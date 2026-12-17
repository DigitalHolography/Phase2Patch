"""Adapter for the authors' MIT-licensed STBN repository.

Set ``repository`` in the method config or ``DOPPLER_STBN_REPOSITORY`` to an
official ZKCCZ/STBN checkout.  STBN's PWC correlation implementation is CUDA-
only, so this baseline intentionally fails fast on CPU instead of substituting
a different network.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import types

import torch
import torch.nn.functional as F


class STBNAdapter(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, images, sigma):
        sequence = images[:, :, None].repeat(1, 1, 3, 1, 1)
        noise = torch.full_like(sequence, float(sigma))
        output, _ = self.network(sequence, noise)
        return output


def _official_network(config):
    repository = config.get("repository") or os.environ.get("DOPPLER_STBN_REPOSITORY")
    root = (Path(repository).expanduser().resolve() if repository else
            Path(__file__).resolve().parents[3] / "external" / "STBN")
    if not (root / "models" / "bdc_2_unify.py").is_file():
        raise RuntimeError(
            "STBN needs the official ZKCCZ/STBN checkout at external/STBN; "
            "alternatively set method config 'repository' or "
            "DOPPLER_STBN_REPOSITORY"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    # The upstream correlation module only needs the decorator during import.
    # Remove the shim before libraries such as einops discover tensor backends.
    cupy_stub = None
    try:
        import cupy  # noqa: F401
    except ImportError:
        cupy_stub = types.ModuleType("cupy")
        cupy_stub.memoize = lambda **kwargs: (lambda function: function)
        sys.modules["cupy"] = cupy_stub
    try:
        from pytorch_pwc.correlation import correlation
    finally:
        if cupy_stub is not None and sys.modules.get("cupy") is cupy_stub:
            del sys.modules["cupy"]
    from models.bdc_2_unify import bdc_2_unify

    # Keep the 9x9 correlation and published PWC weights using PyTorch autograd.

    def torch_correlation(tenFirst, tenSecond):
        first, second = tenFirst, tenSecond
        _, _, height, width = first.shape
        padded = F.pad(second, (4, 4, 4, 4))
        return torch.cat([
            (first * padded[:, :, row:row + height,
                            column:column + width]).mean(1, keepdim=True)
            for row in range(9) for column in range(9)
        ], dim=1)

    correlation.FunctionCorrelation = torch_correlation
    return bdc_2_unify(img_channels=3,
                       num_resblocks=int(config["residual_blocks"]),
                       num_channels=int(config["features"]))


def build_model(config):
    if not torch.cuda.is_available():
        raise RuntimeError("The official STBN implementation requires CUDA")
    return STBNAdapter(_official_network(config))


def predict(model, images, config):
    output = model(images, float(config["noise_sigma"]))
    center = images.shape[1] // 2
    return output[:, center, :3].mean(dim=1, keepdim=True)


def loss(model, images, roi, config, epoch, generator):
    del epoch, generator
    output = model(images, float(config["noise_sigma"]))
    mean = output[:, :, :3].permute(0, 1, 3, 4, 2)
    parameters = output[:, :, 3:9].permute(0, 1, 3, 4, 2)
    factor = output.new_zeros((*parameters.shape[:-1], 3, 3))
    factor[..., 0, :] = parameters[..., 0:3]
    factor[..., 1, :2] = parameters[..., 3:5]
    factor[..., 2, :1] = parameters[..., 5:6]
    identity = torch.eye(3, dtype=output.dtype, device=output.device)
    covariance = (factor.transpose(-1, -2) @ factor +
                  (float(config["noise_sigma"]) ** 2 + 1e-6) * identity)
    target = images[:, :, None].expand(-1, -1, 3, -1, -1)
    difference = (target.permute(0, 1, 3, 4, 2) - mean)[..., None]
    mahalanobis = (difference.transpose(-1, -2) @
                   torch.linalg.solve(covariance, difference))[..., 0, 0]
    likelihood = .5 * (mahalanobis + torch.linalg.slogdet(covariance).logabsdet)
    valid = roi[:, None, 0]
    value = (likelihood * valid).sum() / (
        valid.sum().clamp_min(1) * images.shape[1]
    )
    return {"total": value, "negative_log_likelihood": value}
