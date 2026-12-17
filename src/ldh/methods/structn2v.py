"""StructN2V adapter following the official structured-mask construction.

The official BSD-3-Clause implementation masks sparse target pixels together
with a user-selected line around each target and computes loss at the target
pixels only.  This adapter keeps that construction while using the benchmark's
common grayscale U-Net and data pipeline.
"""
import torch

from .neighbor_arch import UNet


def build_model(config):
    return UNet(in_nc=1, out_nc=1, n_feature=int(config["features"]),
                blindspot=False)


def predict(model, images, config):
    del config
    return model(images)


def structured_masks(images, probability, radius, orientation, generator):
    batch, _, height, width = images.shape
    target = (torch.rand((batch, 1, height, width), generator=generator,
                         device="cpu") < probability).to(images.device)
    hidden = target.clone()
    if orientation in ("horizontal", "both"):
        for offset in range(1, radius + 1):
            hidden[..., offset:] |= target[..., :-offset]
            hidden[..., :-offset] |= target[..., offset:]
    if orientation in ("vertical", "both"):
        for offset in range(1, radius + 1):
            hidden[..., offset:, :] |= target[..., :-offset, :]
            hidden[..., :-offset, :] |= target[..., offset:, :]
    return target.to(images.dtype), hidden.to(images.dtype)


def loss(model, images, roi, config, epoch, generator):
    del epoch
    target, hidden = structured_masks(
        images, float(config["mask_probability"]), int(config["mask_radius"]),
        config["mask_orientation"], generator,
    )
    replacement = torch.rand(images.shape, generator=generator, device="cpu",
                             dtype=images.dtype).to(images.device)
    prediction = model(images * (1 - hidden) + replacement * hidden)
    valid = target * roi
    value = ((prediction - images).square() * valid).sum() / valid.sum().clamp_min(1)
    return {"total": value, "reconstruction": value,
            "masked_fraction": valid.mean()}
