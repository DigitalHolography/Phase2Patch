"""Phase2Patch training pairs, masked loss, and framewise U-Net."""

import numpy as np
import torch
from torch import nn


def phase_donors(record, index, cycle):
    start, stop = cycle
    phase = (index - start) / (stop - start)
    for left, right in record.cycles:
        if (left, right) == cycle:
            continue
        position = left + phase * (right - left)
        lo = int(position)
        weight = position - lo
        hi = lo if weight < 1e-10 else lo + 1
        if hi == right:
            hi = left
        if record.valid[lo] and record.valid[hi]:
            yield lo, hi, 0. if hi == lo else weight


class DonorSamples:
    def __init__(self, record, method, size):
        self.record = record
        self.method = method
        self.size = size
        self.roi = record.masks["roi"]
        self.budget = max(1, 32768 // size**2)
        if self.roi.size < 320 * 512:
            # Keep the same replacement fraction for small standalone inputs.
            self.budget = min(self.budget, max(1, self.roi.sum() // (4 * size**2)))
        valid = np.flatnonzero(record.valid).tolist()
        self.donors = {}
        if method in {"phase2patch", "full_frame"}:
            for cycle in record.cycles:
                for index in range(*cycle):
                    if record.valid[index]:
                        donors = list(phase_donors(record, index, cycle))
                        if donors:
                            self.donors[index] = donors
            self.targets = list(self.donors)
        else:
            self.targets = valid
        self.valid = valid
        summed = np.pad(self.roi, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        self.inside = (summed[size:, size:] - summed[:-size, size:]
                       - summed[size:, :-size] + summed[:-size, :-size]) == size**2

    def __call__(self, index, rng):
        raw = self.record.frames
        target = raw[index]
        image = target.copy()
        mask = np.zeros_like(self.roi)
        donors = self.donors.get(index, ())
        if self.method == "random_patch":
            donors = [(i, i, 0.) for i in self.valid if i != index]

        def patch(region):
            lo, hi, w = donors[int(rng.integers(len(donors)))]
            if lo == hi:
                return raw[lo][region]
            return np.clip(raw[lo][region] * (1.-w) + raw[hi][region] * w, 0, 1)

        if self.method == "full_frame":
            return image, patch(np.s_[:, :]), self.roi
        remaining = self.budget
        for _ in range(self.budget * 100):
            y = int(rng.integers(self.inside.shape[0]))
            x = int(rng.integers(self.inside.shape[1]))
            region = np.s_[y:y+self.size, x:x+self.size]
            if not self.inside[y, x] or mask[region].any():
                continue
            if self.method == "zero_patch":
                image[region] = 0
            elif self.method == "average_patch":
                image[region] = target[region].mean(dtype=np.float64)
            else:
                image[region] = patch(region)
            mask[region] = True
            remaining -= 1
            if remaining == 0:
                return image, target, mask
        raise ValueError(f"{self.record.path.name}: unable to place {self.budget} {self.size}-pixel patches")


def masked_loss(model, inputs, target, mask):
    """Average squared error over replaced pixels in each training sample."""
    mask = mask.float()
    error = (model(inputs[:, None])[:, 0] - target).square() * mask
    return (error.sum((1, 2)) / mask.sum((1, 2))).mean()


class ConvBlock(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(incoming, outgoing, 3, padding=1),
                                    nn.GroupNorm(8, outgoing), nn.SiLU(),
                                    nn.Conv2d(outgoing, outgoing, 3, padding=1),
                                    nn.GroupNorm(8, outgoing), nn.SiLU())

    def forward(self, image):
        return self.layers(image)


class UNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256, 512, 512)):
        super().__init__()
        self.encoders = nn.ModuleList(ConvBlock(1 if i == 0 else width, width)
                                      for i, width in enumerate(widths))
        self.down = nn.ModuleList(nn.Conv2d(a, b, 3, stride=2, padding=1)
                                  for a, b in zip(widths[:-1], widths[1:]))
        self.bottleneck = ConvBlock(widths[-1], widths[-1])
        self.decoders = nn.ModuleList(ConvBlock(2 * width, width) for width in widths)
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2)
                                for a, b in zip(widths[:-1], widths[1:]))
        self.final = nn.Conv2d(widths[0], 1, 3, padding=1)

    def forward(self, image):
        value = image
        skips = []
        for encoder, down in zip(self.encoders, self.down):
            value = encoder(value)
            skips.append(value)
            value = down(value)
        skips.append(self.encoders[-1](value))
        value = self.bottleneck(skips[-1])
        for level in reversed(range(len(skips))):
            value = self.decoders[level](torch.cat((value, skips[level]), dim=1))
            if level:
                value = self.up[level-1](value)[..., :skips[level-1].shape[-2], :skips[level-1].shape[-1]]
        return self.final(value)
