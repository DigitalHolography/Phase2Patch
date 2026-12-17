"""Canonical Noise2Noise for synthetic records with an independent target.

The runner puts the input and independent noisy target in channels zero and
one during training.  Inference still receives one channel.  This prevents a
real recording from being silently presented as a canonical Noise2Noise pair.
"""
import torch

from .neighbor_arch import UNet


def build_model(config):
    return UNet(in_nc=1, out_nc=1, n_feature=int(config["features"]),
                blindspot=False)


def predict(model, images, config):
    del config
    return model(images[:, :1])


def loss(model, images, roi, config, epoch, generator):
    del config, epoch, generator
    if images.shape[1] != 2:
        raise ValueError(
            "Noise2Noise training needs input and independent noisy target"
        )
    prediction = model(images[:, :1])
    squared = (prediction - images[:, 1:2]).square() * roi
    value = squared.sum() / roi.sum().clamp_min(1)
    return {"total": value, "reconstruction": value}
