"""Method identifiers and model construction shared by training and inference."""

from importlib import import_module


LEARNED = ("phase2patch", "noise2noise", "neighbor2neighbor", "blind2unblind", "structn2v", "udvd", "stbn")
CLASSICAL = ("temporal_average", "bm3d")
ABLATIONS = ("full_frame", "random_patch", "average_patch", "zero_patch")
METHODS = LEARNED + CLASSICAL + ABLATIONS
PRIMARY = ("phase2patch", *ABLATIONS)
TEMPORAL = ("udvd", "stbn")


def model_config(method, epochs):
    config = dict(features=48, schedule_epochs=epochs, increase_ratio=2.,
                  mask_width=4, mask_chunk_size=4, lambda_blind=1.,
                  beta_schedule=dict(schedule_epochs=epochs, start_ratio=.4,
                                     end_ratio=1., start_beta=2., end_beta=20.),
                  mask_probability=.02, mask_radius=4, mask_orientation="both",
                  temporal_frames=5, residual_blocks=5, noise_sigma=25/255)
    if method == "stbn":
        config["features"] = 64
    return config


def build_model(method, config):
    if method in PRIMARY:
        from .phase2patch import UNet

        return UNet(), None
    adapter = import_module(f".{method}", package=__package__)
    return adapter.build_model(config), adapter
