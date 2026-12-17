"""Fixed optimizer budgets for the paper and single-record experiments."""

from math import gcd
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..methods.phase2patch import DonorSamples, masked_loss
from ..methods.registry import PRIMARY, TEMPORAL, build_model, model_config


class BaselineSamples:
    def __init__(self, record, method):
        self.record = record
        self.radius = 2 if method in TEMPORAL else 0
        self.targets = [i for i in range(self.radius, len(record.frames)-self.radius)
                        if record.valid[i-self.radius:i+self.radius+1].all()]
        self.size = min(256 if method == "neighbor2neighbor" else 128, *record.frames.shape[1:])
        self.paired = record.array("paired.npy") if method == "noise2noise" else None
        if method == "noise2noise" and self.paired is None:
            raise ValueError("Noise2Noise requires independent paired synthetic observations")

    def __call__(self, index, rng):
        record, size = self.record, self.size
        height, width = record.frames.shape[1:]
        top, left = int(rng.integers(height-size+1)), int(rng.integers(width-size+1))
        y, x = slice(top, top+size), slice(left, left+size)
        images = (np.stack((record.frames[index, y, x], self.paired[index, y, x]))
                  if self.paired is not None else record.frames[index-self.radius:index+self.radius+1, y, x])
        mask = record.masks["roi"][None, y, x].astype(np.float32)
        if rng.random() < .5:
            images, mask = images[..., ::-1], mask[..., ::-1]
        if rng.random() < .5:
            images, mask = images[..., ::-1, :], mask[..., ::-1, :]
        turns = int(rng.integers(4))
        images, mask = (np.rot90(array, turns, axes=(-2, -1)) for array in (images, mask))
        if self.radius and rng.random() < .5:
            images = images[::-1]
        return np.ascontiguousarray(images), np.ascontiguousarray(mask)


def train_fixed(record, method, folder, *, updates=8000, size=16, device="cuda",
                learning_rate=None, initialization=None, score_every=0, on_checkpoint=None):
    if updates < 1 or size < 1 or score_every < 0 or learning_rate is not None and learning_rate <= 0:
        raise ValueError("Use a positive budget, patch size and learning rate")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / "fixed.pt"
    last = folder / "resume.pt"
    primary = method in PRIMARY
    batch_size = 1 if method == "stbn" else 2
    if size > min(record.frames.shape[1:]) and primary:
        raise ValueError("Patch exceeds frame dimensions")
    samples = DonorSamples(record, method, size) if primary else BaselineSamples(record, method)
    pool = samples.targets
    if not pool:
        raise ValueError(f"{record.path.name}: no eligible training targets")
    steps = (len(pool)+batch_size-1)//batch_size if primary else gcd(250, updates)
    rate = learning_rate or {"udvd": 1e-4}.get(method, 5e-5 if primary else 3e-4)
    recipe = dict(method=method, size=size, budget=updates, learning_rate=rate,
                  record=str(record.path.resolve()), device=str(device),
                  initialization=str(Path(initialization).resolve()) if initialization else "")
    if final.is_file():
        if torch.load(final, map_location="cpu", weights_only=True)["recipe"] != recipe:
            raise ValueError(f"{folder}: saved checkpoint has a different recipe")
        return final

    device = torch.device(device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    generator = torch.Generator().manual_seed(2026)
    config = model_config(method, (updates+steps-1)//steps)
    model, adapter = build_model(method, config)
    model.to(device)
    if initialization is not None:
        source = torch.load(initialization, map_location="cpu", weights_only=True)
        model.load_state_dict(source["weights"])
    optimizer_type = torch.optim.AdamW if primary else torch.optim.Adam
    optimizer = optimizer_type(model.parameters(), lr=rate, weight_decay=.01 if primary else
                               1e-8 if method == "blind2unblind" else 0.)
    completed, elapsed = 0, 0.
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["recipe"] != recipe:
            raise ValueError(f"{folder}: saved training state has a different recipe")
        model.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["numpy_rng"]
        generator.set_state(saved["generator"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        completed, elapsed = saved["updates"], saved["training_seconds"]

    def state():
        return dict(weights=model.state_dict(), method=method, size=size, config=config, recipe=recipe,
                    updates=completed, training_seconds=elapsed)

    def save(path, values):
        temporary = path.with_suffix(".tmp")
        torch.save(values, temporary)
        temporary.replace(path)

    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    benchmark = torch.backends.cudnn.benchmark
    cudnn_deterministic = torch.backends.cudnn.deterministic
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=method == "stbn")
    try:
        while completed < updates:
            epoch = completed // steps + 1
            # Mirror the article's seeded order. Primary training visits each target once per pass.
            first = int(rng.choice(len(pool)))
            candidates = ([i for i in range(len(pool)) if i != first] if primary else len(pool))
            extra = (len(pool) if primary else steps * batch_size) - 1
            choices = np.r_[first, rng.choice(candidates, extra, replace=not primary)]
            rng.shuffle(choices)
            started = perf_counter()
            model.train()
            for start in range(0, len(choices), batch_size):
                batch = [samples(pool[i], rng) for i in choices[start:start+batch_size]]
                tensors = [torch.from_numpy(np.stack(arrays)).to(device) for arrays in zip(*batch)]
                optimizer.zero_grad(set_to_none=True)
                if primary:
                    loss = masked_loss(model, *tensors)
                else:
                    loss = adapter.loss(model, *tensors, config, epoch, generator)["total"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{method}: nonfinite loss at update {completed + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1. if primary else 5., error_if_nonfinite=True)
                optimizer.step()
                completed += 1
                if completed == updates:
                    break
                if on_checkpoint and score_every and completed % score_every == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    elapsed += perf_counter() - started
                    model.eval()
                    on_checkpoint(completed, model, adapter, config)
                    model.train()
                    started = perf_counter()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed += perf_counter() - started
            if completed == updates:
                save(final, state())
                last.unlink(missing_ok=True)
            elif not primary or epoch % 5 == 0:
                save(last, dict(state(), optimizer=optimizer.state_dict(), numpy_rng=rng.bit_generator.state,
                                generator=generator.get_state(), torch_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
            print(f"{record.path.name}/{method}: {completed}/{updates} updates, loss {loss.item():.6g}", flush=True)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cudnn.benchmark = benchmark
        torch.backends.cudnn.deterministic = cudnn_deterministic
    return final
