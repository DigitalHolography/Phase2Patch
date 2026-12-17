"""The article's framewise two-stage VapourSynth BM3DCUDA baseline."""

import os
from pathlib import Path

import numpy as np


def cuda_filter():
    try:
        import vapoursynth as vs
    except ImportError as error:
        raise RuntimeError("The article BM3D baseline requires VapourSynth with BM3DCUDA") from error

    plugin = os.environ.get("LDH_BM3D_PLUGIN")
    if not hasattr(vs.core, "bm3dcuda") and plugin:
        vs.core.std.LoadPlugin(path=str(Path(plugin).resolve(strict=True)))
    if not hasattr(vs.core, "bm3dcuda"):
        raise RuntimeError("Install BM3DCUDA or set LDH_BM3D_PLUGIN to its shared library")
    return vs, vs.core.bm3dcuda.BM3Dv2


def frames(noisy):
    vs, filter_clip = cuda_filter()
    count, height, width = noisy.shape
    blank = vs.core.std.BlankClip(width=width, height=height, length=count, format=vs.GRAYS)

    def load_frame(n, f):
        frame = f.copy()
        np.copyto(np.asarray(frame[0]), noisy[n])
        return frame

    source = vs.core.std.ModifyFrame(blank, blank, load_frame)
    # VapourSynth takes sigma on a 0–255 scale for float images as well.
    settings = dict(sigma=255 * .08, radius=0, block_step=4)
    basic = filter_clip(source, **settings)
    refined = filter_clip(source, ref=basic, **settings)
    for frame in refined.frames(prefetch=8, backlog=16, close=True):
        yield np.asarray(frame[0])
