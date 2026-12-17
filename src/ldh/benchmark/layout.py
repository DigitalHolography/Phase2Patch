"""Paths for benchmark outputs."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CohortLayout:
    root: Path

    @property
    def methods(self):
        return self.root / "methods"

    def comparison_figure(self, recording, *, ablation=False):
        filename = "denoising_comparison_ablation.png" if ablation else "denoising_comparison.png"
        return self.root / "results" / "comparison_figures" / recording / filename

    def comparison_video(self, recording):
        return self.root / "results" / "comparison_videos" / recording / "comparison.avi"

    @property
    def tradeoffs(self):
        return self.root / "results" / "table_tradeoffs"
