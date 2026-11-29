"""Evaluation protocol: windows, horizon, sampling grid, result paths.

Horizon shrinks with the sampling rate (192 / 96 / 64 / 48 points, two days at 15
minutes); frequency labels use the dataset's **native** step, 30 minutes on LCL.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

#: Evaluation window per dataset, as ``data/README.md``; ``end`` is exclusive.
DATASET_WINDOWS = {
    "belgium": ("2024-01-01 00:00:00", "2024-04-01 00:00:00"),
    "germany": ("2024-01-01 00:00:00", "2024-04-01 00:00:00"),
    "london": ("2013-01-01 00:00:00", "2014-01-01 00:00:00"),
    "zonnedael": ("2013-01-01 00:00:00", "2013-07-01 00:00:00"),
}

#: Native step in minutes: London LCL is half-hourly, everything else quarter-hourly.
DATASET_STEP_MINUTES = {
    "belgium": 15,
    "germany": 15,
    "london": 30,
    "zonnedael": 15,
}


def window(dataset: str):
    """``(start, end)`` timestamps of a dataset's evaluation window."""
    start, end = DATASET_WINDOWS[dataset]
    return pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")


def step_minutes(sampling_rate: float) -> int:
    """Subsampling factor of the paper: 100 % keeps every point, 25 % every fourth."""
    return max(1, int(round(100.0 / float(sampling_rate))))


def horizon_for(sampling_rate: float) -> int:
    """Horizon in points: 192 at 100 %, 48 at 25 %."""
    return 192 // step_minutes(sampling_rate)


def freq_for(sampling_rate: float, dataset: str | None = None, style: str = "min") -> str:
    """Frequency label handed to the model, on the dataset's **native** step.

    ``dataset=None`` keeps the paper's 15-minute grid.  Labelling London
    ``15min`` makes every generated clock run at half speed.
    """
    base = DATASET_STEP_MINUTES[dataset] if dataset else 15
    minutes = int(base * step_minutes(sampling_rate))
    return f"{minutes}T" if style == "T" else f"{minutes}min"


def steps_per_day(sampling_rate: float, dataset: str | None = None) -> int:
    """Points in one wall-clock day after subsampling."""
    base = DATASET_STEP_MINUTES[dataset] if dataset else 15
    return int(round(1440.0 / (base * step_minutes(sampling_rate))))


def sampling_tag(sampling_rate: float) -> str:
    """Directory tag the paper's tree already uses (25, 33, 50, 100)."""
    return f"{float(sampling_rate):.0f}"


def runs_for(model: str) -> int:
    """Runs per cell: one for a deterministic model, ten when seeds are averaged."""
    return 1 if model in ("LightGBM", "Chronos2", "Timestral", "TimesFM3") else 10


def run_dir(root, dataset: str, model: str, sampling_rate: float, run: int = 1,
            epochs: int | None = None, style: str = "run", exog_level: str = "L0"):
    """Result directory of one run.

    ``style="epochs"`` gives the NeuralForecast/GluonTS layout
    ``Epochs_<epochs>_<n>``; any ``exog_level`` but ``L0`` adds a component, so an
    improved run cannot overwrite the paper's tree.
    """
    base = Path(root) / f"results_{dataset}" / model / f"Sampling_{sampling_tag(sampling_rate)}"
    if exog_level != "L0":
        if exog_level not in ("L0", "COV"):
            raise ValueError(f"unknown exog level {exog_level!r}; known: {('L0', 'COV')}")
        base = base / exog_level
    if style == "epochs":
        return base / f"Epochs_{epochs}_{run}"
    return base / f"Run_{run}"


def validation_windows(n_points: int, horizon: int, steps_per_day_: int,
                       days: int = 14) -> list[tuple[int, int]]:
    """``[(train_end, eval_end)]`` windows inside the tuning block.

    Anchored **backwards** from the test edge, so the window closest to the test
    block is always evaluated instead of the remainder being dropped there.
    """
    if n_points <= horizon:
        raise ValueError(f"series of {n_points} points cannot hold horizon {horizon}")
    block = int(days) * steps_per_day_
    val_end = n_points - horizon
    val_start = max(horizon, val_end - block)
    windows, end = [], val_end
    while end - horizon >= val_start:
        windows.append((end - horizon, end))
        end -= horizon
    if not windows:
        raise ValueError("validation block is shorter than one horizon")
    return list(reversed(windows))
