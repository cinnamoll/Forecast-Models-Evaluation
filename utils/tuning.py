"""Which tuning run supplies the parameters of a reported cell.

Tuning sets are single 15-minute series (germany, zonnedael9, belgium_pv1) whose
parameters transfer to the cells mapped below; an unmapped dataset raises.
"""

from __future__ import annotations

from pathlib import Path

from utils.protocol import sampling_tag

#: Part of the study and JSON file names; bump when the search space changes so an
#: old run stays readable instead of being silently reused.
SPACE_VERSION = 2

#: Series the search is allowed to run on, in the spelling the JSON files use.
TUNE_SETS = ("germany", "zonnedael9", "belgium_pv1")

#: Reported cell -> the tuning set its parameters come from; the tuning cells
#: select themselves, so the appendix has to say their row is self-tuned.
TRANSFER = {
    "germany": "germany",
    "zonnedael9": "zonnedael9",
    "belgium_pv1": "belgium_pv1",
    "london": "zonnedael9",
    "zonnedael8": "zonnedael9",
    "zonnedael43": "zonnedael9",
    "belgium_pv2": "belgium_pv1",
    "belgium_pv3": "belgium_pv1",
    "belgium_pv4": "belgium_pv1",
    "belgium_bess1": "belgium_pv1",
    "belgium_bess2": "belgium_pv1",
    "belgium_bess3": "belgium_pv1",
    "belgium_bess4": "belgium_pv1",
}

#: Dataset spelling of ``scripts/run_benchmark.py`` -> tuning set.  A dataset is one
#: run over all its series, so Belgium's eight series share PV house 1's search.
RUN_SOURCE = {
    "germany": "germany",
    "london": "zonnedael9",
    "zonnedael": "zonnedael9",
    "belgium": "belgium_pv1",
}


def tune_source(dataset: str) -> str:
    """Tuning set that supplies ``dataset`` (a tuning set supplies itself)."""
    source = RUN_SOURCE.get(dataset, dataset)
    if source not in TUNE_SETS:
        raise KeyError(f"{dataset!r} has no tuning source; known: {', '.join(sorted(RUN_SOURCE))}")
    return source


def transfer_targets(source: str) -> list[str]:
    """Reported cells that borrow the parameters tuned on ``source``."""
    return sorted(cell for cell, origin in TRANSFER.items() if origin == source)


def _tuned_file(root, model: str, source: str, level: str, sampling_rate: float,
                space_version: int) -> Path:
    return (Path(root) / "tuning"
            / f"{model}_{source}_{level}_{sampling_tag(sampling_rate)}_v{space_version}.json")


def tuned_resolution(root, model: str, dataset: str, level: str, sampling_rate: float,
                     space_version: int = SPACE_VERSION):
    """Path of the tuned JSON for a cell, plus the sampling rate it was tuned at.

    The tuned values are architecture choices, independent of the sampling grid, so
    a 100 % search is reused at every other rate: prefer the exact rate, else the
    100 % file.  ``(path, None)`` means the cell trains on the paper's defaults.
    """
    source = tune_source(dataset)
    exact = _tuned_file(root, model, source, level, sampling_rate, space_version)
    if exact.exists():
        return exact, float(sampling_rate)
    fallback = _tuned_file(root, model, source, level, 100.0, space_version)
    if fallback.exists():
        return fallback, 100.0
    return exact, None

