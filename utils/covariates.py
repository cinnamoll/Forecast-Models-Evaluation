"""Exogenous covariates and the role split that keeps them leak-free.

``known_future`` (calendar, day-ahead price) spans the horizon; ``past_only``
(weather, BESS soc) stops at the origin.  Sources live under ``data/exogenous``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

#: Raw ERA5 column -> model feature name.
WEATHER_COLUMNS = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "cloud_cover": "cloud_cover",
    "shortwave_radiation": "ghi",
    "wind_speed_10m": "wind_speed",
}

CALENDAR_COLUMNS = ("hour", "dayofweek")
#: ``temperature`` stands in for ``ghi``: it ablates under 4 % here, while ``ghi``
#: cost Timestral +3.7 % on Belgium PV.  ``--covariates`` gives it back.
TIMESHAP_COLUMNS = ("hour", "dayofweek", "humidity", "temperature", "cloud_cover")

#: ``base -> (period in the column's own units, period in days)``.  A checkpoint
#: with an embedding table wants the integer code; a numeric reader wants the pair.
CYCLIC_CALENDAR = {"hour": (24.0, 1), "dayofweek": (7.0, 7)}

CYCLIC_SUFFIXES = ("_sin", "_cos")


def cyclic_columns(base: str) -> tuple:
    return tuple(f"{base}{suffix}" for suffix in CYCLIC_SUFFIXES)


def base_variable(column: str) -> str:
    """``hour_sin`` -> ``hour``; TimeSHAP scores one player per variable, not column."""
    for suffix in CYCLIC_SUFFIXES:
        if column.endswith(suffix):
            return column[: -len(suffix)]
    return column


def expand_cyclic_names(columns, cycles: dict) -> list:
    """``hour`` -> ``hour_sin, hour_cos``, only when that pair exists in ``cycles``."""
    expanded = []
    for name in columns:
        pair = cyclic_columns(name) if base_variable(name) == name else ()
        expanded.extend(pair if pair and pair[0] in cycles else (name,))
    return expanded


def rows_per_day(frame: pd.DataFrame) -> int:
    """Rows per day, measured on ``ds``: London is 30-minute data, the others 15."""
    if "ds" not in frame.columns:
        raise KeyError("a frame without a 'ds' column has no measurable day length")
    step = pd.to_datetime(pd.Series(frame["ds"])).diff().median()
    if not step or np.isnan(pd.Timedelta(step).total_seconds()):
        raise ValueError("cannot measure the step of a frame with a single timestamp")
    return max(int(round(pd.Timedelta(hours=24) / pd.Timedelta(step))), 1)


def cyclic_calendar(frame: pd.DataFrame, columns=None, steps_per_day: int = 24) -> tuple:
    """Replace integer calendar codes by ``(sin, cos)`` on the natural period.

    Returns ``(frame, cycles)``, ``cycles`` mapping each new column to its cycle
    length in rows, which ``utils.timeshap.periodic_background`` reads.
    """
    columns = tuple(CYCLIC_CALENDAR if columns is None else columns)
    present = [c for c in columns if c in frame.columns]
    if not present:
        return frame, {}
    two_pi = 2.0 * np.pi
    blocks, cycles = [], {}
    for column in frame.columns:
        if column not in present:
            blocks.append(frame[[column]])
            continue
        period_units, period_days = CYCLIC_CALENDAR[column]
        angle = two_pi * frame[column].to_numpy(dtype=float) / period_units
        blocks.append(pd.DataFrame({f"{column}_sin": np.sin(angle),
                                    f"{column}_cos": np.cos(angle)}, index=frame.index))
        for name in cyclic_columns(column):
            cycles[name] = int(period_days * steps_per_day)
    return pd.concat(blocks, axis=1), cycles



def calendar_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    """The paper's day/hour block; ``dayofweek`` runs Monday..Sunday as 0..6."""
    index = pd.DatetimeIndex(index)
    return pd.DataFrame(
        {
            "hour": index.hour.to_numpy(),
            "dayofweek": index.dayofweek.to_numpy(),
        },
        index=index,
    )


def _naive(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Drop the timezone: the exogenous archives are stored on wall clock."""
    index = pd.DatetimeIndex(index)
    return index.tz_localize(None) if index.tz is not None else index


def weather_frame(dataset: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hourly reanalysis interpolated onto ``index``, one column per feature."""
    path = (Path(__file__).resolve().parents[1] / "data" / "exogenous" / "weather" / {
        "belgium": "brussels_2024.csv",
        "germany": "lower_saxony_approx_2024.csv",
        "london": "london_2013.csv",
        "zonnedael": "zonnedael_approx_2013.csv",
    }[dataset])
    if not path.exists():
        raise FileNotFoundError(f"weather archive missing for {dataset}: {path}")
    raw = pd.read_csv(path, parse_dates=["time"])
    raw = raw.set_index("time").sort_index()
    present = [c for c in WEATHER_COLUMNS if c in raw.columns]
    if not present:
        raise ValueError(f"{path.name} carries none of {sorted(WEATHER_COLUMNS)}")

    target = _naive(index)
    grid = raw[present].reindex(raw.index.union(target)).interpolate(method="time")
    values = grid.reindex(target)[present].rename(columns=WEATHER_COLUMNS)
    # Edges only: a gap inside the archive stays NaN rather than becoming data.
    values = values.ffill().bfill()
    if values.isna().any().any():
        raise ValueError(f"{path.name} leaves NaN inside {target[0]} .. {target[-1]}")
    values.index = pd.DatetimeIndex(index)
    return values


def _belgium_house_dir(house: int) -> Path:
    root = Path(__file__).resolve().parents[1] / "data" / "exogenous" / "Belgium"
    for candidate in sorted(root.glob(f"house{house}_*")):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"no Belgium exogenous directory for house {house} under {root}")


def price_frame(dataset: str, house: int | None, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Day-ahead price aligned to ``index``; Belgium only, empty frame elsewhere."""
    if dataset != "belgium" or house is None:
        return pd.DataFrame(index=index)
    path = _belgium_house_dir(house) / "day_ahead_prices.csv"
    if not path.exists():
        return pd.DataFrame(index=index)
    raw = pd.read_csv(path, parse_dates=["datetime"])
    column = [c for c in raw.columns if c != "datetime"][0]
    series = raw.set_index("datetime")[column].sort_index().astype(float)
    target = _naive(index)
    # Constant per hour: hold the last cleared value, never interpolate a price.
    aligned = series.reindex(series.index.union(target)).ffill().bfill().reindex(target)
    frame = pd.DataFrame({"day_ahead_price": aligned.to_numpy()}, index=pd.DatetimeIndex(index))
    return frame


def soc_frame(dataset: str, house: int | None, task: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """BESS state of charge, BESS tasks only.

    Readings outside [0, 1] are sensor glitches (the released file reaches 6.5):
    they are kept as missing and carried forward, as a controller would see them.
    """
    if dataset != "belgium" or house is None or task != "battery":
        return pd.DataFrame(index=index)
    path = _belgium_house_dir(house) / "soc.csv"
    if not path.exists():
        return pd.DataFrame(index=index)
    raw = pd.read_csv(path, parse_dates=["datetime"])
    column = [c for c in raw.columns if c != "datetime"][0]
    series = raw.set_index("datetime")[column].astype(float).sort_index()
    series = series.where(series.between(0.0, 1.0))
    target = _naive(index)
    aligned = series.reindex(series.index.union(target)).ffill().reindex(target)
    if aligned.isna().all():
        return pd.DataFrame(index=index)
    aligned = aligned.bfill()
    return pd.DataFrame({"soc": aligned.to_numpy()}, index=pd.DatetimeIndex(index))


def roles_for(frame: pd.DataFrame) -> dict:
    """Split the covariate columns by role.

    ``known_future`` may be read over the horizon (calendar plus day-ahead price),
    everything else measured is ``past_only``.
    """
    # Cyclic pairs stay out of ``categorical`` so they reach a model as a number.
    calendar_names = tuple(name for base in CYCLIC_CALENDAR for name in cyclic_columns(base))
    known_future_columns = CALENDAR_COLUMNS + calendar_names + ("day_ahead_price",)
    categorical_columns = CALENDAR_COLUMNS

    known_future, past_only, categorical = [], [], []
    for column in frame.columns:
        if column in known_future_columns:
            known_future.append(column)
        else:
            past_only.append(column)
        if column in categorical_columns:
            categorical.append(column)
    return {
        "known_future": known_future,
        "past_only": past_only,
        "categorical": [c for c in categorical if c in frame.columns],
    }


def restrict_columns(frame: pd.DataFrame, roles: dict, keep) -> tuple:
    """Keep ``keep`` covariate columns and re-derive the roles.

    Roles are recomputed, not filtered: a dropped column must leave every list at
    once, or ``prepare_inputs`` would still ask for it.
    """
    missing = [column for column in keep if column not in frame.columns]
    if missing:
        raise KeyError(f"covariates not in the frame: {missing} "
                       f"(available: {[c for c in frame.columns if c not in ('unique_id', 'ds', 'y')]})")
    wanted = set(keep)
    labels = [c for c in ("unique_id", "ds", "y") if c in frame.columns]
    pruned = frame[labels + [c for c in frame.columns if c in wanted]]
    # Labels are carried for the caller but are not channels.
    covariates = [c for c in pruned.columns if c not in ("unique_id", "ds", "y")]
    if not covariates:
        return pruned, {"known_future": [], "past_only": [], "categorical": []}
    return pruned, roles_for(pruned[covariates])


def build_covariates(dataset: str, index: pd.DatetimeIndex, task: str,
                     level: str = "COV", house: int | None = None):
    """Covariate frame aligned to ``index`` plus its role split.

    ``level="L0"`` is the paper's baseline, the calendar block only.
    """
    index = pd.DatetimeIndex(index)
    if level not in ("L0", "COV"):
        raise ValueError(f"unknown covariate level {level!r}; known: ('L0', 'COV')")

    blocks = [calendar_frame(index)]
    if level == "COV":
        blocks.append(weather_frame(dataset, index))
        blocks.append(price_frame(dataset, house, index))
        blocks.append(soc_frame(dataset, house, task, index))

    frame = pd.concat(blocks, axis=1)
    frame = frame.loc[:, ~frame.columns.duplicated()]
    frame.index = index
    frame.index.name = "ds"
    if frame.isna().any().any():
        missing = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"covariates {missing} carry NaN for {dataset}")
    return frame, roles_for(frame)


def attach_block(frame: pd.DataFrame, dataset: str, house: int | None, task: str,
                 column: str) -> pd.DataFrame:
    """Append one optional block that the task gate skipped (``soc``, price).

    The explained model then runs *with* that channel, unlike the benchmark's own
    run for the series, and the report has to say so.
    """
    index = pd.DatetimeIndex(frame["ds"])
    builders = {
        "soc": lambda: soc_frame(dataset, house, "battery", index),
        "day_ahead_price": lambda: price_frame(dataset, house, index),
    }
    if column not in builders:
        raise KeyError(f"cannot attach {column!r}: known optional blocks are "
                       f"{sorted(builders)}; available now: "
                       f"{[c for c in frame.columns if c not in ('unique_id', 'ds', 'y')]}")
    block = builders[column]()
    if block.empty or column not in block.columns:
        raise KeyError(f"{column!r} is not available for {dataset}/{task} (house={house}); "
                       f"available now: "
                       f"{[c for c in frame.columns if c not in ('unique_id', 'ds', 'y')]}")
    block = block.reset_index(drop=True)
    block.index = frame.index
    return pd.concat([frame, block], axis=1)


def scale_covariates(frame: pd.DataFrame, roles: dict, train_end: int) -> pd.DataFrame:
    """Min-max scale continuous covariates to [0, 1] on rows before ``train_end``.

    Bounds come from the training rows only, so the test range cannot leak in;
    categorical codes stay integers because the models embed them.
    """
    scaled = frame.copy()
    for column in frame.columns:
        if column in roles["categorical"]:
            continue
        train = frame[column].iloc[:train_end]
        low, high = float(train.min()), float(train.max())
        span = high - low
        if span <= 0:
            scaled[column] = 0.0
        else:
            scaled[column] = ((frame[column] - low) / span).clip(0.0, 1.0)
    return scaled


def shift_past_only(frame: pd.DataFrame, roles: dict, points: int) -> pd.DataFrame:
    """Lag every past-only column by ``points`` steps.

    A row at ``t`` predicts from ``t``'s covariates, so a measured one must be the
    value known at the origin, ``t - horizon``.  Call it after subsampling:
    ``points`` counts rows of ``frame``.
    """
    if points <= 0 or not roles["past_only"]:
        return frame
    shifted = frame.copy()
    for column in roles["past_only"]:
        shifted[column] = frame[column].shift(int(points)).bfill()
    return shifted


def points_per_day(index) -> int:
    """Points in one wall-clock day of an already subsampled grid."""
    steps = pd.Series(pd.DatetimeIndex(index)).diff().dropna()
    if steps.empty:
        return 1
    return max(1, int(round(86400.0 / float(steps.dt.total_seconds().median()))))


def target_features(y: pd.Series, horizon: int, per_day: int) -> pd.DataFrame:
    """Lag and rolling features of the target, all known at the forecast origin.

    Every lag is at least ``horizon``; leading NaNs stay NaN (no history there),
    and the ``y_`` prefix keeps the columns out of the TimeSHAP player set.
    """
    lags = sorted({lag for lag in (horizon, 2 * horizon, per_day, 2 * per_day, 7 * per_day)
                   if lag >= horizon})
    columns = {}
    for lag in lags:
        columns[f"y_lag_{lag}"] = y.shift(lag)
    shifted = y.shift(horizon)
    for width in sorted({per_day, 7 * per_day}):
        window = shifted.rolling(width, min_periods=max(2, width // 4))
        columns[f"y_mean_{width}"] = window.mean()
        columns[f"y_std_{width}"] = window.std()
    week = 7 * per_day
    columns[f"y_delta_{week}"] = shifted - y.shift(week + horizon)
    return pd.DataFrame(columns, index=y.index)


def attach_target_features(frame: pd.DataFrame, y: pd.Series, horizon: int,
                           per_day: int | None = None) -> pd.DataFrame:
    """``frame`` plus :func:`target_features`, row-aligned."""
    per_day = per_day or points_per_day(y.index)
    block = target_features(y.reset_index(drop=True), horizon, per_day)
    base = frame.reset_index(drop=True)
    return pd.concat([base, block.reset_index(drop=True)], axis=1)


def column_groups(columns) -> dict:
    """``column -> block name`` for the TimeSHAP player set.

    Grouping is physical, not syntactic: ``ghi`` and ``cloud_cover`` are one
    player, so Shapley cannot split credit between two channels of one signal.
    """
    feature_groups = {
        "time_of_day": ("hour",) + cyclic_columns("hour"),
        "day_of_week": ("dayofweek",) + cyclic_columns("dayofweek"),
        "temperature": ("temperature",),
        "radiation": ("ghi", "cloud_cover"),
        "air": ("humidity", "wind_speed"),
        "price": ("day_ahead_price",),
        "state": ("soc",),
    }
    groups = {}
    for column in columns:
        for group, members in feature_groups.items():
            if column in members:
                groups[column] = group
                break
        else:
            groups[column] = "other"
    return groups


def group_columns(columns) -> dict:
    """``block name -> [columns]``, in the physical block order."""
    group_order = ("time_of_day", "day_of_week", "temperature", "radiation",
                   "air", "price", "state")
    per_column = column_groups(columns)
    grouped = {}
    for column, group in per_column.items():
        grouped.setdefault(group, []).append(column)
    ordered = {name: grouped[name] for name in group_order if name in grouped}
    for name in sorted(set(grouped) - set(ordered)):
        ordered[name] = grouped[name]
    return ordered
