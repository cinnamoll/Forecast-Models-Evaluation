"""TimeSHAP: exact Shapley over four history days plus covariate blocks.

Inactive players are replaced by the hour-of-day training mean and ``N <= 12``
players are enumerated, so the values carry no sampling error.  Nothing here
refits a model: a game whose ``f`` changes between coalitions has no Shapley
values, so refitting is the caller's job.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from utils.covariates import base_variable


@dataclass(frozen=True)
class Player:
    name: str
    positions: Tuple[int, ...]
    columns: Tuple[str, ...]
    kind: str = "covariate"

    @property
    def size(self) -> int:
        return len(self.positions)


def temporal_players(n_context: int, steps_per_day: int) -> List[Player]:
    """``hist_d1`` (most recent day) .. ``hist_d4``; fewer when the context is shorter."""
    players = []
    for day in range(1, 5):
        end = n_context - (day - 1) * steps_per_day
        start = max(0, n_context - day * steps_per_day)
        if end <= start:
            break
        players.append(Player(name=f"hist_d{day}", positions=tuple(range(start, end)),
                              columns=("y",), kind="temporal"))
    return players


def covariate_players(frame: pd.DataFrame, groups: Dict[str, Sequence[str]],
                      roles: Dict[str, Sequence[str]], n_context: int) -> List[Player]:
    """One player per covariate block.

    A known-future block owns its horizon rows too, a past-only block only the
    context rows — that is all the model is ever given of it.
    """
    known = set(roles.get("known_future", []))
    players = []
    for name, columns in groups.items():
        present = tuple(c for c in columns if c in frame.columns)
        if not present:
            continue
        rows = tuple(range(len(frame))) if all(c in known for c in present) else tuple(range(n_context))
        players.append(Player(name=name, positions=rows, columns=present, kind="covariate"))
    return players


def players_per_variable(frame: pd.DataFrame, roles: Dict[str, Sequence[str]],
                         n_context: int) -> List[Player]:
    """One player per covariate variable, not per physical block: ``2^C`` coalitions.

    A cyclic pair (``hour_sin``/``hour_cos``) stays one player, since no game can
    separate columns that are exact functions of each other.
    """
    known = set(roles.get("known_future", []))
    order, grouped = [], {}
    for column in frame.columns:
        if column in ("unique_id", "ds", "y"):
            continue
        variable = base_variable(column)
        if variable not in grouped:
            grouped[variable] = []
            order.append(variable)
        grouped[variable].append(column)
    players = []
    for variable in order:
        columns = tuple(grouped[variable])
        rows = (tuple(range(len(frame))) if all(c in known for c in columns)
                else tuple(range(n_context)))
        players.append(Player(name=variable, positions=rows, columns=columns, kind="covariate"))
    return players


def periodic_background(frame: pd.DataFrame, steps_per_day: int, train_end: int,
                        cycles: Dict[str, int] | None = None) -> pd.DataFrame:
    """Per-phase mean of every numeric column over the training rows, one day by default.

    ``cycles`` overrides a column's period in rows (a weekly column needs
    ``7 * steps_per_day``).  A column that already equals its own phase profile is
    rotated half a cycle: otherwise the background reproduces it, ``phi ≡ 0``, and
    the time-of-day effect silently disappears.
    """
    numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    train = frame.iloc[:train_end][numeric]
    if train.empty:
        raise ValueError("no training rows to build the background from")
    index = np.arange(len(frame))
    periods = {column: max(int((cycles or {}).get(column, steps_per_day)), 1)
               for column in numeric}

    profile = pd.DataFrame(index=frame.index, columns=numeric, dtype=float)
    for period in sorted(set(periods.values())):
        columns = [c for c in numeric if periods[c] == period]
        slots = index % period
        means = train[columns].groupby(slots[: len(train)]).mean()
        column_means = train[columns].mean()
        table = pd.DataFrame(index=range(period), columns=columns, dtype=float)
        for phase in range(period):
            table.loc[phase] = means.loc[phase] if phase in means.index else column_means
        profile[columns] = table.iloc[slots].to_numpy()

    for column in numeric:
        period = periods[column]
        shift = period // 2
        if shift <= 0:
            continue
        original = frame[column].to_numpy(dtype=float)
        values = profile[column].to_numpy(dtype=float)
        if not _is_phase_profile(original, values):
            continue
        table = np.full(period, float(np.nanmean(values)) if values.size else 0.0)
        take = min(period, len(original))
        table[:take] = original[:take]
        slots = index % period
        profile[column] = table[(slots + shift) % period]
    return profile


def _is_phase_profile(original: np.ndarray, values: np.ndarray, atol: float = 1e-9) -> bool:
    """Does ``values`` reproduce ``original`` up to rounding of the per-phase mean?"""
    if original.shape != values.shape:
        return False
    scale = float(np.nanmax(np.abs(values))) if values.size else 0.0
    return bool(np.allclose(original, values, rtol=0.0, atol=atol * max(scale, 1.0)))


def apply_coalition(frame: pd.DataFrame, background: pd.DataFrame, players: Sequence[Player],
                    active: Iterable[str], mode: str = "background") -> pd.DataFrame:
    """``h_X(z)``: rows of inactive players are replaced by the background.

    ``mode`` is ``background`` (hour-of-day profile), ``mean`` (one constant per
    column) or ``zero`` (only meaningful for the scaled covariates).
    """
    active = set(active)
    perturbed = frame.copy()
    for player in players:
        if player.name in active:
            continue
        rows = list(player.positions)
        columns = [c for c in player.columns if c in frame.columns and c in background.columns]
        if not columns or not rows:
            continue
        positions = np.asarray(rows)
        for column in columns:
            if mode == "background":
                values = background[column].to_numpy()[positions]
            elif mode == "mean":
                values = np.repeat(frame[column].to_numpy()[positions].mean(), len(positions))
            elif mode == "zero":
                values = np.zeros(len(positions))
            else:
                raise ValueError(f"unknown perturbation mode {mode!r}")
            # Integer calendar codes stay integers: the models embed these columns.
            if pd.api.types.is_integer_dtype(frame[column].dtype):
                values = np.rint(values).astype(frame[column].dtype)
            perturbed.iloc[positions, perturbed.columns.get_loc(column)] = values
    return perturbed


def drop_noop_players(frame: pd.DataFrame, players: Sequence[Player],
                      background: pd.DataFrame) -> Tuple[List[Player], List[str]]:
    """Split players into ``(kept, dropped)``: a no-op perturbation gives ``phi ≡ 0``."""
    kept, dropped = [], []
    for player in players:
        positions = list(player.positions)
        columns = [c for c in player.columns if c in frame.columns and c in background.columns]
        if not positions or not columns:
            kept.append(player)
            continue
        same = all(
            np.array_equal(frame[column].to_numpy(dtype=float)[positions],
                           background[column].to_numpy(dtype=float)[positions])
            for column in columns)
        if same:
            dropped.append(player.name)
        else:
            kept.append(player)
    return kept, dropped


def enumerate_game(payoff: Callable[[Tuple[str, ...]], np.ndarray], players: Sequence[Player],
                   max_players: int = 12) -> Dict[frozenset, np.ndarray]:
    """Evaluate ``f`` on all ``2^N`` coalitions (``N <= max_players``)."""
    if len(players) > max_players:
        raise ValueError(f"{len(players)} players need {2 ** len(players)} coalitions; "
                         f"raise --max-players above {max_players} only if that cost is affordable, "
                         "group the covariates, or sample the game")
    names = [p.name for p in players]
    values: Dict[frozenset, np.ndarray] = {}
    for size in range(len(names) + 1):
        for subset in itertools.combinations(names, size):
            values[frozenset(subset)] = np.asarray(payoff(tuple(subset)), dtype=float)
    return values


def shapley_exact(values: Dict[frozenset, np.ndarray], players: Sequence[Player]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Shapley values per forecast step: ``phi_i = sum_S |S|!(N-|S|-1)!/N! (f(S+i) - f(S))``."""
    n = len(players)
    names = [p.name for p in players]
    horizon = next(iter(values.values())).shape[0]
    phi = np.zeros((n, horizon))
    empty = values[frozenset()]
    for index, name in enumerate(names):
        others = [other for other in names if other != name]
        for size in range(len(others) + 1):
            weight = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
            for subset in itertools.combinations(others, size):
                without = values[frozenset(subset)]
                with_player = values[frozenset(set(subset) | {name})]
                phi[index] += weight * (with_player - without)
    full = values[frozenset(names)]
    return phi, empty, full


def additivity_residual(phi: np.ndarray, base: np.ndarray, prediction: np.ndarray) -> float:
    """``max_t |sum_i phi[i, t] + base[t] - f(X)[t]| / max_t |f(X)[t]|``."""
    scale = float(np.max(np.abs(prediction))) or 1.0
    return float(np.max(np.abs(phi.sum(axis=0) + base - prediction)) / scale)


def shares_by_player(phi: np.ndarray, players: Sequence[Player]) -> pd.Series:
    """``sum_t |phi_i| / sum_i sum_t |phi_i|`` — shares that sum to one."""
    magnitude = np.abs(phi).sum(axis=1)
    total = float(magnitude.sum())
    values = magnitude / total if total > 0 else np.zeros_like(magnitude)
    return pd.Series(values, index=[p.name for p in players])


def group_shares(shares: pd.Series) -> pd.Series:
    """Collapse the history players into ``target_history``, the block the table asks about.

    The row is omitted when the game had no history players, so it cannot read as
    "the model ignores the past" when the past was never a player.
    """
    grouped = {}
    history = 0.0
    has_history = False
    for name, value in shares.items():
        if name.startswith("hist_d"):
            history += float(value)
            has_history = True
        else:
            grouped[name] = float(value)
    if has_history:
        return pd.Series({"target_history": history, **grouped})
    return pd.Series(grouped)


def signed_by_player(phi: np.ndarray, players: Sequence[Player]) -> pd.Series:
    """Signed mean contribution per player, for the dependence-style table."""
    return pd.Series(phi.mean(axis=1), index=[p.name for p in players])


def temporal_pruning_report(phi: np.ndarray, players: Sequence[Player]) -> pd.DataFrame:
    """Per-day magnitude of the target-history players: a negligible oldest day admits a coarser split."""
    rows = []
    for index, player in enumerate(players):
        if player.kind != "temporal":
            continue
        rows.append({"player": player.name, "steps": player.size,
                     "mean_abs_contribution": float(np.abs(phi[index]).mean())})
    # Keep the header when the history players are held fixed (covariate-only game).
    return pd.DataFrame(rows, columns=["player", "steps", "mean_abs_contribution"])
