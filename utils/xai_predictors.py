"""Predictor for the TimeSHAP game of the LightGBM baseline.

One fitted booster, so a coalition is a new design matrix rebuilt with the same
helpers the reported cell uses.  ``predict(frame) -> np.ndarray`` of ``horizon``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABELS = ("unique_id", "ds", "y")


def lightgbm_predictor(frame: pd.DataFrame, roles: dict, horizon: int, gpu: int,
                       params: dict | None, seed: int = 0, log=None):
    """One booster on the row's own covariates and its own target history.

    Mirrors ``models/models_statsml.py``: measured columns are lagged by one
    horizon, announced ones are left alone, target lags and rolling statistics are
    attached, and the model is fitted on the context rows.
    """
    import lightgbm as lgb

    from utils.covariates import attach_target_features, shift_past_only

    feature_columns = [c for c in frame.columns if c not in LABELS]
    design = shift_past_only(frame[feature_columns], roles, horizon) if roles.get("past_only") \
        else frame[feature_columns]
    design = attach_target_features(design, frame["y"], horizon)
    context_rows = len(frame) - horizon
    booster_params = {"random_state": seed, "bagging_fraction": 0.5, "feature_fraction": 0.5,
                      "bagging_freq": 1, "verbosity": -1, "n_jobs": -1, "deterministic": False}
    booster_params["device_type"] = "gpu" if gpu in (0, 1) else "cpu"
    # ``objective`` is not protected: the cell's tuned loss must reach the booster.
    protected = {"random_state", "n_jobs", "verbosity", "device_type"}
    booster_params.setdefault("objective", "regression_l1")
    booster_params.setdefault("metric", "mae")
    applied = {k: v for k, v in dict(params or {}).items() if k not in protected}
    booster_params.update(applied)
    if applied and log:
        log.info("LightGBM: tuned parameters %s", applied)
    booster = lgb.LGBMRegressor(**booster_params).fit(
        design.iloc[:context_rows], frame["y"].iloc[:context_rows])

    def predict(perturbed: pd.DataFrame) -> np.ndarray:
        features = [c for c in perturbed.columns if c not in LABELS]
        matrix = (shift_past_only(perturbed[features], roles, horizon)
                  if roles.get("past_only") else perturbed[features])
        # From the *perturbed* target, so a history player moves the lags too.
        matrix = attach_target_features(matrix, perturbed["y"], horizon)
        return booster.predict(matrix.iloc[-horizon:])

    predict.booster = booster
    return predict
