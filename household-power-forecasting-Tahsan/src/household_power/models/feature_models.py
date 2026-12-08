"""
Part 6: feature-based machine-learning model (LightGBM gradient boosting).

LightGBM (Ke et al., 2017) is a histogram-based gradient-boosted decision
tree ensemble. It handles non-linear interactions (e.g. hour x weekend)
without manual specification, is fast on tens of thousands of rows and
gives feature importances.

Tuning uses only the validation period (the 14 days before the test set):
the number of boosting rounds is chosen by early stopping on validation,
then the model is refitted on all training data with that number of rounds.
The test period is used once, for the final evaluation.
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from .. import config

LGB_PARAMS = dict(
    objective="l2",
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=config.RANDOM_STATE,
    n_jobs=-1,
    verbose=-1,
)


def fit_lgbm(X_train, y_train, X_valid=None, y_valid=None,
             max_rounds: int = 3000, early_stopping: int = 100,
             n_estimators: int | None = None) -> lgb.LGBMRegressor:
    """
    Fit LightGBM. With a validation set, early stopping picks the number of
    trees; otherwise ``n_estimators`` is used as given.
    """
    if X_valid is not None:
        model = lgb.LGBMRegressor(n_estimators=max_rounds, **LGB_PARAMS)
        warnings.filterwarnings("ignore", category=FutureWarning)
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric="l1",
                  callbacks=[lgb.early_stopping(early_stopping, verbose=False)])
    else:
        model = lgb.LGBMRegressor(n_estimators=n_estimators or 500, **LGB_PARAMS)
        model.fit(X_train, y_train)
    return model


def train_with_validation(table: pd.DataFrame, feature_cols: list[str],
                          test_steps: int = config.TEST_STEPS,
                          valid_steps: int = config.VALID_STEPS):
    """
    1. Fit on train-minus-validation, early-stop on validation.
    2. Refit on the full training period with the chosen number of trees.
    3. Predict the test period.

    Returns (final_model, test_predictions, validation_MAE, n_trees).
    """
    y = table[config.TARGET]
    X = table[feature_cols]
    X_tr, y_tr = X.iloc[:-(test_steps + valid_steps)], y.iloc[:-(test_steps + valid_steps)]
    X_va, y_va = X.iloc[-(test_steps + valid_steps):-test_steps], y.iloc[-(test_steps + valid_steps):-test_steps]
    X_full, y_full = X.iloc[:-test_steps], y.iloc[:-test_steps]
    X_te = X.iloc[-test_steps:]

    m_val = fit_lgbm(X_tr, y_tr, X_va, y_va)
    n_trees = int(m_val.best_iteration_ or m_val.n_estimators)
    valid_mae = float(np.mean(np.abs(m_val.predict(X_va) - y_va)))

    final = fit_lgbm(X_full, y_full, n_estimators=n_trees)
    pred = pd.Series(final.predict(X_te), index=X_te.index)
    return final, pred, valid_mae, n_trees


def fit_quantile_models(table: pd.DataFrame, feature_cols: list[str], n_trees: int,
                        quantiles=(0.025, 0.975), test_steps: int = config.TEST_STEPS):
    """
    Prediction intervals for the feature model via quantile regression:
    one LightGBM per quantile with the pinball loss.
    """
    y = table[config.TARGET]
    X = table[feature_cols]
    out = {}
    for q in quantiles:
        params = {**LGB_PARAMS, "objective": "quantile", "alpha": q}
        m = lgb.LGBMRegressor(n_estimators=n_trees, **params)
        m.fit(X.iloc[:-test_steps], y.iloc[:-test_steps])
        out[q] = pd.Series(m.predict(X.iloc[-test_steps:]), index=X.index[-test_steps:])
    return out


def importance_table(model: lgb.LGBMRegressor, feature_cols: list[str],
                     groups: dict[str, list[str]]) -> pd.DataFrame:
    """Gain-based feature importance, with each feature's group attached."""
    gain = model.booster_.feature_importance(importance_type="gain")
    group_of = {c: g for g, cols in groups.items() for c in cols}
    df = pd.DataFrame({"feature": feature_cols, "gain": gain,
                       "group": [group_of[c] for c in feature_cols]})
    df["gain_share"] = df["gain"] / df["gain"].sum()
    return df.sort_values("gain", ascending=False).reset_index(drop=True)


def group_permutation_importance(model, X: pd.DataFrame, y: pd.Series,
                                 groups: dict[str, list[str]], n_repeats: int = 5,
                                 seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """
    Increase in MAE when all columns of a feature group are shuffled together
    (rows permuted jointly, so within-group relationships are kept). Unlike
    gain importance, this measures how much the predictions rely on a group.
    """
    rng = np.random.default_rng(seed)
    base = np.mean(np.abs(model.predict(X) - y))
    rows = []
    for g, cols in groups.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].to_numpy()[perm]
            deltas.append(np.mean(np.abs(model.predict(Xp) - y)) - base)
        rows.append({"group": g, "MAE_increase": float(np.mean(deltas)),
                     "MAE_increase_std": float(np.std(deltas))})
    return pd.DataFrame(rows).sort_values("MAE_increase", ascending=False)
