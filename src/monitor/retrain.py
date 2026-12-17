"""Champion and challenger retraining.

When monitoring decides the model needs a refresh, a challenger is trained on the
most recent labelled months. Both models are scored on a holdout taken from the
newest month (data the challenger never saw), and the challenger only replaces
the champion if it is clearly better.
"""
from __future__ import annotations

import pandas as pd

from .model import evaluate, predict, train_model


def champion_vs_challenger(champion, history: list[pd.DataFrame], numeric: list[str],
                           categorical: list[str], target: str, model_params: dict,
                           retrain_cfg: dict):
    window = history[-retrain_cfg["window_months"]:]
    newest = window[-1]
    cut = int(len(newest) * (1 - retrain_cfg["holdout_share"]))
    holdout = newest.iloc[cut:]
    train = pd.concat(window[:-1] + [newest.iloc[:cut]], ignore_index=True)

    challenger = train_model(train, numeric, categorical, target, model_params)
    champ_mae = evaluate(holdout[target], predict(champion, holdout, numeric, categorical))["mae"]
    chall_mae = evaluate(holdout[target], predict(challenger, holdout, numeric, categorical))["mae"]
    promote = chall_mae < champ_mae * (1 - retrain_cfg["min_improvement"])
    return {
        "challenger": challenger,
        "train_rows": len(train),
        "holdout_rows": len(holdout),
        "champion_mae": champ_mae,
        "challenger_mae": chall_mae,
        "promote": promote,
        "train_data": train,
    }
