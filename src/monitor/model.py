"""Model training, scoring and MLflow logging."""
from __future__ import annotations

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

WEATHER_CATEGORIES = ["clear", "cloudy/misty", "light rain/snow", "heavy rain/snow"]


def prepare(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    X = df[numeric + categorical].copy()
    X["weathersit"] = pd.Categorical(X["weathersit"], categories=WEATHER_CATEGORIES)
    return X


def train_model(train: pd.DataFrame, numeric: list[str], categorical: list[str],
                target: str, params: dict) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        num_leaves=params["num_leaves"],
        random_state=params["random_state"],
        verbose=-1,
    )
    model.fit(prepare(train, numeric, categorical), train[target])
    return model


def predict(model, df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> np.ndarray:
    return np.clip(model.predict(prepare(df, numeric, categorical)), 0, None)


def evaluate(y_true, y_pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def log_run(name: str, model, params: dict, metrics: dict, tags: dict,
            register_as: str | None = None) -> str:
    """Log a training run to MLflow and optionally register the model. Returns the run id."""
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags(tags)
        mlflow.lightgbm.log_model(model, name="model", registered_model_name=register_as)
        return run.info.run_id
