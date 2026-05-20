import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.stages.prepare_dataset import load_config


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


if __name__ == "__main__":
    config = load_config("./src/config.yaml")

    df_test = pd.read_csv(config["test"]["testset_path"])

    X_test = df_test.drop(columns=["selling_price"])
    y_test = df_test["selling_price"].values

    model = joblib.load(config["test"]["model_path"])
    power = joblib.load(config["test"]["power_path"])

    y_pred_transformed = model.predict(X_test)
    y_pred = power.inverse_transform(y_pred_transformed.reshape(-1, 1)).ravel()

    rmse, mae, r2 = eval_metrics(y_test, y_pred)

    metrics = {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
    }

    metrics_path = config["test"]["metrics_path"]
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(metrics)