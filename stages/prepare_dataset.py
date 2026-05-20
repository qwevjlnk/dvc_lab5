import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.loggers import get_logger


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as conf_file:
        return yaml.safe_load(conf_file)


def clean_data(path2data):
    logger = get_logger("PREPARE_DATASET")
    logger.info("Load and clean raw data")

    df = pd.read_csv(path2data).copy()
    df = df.drop_duplicates().reset_index(drop=True)

    required_columns = [
        "name",
        "year",
        "selling_price",
        "km_driven",
        "fuel",
        "seller_type",
        "transmission",
        "owner",
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=required_columns).copy()

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["selling_price"] = pd.to_numeric(df["selling_price"], errors="coerce")
    df["km_driven"] = pd.to_numeric(df["km_driven"], errors="coerce")

    df = df.dropna(subset=["year", "selling_price", "km_driven"]).copy()

    df = df[(df["year"] >= 1980) & (df["year"] <= 2025)]
    df = df[(df["selling_price"] > 0) & (df["km_driven"] >= 0)]

    df["name"] = df["name"].astype(str).str.strip()
    df["make"] = df["name"].str.split().str[0].fillna("Unknown")
    df["name_words"] = df["name"].str.split().str.len().fillna(1).astype(int)
    df["name_len"] = df["name"].str.len().fillna(0).astype(int)

    current_year = 2024
    df["age"] = (current_year - df["year"]).clip(lower=0).astype(int)
    df["km_per_year"] = df["km_driven"] / df["age"].replace(0, 1)

    df = df.reset_index(drop=True)
    return df


def featurize(dframe, config):
    logger = get_logger("FEATURIZE")
    logger.info("Save prepared dataset with features")

    features_path = config["featurize"]["features_path"]
    os.makedirs(os.path.dirname(features_path), exist_ok=True)
    dframe.to_csv(features_path, index=False)

    logger.info(f"Saved features to {features_path}")
    return dframe


if __name__ == "__main__":
    config = load_config("./src/config.yaml")
    df_prep = clean_data(config["data_load"]["dataset_csv"])
    featurize(df_prep, config)