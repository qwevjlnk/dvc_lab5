import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.loggers import get_logger
from src.stages.prepare_dataset import load_config


def data_split(config):
    logger = get_logger("DATA_SPLIT")

    data_frame = pd.read_csv(config["featurize"]["features_path"])

    train_dataset, test_dataset = train_test_split(
        data_frame,
        test_size=config["data_split"]["test_size"],
        random_state=42,
    )

    train_csv_path = config["data_split"]["trainset_path"]
    test_csv_path = config["data_split"]["testset_path"]

    os.makedirs(os.path.dirname(train_csv_path), exist_ok=True)
    os.makedirs(os.path.dirname(test_csv_path), exist_ok=True)

    train_dataset.to_csv(train_csv_path, index=False)
    test_dataset.to_csv(test_csv_path, index=False)

    logger.info(f"Saved train set to {train_csv_path}")
    logger.info(f"Saved test set to {test_csv_path}")


if __name__ == "__main__":
    config = load_config("./src/config.yaml")
    data_split(config)