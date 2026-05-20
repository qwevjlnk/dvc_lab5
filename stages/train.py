import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.stages.prepare_dataset import load_config
from src.model_scripts.train import train


if __name__ == "__main__":
    config = load_config("./src/config.yaml")
    train(config)