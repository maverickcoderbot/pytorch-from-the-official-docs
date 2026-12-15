# Settings, checked by pydantic before anything runs (Python series callback).
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class TrainConfig(BaseModel):
    data_dir: Path = Path("data/clothes")
    epochs: int = Field(8, ge=1)
    batch_size: int = Field(128, ge=1)
    lr: float = Field(0.001, gt=0)
    amp: bool = True
    seed: int = 1729
    device: Literal["cpu", "cuda"] = "cuda"


class PredictConfig(BaseModel):
    model_path: Path = Path("artifacts/clothes.pt2")
    top_k: int = Field(3, ge=1, le=10)


def load(section: str, path: str = "clothes.toml", **overrides):
    with open(path, "rb") as f:
        values = tomllib.load(f).get(section, {})
    values.update({k: v for k, v in overrides.items() if v is not None})
    model = {"train": TrainConfig, "predict": PredictConfig}[section]
    return model(**values)
