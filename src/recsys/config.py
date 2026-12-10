"""Load and validate the project configuration."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"
SECTIONS = ("seed", "paths", "data", "task", "cutoffs", "retrieval", "ranker")


@dataclass(frozen=True)
class Config:
    """Settings used by all scripts."""

    seed: int
    paths: dict[str, Path]
    data: dict
    task: dict
    cutoffs: dict
    retrieval: dict
    ranker: dict


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """Read the YAML file, check it has what the code needs, and resolve paths."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = [name for name in SECTIONS if name not in raw]
    if missing:
        raise ValueError(f"Config is missing sections: {missing}")
    data = raw["data"]
    files = [data["events_file"], data["category_file"], *data["property_files"]]
    unchecked = [name for name in files if name not in data["sha256"]]
    if unchecked:
        raise ValueError(f"No checksum recorded for: {unchecked}")
    paths = {name: PROJECT_ROOT / value for name, value in raw["paths"].items()}
    cutoffs = {
        "train": list(
            pd.date_range(
                raw["cutoffs"]["train"]["start"],
                raw["cutoffs"]["train"]["end"],
                freq=f"{raw['cutoffs']['train']['step_days']}D",
            )
        ),
        "development": pd.Timestamp(raw["cutoffs"]["development"]),
        "final": pd.Timestamp(raw["cutoffs"]["final"]),
    }
    horizon = pd.Timedelta(days=raw["task"]["horizon_days"])
    ordered = [*cutoffs["train"], cutoffs["development"], cutoffs["final"]]
    if ordered != sorted(ordered):
        raise ValueError("cutoffs must be in time order: train, development, final")
    if cutoffs["train"][-1] + horizon > cutoffs["development"]:
        raise ValueError("a training target week overlaps the development cutoff")
    if cutoffs["development"] + horizon > cutoffs["final"]:
        raise ValueError("the development target week overlaps the final cutoff")
    return Config(
        seed=int(raw["seed"]),
        paths=paths,
        data=data,
        task=raw["task"],
        cutoffs=cutoffs,
        retrieval=raw["retrieval"],
        ranker=raw["ranker"],
    )
