"""Frozen experiment settings. Run commands from the repository root."""

import json
import os
from pathlib import Path

ROOT = Path(os.getenv("MTA_ROOT", Path.cwd())).resolve()
DATA = ROOT / "data"
SPLITS = ROOT / "splits"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

MODEL = "Qwen/Qwen3.5-4B"
TOKENIZER = os.getenv("MTA_TOKENIZER", MODEL)
SEED = 42
RANK = 32
THRESHOLD = 2.859882414340973
SIDES = ("positive", "negative")


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
