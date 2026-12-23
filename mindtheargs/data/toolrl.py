"""Single-turn ToolRL records and batching."""
# Adapted for MindTheArgs from Datawhale agentic-rl-lab under Apache-2.0. See NOTICE.

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ToolExample:
    id: str
    instruction: str
    input: str
    ground_truth: str
    has_tool_call: bool


def load_examples(path: str | Path) -> list[ToolExample]:
    examples: list[ToolExample] = []
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            examples.append(
                ToolExample(
                    id=str(row["id"]),
                    instruction=row["instruction"],
                    input=row["input"],
                    ground_truth=row["ground_truth"],
                    has_tool_call=bool(row["has_tool_call"]),
                )
            )
    return examples


def shuffled_examples(path: str | Path, seed: int) -> list[ToolExample]:
    examples = load_examples(path)
    random.Random(seed).shuffle(examples)
    return examples


def take_batch(examples: list[ToolExample], start: int, batch_size: int) -> list[ToolExample]:
    if not examples:
        return []
    return [examples[(start + offset) % len(examples)] for offset in range(batch_size)]
