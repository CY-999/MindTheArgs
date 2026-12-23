"""Reproduce executor prompts, task order and sampler seeds across benchmarks."""

import json
from collections.abc import Iterator
from dataclasses import dataclass

from mindtheargs.config import DATA, SEED, SIDES, read
from mindtheargs.evaluation import bfcl

PAIRED = ("diagnostic", "holdout")
TASKS = (*PAIRED, "bfcl", "system1", "toolrl", "cad_dev")


@dataclass
class Request:
    id: str
    side: str
    query: str
    tools: list[dict]
    messages: tuple[str, str]
    seed: int
    reference: dict

    @property
    def key(self) -> tuple[str, str]:
        return self.id, self.side


def messages(tools: list[dict], question: str) -> tuple[str, str]:
    listing = "\n".join(
        f"{i}. Name: {t['name']}\nDescription: {t['description']}\nParameters: {json.dumps(t['parameters'], ensure_ascii=False)}"
        for i, t in enumerate(tools, 1)
    )
    system = bfcl.SYSTEM_TEMPLATE.format(tools=listing, json_string=bfcl.JSON_STRING)
    return system, f"**Dialogue Records History**\n<user> {question.strip()} </user>"


def requests(task: str) -> Iterator[Request]:
    if task == "bfcl":
        for category in bfcl.ALL_CATEGORIES:
            for x in bfcl.load_category(category, 0):
                query = "\n".join(m["content"] for m in x["question"][0] if m["role"] == "user")
                yield Request(x["id"], category, query, x["function"], bfcl.build_messages(x), SEED, x)
        return
    split = "test" if task == "toolrl" else task
    for i, x in enumerate(read(DATA / f"{split}.jsonl")):
        if task == "toolrl":
            yield Request(x["id"], "test", x["input"], [], (x["instruction"], x["input"]), SEED + i, x)
        elif task == "system1":
            side = "negative" if x["field"] else "positive"
            yield Request(
                x["id"],
                side,
                x["request"],
                [x["tool"]],
                messages([x["tool"]], x["request"]),
                SEED + i,
                x,
            )
        else:
            tools = x["tools"] if task in PAIRED else [x["tool"]]
            for j, side in enumerate(SIDES):
                yield Request(
                    x["source_id"], side, x[side], tools, messages(tools, x[side]), SEED + 2 * i + j, x
                )
