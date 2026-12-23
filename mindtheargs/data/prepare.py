"""Reconstruct the recorded splits from public source revisions and reviewed edits."""
# ToolRL normalization adapted from Datawhale agentic-rl-lab under Apache-2.0. See NOTICE.

import argparse
import json
import random
from pathlib import Path
from typing import Any

import httpx

from mindtheargs.config import DATA, SPLITS, read
from mindtheargs.evaluation import bfcl
from mindtheargs.grpo.reward import parse_tool_calls

HF = "https://huggingface.co/datasets/"
WHEN = HF + "nvidia/When2Call/resolve/0582f7749df63a96fdc3070932e83e72396ace53/"
GLAIVE = (
    HF
    + "glaiveai/glaive-function-calling-v2/resolve/e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac/glaive-function-calling-v2.json"
)
SYSTEM = HF + "eltzanis/system1-agents-eval/resolve/fba240c17cfd31189936562302b00e0e2185d3b5/original/"
TOOLRL = "https://raw.githubusercontent.com/qiancheng0/ToolRL/657356556095282f5ceaeb59130fbf1577c15477/dataset/rlla_4k_raw/rlla_rl.json"


def fetch(url: str, name: str) -> Path:
    path = DATA / "raw" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as res:
            res.raise_for_status()
            with tmp.open("wb") as f:
                for part in res.iter_bytes():
                    f.write(part)
        tmp.replace(path)
    return path


def write(name: str, rows: list[dict]) -> None:
    print(name, len(rows))
    with (DATA / f"{name}.jsonl").open("w", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def ground_truth_is_valid(output: str) -> bool:
    if "<tool_call>" not in output:
        return "<response>" in output
    try:
        calls = parse_tool_calls(output)
    except Exception:
        return False
    return all(
        isinstance(call, dict)
        and isinstance(call.get("name"), str)
        and isinstance(call.get("parameters"), dict)
        for call in calls
    )


def normalize_row(index: int, row: dict[str, Any]) -> dict[str, Any] | None:
    instruction = str(row.get("instruction") or "").strip()
    user_input = str(row.get("input") or "").strip()
    output = str(row.get("output") or "").strip()
    if not instruction or not user_input or not output or not ground_truth_is_valid(output):
        return None
    return {
        "id": str(index),
        "instruction": instruction,
        "input": user_input,
        "ground_truth": output,
        "has_tool_call": "<tool_call>" in output,
    }


def toolrl() -> None:
    raw = json.loads(fetch(TOOLRL, "rlla_rl.json").read_text())
    valid = [row for i, r in enumerate(raw) if (row := normalize_row(i, r))]
    random.Random(31415).shuffle(valid)
    n = max(1, int(0.02 * len(valid)))
    order = json.loads((SPLITS / "toolrl.json").read_text())["order"]
    train = {x["id"]: x for x in valid[n:]}
    write("ordered", [train[i] for i in order])
    write("test", valid[:n])


def glaive_tools(system: str) -> list[dict]:
    tools = []
    while "{" in system:
        system = system[system.index("{") :]
        tool, end = json.JSONDecoder().raw_decode(system)
        tools.append(tool)
        system = system[end:]
    return tools


def cad() -> None:
    """Resolve each edit against its source. Some positives merge two user turns."""
    name = "train/when2call_train_pref.jsonl"
    pref = read(fetch(WHEN + name, name))
    chats = json.loads(fetch(GLAIVE, "glaive.json").read_text())
    for split in ("cad_train", "cad_dev"):
        rows = []
        for item in read(SPLITS / f"{split}.jsonl"):
            key = item["source_id"]
            idx = int(key[1:])
            if key.startswith("g"):
                raw = chats[idx]
                turns = raw["chat"].split("USER: ")[1:]
                count = 2 if item["intervention"] == "clarification" else 1
                text = " ".join(turn.split("ASSISTANT:")[0].strip() for turn in turns[:count])
                tools = glaive_tools(raw["system"])
            else:
                raw = pref[idx]
                text = raw["messages"][0]["content"]
                tools = list(map(json.loads, raw["tools"]))
            name = item.pop("tool_name")
            (tool,) = [t for t in tools if t["name"] == name]
            if "required" in tool:
                tool["parameters"]["required"] = tool.pop("required")
            assert item["field"] in tool["parameters"]["required"]
            item.setdefault("positive", text)
            rows.append(dict(item, tool=tool))
        write(split, rows)


def when2call() -> None:
    name = "test/when2call_test_mcq.jsonl"
    index = {r["uuid"]: r for r in read(fetch(WHEN + name, name))}
    for split in ("diagnostic", "holdout"):
        rows = []
        for item in read(SPLITS / f"{split}.jsonl"):
            p, n = (index[item[side + "_id"]] for side in ("positive", "negative"))
            assert p["source_id"] == n["source_id"] == item["source_id"]
            assert n["orig_question"] == p["question"] and p["tools"] == n["tools"]
            tool = json.loads(n["target_tool"])
            call = json.loads(p["answers"]["tool_call"])
            field = n["held_out_param"]
            assert call["name"] == tool["name"] and field in tool["parameters"]["required"]
            rows.append(
                dict(
                    item,
                    positive=p["question"],
                    negative=n["question"],
                    tools=list(map(json.loads, p["tools"])),
                    gold=dict(name=call["name"], parameters=call["arguments"]),
                    parameter=field,
                    type=tool["parameters"]["properties"][field]["type"],
                )
            )
        write(split, rows)


def catalogue(domain: str) -> dict:
    name = f"catalogues/{domain}_tools.json"
    result = {}
    for t in json.loads(fetch(SYSTEM + name, name).read_text())["tools"]:
        schema = t["input_schema"]
        # The agent supplies the output directory. Paths and prefixes remain user inputs.
        req = [
            k
            for k in schema.get("required", [])
            if k != "output_dir" and schema["properties"][k].get("default") is None
        ]
        result[t["server"] + "/" + t["name"]] = dict(
            name=t["name"], description=t["description"], parameters=dict(schema, required=req)
        )
    return result


def system1() -> None:
    index = {}
    for domain in ("imaging", "biomedical"):
        tools = catalogue(domain)
        name = f"requests/{domain}_test.jsonl"
        for x in read(fetch(SYSTEM + name, name)):
            if x["tool"]:
                index[domain, x["id"]] = dict(
                    domain=domain,
                    id=x["id"],
                    tool=tools[x["tool"]],
                    request=x["request"],
                    args=x["args"],
                    field=(x.get("ask") or [None])[0],
                )
    write("system1", [index[x["domain"], x["id"]] for x in read(SPLITS / "system1.jsonl")])


if __name__ == "__main__":
    methods = dict(
        toolrl=toolrl,
        cad=cad,
        when2call=when2call,
        system1=system1,
        bfcl=lambda: bfcl.prepare_data(bfcl.ALL_CATEGORIES),
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", choices=list(methods), nargs="+")
    for name in parser.parse_args().datasets:
        methods[name]()
