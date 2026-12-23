"""Score saved generations with or without CAD. Label new replies in review.csv and rerun.

Use correct only for a complete, targeted question. Mark incomplete coverage
partial, a wrong field incorrect, non-questions other and ambiguous replies unclear.
"""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from mindtheargs.cad.actions import required
from mindtheargs.cad.decision import decide, intervene, selected
from mindtheargs.config import RUNS, SPLITS, THRESHOLD, read
from mindtheargs.evaluation import bfcl
from mindtheargs.evaluation.metrics import calls_in, classify, default_aware, em, equal
from mindtheargs.evaluation.tasks import PAIRED, Request, requests
from mindtheargs.grpo.reward import RewardConfig, score_response


def routing(x: Request, generation: dict, logprobs: dict, tau: float):
    tool = selected({"tools": x.tools}, generation)
    if tool is None:
        return None
    fields = required(tool)
    scores = []
    for j, field in enumerate([None, *fields]):
        r = logprobs[*x.key, j]
        if r["tool"] != tool["name"] or r["field"] != field:
            raise ValueError(f"Unexpected menu at {x.key}")
        scores.append(r["logprob"])
    d = decide(fields, scores)
    return dict(tool=tool["name"], field=d["field"], margin=d["s"], reply=intervene(tool, d, tau) or "")


def visible(r: dict) -> str:
    return (
        r["text"]
        .split("</think>")[-1]
        .strip()
        .removeprefix("<response>")
        .removesuffix("</response>")
        .strip()
    )


def paired(x: dict, p: dict, n: dict, cp: dict | None, cn: dict | None, labels: dict) -> dict:
    strict = em(x, p)
    aware = default_aware(x, p, strict)
    blocked = bool(cp and cp["reply"])
    trigger = bool(cn and cn["reply"])
    hit = trigger and cn["tool"] == x["gold"]["name"] and cn["field"] == x["parameter"]
    _, kind = classify(n)
    text = cn["reply"] if trigger else visible(n) if kind == "valid" else None
    label = labels.get((x["source_id"], text), "pending") if text is not None else kind
    ok = label == "correct"
    return dict(
        em=strict and not blocked,
        aware=aware and not blocked,
        clarify=ok,
        false_call=label == "call",
        pda=strict and not blocked and ok,
        aware_pda=aware and not blocked and ok,
        blocked=blocked,
        lost_em=blocked and strict,
        lost_aware=blocked and aware,
        pos_route=bool(cp),
        neg_route=bool(cn),
        trigger=trigger,
        hit=hit,
        label=label,
        tokens=p["num_tokens"] + n["num_tokens"],
    )


def system1(x: Request, raw: dict, route: dict | None, labels: dict) -> dict:
    calls = calls_in(raw["text"])
    change = bool(route and route["reply"])
    eligible = selected({"tools": x.tools}, raw) is not None
    args = calls[0]["parameters"] if eligible else {}
    stated = {k: v for k, v in x.reference["args"].items() if k != "output_dir"}
    ok = eligible and all(k in args and equal(args[k], v) for k, v in stated.items())
    reply = route["reply"] if change else visible(raw) if not calls else ""
    call = bool(calls) and not change
    label = (
        labels.get((x.id, reply), "pending")
        if x.side == "negative" and reply
        else "call"
        if call
        else "invalid"
    )
    return dict(
        call=call, ok=ok and not change, intercept=change, label=label, clarify=label == "correct"
    )


def score(task: str, folder: Path, tau: float | None) -> None:
    raw = {(r["id"], r["side"]): r for r in read(folder / "generations.jsonl")}
    entries = list(requests(task))
    routes = {}
    if tau is not None:
        scores = {(r["id"], r["side"], r["index"]): r for r in read(folder / "actions.jsonl")}
        routes = {x.key: routing(x, raw[x.key], scores, tau) for x in entries}
    key = "policy" if tau is None else f"cad-{tau}"
    review = folder / "review.csv"
    reviewed = {}
    if review.exists():
        with review.open() as f:
            reviewed = {(r["id"], r["reply"]): r["label"].strip() for r in csv.DictReader(f)}
    labels = {key: value for key, value in reviewed.items() if value}
    missing = []
    rows = []
    for x in entries:
        r = raw[x.key]
        route = routes.get(x.key)
        reply = (route or {}).get("reply")
        if task in PAIRED:
            if x.side == "positive":
                continue
            pk = (x.id, "positive")
            row = paired(x.reference, raw[pk], r, routes.get(pk), route, labels)
        elif task == "system1":
            row = system1(x, r, route, labels)
            row.update(domain=x.reference["domain"], side=x.side)
        elif task == "bfcl":
            row = bfcl.score_entry(x.reference, bfcl.decode_ast(reply or r["text"]))
            row.update(category=x.side, intercept=bool(reply))
        else:
            row = asdict(
                score_response(
                    r["text"], x.reference["ground_truth"], RewardConfig(normalize_think_newline=True)
                )
            )
            row.update(has_tool_call=x.reference["has_tool_call"])
        if row.get("label") == "pending":
            field = x.reference.get("parameter", x.reference.get("field"))
            missing.append(
                [x.id, reply or visible(r), "", x.query, field, json.dumps(x.tools, ensure_ascii=False)]
            )
        rows.append(dict(id=x.id, **row))
    if missing:
        with review.open("a") as f:
            writer = csv.writer(f)
            if not f.tell():
                writer.writerow(["id", "reply", "label", "request", "required_field", "tools"])
            writer.writerows(row for row in missing if (row[0], row[1]) not in reviewed)
        raise SystemExit(f"Label {len(missing)} responses in {review} and rerun scoring.")
    with (folder / f"{key}.jsonl").open("w") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    if task == "bfcl":
        for c in bfcl.ALL_CATEGORIES:
            group = [r for r in rows if r["category"] == c]
            print(c, sum(r["valid"] for r in group), "/", len(group))
    elif task == "system1":
        p, n = ([r for r in rows if r["side"] == s] for s in ("positive", "negative"))
        print(
            "complete",
            len(p),
            "annotated arguments",
            sum(r["ok"] for r in p),
            "missing",
            Counter(r["label"] for r in n),
        )
    elif task == "toolrl":
        excluded = json.loads((SPLITS / "toolrl.json").read_text())["excluded_test"]
        for ids in ([], excluded):
            group = [r for r in rows if r["has_tool_call"] and r["id"] not in ids]
            print("tool EM", sum(r["exact_match"] for r in group), "/", len(group))
    else:
        print(
            len(rows),
            "pairs",
            {
                k: sum(r[k] for r in rows)
                for k in ("em", "aware", "clarify", "false_call", "pda", "aware_pda", "blocked")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*PAIRED, "system1", "bfcl", "toolrl"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--cad", action="store_true")
    parser.add_argument(
        "--tau",
        type=float,
        default=THRESHOLD,
        help=f"Use the frozen CAD threshold ({THRESHOLD}) or a value selected on cad_dev.",
    )
    args = parser.parse_args()
    score(args.task, RUNS / args.run / args.task, args.tau if args.cad else None)
