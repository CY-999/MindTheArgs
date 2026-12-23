"""Recompute published tables from per-item decisions using only the standard library."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from statistics import mean

from mindtheargs.config import RESULTS, THRESHOLD

METHODS = ("Vanilla", "DA-GRPO", "Vanilla + CAD", "DA-GRPO + CAD")
KEYS = ("em", "aware", "false_call", "clarify", "pda", "aware_pda")


def rows(name: str) -> list[dict]:
    with (RESULTS / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def group(data, key):
    bins = defaultdict(list)
    for r in data:
        bins[key(r)].append(r)
    return bins


def total(data, key):
    return sum(int(r[key]) for r in data)


def metrics(data: list[dict]) -> dict:
    counts = {k: total(data, k) for k in KEYS}
    return dict(n=len(data), counts=counts, percent={k: 100 * v / len(data) for k, v in counts.items()})


def changes(data, a, b, k):
    freq = Counter((int(x[a][k]), int(x[b][k])) for x in data.values())
    gain, loss = freq[0, 1], freq[1, 0]
    n = gain + loss
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(gain, loss) + 1)) / 2**n)
    return dict(
        gained=gain,
        lost=loss,
        both=freq[1, 1],
        neither=freq[0, 0],
        net=gain - loss,
        pp=100 * (gain - loss) / len(data),
        exact_p=p,
    )


def paired(split: str) -> dict:
    by_id = defaultdict(dict)
    for r in rows("paired/" + split):
        i = (r["policy"] == "da-grpo") + 2 * int(r["cad"])
        assert i not in by_id[r["id"]]
        by_id[r["id"]][i] = r
        assert int(r["aware_pda"]) == int(r["aware"]) * int(r["clarify"])
        assert int(r["pda"]) == int(r["em"]) * int(r["clarify"])
        assert int(r["clarify"]) == (r["label"] == "correct")
        for col, key in [("positive_margin", "blocked"), ("negative_margin", "trigger")]:
            assert bool(int(r[key])) == bool(r[col] and float(r[col]) > THRESHOLD)
    assert all(len(pair) == 4 for pair in by_id.values())
    results = {}
    tools = group(by_id.values(), lambda x: x[0]["tool"])
    for i, name in enumerate(METHODS):
        data = [x[i] for x in by_id.values()]
        macro = {
            k: mean(100 * mean(int(x[i][k]) for x in xs) for xs in tools.values())
            for k in ("aware_pda", "false_call", "clarify")
        }
        groups = {g: metrics(xs) for g, xs in sorted(group_by_exposure(data).items())}
        results[name] = dict(
            **metrics(data),
            macro=macro,
            groups=groups,
            labels=Counter(x["label"] for x in data),
            residual=Counter(x["cause"] for x in data if x["cause"]),
            routing={
                k: total(data, k)
                for k in ("pos_route", "neg_route", "trigger", "hit", "blocked", "lost_em", "lost_aware")
            },
        )
    transitions = {
        f"{METHODS[a]} -> {METHODS[b]}": {k: changes(by_id, a, b, k) for k in KEYS}
        for a, b in [(0, 1), (0, 2), (1, 3), (2, 3), (0, 3)]
    }
    tool_net = [
        sum(int(x[3]["aware_pda"]) - int(x[1]["aware_pda"]) for x in xs) for xs in tools.values()
    ]
    changes_by_tool = dict(
        gain=sum(d > 0 for d in tool_net), loss=sum(d < 0 for d in tool_net), tie=tool_net.count(0)
    )
    same = [x[3] for x in by_id.values() if int(x[1]["same_call"])]
    split_calls = [r for r in same if int(r["trigger"]) and not int(r["blocked"])]
    return dict(
        methods=results,
        tools=len(tools),
        tool_change=changes_by_tool,
        paired=transitions,
        identical_calls=len(same),
        selective_ask=len(split_calls),
        selective_success=total(split_calls, "aware_pda"),
    )


def group_by_exposure(data):
    out = defaultdict(list)
    for r in data:
        for g in r["groups"].split():
            out[g].append(r)
    return out


def transfer() -> dict:
    tasks = group(rows("transfer/bfcl"), lambda r: r["category"])
    bfcl = {
        c: dict(
            n=len(group),
            policy=total(group, "policy"),
            combined=total(group, "combined"),
            lost=sum(r["policy"] == "1" and r["combined"] == "0" for r in group),
        )
        for c, group in tasks.items()
    }
    cats = [x for c, x in bfcl.items() if c != "irrelevance"]
    bfcl["ast_average"] = {k: mean(x[k] / x["n"] for x in cats) * 100 for k in ("policy", "combined")}
    bfcl["retained"] = sum(x["policy"] - x["lost"] for x in cats) / sum(x["policy"] for x in cats)
    bfcl["review"] = Counter(
        r["policy_review"] + " -> " + r["combined_review"] for r in tasks["irrelevance"]
    )
    system = {}
    for key in ("all", "imaging", "biomedical", "multi", "unseen_field"):
        subset = [
            r for r in rows("transfer/system1") if key in ("all", r["domain"]) or r.get(key) == "1"
        ]
        info = {}
        for c, name in enumerate((METHODS[1], METHODS[3])):
            p, n = (
                [r for r in subset if int(r["cad"]) == c and r["side"] == s]
                for s in ("positive", "negative")
            )
            info[name] = dict(
                complete=len(p),
                arguments=total(p, "ok"),
                calls=total(p, "call"),
                missing=len(n),
                false_calls=total(n, "call"),
                correct=total(n, "clarify"),
            )
        system[key] = info
    return dict(bfcl=bfcl, system1=system)


def ablations() -> dict:
    recorded = json.loads((RESULTS / "ablations/decisions.json").read_text())
    report = {}
    for (name, mode), group_rows in group(
        rows("ablations/diagnostic"), lambda r: (r["model"], r["mode"])
    ).items():
        item = recorded[name][mode]
        derived = metrics(group_rows)
        assert all(item["w2"][k] == v for k, v in derived["counts"].items())
        report[name + " " + mode] = dict(
            **derived,
            tau=item["tau"],
            positive_blocks=total(group_rows, "blocked"),
            dev_pairs=item["dev"]["pairs"],
            position=item["position"].get("all"),
        )
    return report


def training() -> dict:
    groups = [r for r in rows("training/groups") if r["task"] == "pre_call_abstention"]
    stats = {}
    for model, steps in [("vanilla", 20), ("vanilla", 10), ("da-grpo", 10)]:
        subset = [r for r in groups if r["policy"] == model and int(r["step"]) <= steps]
        stats[f"{model} {steps}"] = dict(
            groups=len(subset),
            active_groups=sum(int(x["active"]) > 0 for x in subset),
            calls=total(subset, "calls"),
            positive=total(subset, "positive"),
        )
    return stats


def report() -> dict:
    return dict(
        holdout=paired("holdout"),
        diagnostic=paired("diagnostic"),
        ablations=ablations(),
        **transfer(),
        training=training(),
        efficiency=rows("paired/efficiency"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    result = report()
    if parser.parse_args().json:
        print(json.dumps(result, indent=2))
    else:
        for split in ("holdout", "diagnostic"):
            print(split, *KEYS, sep="\t")
            for name, item in result[split]["methods"].items():
                print(name, *(f"{x:.2f}" for x in item["percent"].values()), sep="\t")
        for key in ("training", "bfcl", "system1", "efficiency"):
            print(key, json.dumps(result[key], indent=2))
        for model, item in result["ablations"].items():
            print(model, "DA-PDA", item["counts"]["aware_pda"], "/", item["n"])
