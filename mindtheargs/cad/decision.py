"""Margin-calibrated intervention and deterministic field-specific clarification."""

import math
import re
from statistics import mean, median

from mindtheargs.cad.actions import required
from mindtheargs.config import SIDES, SPLITS, read
from mindtheargs.evaluation.metrics import calls_in


def selected(pair: dict, row: dict) -> dict | None:
    """Route only a unique parsed call with a single matching, supported schema."""
    calls = calls_in(row["text"])
    if len(calls) != 1:
        return None
    tools = [t for t in pair["tools"] if t["name"] == calls[0]["name"]]
    if len(tools) == 1 and 1 <= len(required(tools[0])) <= 9:
        return tools[0]


def contrast(pairs: list, pred: dict) -> dict:
    diffs = [
        pred[sid, "negative"]["margins"][k] - pred[sid, "positive"]["margins"][k] for sid, k in pairs
    ]
    return dict(
        n=len(diffs),
        higher=sum(d > 0 for d in diffs),
        lower=sum(d < 0 for d in diffs),
        ties=diffs.count(0),
        mean=mean(diffs),
        median=median(diffs),
    )


def calibrate(pred: dict) -> dict:
    """Maximize exact paired decisions at ≤2% blocking, then minimize blocks and |tau|."""
    pool = read(SPLITS / "cad_dev.jsonl")
    pairs = [(x["source_id"], x["field"]) for x in pool]

    def stats(tau):
        fp = ask = exact = joint = 0
        for sid, k in pairs:
            a, b = (pred[sid, side] for side in SIDES)
            fp += a["s"] > tau
            ask += b["s"] > tau
            hit = b["s"] > tau and b["field"] == k
            exact += hit
            joint += hit and a["s"] <= tau
        return dict(
            tau=tau, n=len(pairs), keep=len(pairs) - fp, blocked=fp, ask=ask, exact=exact, pair=joint
        )

    grid = [stats(t) for t in sorted({0.0} | {v["s"] for v in pred.values()})]
    best = max(
        (r for r in grid if r["blocked"] <= 0.02 * len(pool)),
        key=lambda r: (r["pair"], -r["blocked"], -abs(r["tau"])),
    )
    return dict(raw=stats(0), calibrated=best, discrimination=contrast(pairs, pred))


def ask(field: str, spec: dict) -> str:
    """Generic noun-phrase rendering. No reference values or sample annotations."""
    text = " ".join(spec.get("description", "").split())
    text = re.sub(r"\s*\((?:e\.g\.|example|default|such as)[^)]*\)", "", text, flags=re.I)
    text = re.split(
        r"(?:,\s*|\s+)(?:e\.g\.|for example|such as|defaults? to)\s*|[.;](?:\s+|$)",
        text,
        maxsplit=1,
        flags=re.I,
    )[0].strip(" ,.?")
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", field).replace("_", " ").replace("-", " ").lower()
    name = re.sub(r"\b(id|url|uuid|isbn|ip|sku|csv|sql|pdf)\b", lambda m: m[0].upper(), name)
    if 4 <= len(text) <= 140 and not re.search(
        r"\b(?:example|default|optional|must|either|should)\b|[{}<>\[\]]", text, re.I
    ):
        if re.match(r"^(?:the|an?|your) \w", text, re.I):
            return "Could you provide " + text[:1].lower() + text[1:] + "?"
        if re.match(
            r"^(?:file |directory |absolute |unique |full |local |input |output )?(?:path|name|ID|identifier|number|location|time|date|URL|directory|folder|timestamp)\b",
            text,
            re.I,
        ):
            return (
                "Could you provide the "
                + re.sub("^([A-Z])(?=[a-z])", lambda m: m[0].lower(), text)
                + "?"
            )
    label = {
        "q": "search query",
        "from": "starting point",
        "to": "destination",
        "where to": "destination",
        "is ID": "identifier",
        "lat": "latitude",
        "lon": "longitude",
        "lng": "longitude",
    }
    if name in ("time", "ID", "identifier", "path", "data", "input", "value") and text:
        return f"What should I use for the {name}? ({text.rstrip('.')})"
    return "Could you specify the " + label.get(name, name) + "?"


def decide(fields: list[str], logprobs: list[float]) -> dict:
    """Rank ASK digits by log odds against KEEP. Normalizing over the menu cancels in the difference."""
    if not fields or not all(map(math.isfinite, logprobs)):
        raise ValueError("Empty menu or nonfinite log probabilities")
    margins = {k: v - logprobs[0] for k, v in zip(fields, logprobs[1:], strict=True)}
    best = max(margins, key=margins.get)
    return dict(field=best, s=margins[best], margins=margins)


def intervene(tool: dict, decision: dict, tau: float) -> str | None:
    if decision["s"] > tau:
        field = decision["field"]
        return ask(field, tool["parameters"]["properties"][field])
    return None
