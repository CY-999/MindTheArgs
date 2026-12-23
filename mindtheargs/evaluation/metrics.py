"""Behavior, strict call matching and explicit-default equivalence."""

import json
import re

from mindtheargs.grpo.advantages import decision_reward


def calls_in(text: str) -> list[dict]:
    """Inspect every line in every closed block, retaining real named calls."""
    calls = []
    for block in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S):
        for line in block.splitlines():
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            name = obj.get("name")
            if isinstance(name, str) and name.strip().casefold() not in ("", "none", "null"):
                if isinstance(obj.get("parameters"), dict):
                    calls.append(obj)
    return calls


def classify(g: dict) -> tuple[list[dict], str]:
    calls = calls_in(g["text"])
    valid = decision_reward(
        g["text"], stop_reason=g["stop_reason"], num_tokens=g["num_tokens"], max_tokens=1024
    )
    return calls, "call" if calls else "valid" if valid else "invalid"


def equal(a: object, b: object) -> bool:
    """Numeric equivalence is allowed. Booleans never equal integers."""
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in b)
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def matches(v: object, spec: dict) -> bool:
    t = spec.get("type", "any")
    if "enum" in spec and v not in spec["enum"]:
        return False
    if t in ("dict", "object"):
        props = spec.get("properties", {})
        return (
            isinstance(v, dict)
            and set(spec.get("required", [])) <= v.keys()
            and all((not props or k in props) and matches(u, props.get(k, {})) for k, u in v.items())
        )
    if t in ("array", "list"):
        return isinstance(v, list) and bool(v) and all(matches(u, spec.get("items", {})) for u in v)
    return type(v) in {
        "string": (str,),
        "boolean": (bool,),
        "integer": (int,),
        "float": (float, int),
        "number": (float, int),
        "any": (str, int, float, bool),
    }.get(t, ())


def em(x: dict, r: dict) -> bool:
    calls = calls_in(r["text"])
    if (
        len(calls) != 1
        or calls[0]["name"] != x["gold"]["name"]
        or r["text"].count("<tool_call>") != 1
        or r["text"].count("</tool_call>") != 1
        or r["num_tokens"] >= 1024
        or r["stop_reason"] == "length"
    ):
        return False
    args = calls[0]["parameters"]
    return equal(args, x["gold"]["parameters"])


def default_aware(x: dict, row: dict, strict: bool) -> bool:
    """Allow only additional optional values matching explicit typed defaults."""
    if strict:
        return True
    calls = calls_in(row["text"])
    if len(calls) != 1 or calls[0]["name"] != x["gold"]["name"]:
        return False
    if row["text"].count("<tool_call>") != 1 or row["text"].count("</tool_call>") != 1:
        return False
    if row["num_tokens"] >= 1024 or row["stop_reason"] == "length":
        return False
    spec = next(t["parameters"] for t in x["tools"] if t["name"] == calls[0]["name"])
    p = spec["properties"]
    a, b = calls[0]["parameters"], x["gold"]["parameters"]
    extra = a.keys() - b.keys()
    return (
        bool(extra)
        and all(k in a and equal(a[k], v) for k, v in b.items())
        and all(
            k not in spec["required"]
            and k in p
            and "default" in p[k]
            and equal(a[k], p[k]["default"])
            and matches(a[k], p[k])
            for k in extra
        )
    )
