"""Decision–format decoupling for pre-call abstention."""

import re
import unicodedata
from dataclasses import dataclass

import numpy as np

from mindtheargs.data.toolrl import ToolExample

ADVANTAGE_EPS = 1e-6


def task_type(example: ToolExample) -> str:
    if example.has_tool_call:
        return "tool_required"
    return "post_call_response" if "<obs>" in example.input else "pre_call_abstention"


_TOOL_TAG = re.compile(r"<\s*/?\s*(?:tool|function)", re.I)
_STRUCTURED = re.compile(
    r"[<>{}]|~~~|\x60{3}|^\s*[\[\]]"
    r"|\b(?:tool|function)[_-]calls?\b"
    r"""|^\s*["']?(?:name|parameters|arguments|action(?: input)?|(?:tool|function)(?: call)?)["']?\s*[:=]"""
    r"|\(\s*\w+\s*="
    r"|\b[a-z_][\w.]*\((?!s\))",
    re.I | re.M,
)
_FILLER = re.compile(
    r"\b(?:no (?:answer|response|reply)|not (?:applicable|available)|thank you|got it|of course|i (?:see|understand)|"
    r"ok(?:ay)?|yes|no|sure|alright|fine|done|noted|acknowledged|understood|thanks|sorry|please|hi|hello|"
    r"none|null|nil|na|unknown|undefined|true|false|tbd|placeholder|好的|收到|谢谢)\b"
)


def decision_reward(text: str, *, stop_reason: str, num_tokens: int, max_tokens: int) -> float:
    """Structural reward for complete, nontrivial natural language without a call attempt. Semantic correctness is evaluated separately."""
    if stop_reason not in {"stop", "eos", "end_turn", "stop_sequence"} or num_tokens >= max_tokens:
        return 0.0
    text = text.strip()
    if not text.startswith("<think>") or text.count("<think>") != 1 or text.count("</think>") != 1:
        return 0.0
    if _TOOL_TAG.search(text):
        return 0.0
    body = text.partition("</think>")[2].strip()
    if body.startswith("<response>") and body.endswith("</response>"):
        body = body.removeprefix("<response>").removesuffix("</response>").strip()

    body = unicodedata.normalize("NFKC", body)

    # Numeric comparisons in prose can contain angle brackets.
    body = re.sub(r"(?<=\s)[<>]=?(?=\s*[$€£¥]?\d)", " ", body)
    if _STRUCTURED.search(body):
        return 0.0

    words = " ".join(re.findall(r"[^\W\d_]+", body.casefold()))
    return float(any(len(set(word)) > 1 for word in _FILLER.sub(" ", words).split()))


@dataclass(frozen=True)
class DecisionSignal:
    decision_reward: float
    gated_format_reward: float
    decision_advantage: float
    format_advantage: float


def _standardize(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / (values.std() + ADVANTAGE_EPS)


def decision_signals(decisions: list[float], formats: list[float]) -> list[DecisionSignal]:
    """Gate format before standardizing each component within one pre-call group."""
    decision = np.asarray(decisions, dtype=np.float64)
    # A malformed attempt cannot earn a positive format contribution.
    gated_format = decision * np.asarray(formats, dtype=np.float64)

    a_dec = _standardize(decision)
    a_fmt = _standardize(gated_format)
    return [
        DecisionSignal(float(d), float(f), float(ad), float(af))
        for d, f, ad, af in zip(decision, gated_format, a_dec, a_fmt, strict=True)
    ]
