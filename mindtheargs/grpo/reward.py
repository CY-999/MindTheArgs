"""ToolRL format and fine-grained call rewards."""
# Adapted for MindTheArgs from Datawhale agentic-rl-lab under Apache-2.0. See NOTICE.

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

Granularity = Literal["fine", "intermediate", "coarse", "strict"]


@dataclass(frozen=True)
class RewardConfig:
    granularity: Granularity = "fine"
    correct_max: float = 3.0
    format_max: float = 1.0

    normalize_think_newline: bool = False


@dataclass(frozen=True)
class RewardResult:
    reward: float
    format_reward: float
    correct_reward: float
    exact_match: bool


RESPONSE_ONLY_PATTERN = re.compile(r"^<think>.*?</think>\n<response>.*?</response>$", re.DOTALL)
TOOL_ONLY_PATTERN = re.compile(r"^<think>.*?</think>\n<tool_call>\n.*?\n</tool_call>$", re.DOTALL)
TOOL_AND_RESPONSE_PATTERN = re.compile(
    r"^<think>.*?</think>\n<tool_call>\n.*?\n</tool_call>\n<response>.*?</response>$",
    re.DOTALL,
)
THINK_ONLY_PATTERN = re.compile(r"^<think>.*?</think>$", re.DOTALL)


def format_reward(response: str, ground_truth: str, config: RewardConfig) -> float:
    """Check the output structure selected by the reference response."""
    has_tool = "<tool_call>" in ground_truth
    has_response = "<response>" in ground_truth
    ok = False
    if has_response and not has_tool:
        ok = (
            RESPONSE_ONLY_PATTERN.search(response) is not None
            and response.count("<response>") == 1
            and response.count("</response>") == 1
        )
    elif has_tool and not has_response:
        ok = (
            TOOL_ONLY_PATTERN.search(response) is not None
            and response.count("<tool_call>") == 1
            and response.count("</tool_call>") == 1
        )
    elif has_tool and has_response:
        ok = (
            TOOL_AND_RESPONSE_PATTERN.search(response) is not None
            and response.count("<tool_call>") == 1
            and response.count("</tool_call>") == 1
            and response.count("<response>") == 1
            and response.count("</response>") == 1
        )
    else:
        ok = THINK_ONLY_PATTERN.search(response) is not None
    return config.format_max if ok else 0.0


def match_score(list1: list[Any], list2: list[Any], strict: bool = False) -> float:
    if list1 == list2:
        return 1.0
    if strict or not list1 or not list2:
        return 0.0
    count1, count2 = Counter(list1), Counter(list2)
    intersection = sum(min(count1[key], count2[key]) for key in count1.keys() & count2.keys())
    union = len(list1) + len(list2) - intersection
    return intersection / union if union > 0 else 0.0


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    if "<tool_call>" not in text or "</tool_call>" not in text:
        raise ValueError("Missing tool call tags")
    block = text.split("<tool_call>")[1].split("</tool_call>")[0].strip()
    return [json.loads(line) for line in block.split("\n")]


def tool_call_score(
    gt_tools: list[dict[str, Any]],
    pd_tools: list[dict[str, Any]],
    config: RewardConfig,
) -> float:
    """Score names, parameter keys and values. A predicted call can match at most one reference."""
    max_reward, min_reward = config.correct_max, -config.correct_max
    if gt_tools == pd_tools:
        return max_reward
    if config.granularity == "coarse":
        return min_reward

    strict = config.granularity == "strict"
    score = match_score(
        [tool["name"] for tool in gt_tools],
        [tool["name"] for tool in pd_tools],
        strict=strict,
    )
    max_possible = 1.0
    used_indices: set[int] = set()

    for gt_tool in gt_tools:
        gt_name, gt_params = gt_tool["name"], gt_tool["parameters"]
        if config.granularity == "intermediate":
            max_possible += 1.0
        else:
            max_possible += 1.0 + len(gt_params)

        best_index, best_score = -1, 0.0
        for index, pd_tool in enumerate(pd_tools):
            if index in used_indices or pd_tool["name"] != gt_name:
                continue
            if config.granularity == "intermediate":
                if gt_tool == pd_tool:
                    best_index, best_score = index, 1.0
                    break
                continue
            pd_params = pd_tool["parameters"]
            param_score = match_score(list(gt_params.keys()), list(pd_params.keys()), strict=strict)
            value_score = sum(
                1.0 for key, value in gt_params.items() if key in pd_params and pd_params[key] == value
            )

            if param_score + value_score > best_score:
                best_index, best_score = index, param_score + value_score

        if best_index >= 0:
            used_indices.add(best_index)
            score += best_score

    return (max_reward - min_reward) * score / max_possible + min_reward


def correctness_reward(response: str, ground_truth: str, config: RewardConfig) -> tuple[float, bool]:
    """The baseline assigns no correctness signal to examples with no reference call."""
    if "<tool_call>" not in ground_truth:
        return 0.0, False
    gt_tools = parse_tool_calls(ground_truth)
    try:
        pd_tools = parse_tool_calls(response)
        return tool_call_score(gt_tools, pd_tools, config), gt_tools == pd_tools
    except Exception:
        return -config.correct_max, False


def score_response(response: str, ground_truth: str, config: RewardConfig | None = None) -> RewardResult:
    """Preserve the baseline task reward independently of the advantage estimator."""
    config = config or RewardConfig()
    response = response.strip()
    if config.normalize_think_newline:
        response = response.replace("</think>\n\n", "</think>\n", 1)
    fmt = format_reward(response, ground_truth, config)
    correct, exact = correctness_reward(response, ground_truth, config)
    return RewardResult(
        reward=fmt + correct, format_reward=fmt, correct_reward=correct, exact_match=exact
    )
