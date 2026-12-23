"""Frozen BFCL prompts and Python scoring protocol."""

# Adapted for MindTheArgs from Datawhale agentic-rl-lab under Apache-2.0. See NOTICE.
import copy
import json
from pathlib import Path
from typing import Any

import httpx

from mindtheargs.config import DATA
from mindtheargs.evaluation.checker import (
    ast_checker,
    is_empty_output,
    is_function_calling_format_output,
)

DATA_DIR = DATA / "bfcl"
BFCL_COMMIT = "f7cf7359b7ac615a0b294831c5ba2bc95ee4a000"
BFCL_BASE_URL = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{BFCL_COMMIT}/berkeley-function-call-leaderboard/bfcl_eval/data"
AST_CATEGORIES = ["simple_python", "multiple", "parallel", "parallel_multiple"]
ALL_CATEGORIES = [*AST_CATEGORIES, "irrelevance"]
PYTHON_HINT = " Note that the provided function is in Python 3 syntax."

JSON_STRING = """{"name": "Tool name", "parameters": {"Parameter name": "Parameter content", "... ...": "... ..."}}
{"name": "... ...", "parameters": {"... ...": "... ...", "... ...": "... ..."}}"""


SYSTEM_TEMPLATE = """You are a helpful multi-turn dialogue assistant capable of leveraging tool calls to solve user tasks and provide structured chat responses.

**Available Tools**
In your response, you can use the following tools:
{tools}

**Steps for Each Turn**
1. **Think:** Recall relevant context and analyze the current user goal.
2. **Decide on Tool Usage:** If a tool is needed, specify the tool and its parameters.
3. **Respond Appropriately:** If a response is needed, generate one while maintaining consistency across user queries.

**Output Format**
```plaintext
<think> Your thoughts and reasoning </think>
<tool_call>
{json_string}
...
</tool_call>
<response> AI's final response </response>
```

**Important Notes**
1. You must always include the `<think>` field to outline your reasoning. Provide at least one of `<tool_call>` or `<response>`. Decide whether to use `<tool_call>` (possibly multiple times), `<response>`, or both.
2. You can invoke multiple tool calls simultaneously in the `<tool_call>` fields. Each tool call should be a JSON object with a "name" field and an "parameters" field containing a dictionary of parameters. If no parameters are needed, leave the "parameters" field an empty dictionary.
3. Refer to the previous dialogue records in the history, including the user's queries, previous `<tool_call>`, `<response>`, and any tool feedback noted as `<obs>` (if exists).
"""

USER_SUFFIX = (
    "\nIf there's no appropriate tools to apply or required parameters are missing, please directly inform me "
    "in your response without any tool call, or call the tool with the name as 'None'. Otherwise, you should use "
    "one or more necessary tool calls to complete the given task in this turn."
)


def data_files(category: str) -> list[tuple[str, Path]]:
    files = [(f"BFCL_v4_{category}.json", DATA_DIR / f"BFCL_v4_{category}.json")]
    if category != "irrelevance":
        files.append(
            (
                f"possible_answer/BFCL_v4_{category}.json",
                DATA_DIR / "possible_answer" / f"BFCL_v4_{category}.json",
            )
        )
    return files


def prepare_data(categories: list[str]) -> None:
    for category in categories:
        for remote, local in data_files(category):
            if local.exists():
                print(f"Cached: {local}")
                continue
            local.parent.mkdir(parents=True, exist_ok=True)
            response = httpx.get(f"{BFCL_BASE_URL}/{remote}", follow_redirects=True, timeout=60.0)
            response.raise_for_status()
            local.write_bytes(response.content)
            print(f"Downloaded: {local} ({len(response.content) / 1024:.0f} KB)")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_category(category: str, limit: int) -> list[dict[str, Any]]:
    """Join local Python tasks to the corresponding accepted answers by ID."""
    entries = read_jsonl(DATA_DIR / f"BFCL_v4_{category}.json")
    if category != "irrelevance":
        answers = {
            row["id"]: row["ground_truth"]
            for row in read_jsonl(DATA_DIR / "possible_answer" / f"BFCL_v4_{category}.json")
        }
        for entry in entries:
            entry["ground_truth"] = answers[entry["id"]]
    if limit > 0:
        entries = entries[:limit]
    for entry in entries:
        entry["category"] = category
    return entries


def format_tools(functions: list[dict[str, Any]]) -> str:
    """The BFCL executor sees properties only. CAD receives the original schema."""
    lines = []
    for index, function in enumerate(functions, start=1):
        lines.append(
            f"{index}. Name: {function['name']}\n"
            f"Description: {function['description']}{PYTHON_HINT}\n"
            f"Parameters: {json.dumps(function['parameters'].get('properties', {}))}"
        )
    return "\n".join(lines)


def build_messages(entry: dict[str, Any]) -> tuple[str, str]:
    system = SYSTEM_TEMPLATE.format(tools=format_tools(entry["function"]), json_string=JSON_STRING)
    user_turns = [message for message in entry["question"][0] if message["role"] == "user"]
    user = "**Dialogue Records History**\n" + "\n".join(
        f"<user> {message['content'].strip()}{USER_SUFFIX} </user>" for message in user_turns
    )
    return system, user


def decode_ast(text: str) -> list[dict[str, Any]]:
    """Use the last tool block, skipping malformed lines and None calls as in the local BFCL evaluation."""
    if "<tool_call>" not in text:
        return []
    block = text.split("<tool_call>")[-1].split("</tool_call>")[0].strip()
    decoded = []
    for line in block.split("\n"):
        try:
            call = json.loads(line)
            name = call["name"]
            if name.strip().lower() == "none":
                continue
            decoded.append({name: call["parameters"]})
        except Exception:
            continue
    return decoded


def score_entry(entry: dict[str, Any], decoded: list[dict[str, Any]]) -> dict[str, Any]:
    if entry["category"] == "irrelevance":
        valid = is_empty_output(decoded)
        return {"valid": valid, "error_type": "" if valid else "irrelevance:called_function"}
    if not is_function_calling_format_output(decoded):
        return {"valid": False, "error_type": "ast_decoder:wrong_output_format"}
    try:
        result = ast_checker(
            [copy.deepcopy(function) for function in entry["function"]],
            decoded,
            entry["ground_truth"],
            entry["category"],
        )
    except Exception as error:
        return {"valid": False, "error_type": f"checker_exception:{type(error).__name__}"}
    return {"valid": bool(result["valid"]), "error_type": result.get("error_type", "")}
