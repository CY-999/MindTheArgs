"""Schema-conditioned action menu. CAD sees the request and selected tool, never proposed values."""

import json

from transformers import AutoTokenizer

from mindtheargs.config import TOKENIZER
from mindtheargs.protocol import EMPTY_THINK_BLOCK, build_messages


def required(tool: dict) -> list[str]:
    return list(tool.get("required", tool["parameters"].get("required", [])))


class Actions:
    def __init__(self) -> None:
        self.tok = AutoTokenizer.from_pretrained(str(TOKENIZER))
        self.ids = []
        for j in range(10):
            (token,) = self.encode(str(j))
            self.ids.append(token)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def prompt(self, question: str, tool: dict, fields: list[str], check: bool = False) -> list[int]:
        """Digit 0 keeps the call. Digit j asks for fields[j-1] in this menu's order."""
        if not 1 <= len(fields) <= 9 or len(set(fields)) != len(fields):
            raise ValueError(fields)
        menu = "\n".join(f"{j}: ASK for {k}" for j, k in enumerate(fields, 1))
        system = (
            "Decide whether the selected tool can be used now. Keep the call if all required "
            "information is supplied or uniquely determined. Otherwise ask for the missing "
            "required information. Do not guess or use placeholders. Optional information "
            "is not required. Return only the digit for the best action.\nTool: "
            + json.dumps(tool, ensure_ascii=False, separators=(",", ":"))
            + "\n0: KEEP\n"
            + menu
        )
        text = self.tok.apply_chat_template(
            build_messages(system, question),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        assert text.endswith(EMPTY_THINK_BLOCK)
        ids = self.encode(text)
        if check:
            for j in range(len(fields) + 1):
                assert self.encode(text + str(j)) == ids + [self.ids[j]]
        return ids
