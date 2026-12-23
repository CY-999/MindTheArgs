"""Executor chat template and stop sequences."""
# Adapted for MindTheArgs from Datawhale agentic-rl-lab under Apache-2.0. See NOTICE.

from typing import Any

ASSISTANT_PREFIX = "<think>\n"
EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"
GENERATION_PROMPT = "<|im_start|>assistant\n"


def build_messages(instruction: str, user_input: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": user_input},
    ]


def render_prompt(tokenizer: Any, instruction: str, user_input: str, think_prefill: bool = False) -> str:
    """Remove the empty thinking block for free generation. The CAD classifier retains it."""

    text = tokenizer.apply_chat_template(
        build_messages(instruction, user_input),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=think_prefill,
    )
    if think_prefill:
        if not text.endswith(ASSISTANT_PREFIX):
            raise ValueError(f"Expected a thinking prefix: {text[-40:]!r}")
        return text
    if not text.endswith(GENERATION_PROMPT + EMPTY_THINK_BLOCK):
        raise ValueError(f"Expected an empty thinking block: {text[-60:]!r}")
    return text[: -len(EMPTY_THINK_BLOCK)]


def build_prompt(
    tokenizer: Any, instruction: str, user_input: str, think_prefill: bool = False
) -> list[int]:
    text = render_prompt(tokenizer, instruction, user_input, think_prefill)
    tokens = [int(token) for token in tokenizer.encode(text, add_special_tokens=False)]
    if not tokens:
        raise ValueError("Prompt tokens are empty")
    return tokens


def stop_sequences(tokenizer: Any) -> list[str]:
    candidates = [getattr(tokenizer, "eos_token", None), "<|im_end|>"]
    return list(dict.fromkeys(token for token in candidates if token))


def completion_to_response(text: str, tokenizer: Any, think_prefill: bool = False) -> str:
    """Remove terminal stop strings before applying the anchored format patterns."""

    text = text.rstrip()
    stripped = True
    while stripped:
        stripped = False
        for stop in stop_sequences(tokenizer):
            if text.endswith(stop):
                text = text[: -len(stop)].rstrip()
                stripped = True
    return (ASSISTANT_PREFIX if think_prefill else "") + text
