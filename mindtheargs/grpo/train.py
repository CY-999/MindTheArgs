"""Vanilla and decision-aware GRPO with the same clipped PPO update."""

# Adapted for MindTheArgs from Datawhale agentic-rl-lab under Apache-2.0. See NOTICE.
import argparse
import asyncio
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pytrio as trio
from tqdm import tqdm

from mindtheargs.config import DATA, MODEL, RANK, RUNS, SEED, SPLITS
from mindtheargs.data.toolrl import ToolExample, load_examples, shuffled_examples, take_batch
from mindtheargs.grpo.advantages import (
    ADVANTAGE_EPS,
    DecisionSignal,
    decision_reward,
    decision_signals,
    task_type,
)
from mindtheargs.grpo.reward import RewardConfig, RewardResult, score_response
from mindtheargs.protocol import build_prompt, completion_to_response, stop_sequences

MAX_MICRO_BATCH_ITEMS = 32
MAX_MICRO_BATCH_PADDED_TOKENS = 64_000
FIXED_TRAIN = DATA / "ordered.jsonl"
PPO_LOSS_CONFIG = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}


@dataclass
class Sample:
    question_index: int
    prompt_tokens: list[int]
    tokens: list[int]
    logprobs: list[float]
    text: str
    stop_reason: str
    result: RewardResult
    advantage: float = 0.0
    decision: DecisionSignal | None = None


@dataclass
class TrainingDatum:
    datum: trio.Datum
    num_tokens: int


def filter_by_prompt_length(
    examples: list[ToolExample],
    tokenizer: Any,
    max_prompt_tokens: int,
    think_prefill: bool = False,
) -> tuple[list[ToolExample], list[list[int]]]:
    kept: list[ToolExample] = []
    prompts: list[list[int]] = []
    for example in tqdm(examples, desc="Tokenizing prompts", unit="example"):
        tokens = build_prompt(tokenizer, example.instruction, example.input, think_prefill)
        if len(tokens) <= max_prompt_tokens:
            kept.append(example)
            prompts.append(tokens)
    return kept, prompts


def read_sequence(
    sequence: Any, tokenizer: Any, think_prefill: bool = False
) -> tuple[list[int], list[float], str, str]:
    tokens = [int(token) for token in sequence.tokens]
    logprobs = [float(value) for value in sequence.logprobs]
    if len(tokens) != len(logprobs):
        raise ValueError(f"Token/logprob length mismatch: {len(tokens)} != {len(logprobs)}")
    text = sequence.text
    if text is None:
        text = tokenizer.decode(tokens, skip_special_tokens=False)
    return (
        tokens,
        logprobs,
        completion_to_response(text, tokenizer, think_prefill),
        str(getattr(sequence, "stop_reason", "")),
    )


async def sample_batch_async(
    sampling_client: Any,
    prompts: list[list[int]],
    params: trio.SamplingParams,
    group_size: int,
) -> list[Any]:
    tasks = [
        sampling_client.sample_async(
            prompt=trio.ModelInput.from_ints(prompt),
            num_samples=group_size,
            sampling_params=params,
            return_text=True,
        )
        for prompt in prompts
    ]
    return list(await asyncio.gather(*tasks))


def compute_group_advantages(
    samples: list[Sample],
    normalize_std: bool,
    *,
    batch: list[ToolExample] | None = None,
    advantage_mode: str = "vanilla",
    format_adv_weight: float = 0.25,
    max_tokens: int = 1024,
) -> None:
    """Assign one advantage per sequence. Only pre-call abstention uses decoupled credit."""
    if advantage_mode not in {"vanilla", "decoupled"}:
        raise ValueError(f"Unknown advantage_mode: {advantage_mode}")
    if advantage_mode == "vanilla":
        batch = None
    elif batch is None or not normalize_std:
        raise ValueError("Decoupling requires group normalization and task labels")
    groups: dict[int, list[Sample]] = defaultdict(list)
    for sample in samples:
        sample.decision = None
        groups[sample.question_index].append(sample)
    for index, group in groups.items():
        if batch is not None and task_type(batch[index]) == "pre_call_abstention":
            decisions = [
                decision_reward(
                    s.text, stop_reason=s.stop_reason, num_tokens=len(s.tokens), max_tokens=max_tokens
                )
                for s in group
            ]
            signals = decision_signals(decisions, [s.result.format_reward for s in group])
            for sample, signal in zip(group, signals, strict=True):
                sample.decision = signal
                sample.advantage = (
                    signal.decision_advantage + format_adv_weight * signal.format_advantage
                )
            continue
        rewards = np.asarray([sample.result.reward for sample in group], dtype=np.float64)
        centered = rewards - rewards.mean()
        if normalize_std:
            centered = centered / (rewards.std() + ADVANTAGE_EPS)
        for sample, advantage in zip(group, centered, strict=True):
            sample.advantage = float(advantage)


def rollout_batch(
    sampling_client: Any,
    tokenizer: Any,
    batch: list[ToolExample],
    prompts: list[list[int]],
    params: trio.SamplingParams,
    args: argparse.Namespace,
    reward_config: RewardConfig,
) -> list[Sample]:
    responses = asyncio.run(sample_batch_async(sampling_client, prompts, params, args.group_size))
    samples: list[Sample] = []
    for question_index, (example, prompt, response) in enumerate(
        zip(batch, prompts, responses, strict=True)
    ):
        if len(response.sequences) != args.group_size:
            raise RuntimeError(f"Expected {args.group_size} sequences, got {len(response.sequences)}")
        for sequence in response.sequences:
            tokens, logprobs, text, stop_reason = read_sequence(
                sequence, tokenizer, think_prefill=args.think_prefill
            )
            samples.append(
                Sample(
                    question_index=question_index,
                    prompt_tokens=prompt,
                    tokens=tokens,
                    logprobs=logprobs,
                    text=text,
                    stop_reason=stop_reason,
                    result=score_response(text, example.ground_truth, reward_config),
                )
            )
    compute_group_advantages(
        samples,
        normalize_std=not args.no_std_norm,
        batch=batch,
        advantage_mode=args.advantage_mode,
        format_adv_weight=args.format_adv_weight,
        max_tokens=args.max_tokens,
    )
    return samples


def write_rollouts(
    path: Path,
    step: int,
    batch: list[ToolExample],
    samples: list[Sample],
    *,
    advantage_mode: str = "vanilla",
) -> None:
    group_size = len(samples) // len(batch)
    with path.open("a", encoding="utf-8") as file:
        for index, sample in enumerate(samples):
            example = batch[sample.question_index]
            record = {
                "step": step,
                "example_id": example.id,
                "question_index": sample.question_index,
                "sample_index": index % group_size,
                "has_tool_call": example.has_tool_call,
                "text": sample.text,
                "ground_truth": example.ground_truth,
                "reward": sample.result.reward,
                "format_reward": sample.result.format_reward,
                "correct_reward": sample.result.correct_reward,
                "exact_match": sample.result.exact_match,
                "advantage": sample.advantage,
                "stop_reason": sample.stop_reason,
                "num_tokens": len(sample.tokens),
            }
            if advantage_mode != "vanilla":
                signal = sample.decision
                record.update(
                    task_type=task_type(example),
                    decision_reward=signal.decision_reward if signal else None,
                    gated_format_reward=signal.gated_format_reward if signal else None,
                    decision_advantage=signal.decision_advantage if signal else None,
                    format_advantage=signal.format_advantage if signal else None,
                    final_advantage=sample.advantage,
                )
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_datum(sample: Sample) -> TrainingDatum:
    """Align token t with the prefix ending at t−1. The last prompt position predicts the first completion token."""
    if not sample.tokens:
        raise ValueError("Cannot train on an empty completion")
    observation_len = len(sample.prompt_tokens) - 1
    input_tokens = sample.prompt_tokens + sample.tokens[:-1]
    target_tokens = [0] * observation_len + sample.tokens
    logprobs = [0.0] * observation_len + sample.logprobs
    advantages = [0.0] * observation_len + [sample.advantage] * len(sample.tokens)
    if not len(input_tokens) == len(target_tokens) == len(logprobs) == len(advantages):
        raise ValueError("Mismatched PPO tensor lengths")
    datum = trio.Datum(
        model_input=trio.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": np.asarray(target_tokens, dtype=np.int64),
            "logprobs": np.asarray(logprobs, dtype=np.float32),
            "advantages": np.asarray(advantages, dtype=np.float32),
        },
    )
    return TrainingDatum(datum=datum, num_tokens=len(input_tokens))


def pack_micro_batches(datums: list[TrainingDatum]) -> list[list[TrainingDatum]]:
    """First-fit decreasing with a limit on padded token count."""
    batches: list[list[TrainingDatum]] = []
    batch_max_tokens: list[int] = []
    for item in sorted(datums, key=lambda datum: datum.num_tokens, reverse=True):
        for index, batch in enumerate(batches):
            next_items = len(batch) + 1
            next_max_tokens = max(batch_max_tokens[index], item.num_tokens)
            if (
                next_items <= MAX_MICRO_BATCH_ITEMS
                and next_items * next_max_tokens <= MAX_MICRO_BATCH_PADDED_TOKENS
            ):
                batch.append(item)
                batch_max_tokens[index] = next_max_tokens
                break
        else:
            batches.append([item])
            batch_max_tokens.append(item.num_tokens)
    return batches


def weight_micro_batch_for_global_mean(
    micro_batch: list[TrainingDatum], total_samples: int
) -> list[trio.Datum]:
    """Scale each micro-batch mean by its fraction of the original batch, including zero-advantage samples in the denominator."""
    weight = np.float32(len(micro_batch) / total_samples)
    weighted: list[trio.Datum] = []
    for item in micro_batch:
        inputs = item.datum.loss_fn_inputs
        weighted.append(
            trio.Datum(
                model_input=item.datum.model_input,
                loss_fn_inputs={
                    "target_tokens": inputs["target_tokens"].to_numpy(),
                    "logprobs": inputs["logprobs"].to_numpy(),
                    "advantages": inputs["advantages"].to_numpy() * weight,
                },
            )
        )
    return weighted


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def rollout_metrics(
    samples: list[Sample], args: argparse.Namespace, reward_config: RewardConfig
) -> dict[str, float]:
    groups: dict[int, list[float]] = defaultdict(list)
    for sample in samples:
        groups[sample.question_index].append(sample.advantage)
    truncated = [
        sample.stop_reason == "length" or len(sample.tokens) >= args.max_tokens for sample in samples
    ]
    return {
        "reward/mean": mean([s.result.reward for s in samples]),
        "reward/format": mean([s.result.format_reward for s in samples]),
        "reward/correct": mean([s.result.correct_reward for s in samples]),
        "reward/format_pass_rate": mean(
            [float(s.result.format_reward == reward_config.format_max) for s in samples]
        ),
        "reward/exact_match": mean([float(s.result.exact_match) for s in samples]),
        "rollout/gen_len": mean([float(len(s.tokens)) for s in samples]),
        "rollout/truncated_rate": mean([float(flag) for flag in truncated]),
        "train/degenerate_group_rate": mean(
            [float(all(advantage == 0.0 for advantage in values)) for values in groups.values()]
        ),
    }


def merge_trainer_metrics(results: list[Any]) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for result in results:
        for key, value in dict(result.metrics).items():
            if isinstance(value, (int, float, np.number)):
                values[key].append(float(value))
    return {
        f"trainer/{key}": sum(items) if key in {"loss_mean", "loss/mean"} else mean(items)
        for key, items in values.items()
    }


def save_checkpoint(training_client: Any, name: str) -> None:
    state = training_client.save_state(name=f"{name}-state").result()
    weights = training_client.save_weights_for_sampler(name=f"{name}-weights").result()
    print(f"Saved state: {state.path}")
    print(f"Saved sampler weights: {weights.path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=FIXED_TRAIN)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument(
        "--advantage-mode",
        choices=["vanilla", "decoupled"],
        default="vanilla",
        help="Use the ToolRL baseline (vanilla) or DA-GRPO (decoupled).",
    )
    parser.add_argument("--format-adv-weight", type=float, default=0.25)
    parser.add_argument("--max-train-samples", type=int, default=320)
    parser.add_argument("--base-model", default=MODEL)
    parser.add_argument("--lora-rank", type=int, default=RANK)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--questions-per-batch", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument(
        "--granularity",
        choices=["fine", "intermediate", "coarse", "strict"],
        default="fine",
    )
    parser.add_argument("--correct-max", type=float, default=3.0)
    parser.add_argument("--no-std-norm", action="store_true")
    parser.add_argument(
        "--strict-think-newline",
        action="store_true",
    )
    parser.add_argument(
        "--think-prefill",
        action="store_true",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--save-rollouts",
        action="store_true",
    )
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--execute", action="store_true", help="Start a paid training run")
    args = parser.parse_args()
    if not np.isfinite(args.format_adv_weight) or args.format_adv_weight < 0:
        parser.error("--format-adv-weight must be finite and nonnegative")
    if args.advantage_mode != "vanilla" and args.no_std_norm:
        parser.error("DA-GRPO requires group normalization")
    if args.data.resolve() == FIXED_TRAIN:
        args.no_shuffle = True
    return args


def training_examples(args: argparse.Namespace) -> list[ToolExample]:
    """Use the recorded order after the original shuffle and prompt-length filter."""
    examples = load_examples(args.data) if args.no_shuffle else shuffled_examples(args.data, args.seed)
    if args.advantage_mode != "vanilla" or args.data.resolve() != DATA / "train.jsonl":
        dev_ids = set(json.loads((SPLITS / "toolrl.json").read_text())["excluded_dev"])
        if not dev_ids:
            raise ValueError("Missing development IDs")
        examples = [e for e in examples if e.id not in dev_ids]
        if args.data.resolve() == FIXED_TRAIN and (
            len(examples) != 640 or len({e.id for e in examples}) != 640
        ):
            raise ValueError("Expected 640 unique training IDs")
    if args.max_train_samples > 0:
        examples = examples[: args.max_train_samples]
    return examples


def main(args: argparse.Namespace) -> None:
    examples = training_examples(args)
    if not examples:
        raise ValueError("Empty training split")

    if not args.execute:
        print(f"Loaded {len(examples)} examples", vars(args))
        return
    RUNS.mkdir(exist_ok=True)
    log_path = RUNS / f"{args.run_name}.jsonl"
    if log_path.exists():
        raise FileExistsError(log_path)
    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=args.base_model,
        rank=args.lora_rank,
        seed=args.seed,
    )
    tokenizer = training_client.get_tokenizer()

    original_size = len(examples)
    examples, prompts = filter_by_prompt_length(
        examples, tokenizer, args.max_prompt_tokens, think_prefill=args.think_prefill
    )
    if args.data.resolve() == FIXED_TRAIN and len(examples) != original_size:
        raise ValueError("Length filtering changed the training order")
    print(f"Loaded {len(examples)} examples up to {args.max_prompt_tokens} tokens")
    if not examples:
        raise ValueError("All prompts exceed the length limit")

    reward_config = RewardConfig(
        granularity=args.granularity,
        correct_max=args.correct_max,
        normalize_think_newline=not args.strict_think_newline,
    )
    sampling_params = trio.SamplingParams(
        max_tokens=args.max_tokens,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        stop=stop_sequences(tokenizer),
    )
    adam_params = trio.AdamParams(learning_rate=args.learning_rate, beta1=args.beta1, beta2=args.beta2)
    rollout_path: Path | None = None
    if args.save_rollouts:
        rollout_path = RUNS / "rollouts" / f"{args.run_name}.jsonl"
        rollout_path.parent.mkdir(parents=True, exist_ok=True)
        rollout_path.touch(exist_ok=False)
        print(f"Rollouts will be saved to {rollout_path}")

    with log_path.open("x") as log:
        for step in tqdm(range(args.max_steps), desc="Training", unit="step"):
            step_started = perf_counter()
            start = step * args.questions_per_batch
            batch = take_batch(examples, start, args.questions_per_batch)
            batch_prompts = [prompts[(start + offset) % len(prompts)] for offset in range(len(batch))]

            # Always sample on-policy from the current LoRA.
            sampling_client = training_client.save_weights_and_get_sampling_client()
            rollout_started = perf_counter()
            samples = rollout_batch(
                sampling_client, tokenizer, batch, batch_prompts, sampling_params, args, reward_config
            )
            rollout_seconds = perf_counter() - rollout_started

            if rollout_path is not None:
                write_rollouts(rollout_path, step, batch, samples, advantage_mode=args.advantage_mode)

            # Sparse upload only. The global denominator still includes every sampled sequence.
            datums = [build_datum(sample) for sample in samples if sample.advantage != 0.0]
            micro_batches = pack_micro_batches(datums)
            trainer_results = [
                training_client.forward_backward(
                    weight_micro_batch_for_global_mean(micro_batch, total_samples=len(samples)),
                    loss_fn="ppo",
                    loss_fn_config=PPO_LOSS_CONFIG,
                ).result()
                for micro_batch in micro_batches
            ]
            if micro_batches:
                training_client.optim_step(adam_params).result()

            metrics = rollout_metrics(samples, args, reward_config)
            metrics.update(merge_trainer_metrics(trainer_results))
            loss_mean = metrics.get("trainer/loss_mean", metrics.get("trainer/loss/mean"))
            metrics["train/num_datums"] = float(len(datums))
            metrics["train/micro_batches"] = float(len(micro_batches))
            metrics["train/tokens"] = float(sum(item.num_tokens for item in datums))
            metrics["train/update_skipped"] = float(not micro_batches)

            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                save_checkpoint(training_client, f"{args.run_name}-step-{step + 1}")

            metrics["time/rollout_seconds"] = rollout_seconds
            metrics["time/step_seconds"] = perf_counter() - step_started
            print(json.dumps(dict(step=step + 1, **metrics)), file=log, flush=True)
            loss_text = (
                "skipped"
                if not micro_batches
                else ("missing" if loss_mean is None else f"{loss_mean:.4f}")
            )
            tqdm.write(
                f"step={step + 1}/{args.max_steps} "
                f"time={metrics['time/step_seconds']:.1f}s "
                f"loss={loss_text} datums={len(datums)} "
                f"reward={metrics['reward/mean']:.3f} "
                f"format={metrics['reward/format_pass_rate']:.3f} "
                f"correct={metrics['reward/correct']:.3f} "
                f"exact={metrics['reward/exact_match']:.3f} "
                f"degenerate={metrics['train/degenerate_group_rate']:.2f}"
            )

        if args.save_every <= 0 or args.max_steps % args.save_every != 0:
            save_checkpoint(training_client, f"{args.run_name}-final")


if __name__ == "__main__":
    main(parse_args())
