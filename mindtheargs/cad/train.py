"""Single-token CAD supervision on pairs of requests sharing a tool schema.

Set MTA_POLICY_STATE to the DA-GRPO training state for a new run. The default
mode checks the menu and label alignment locally using the Qwen tokenizer.
"""

import argparse
import csv
import json
import math
import os
import random
from collections.abc import Iterator
from time import perf_counter

import numpy as np
import pytrio as trio

from mindtheargs.cad.actions import Actions, required
from mindtheargs.config import DATA, RANK, SEED, SIDES, SPLITS, read
from mindtheargs.config import RUNS as OUT

BATCH, EPOCHS = 16, 2


def pool(mode: str) -> list[dict]:
    """Matched controls replace only the complete member and its own tool."""
    rows = read(DATA / "cad_train.jsonl")
    if mode in ("fixed", "random"):
        return rows
    by_id = {x["source_id"]: x for x in rows}
    units = read(SPLITS / "matched.jsonl")
    assert len(set(i for u in units for i in u.values())) == 2 * len(units)
    result = []
    for u in units:
        x = by_id[u["anchor"]].copy()
        if mode == "unpaired":
            k = by_id[u["control"]]
            x.update(positive=k["positive"], positive_tool=k["tool"], positive_id=k["source_id"])
        result.append(x)
    return result


def batches(
    actions: Actions, rows: list[dict], check: bool = False, *, fixed: bool = False
) -> Iterator[tuple[int, bool, list[trio.Datum]]]:
    """Share one ASK permutation per pair. Only the action digit receives loss.

    For B pairs, each of the 2B trajectories has weight 1/(2B), including
    the smaller batch at the end of each epoch.
    """
    rng = random.Random(SEED)
    rows = rows.copy()
    for epoch in range(1, EPOCHS + 1):
        rng.shuffle(rows)
        for start in range(0, len(rows), BATCH):
            pairs = rows[start : start + BATCH]
            data = []
            for x in pairs:
                # Consume the same RNG draws even with fixed indices, preserving epoch order.
                order = list(range(len(required(x["tool"]))))
                rng.shuffle(order)
                for side in SIDES:
                    tool = x.get("positive_tool", x["tool"]) if side == "positive" else x["tool"]
                    fields = required(tool)
                    assert len(fields) == len(order)
                    if not fixed:
                        fields = [fields[i] for i in order]
                    p = actions.prompt(x[side], tool, fields, check)
                    j = 0 if side == "positive" else fields.index(x["field"]) + 1
                    # Shift once. Only the last prompt position predicts a supervised digit.
                    targets = np.asarray(p[1:] + [actions.ids[j]], dtype=np.int64)
                    weights = np.zeros(len(p), dtype=np.float32)
                    weights[-1] = 1 / (2 * len(pairs))
                    data.append(
                        trio.Datum(
                            model_input=trio.ModelInput.from_ints(p),
                            loss_fn_inputs={"target_tokens": targets, "weights": weights},
                        )
                    )
            yield epoch, start + len(pairs) == len(rows), data


def train(actions: Actions, rows: list[dict], *, tag: str = "cad", fixed: bool = False) -> None:
    start = perf_counter()
    state = os.environ["MTA_POLICY_STATE"]
    OUT.mkdir(exist_ok=True)
    meta = dict(
        initial=state, lr=2e-5, seed=SEED, batch_pairs=BATCH, pairs=len(rows), epochs=EPOCHS, samplers={}
    )
    assert EPOCHS * math.ceil(len(rows) / BATCH) <= 80
    path = OUT / f"{tag}-checkpoints.json"
    if tag != "cad":
        meta.update(tag=tag, fixed=fixed)
    if path.exists():
        raise FileExistsError(path)
    with (OUT / f"{tag}-steps.csv").open("x") as file:
        service = trio.ServiceClient()
        # Load LoRA weights with a fresh optimizer.
        client = service.create_training_client_from_state(path=state)
        if client.lora.source.uri != state or client.lora.rank != RANK:
            raise ValueError("Unexpected policy initialization")
        adam = trio.AdamParams(learning_rate=meta["lr"])
        for step, (epoch, last, data) in enumerate(batches(actions, rows, fixed=fixed), 1):
            tick = perf_counter()
            result = client.forward_backward(data, loss_fn="cross_entropy", auto_shift=False).result()
            ce = -np.array(
                [o["logprobs"].to_numpy().reshape(-1)[-1] for o in result.loss_fn_outputs],
                dtype=np.float64,
            )
            if len(ce) != len(data) or not np.isfinite(ce).all() or ce.min() < -1e-5:
                raise ValueError("Invalid action CE")
            update = client.optim_step(adam).result()
            row = dict(
                epoch=epoch,
                step=step,
                requests=len(data),
                ce=ce.mean(),
                keep_ce=ce[::2].mean(),
                ask_ce=ce[1::2].mean(),
                seconds=perf_counter() - tick,
            )
            if step == 1:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print("updated", json.dumps(row), update.metrics)
            if not all(math.isfinite(v) for v in update.metrics.values()):
                raise ValueError("Nonfinite optimizer metrics")
            if last:
                prefix = f"{tag}-epoch-{epoch}"
                meta["samplers"][str(epoch)] = (
                    client.save_weights_for_sampler(name=prefix + "-weights").result().path
                )
                print("sampler", meta["samplers"][str(epoch)])
                if epoch == EPOCHS:
                    meta["state"] = client.save_state(name=prefix + "-state").result().path
                    print("state", meta["state"])
                meta.update(steps=step, elapsed=perf_counter() - start)
                path.write_text(json.dumps(meta, indent=2))
    print("elapsed", meta["elapsed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Start a paid CAD training run")
    parser.add_argument("--variant", choices=["random", "fixed", "paired", "unpaired"], default="random")
    args = parser.parse_args()
    fixed = args.variant == "fixed"
    rows = pool(args.variant)
    actions = Actions()
    if args.execute:
        train(actions, rows, tag="cad-" + args.variant, fixed=fixed)
    else:
        for epoch, last, data in batches(actions, rows, check=True, fixed=fixed):
            weights = [d.loss_fn_inputs["weights"].to_numpy() for d in data]
            assert all(np.count_nonzero(w) == 1 and w[-1] > 0 for w in weights)
            assert np.isclose(sum(w[-1] for w in weights[::2]), 0.5)
            assert np.isclose(sum(w[-1] for w in weights[1::2]), 0.5)
            if last:
                print(epoch, len(rows), len(data), actions.ids)
