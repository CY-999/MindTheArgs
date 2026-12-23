"""Generate once per executor and score CAD on the selected tool.

Use a separate --run name for each executor. Set MTA_EXECUTOR and, for --cad,
MTA_CAD to sampler weights. The cad_dev split needs only MTA_CAD and selects
the intervention threshold. Without --execute the command counts requests locally.
"""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path

import pytrio as trio

from mindtheargs.cad.actions import Actions, required
from mindtheargs.cad.decision import calibrate, decide, selected
from mindtheargs.config import MODEL, RUNS, read
from mindtheargs.evaluation.tasks import TASKS, requests
from mindtheargs.protocol import build_prompt, completion_to_response, stop_sequences


def cached(path: Path) -> list[dict]:
    return read(path) if path.is_file() else []


async def generate(service, tok, items, path: Path, uri: str):
    existing = cached(path)
    done = {(r["id"], r["side"]) for r in existing}
    assert len(done) == len(existing) and done <= {x.key for x in items}
    todo = iter([x for x in items if x.key not in done])
    if len(done) == len(items):
        return
    client = await service.create_sampling_client_async(base_model=MODEL, model_path=uri or None)
    with path.open("a") as f:

        async def worker():
            for x in todo:
                prompt = build_prompt(tok, *x.messages)
                params = trio.SamplingParams(
                    max_tokens=1024, seed=x.seed, temperature=0.0, top_p=1.0, stop=stop_sequences(tok)
                )
                response = await client.sample_async(
                    prompt=trio.ModelInput.from_ints(prompt),
                    num_samples=1,
                    sampling_params=params,
                    return_text=True,
                )
                (seq,) = response.sequences
                text = (
                    seq.text
                    if seq.text is not None
                    else tok.decode(seq.tokens, skip_special_tokens=False)
                )
                row = dict(
                    id=x.id,
                    side=x.side,
                    text=completion_to_response(text, tok),
                    num_tokens=len(seq.tokens),
                    stop_reason=str(seq.stop_reason),
                    prompt_tokens=len(prompt),
                    seed=x.seed,
                )
                print(json.dumps(row, ensure_ascii=False), file=f, flush=True)

        await asyncio.gather(*(worker() for _ in range(32)))


async def score(service, actions: Actions, jobs, path: Path, uri: str, reverse: bool):
    """Score the *actual* digit after the shared prefix. Each digit is a separate SDK request."""
    cache = {(r["id"], r["side"], r["index"]): r for r in cached(path)}
    menus = {}
    queue = []
    for x, tool in jobs:
        fields = required(tool)
        if reverse:
            fields.reverse()
        ids = actions.prompt(x.query, tool, fields, check=True)
        menus[x.key] = fields
        for j, field in enumerate([None, *fields]):
            key = (*x.key, j)
            row = dict(
                id=x.id,
                side=x.side,
                index=j,
                field=field,
                tool=tool["name"],
                token=actions.ids[j],
                prompt_tokens=len(ids),
            )
            if key in cache:
                assert row.items() <= cache[key].items()
            else:
                queue.append((key, row, ids))
    if queue:
        client = await service.create_sampling_client_async(base_model=MODEL, model_path=uri)
        todo = iter(queue)
        with path.open("a") as f:

            async def worker():
                for key, row, ids in todo:
                    tokens = ids + [row["token"]]
                    lp = await client.compute_logprobs_async(prompt=trio.ModelInput.from_ints(tokens))
                    if (
                        len(lp) != len(tokens)
                        or lp[-1] is None
                        or not math.isfinite(lp[-1])
                        or lp[-1] > 1e-5
                    ):
                        raise ValueError(f"Invalid digit log probability for {key}")
                    row["logprob"] = lp[-1]
                    print(json.dumps(row), file=f, flush=True)
                    cache[key] = row

            await asyncio.gather(*(worker() for _ in range(32)))
    return {
        key: decide(fields, [cache[*key, j]["logprob"] for j in range(1 + len(fields))])
        for key, fields in menus.items()
    }


async def main(args: argparse.Namespace) -> None:
    items = list(requests(args.task))
    print(args.task, len(items), "requests")
    if not args.execute:
        return
    policy = "" if args.task == "cad_dev" else os.environ["MTA_EXECUTOR"]
    verifier = os.environ["MTA_CAD"] if args.cad else None
    folder = RUNS / args.run / args.task
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "models.json"
    settings = {"executor": policy, "cad": verifier}
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError("Use a distinct --run name for each checkpoint combination")
    config.write_text(json.dumps(settings))
    actions = Actions()
    service = trio.ServiceClient()
    if args.task == "cad_dev":
        jobs = [(x, x.tools[0]) for x in items]
    else:
        path = folder / "generations.jsonl"
        await generate(service, actions.tok, items, path, policy)
        if not args.cad:
            return
        gen = {(r["id"], r["side"]): r for r in read(path)}
        jobs = [(x, t) for x in items if (t := selected({"tools": x.tools}, gen[x.key]))]
    if args.reverse:
        # Filter only the post-hoc robustness probe, never the end-to-end routing decision.
        jobs = [
            (x, t)
            for x, t in jobs
            if x.side == "negative"
            and len(required(t)) >= 2
            and (
                args.task not in ("diagnostic", "holdout")
                or (x.reference["gold"]["name"] == t["name"] and x.reference["parameter"] in required(t))
            )
        ]
    name = "reverse" if args.reverse else "actions"
    pred = await score(service, actions, jobs, folder / f"{name}.jsonl", verifier, args.reverse)
    print(len(pred), "decisions")
    if args.task == "cad_dev" and not args.reverse:
        result = calibrate(pred)
        (folder / "calibration.json").write_text(json.dumps(result, indent=2))
        print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--run", required=True)
    parser.add_argument("--cad", action="store_true")
    parser.add_argument(
        "--reverse", action="store_true", help="Reverse ASK positions for multi-field missing requests"
    )
    parser.add_argument("--execute", action="store_true", help="Submit paid inference requests")
    args = parser.parse_args()
    if args.task == "cad_dev":
        args.cad = True
    if (args.cad and args.task == "toolrl") or (args.reverse and (not args.cad or args.task == "bfcl")):
        parser.error("Unsupported routing mode for this benchmark")
    asyncio.run(main(args))
