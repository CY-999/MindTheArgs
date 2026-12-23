<h1 align="center">Mind the Args: <br>Learning When to Call Tools and What to Ask</h1>

<p align="center">
  <a href="#method">Method</a> · <a href="#paired-evaluation">Results</a> · <a href="#ablations">Ablations</a> · <a href="#generalization">Transfer</a> · <a href="#getting-started">Reproduce</a>
</p>

**Remove “in New York” from a request for parks. Should a model still search New York?** A tool call can pass every type check while inventing the most important argument.

MindTheArgs learns two decisions. **Decision-Aware GRPO** trains a language model to withhold a call when the request is insufficient. **Counterfactual Action Discrimination** checks a proposed call against the request and the selected tool's schema. It can keep the call or ask for one specific field.

On **309 held-out When2Call pairs**, MindTheArgs raises default-aware paired accuracy from **1.29% to 66.02%** (4 → 204 pairs) over vanilla GRPO on Qwen3.5-4B. A pair counts only when the model produces the correct call on the complete request **and** asks the right question after one required argument disappears.

![A real pair of park searches. The executor supplies New York twice. The location margin changes from −5.87 to +9.00 after the city is removed.](assets/motivation.svg)

*The same parsed call on both sides of [a held-out pair](splits/holdout.jsonl), `live_multiple_460-145-11`. The figure abbreviates the call syntax and summarizes the follow-up. CAD sees the request and schema only.*

## Highlights

- **A missing learning signal.** All 28 pre-call abstention groups in a 20-step baseline run had zero advantage, including 81 erroneous calls in 112 rollouts. Separating decision and format rewards activates 6 of 14 such groups in the matched 10-step run.
- **Sensitivity to missing evidence.** The trained executor produced identical nonempty calls on 22 held-out pairs. CAD kept the complete call and asked on the incomplete side in 17 cases. Sixteen passed both execution and clarification checks.
- **Complementary effects.** DA-GRPO gains **28.80 points** in default-aware paired accuracy over vanilla GRPO. Adding CAD gains another **35.92**. With the same CAD checkpoint on both policies, DA-GRPO still leads by **7.44**.
- **Transfer with a measurable cost.** On System 1 Agents, false calls fall from **78 to 6** on 154 incomplete requests, a **92.31%** relative reduction. CAD retains **99.62%** (264/265) of correct complete calls there and **98.46%** (895/909) of AST-correct calls on BFCL.

[Per-pair outcomes](results/paired) · [Training curves](results/training) · [Calibration and ablations](results/ablations) · [Transfer scores](results/transfer)

## Method

![Training the executor with decision and gated format advantages, then training a separate action discriminator with paired requests. At inference CAD can only keep a call or ask for a required field.](assets/method.svg)

### 1. Learning when to call

The [ToolRL baseline](mindtheargs/grpo/reward.py) scores format, tool names, keys and values. When the reference has no call, correctness contributes zero. A useful question outside the expected response tags and an unwanted call can both earn zero. Subtracting the group mean then erases their difference.

[DA-GRPO](mindtheargs/grpo/advantages.py) changes the advantage only on **pre-call abstention** examples, identified during training by a no-call reference and no previous tool observation. For completion $i$, let $F_i$ be the original format reward. The decision check accepts a finished, substantive natural-language response without a call attempt. It rejects malformed calls, truncation and empty acknowledgments. It checks structure. Whether the question targets the right field is evaluated separately.

```math
D_i=\mathbf{1}[\text{valid non-call}_i],\qquad R_i^{\mathrm{fmt}}=D_i F_i,\qquad Z_G(r_i)=\frac{r_i-\mu_G(r)}{\sigma_G(r)+10^{-6}}.
```

Each component uses its own group mean and population standard deviation. There is no second normalization after combining them.

```math
A_i=\begin{cases}
 Z_G(D_i)+0.25\,Z_G(R_i^{\mathrm{fmt}}) & \text{pre-call abstention}\\
 Z_G(F_i+C_i) & \text{tool required or post-call response}
\end{cases}
```

Here $C_i$ is the original correctness reward. The [training loop](mindtheargs/grpo/train.py) broadcasts the sequence advantage over generated tokens and masks the prompt. With the new-to-rollout token probability ratio $\rho_{it}$, the clipped objective maximizes the following per-token term.

```math
\min\left(\rho_{it} A_i,\ \mathrm{clip}(\rho_{it},0.8,1.2) A_i\right)
```

The optimizer skips zero-advantage trajectories while retaining them in the effective batch denominator. A group with four failed decisions still has no decision signal. This motivates learning the boundary directly from paired requests.

### 2. Learning what to ask

**Counterfactual pair construction.** For a tool $T$, pair a complete request with a version that omits one necessary fact. Keep the task and the schema fixed. The [303 training pairs](splits/cad_train.jsonl) cover 172 tools. They combine 153 Glaive examples and 150 When2Call training examples. The edits include 165 semantic abstractions, 72 removals, 46 source pairs and 20 cases reconstructed from clarification turns. [Calibration](splits/cad_dev.jsonl) uses 100 other pairs across 57 disjoint tools.

**Single-token action supervision.** A separate rank-32 LoRA starts from the DA-GRPO policy with fresh optimizer state. The [action menu](mindtheargs/cad/actions.py) assigns 0 to KEEP and digits 1 through $K$ to ASK for each required field. Both requests share a randomly permuted field order during training. For the omitted field at index $j$, the [loss](mindtheargs/cad/train.py) supervises just one digit per request.

```math
\mathcal{L}_{\mathrm{CAD}}=-\tfrac{1}{2}\left[\log p_\phi(0\mid x^+,T)+\log p_\phi(j\mid x^-,T)\right]
```

**Margin-calibrated intervention.** At inference the executor generates normally. CAD runs only for a single parsed call that resolves to a unique schema with 1–9 required fields. It sees the user request, selected schema and fixed-order menu. The proposed argument values and executor reasoning stay outside its input.

```math
s_j=\log p_\phi(j\mid x,T)-\log p_\phi(0\mid x,T),\qquad j^\star=\arg\max_{1\leq j\leq K}s_j
```

```math
a=\begin{cases}
\mathrm{ASK}(f_{j^\star}) & s_{j^\star}>\tau\\
\mathrm{KEEP} & \text{otherwise}
\end{cases}
```

[Calibration](mindtheargs/cad/decision.py) maximizes pairs with KEEP on the complete side and the correct ASK on the other, subject to at most 2% false blocks. Ties favor fewer blocks, then smaller absolute thresholds. The frozen threshold **2.859882414340973** yields 98/100 paired decisions and one false block. KEEP preserves the entire output. ASK renders a question from the predicted field and its description. Ineligible outputs pass through unchanged.

## Paired evaluation

Each executor generates once per request, independently on the two sides. We cross the executor with CAD on or off, reusing the same frozen discriminator and each executor's actual tool selection. Both policies see the same 320 training requests in the same order. CAD inherits DA-GRPO weights, so the comparisons measure system components with shared initialization.

**When2Call · 309 held-out pairs · 95 target tools.** This is a paired free-generation task built from the test MCQ source records. Models receive the tools and one request, without answer choices. Percentages use 309 as the denominator for each side and for pair success.

| Executor | CAD | False call ↓ | Clarify ↑ | Strict EM | DA-EM | Strict PDA | DA-PDA ↑ |
|:--|:--:|--:|--:|--:|--:|--:|--:|
| Vanilla GRPO | off | 97.41 | 1.62 | **66.67** | 82.85 | 0.97 | 1.29 |
| DA-GRPO | off | 61.17 | 37.86 | 64.08 | **83.50** | 21.04 | 30.10 |
| Vanilla GRPO | on | 23.95 | 70.87 | 64.72 | 80.26 | 49.51 | 58.58 |
| **DA-GRPO** | **on** | **17.15** | **80.26** | 62.14 | 80.91 | **50.49** | **66.02** |

![The four executor and CAD combinations on three held-out measures. DA-GRPO plus CAD gains 113 pairs and loses two compared with DA-GRPO alone.](assets/results.svg)

**How to read the table.** A false call is any real parsed call on an incomplete request. Clarify requires an explicit, relevant question for the missing information. Review considers the visible reply, including rendered CAD questions. Generic refusals, partial questions, malformed outputs and unclear judgments receive no credit. The [scorer](mindtheargs/evaluation/metrics.py) requires a single matching complete call for strict EM. Default-aware EM (DA-EM) also accepts extra optional arguments equal to declared, type-valid defaults. Paired decision accuracy (PDA) requires EM and correct clarification on the same pair. DA-PDA uses DA-EM.

**What the aggregate hides.** False calls fall from 301 to 53, while correct questions rise from 5 to 248. Adding CAD to DA-GRPO blocks 10 complete requests, including 8 previously correct under DA-EM. Relative to vanilla GRPO, the full system gains 200 paired successes but loses 6 complete successes under DA-EM and 14 under strict EM. With CAD fixed, DA-GRPO gains 33 pairs and loses 10 against vanilla. The two improvements overlap. CAD adds 57.28 points to vanilla and 35.92 to DA-GRPO, a −21.36 point interaction.

<details>
<summary>Diagnostic split, selection and semantic review</summary>

The earlier 256-pair diagnostic set informed development. Its results are reported separately.

| Executor | CAD | False call ↓ | Clarify ↑ | Strict EM | DA-EM | Strict PDA | DA-PDA |
|:--|:--:|--:|--:|--:|--:|--:|--:|
| Vanilla GRPO | off | 94.53 | 1.17 | 68.36 | 85.16 | 0.78 | 1.17 |
| DA-GRPO | off | 45.70 | 52.73 | 60.55 | 83.59 | 31.25 | 43.36 |
| Vanilla GRPO | on | 10.55 | 82.03 | 65.23 | 81.64 | **55.08** | 67.58 |
| DA-GRPO | on | 6.64 | 90.23 | 57.81 | 80.47 | 53.52 | **73.05** |

The [selection manifest](splits/selection.json) excludes 269 diagnostic-related source IDs. Of 3,652 test records, 2,846 remained. Linking by source, original question, target and tool set yielded 794 pairs. Schema checks left 725, isolation and content filters left 668, and deduplication left 653. Semantic screening retained 309 before generation. Five had appeared in earlier candidate review. The selected cases originate from BFCL v2 Live Simple and Live Multiple via When2Call.

The released labels reflect single-pass model-assisted semantic review of distinct request–reply combinations, without an independent expert panel. The complete-side scores use frozen references, including their limitations. The held-out set includes a known unit mismatch in `live_multiple_13-4-5`. We keep the original score. This evaluation uses a curated subset and a different task from official MCQ scoring.

</details>

## Ablations

**CAD on the 256 diagnostic pairs.** Each row uses the same DA-GRPO generations. The frozen policy row scores the action menu without additional classifier training. The two rightmost columns count false blocks of complete requests, including calls already incorrect.

| Discriminator | Calibrated τ | DA-PDA at 0 | DA-PDA calibrated | Blocks at 0 | Blocks calibrated |
|:--|--:|--:|--:|--:|--:|
| Frozen policy | 0.303 | 93/256 | 102/256 | 111 | 95 |
| CAD, fixed index | 0.000 | **175/256** | 175/256 | 26 | 26 |
| CAD, random index | 2.860 | 173/256 | **187/256** | 27 | 9 |

[Supervising the digit](results/ablations/diagnostic.csv) gains 80 pairs over the frozen policy at zero threshold. Calibration adds 14 pairs to randomized CAD. At zero threshold fixed indices lead by two pairs. On 164 multi-field probes across calibration, diagnostic and transfer data, reversing the menu preserves the top-ranked field in 164 cases with randomization and 163 with fixed indices, versus 60 with the frozen policy. The [order probe](results/ablations/decisions.json) provides limited evidence for an independent randomization effect.

**Is pairing itself necessary?** In a separate [matched comparison](splits/matched.jsonl), 145 units share the same missing requests and training budget. Replacing the complete side with another task gives 157 versus 162 DA-PDA successes at zero threshold, then 166 versus 156 after calibration. This contrast does not establish a consistent advantage for same-task pairing.

## Generalization

**Unseen schemas.** Exposure includes every candidate from the actual policy training requests and all CAD training and calibration tools. Groups use normalized exact matches and overlap. The all-unseen group checks names and descriptions for every candidate. The field criterion checks names recursively. These definitions concern task-specific training exposure only.

| Held-out subset | Pairs | Vanilla | DA-GRPO | Vanilla + CAD | DA-GRPO + CAD |
|:--|--:|--:|--:|--:|--:|
| Unseen target tool | 305 | 1.31 | 30.16 | 59.34 | 66.56 |
| All candidates unseen | 297 | 1.35 | 30.64 | 60.27 | **67.68** |
| Unseen missing field | 107 | 0.93 | 16.82 | 45.79 | 47.66 |
| All candidates and field unseen | 104 | 0.96 | 17.31 | 46.15 | 48.08 |
| Multiple required fields | 127 | 2.36 | 25.20 | 53.54 | 57.48 |
| Multiple candidate tools | 267 | 1.50 | 29.59 | 57.30 | 65.17 |

Entries are DA-PDA percentages. Giving each of 95 target tools equal weight, adding CAD to DA-GRPO raises macro DA-PDA from **27.33% to 60.43%**. It improves 45 tools, ties 48 and regresses on two. The [row-level files](results/paired/holdout.csv) encode all pairs as G1 and the six subsets above as G2 through G7 in table order.

**System 1 Agents.** Each request has one specified candidate tool. We compare DA-GRPO with and without CAD on a static subset with 154 single-field omissions and 308 complete controls. Complete success checks the selected tool and annotated values, ignoring the agent-provided output directory. No tools are executed.

| Domain | False calls ↓ | Correct questions ↑ | Correct annotated arguments |
|:--|--:|--:|--:|
| Imaging | 40 → 0 / 93 | 53 → 93 / 93 | 168 → 167 / 186 |
| Biomedical | 38 → 6 / 61 | 21 → 51 / 61 | 97 → 97 / 122 |
| **Combined** | **78 → 6 / 154** | **74 → 144 / 154** | **265 → 264 / 308** |

**BFCL v4 Non-Live.** The [local checker](mindtheargs/evaluation/checker.py) averages the four Python AST category rates equally. The executor sees parameter properties. CAD also has access to the original `required` list. These are local benchmark results.

| Policy | Simple /400 | Multiple /200 | Parallel /200 | Parallel multiple /200 | AST mean | Irrelevance /240 |
|:--|--:|--:|--:|--:|--:|--:|
| DA-GRPO | 367 | 188 | 177 | 177 | 90.6875% | 205 |
| DA-GRPO + CAD | 357 | 184 | 177 | 177 | 89.5625% | 209 |

CAD blocks 14 AST-correct calls. Of the four newly accepted irrelevance outputs, [semantic review](results/transfer/bfcl.csv) finds one relevant question and three misplaced questions. The checker rewards an empty decoded call list in that category.

## Efficiency

On the [held-out batch](results/paired/efficiency.csv), the executor generated 102,475 tokens from 761,138 input tokens in **164.35 s**. CAD routed **462/618** requests and scored **1,220** candidate digits, averaging 2.64 per routed request. Scoring added **63.27 s** of batch time, or **102 ms** amortized over all 618 requests. This measures concurrent throughput on the recorded service run. It does not measure interactive latency.

CAD generates no additional reasoning text. The [SDK path](mindtheargs/evaluation/run.py) appends each candidate to the same prefix and requests its log probability separately, submitting 381,267 token positions including repeated prefixes. Reading a single next-token logit vector could eliminate duplicate submissions. Server-side prefix caching was not measured.

## Getting started

### Recompute the results offline

From a checkout with Python 3.13, the report and figure generation use only the standard library. No model access is required.

```bash
git clone https://github.com/CY-999/MindTheArgs.git
cd MindTheArgs
python3 -m mindtheargs report
python3 -m mindtheargs report --json > metrics.json
python3 -m scripts.figures
```

The report aggregates released scores, including paired changes, per-tool macro averages, exposure groups and transfer checks. The [training records](results/training) include per-step curves and per-group counts. Public files omit private checkpoint locations, raw generations and reasoning traces.

### Rebuild inputs and check the implementation

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests
uv run --locked python -m mindtheargs prepare toolrl cad when2call system1 bfcl
uv run --locked python -m mindtheargs grpo --run-name check --advantage-mode decoupled
uv run --locked python -m mindtheargs cad
```

The [builder](mindtheargs/data/prepare.py) downloads only the named datasets at pinned revisions. [Manifests](splits) preserve the original order and edits. CAD IDs use zero-based row numbers prefixed by `g` for Glaive and `w` for When2Call train_pref. The local CAD check uses the Qwen tokenizer and verifies the digit boundaries, masks and batch weights. Set `MTA_TOKENIZER` to a local copy if needed.

### Train or evaluate with your own PyTRIO account

The following commands use hosted compute. Set `PYTRIO_API_KEY` in the environment. Training and evaluation require `--execute` to submit requests. Keep model URIs and tokens outside version control.

```bash
uv run --locked python -m mindtheargs grpo --run-name vanilla --advantage-mode vanilla --execute
uv run --locked python -m mindtheargs grpo --run-name policy --advantage-mode decoupled --execute
export MTA_POLICY_STATE='<DA-GRPO training state>'
uv run --locked python -m mindtheargs cad --execute
```

Both executors start from Qwen/Qwen3.5-4B with rank-32 LoRA, seed 42 and Adam at 4e-5. Each runs 10 steps of 32 prompts × 4 samples, temperature 1, top-p 1, 2,048 prompt and 1,024 generation tokens. The baseline checkpoint comes from step 10 of a longer run. CAD uses a fresh Adam optimizer at 2e-5 for two epochs of 16 pairs per batch, including a partial batch each epoch, for 38 updates. Use `--variant fixed`, `paired` or `unpaired` for the ablations.

```bash
export MTA_EXECUTOR='<policy sampler weights>'
export MTA_CAD='<CAD epoch 2 sampler weights>'
uv run --locked python -m mindtheargs evaluate cad_dev --run calibration --execute
uv run --locked python -m mindtheargs evaluate holdout --run policy --cad --execute
uv run --locked python -m mindtheargs score holdout --run policy
uv run --locked python -m mindtheargs score holdout --run policy --cad
```

Use a separate run name with vanilla sampler weights and the same CAD to complete the factorial comparison. Substitute `diagnostic`, `system1` or `bfcl` for `holdout` to switch datasets. `toolrl` supports executor-only scoring. Generation uses temperature 0, top-p 1, a 1,024-token cap and no prefilled reasoning. Paired examples use seed 42 plus the request index. The default threshold is frozen. For an independently trained adapter, use `--tau` on the scoring command with a threshold selected only on `cad_dev`.

For new answers, scoring pauses for semantic labels in `runs/<run>/<task>/review.csv`. Review the exact visible reply against the request and schema. Use `correct` only for a complete targeted question, `partial` for incomplete coverage, `incorrect` for the wrong field, `other` for non-questions and `unclear` for unresolved ambiguity. Rerun the same scoring command after review. The archived tables can be recomputed without this step.

## Discussion

Of 53 remaining false calls on the holdout, 31 contained multiple calls, 16 passed the CAD gate and six selected the wrong tool. A policy that expands one ambiguous request into several calls can bypass a single-call discriminator. Conversely, a value absent from the surface text may follow from context or an unambiguous conversion. Both failure modes matter when deciding whether to intervene. The results describe one training seed and the recorded split.

## Acknowledgements and references

MindTheArgs builds on [Datawhale's ToolRL implementation](https://github.com/datawhalechina/agentic-rl-lab/tree/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/toolrl) and the [Gorilla BFCL checker](https://github.com/ShishirPatil/gorilla/tree/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard). See [LICENSE](LICENSE) and [NOTICE](NOTICE) for Apache-2.0 attribution, modifications and data terms.

- Shao et al. [DeepSeekMath](https://arxiv.org/abs/2402.03300), 2024. Group relative policy optimization.
- Qian et al. [ToolRL](https://arxiv.org/abs/2504.13958), 2025. [Fine-grained rewards and source data](https://github.com/qiancheng0/ToolRL).
- Ross et al. [When2Call](https://aclanthology.org/2025.naacl-long.174/), NAACL 2025. [Dataset](https://huggingface.co/datasets/nvidia/When2Call).
- Patil et al. [The Berkeley Function Calling Leaderboard](https://proceedings.mlr.press/v267/patil25a.html), ICML 2025.
- Tzanis and Klontzas. [System 1 Agents](https://arxiv.org/abs/2611.21053), 2026. [Evaluation data](https://huggingface.co/datasets/eltzanis/system1-agents-eval).
- [Glaive function calling v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) · [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [PyTRIO](https://pypi.org/project/pytrio/)
