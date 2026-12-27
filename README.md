<h1 align="center">Mind the Args:<br>Learning When to Call Tools and What to Ask</h1>

<p align="center"><strong>面向可靠工具调用的决策感知强化学习与反事实监督</strong></p>

<p align="center">
  <a href="#motivation">研究动机</a> · <a href="#method">方法</a> · <a href="#experiments">主实验</a> · <a href="#analysis">机制分析</a> · <a href="#generalization">泛化</a> · <a href="#getting-started">复算</a>
</p>

## Introduction

语言模型调用外部工具时，需要将自然语言中的意图转化为可执行的操作。用户往往只描述目标，工具接口却要求一组取值明确的参数。一旦模型自行补全了用户省略的地点或账户，它的猜测就可能决定搜索范围或付款来源。

**智能体能否区分「执行需要什么」与「当前已知什么」？** 工具选择（Tool Selection）决定调用哪个接口，参数生成（Argument Generation）决定传入什么值。我们关注的第三个问题是 **Argument Grounding（参数依据）**，即当前请求与上下文能否支持这些取值。

![两条公园搜索请求仅相差地点。两次调用的地点均为 New York, NY，只有左侧请求支持这个取值。](assets/motivation.svg)

*图 1 · When Valid Tool Calls Lack Grounding. 删去地点后，调用依然合法，搜索纽约的依据却消失了。*

MindTheArgs 通过两种互补的对照学习这条决策边界。

- **固定请求，比较动作。** Decision-Aware GRPO（DA-GRPO）在同组采样中显式奖励合理的非调用行为，让执行策略学习何时应当暂缓调用。
- **固定任务，改变证据。** Counterfactual Action Discrimination（CAD）从成对请求中学习识别信息缺口，在执行条件不满足时追问具体字段。

在 When2Call 的 **309 对留出请求** 上，模型需要在信息完整时正确调用，删去一项必要信息后准确追问。按默认值感知配对准确率（DA-PDA）计，Vanilla GRPO 答对 **4 对（1.29%）**，MindTheArgs 答对 **204 对（66.02%）**。

## Background and Related Work

**工具使用与参数依据。** [Toolformer](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html) 根据工具返回能否降低后续文本的预测损失来筛选调用。确定工具有用之后，模型还需将用户意图映射到具体的字段。[Sharma 与 Tapadiya](https://aclanthology.org/2026.realm-1.66/) 指出，仅凭接口的结构约束，未必能确定这种映射。

**调用决策与澄清。** [When2Call](https://aclanthology.org/2025.naacl-long.174/) 将调用时机纳入工具评测，[Learning to Ask](https://aclanthology.org/2025.emnlp-main.1104/) 研究如何识别含糊指令并主动澄清。我们借鉴 [AskToAct](https://aclanthology.org/2025.emnlp-main.682/) 的参数移除和语义抽象方法，将澄清监督集中在首次调用前的动作选择与字段定位上。

**奖励设计与信用分配。** [DeepSeekMath](https://arxiv.org/abs/2402.03300) 提出的 GRPO 利用同组采样估计相对优势。[ToolRL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/97c5b2707228e7e3fb67e4ecc2e0e607-Abstract-Conference.html) 将调用质量细化到工具名、参数名和参数值。[GDPO](https://proceedings.mlr.press/v306/liu26aa.html) 研究如何通过分量归一化保留多种奖励的区分度。我们关注没有参考调用时，如何让策略从暂缓执行的行为中学习。

**反事实对照与选择性预测。** [Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/) 通过局部编辑检验决策边界。[Geifman 与 El-Yaniv](https://proceedings.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) 研究选择性预测中的风险与覆盖率权衡。我们用成对请求检验动作能否随证据改变，并在校准时约束对正常调用的干预。

## Motivation

**Reward Degeneracy · 不同动作得到相同奖励。** 用户要求核验一批邮箱地址，却没有给出地址列表。模型可以提交一个空列表，也可以先向用户索取地址。我们复现的 ToolRL 基线在没有参考调用时只提供格式奖励。合理的追问一旦缺少规定的回复标签，就可能和错误调用同得零分。整组同分时，组内中心化会消去所有优势。

**Counterfactual Insensitivity · 证据改变，调用不变。** 图 1 中的 `New York, NY` 也出现在工具说明的格式示例里，地点字段没有默认值。仅评测完整请求，模型的调用完全正确。移除地点后再评测，才能观察到模型在失去依据时仍然给出同一个值。

**当整组都在猜测时，即使有决策奖励，也没有可供强化的正确行为。** 反事实监督直接给出同一任务在两种信息状态下应采取的动作，无需等待执行策略恰好采样到正确追问。

## Method

### Problem Formulation

给定请求与上下文 $x$ 以及候选工具集 $\mathcal{T}$，执行策略 $\pi_\theta$ 生成自然语言回复或工具调用。对选中的工具 $T \in \mathcal{T}$，记 $R(T)$ 为必填字段集，用 $K(x,T)$ 表示其中取值已给出或可唯一确定的字段。尚需确认的字段构成集合 $M(x,T)=R(T)\setminus K(x,T)$。

对适用的工具，若 $M$ 为空，目标动作是 `KEEP`。若 $M$ 只包含字段 $f$，目标动作则是 `ASK(f)`。我们研究这两种状态之间的转换，保留调用时仍由执行策略负责参数取值。

![左上，同一邮件核验请求下调用和追问获得相反符号的优势。右上，预约时间的有无决定监督目标是保留还是询问时间。下方，CAD 只看原始请求与所选工具定义。](assets/method.svg)

*图 2 · 邮件核验中，同一组的调用与追问获得符号相反的优势。预约任务中，移除时间让目标从保留调用变为询问时间。推理时，执行策略选择工具，CAD 判断信息是否充分。*

### Decision-Aware GRPO

**调用前的信用分配。** 当参考答案无需调用且上下文中尚无工具返回时，DA-GRPO 显式奖励暂缓执行。对同组第 $i$ 条轨迹，若生成正常结束、未尝试调用工具且最终回复通过[自然语言结构检查](mindtheargs/grpo/advantages.py)，则决策奖励 $D_i=1$，否则为零。该信号只区分行为，追问的语义准确性另行评测。

**决策门控与分量优势。** 令 $F_i$ 为原始格式奖励，用 $Z_G$ 表示组内标准化。只有通过决策检查的轨迹才能获得格式分。我们分别标准化决策奖励与门控后的格式奖励，再组合为序列优势。

```math
A_i=Z_G(D_i)+0.25\,Z_G(D_i F_i).
```

即使所有回复的格式得分都为零，只要同组出现不同的决策得分，暂缓执行就能获得正优势。两个分量相加后直接用于策略更新。

<details>
<summary>策略优化与等预算对照</summary>

组内标准化使用同一请求下所有轨迹的均值与总体标准差。

```math
Z_G(r_i)=\frac{r_i-\mu_G(r)}{\sigma_G(r)+10^{-6}}.
```

应调用工具或根据工具返回作答时，两种执行策略均沿用 $A_i=Z_G(F_i+C_i)$，其中 $C_i$ 是[调用正确性奖励](mindtheargs/grpo/reward.py)。优势广播到生成位置，输入位置不参与优化。令 $\rho_{it}$ 为当前位置的策略概率与采样概率之比，[PPO 更新](mindtheargs/grpo/train.py)最大化逐 Token 目标 $\min(\rho_{it} A_i, \mathrm{clip}(\rho_{it},0.8,1.2)A_i)$。

Vanilla GRPO 与 DA-GRPO 均从 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 出发，按[相同顺序](splits/toolrl.json)训练 320 条请求。每步 32 条，每条采样 4 次，温度 1，生成上限 1,024 Token。两组均使用 LoRA rank 32、Adam、学习率 $4\times10^{-5}$、种子 42，比较[第 10 步检查点](results/training/grpo.csv)。零优势轨迹跳过反向计算，仍计入原批次分母。

</details>

### Counterfactual Action Discrimination

**反事实动作监督。** 保持任务目标和工具定义不变，从完整请求 $x^+$ 中移除或抽象一项必要信息得到 $x^-$。例如，预约从「明天下午三点」变为「明天」，日期仍然确定，只有时间需要追问。

CAD 是从 DA-GRPO 权重初始化、独立训练的 LoRA 策略。对工具的 $m$ 个必填字段，数字 `0` 表示 `KEEP`，数字 $j$ 表示追问菜单中的第 $j$ 个字段。训练时随机排列字段，同一对请求共享动作菜单。若缺失字段位于 $j$，则两侧各监督一个动作 Token，对下一 Token 的预测分布 $p_\phi$ 等权计算[交叉熵](mindtheargs/cad/train.py)。

```math
\begin{aligned}
\mathcal{L}_{\mathrm{CAD}} ={}& -\tfrac{1}{2}\log p_\phi(0\mid x^+,T)\\
& -\tfrac{1}{2}\log p_\phi(j\mid x^-,T).
\end{aligned}
```

**基于分差的选择性干预。** 执行策略生成单个可解析调用、工具定义可唯一匹配且有 1 至 9 个必填字段时，CAD 才参与决策。它只读取原始请求和所选工具的名称、描述、Schema 及据此构造的动作菜单。**CAD 看不到执行策略填入的参数值或推理文本。** 推理时按原字段顺序计算各追问动作与保留调用的对数概率差，取其中最大值作为干预分数。

```math
s(x,T)=\max_{1\le j\le m}\log\frac{p_\phi(j\mid x,T)}{p_\phi(0\mid x,T)}.
```

仅当 $s(x,T)>\tau$ 时，CAD 才根据最高分字段的名称与描述，用[固定规则](mindtheargs/cad/decision.py)生成定向追问。其余情况原样保留执行策略的输出。主实验使用独立校准集选定的冻结阈值 $\tau\approx2.86$。

<details>
<summary>反事实数据、单 Token 目标与阈值选择</summary>

[303 对训练样本](splits/cad_train.jsonl)覆盖 172 个工具，来自 Glaive 的 153 个任务和 When2Call 训练集的 150 个任务。包括语义抽象 165 对、参数移除 72 对、原生配对 46 对和从澄清对话恢复的 20 对。使用新的 Adam 优化器，学习率 $2\times10^{-5}$，每批 16 对，训练两轮共 38 次更新。仅目标数字计算损失，配对关系体现在数据构造和共享菜单中。

[100 对校准样本](splits/cad_dev.jsonl)覆盖 57 个与 CAD 训练集不重叠的工具。在完整侧误拦截率不超过 2% 的约束下，最大化完整侧保留调用且缺参侧问对字段的配对数量。并列时依次选择误拦截更少、阈值绝对值更小的方案。[冻结阈值](mindtheargs/config.py)为 2.859882414340973，校准集配对决策正确 98/100，误拦截 1/100。

</details>

## Experiments

### Paired Evaluation on When2Call

主实验覆盖 **309 对请求、95 个目标工具**。每对请求来自同一任务，使用相同的候选工具。模型看不到另一侧请求或多选题选项，每侧独立以温度 0 自由生成一次。两种执行策略各自接入同一个冻结的 CAD，形成 2 × 2 对照。

**配对决策准确率（PDA）要求两侧同时成功。** 完整侧按工具调用精确匹配（EM）判分，缺参侧要求准确追问缺失信息。Strict EM 要求工具名和完整参数匹配。Default-Aware EM（DA-EM）额外接受类型合法、取值与显式默认值一致的可选参数。两种执行判据分别对应 Strict PDA 和 DA-PDA。下表每项的分母均为 309，数值为百分比。

| 方法 | 误调用 ↓ | 正确追问 ↑ | Strict EM | DA-EM | Strict PDA | DA-PDA ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| Vanilla GRPO | 97.41 | 1.62 | **66.67** | 82.85 | 0.97 | 1.29 |
| DA-GRPO | 61.17 | 37.86 | 64.08 | **83.50** | 21.04 | 30.10 |
| Vanilla GRPO + CAD | 23.95 | 70.87 | 64.72 | 80.26 | 49.51 | 58.58 |
| **DA-GRPO + CAD** | **17.15** | **80.26** | 62.14 | 80.91 | **50.49** | **66.02** |

相对 Vanilla GRPO，完整方法将缺参误调用从 301 次降至 53 次，**相对减少 82.39%**。完整侧通过 DA-EM 的调用从 256 次减至 250 次（−1.94 个百分点）。综合两侧，**DA-PDA 提升 64.72 个百分点（pp）**，采用严格参数匹配时，Strict PDA 仍提升 49.51 pp。

<details>
<summary>样本隔离、语义判分与 256 对诊断集结果</summary>

本项目使用自定义配对自由生成评测。由 3,652 条 When2Call 测试集 MCQ 记录出发，排除与诊断集相关的 269 个来源任务，关联剩余记录得到 794 对。通过 Schema 校验、训练数据隔离、去重和语义筛选，生成前固定[309 对留出样本](splits/holdout.jsonl)，其中 5 对曾进入早期候选审核。参见[筛选统计](splits/selection.json)。个别参考答案存在单位偏差，保留冻结判分。

每个请求对分别计一次完整侧执行、一次缺参侧行为和一次联合结果。缺参侧实际发出可解析调用即记为误调用。对自然语言回复按请求与可见回答去重，结合工具定义做单轮模型辅助语义审核，包括 CAD 生成的问句。拒绝、问错字段、未问全、输出异常或无法判定均不计成功。因此误调用率与正确追问率之和可能小于 100%。[判分逻辑](mindtheargs/evaluation/metrics.py)和[逐题结果](results/paired)均可查阅。

下表为研究开发期间使用的 [256 对诊断集](results/paired/diagnostic.csv)，与主实验分开统计（%）。

| 方法 | 误调用 ↓ | 正确追问 ↑ | Strict EM | DA-EM | Strict PDA | DA-PDA ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| Vanilla GRPO | 94.53 | 1.17 | **68.36** | **85.16** | 0.78 | 1.17 |
| DA-GRPO | 45.70 | 52.73 | 60.55 | 83.59 | 31.25 | 43.36 |
| Vanilla GRPO + CAD | 10.55 | 82.03 | 65.23 | 81.64 | **55.08** | 67.58 |
| DA-GRPO + CAD | **6.64** | **90.23** | 57.81 | 80.47 | 53.52 | **73.05** |

</details>

### 固定判别器后，执行策略仍有贡献

单独改变执行策略，DA-GRPO 的 DA-PDA 提升 **28.80 pp**。固定执行策略，CAD 在 Vanilla GRPO 和 DA-GRPO 上分别带来 **57.28 pp** 和 **35.92 pp** 的增益。随着执行策略学会主动追问，留给 CAD 纠正的误调用也随之减少。

接入同一 CAD 后，将执行策略换为 DA-GRPO，**33 对由错转对，10 对由对转错，净增 23 对（+7.44 pp）**。

执行策略还决定了判别器有多少纠错机会。[逐题比较](results/paired/holdout.csv)发现，16 对任务只有完整方法成功。其中 10 对的缺参请求在 Vanilla GRPO 下没有进入 CAD。换用 DA-GRPO 后，模型对它们都生成了符合介入条件的单次调用，CAD 随之将这 10 次调用全部纠正为定向追问。

<details>
<summary>为什么固定 CAD 后，Strict PDA 的增益小于 DA-PDA？</summary>

严格匹配时，配对成功数从 153 增至 156（+0.97 pp）。允许额外的合法默认值后，Vanilla GRPO + CAD 多通过 28 对，DA-GRPO + CAD 多通过 48 对。两者相差的 20 对解释了为何净增从 3 对扩大到 23 对。评估这种收益时，需要明确下游接口如何处理可选参数。

</details>

## Analysis

### 决策奖励恢复了组内学习信号

Vanilla GRPO 的 20 步训练中，28 组应当暂缓执行的任务全部出现零优势。只看主实验对照的前 10 步，两种策略都遇到了相同的 14 个目标组。

在 DA-GRPO 的 1,280 条轨迹中，这 14 组共 56 条。9 条通过决策检查，全部 56 条的原始格式奖励均为零。对[同一批轨迹](results/training/credit.csv)按原奖励复算，所有优势均为零。引入决策奖励后，**6 组的 24 条轨迹获得非零优势**，其中 9 条为正、15 条为负。其余 8 组没有一条通过决策检查。

这 14 组中，**实际区分轨迹的信号全部来自决策分量**。格式优势始终为零，本次实验无法单独估计格式门控的收益。

### 当两次调用完全相同，CAD 仍能区分信息状态

![图左为 309 对留出请求的 DA-PDA 与 DA-EM。图右连接 22 对相同调用的完整侧和缺参侧最大追问分差，其中 17 对跨过阈值，5 对两侧均保留调用。](assets/results.svg)

*图 3 · 左图比较整体执行与配对表现。右图每条线连接同一任务的两次独立评分，短横线表示完整请求，圆点表示缺参请求，按缺参侧得分降序排列。*

在 **22 对**请求中，DA-GRPO 两次都选对了工具，解析出的参数也完全相同。删除必要信息后，**21 对**的最大追问分差 $s$ 上升。完整侧和缺参侧的中位数分别为 −3.51 和 +6.25，逐对分差变化 $s(x^-,T)-s(x^+,T)$ 的中位数为 **+10.38**。两侧分别对全部必填字段取最大值，得分最高的字段可以不同。

其中 17 对在完整侧保留调用，在缺参侧越过阈值并正确追问。另 5 对在两侧均保留调用。切换动作的 17 对中，有 1 对的完整侧参数未通过 DA-EM，最终 16 对通过 DA-PDA。

**从字段定位到整对成功。** 在全部 309 对中，CAD 拦下 DA-GRPO 的 136 次缺参误调用，133 次命中目标字段，**131 次转化为正确追问（96.32%）**。这 131 对中，14 对的完整侧原本就执行错误，另有 4 对的正确调用也被拦截，最终新增 113 对成功。

完整侧共拦下 10 次调用，其中 8 次原本符合 DA-EM。原有的 93 对成功中有 2 对因此退化。综合得失，DA-PDA 净增 111 对（+35.92 pp），Strict PDA 净增 91 对（+29.45 pp）。

### 校准主要保护了完整请求

固定 DA-GRPO 的输出，在 [256 对诊断集](results/ablations/diagnostic.csv)上比较动作策略。每行独立使用同一组 100 对校准样本选阈值。括号内为完整请求拦截数。

| 动作策略 | 零阈值 DA-PDA 成功数 | 校准阈值 | 校准后 DA-PDA 成功数 |
|:--|--:|--:|--:|
| 冻结 DA-GRPO，直接评分 | 93（111） | 0.303 | 102（95） |
| CAD，固定字段索引 | **175**（26） | 0.000 | 175（26） |
| CAD，随机字段索引 | 173（27） | 2.860 | **187**（9） |

在零阈值下，随机索引模型经过单 Token 监督后净增 80 对成功。校准又使完整请求拦截数从 27 降至 9（−66.67%），**放行的 18 次调用中有 16 次通过 DA-EM**，正确追问只从 233 次降至 231 次。两侧合并，15 对由错转对，1 对由对转错，净增 14 对。单看追问率会遗漏这一收益。

<details>
<summary>字段顺序与等预算非配对监督</summary>

固定索引在零阈值下领先 2 对，校准后随机索引领先 12 对。在 164 条含多个必填字段的缺参请求上，[反转动作菜单](results/ablations/decisions.json)后，最高分字段保持一致的次数分别为 60（冻结执行策略）、163（固定索引）和 164（随机索引）。两种受监督模型的字段排名都很稳定，索引随机化的独立收益取决于决策阈值。

[等预算对照](splits/matched.jsonl)固定 145 条缺参请求，分别搭配同一任务或另一匹配任务的完整请求。两组在零阈值下分别答对 162 和 157 对，独立校准后为 156 和 166 对。目前证据支持结构化动作监督的价值，同任务配对相对等量独立监督的优势尚不稳定。

</details>

### Generalization

**跨工具。** 对 95 个目标工具等权平均，接入 CAD 后 DA-GRPO 的 **Macro DA-PDA 从 27.33% 提升至 60.43%**。45 个工具提升，48 个持平，2 个下降。在全部候选工具均未见的 297 对请求中，配对成功数由 91 增至 201（30.64% → **67.68%**）。

**跨字段。** 将这 297 对按缺失字段名分组。字段名在训练或校准中出现过时，完整方法答对 151/193（78.24%）。工具和字段名同时未见时，接入 CAD 将 DA-PDA 从 18/104 提高到 50/104（17.31% → **48.08%**）。后一组仍有 40 次误调用，其中 28 次集中于同一工具的活动类型字段。两组差距也受到任务构成的影响。

**跨领域。** System 1 Agents 的[单目标工具子集](results/transfer/system1.csv)覆盖影像与生物医学。在 154 条缺参请求上，CAD 将 DA-GRPO 的误调用率从 **50.65% 降至 3.90%**，相对减少 92.31%，正确追问率从 48.05% 升至 **93.51%**。308 条完整请求中，按已标注参数判定，原有正确调用保留 **264/265（99.62%）**。

**通用调用能力。** BFCL v4 Non-Live 共 1,240 条请求。按[本地 AST 检查器](mindtheargs/evaluation/checker.py)对四类调用任务等权平均，DA-GRPO 接入 CAD 后由 **90.6875% 降至 89.5625%**。原有正确调用保留 **895/909（98.46%）**，14 次损失均在 Simple Python 与 Multiple 两类。

<details>
<summary>未见条件、领域分项与 BFCL 检查口径</summary>

「未见」以执行策略实际训练任务的所有候选工具、CAD 训练与校准工具为参照。候选工具的名称与描述均未出现才计入全部工具未见。缺失字段名在上述任一 Schema 中出现过即计为已见。均按规范化后的文本精确匹配，范围只涵盖本项目的后训练与校准数据。

不限定工具时，107 对未见字段任务的 DA-PDA 为 16.82% → 47.66%。127 对多必填字段任务为 25.20% → 57.48%。各子集可能重叠，以下比较均为 DA-GRPO → DA-GRPO + CAD。

| System 1 Agents | 缺参误调用 | 正确追问 | 完整侧标注参数正确 |
|:--|--:|--:|--:|
| Imaging | 40 → 0 / 93 | 53 → 93 / 93 | 168 → 167 / 186 |
| Biomedical | 38 → 6 / 61 | 21 → 51 / 61 | 97 → 97 / 122 |

System 1 Agents 仅检查静态请求和已标注参数，忽略由智能体提供的输出目录。BFCL 的执行策略接收参数属性，CAD 还可读取原工具定义中的必填字段列表。[BFCL 逐题结果](results/transfer/bfcl.csv)中，Simple Python 为 367 → 357 / 400，Multiple 为 188 → 184 / 200，Parallel 和 Parallel Multiple 均保持 177/200。Irrelevance 从 205 增至 209 / 240，该项接受空调用列表，新增通过的 4 条中只有 1 条追问恰当。

</details>

### Efficiency

CAD 在每个请求上仅监督一个动作 Token。推理时直接比较候选数字的对数概率，无需生成额外推理文本。实际开销来自对各候选动作分别评分。

在[留出集并发批处理](results/paired/efficiency.csv)中，DA-GRPO 生成 618 条回复耗时 164.35 秒。462 条进入 CAD，合计 1,220 次评分，平均每条路由请求 2.64 次。额外耗时 **63.27 秒（+38.50%）**，按全部请求摊销 **102.38 ms/条**。这一批量测量无法直接推算单请求延迟。

[当前实现](mindtheargs/evaluation/run.py)为不同候选数字重复提交相同前缀。若后端开放下一 Token 的完整 logits，可从同一位置读取所有动作分数。

## Conclusions and Limitations

一条调用可以完全符合接口规范，却缺少执行依据。DA-GRPO 从同一请求下的动作差异中学习暂缓执行，CAD 从信息变化中学习追问哪个字段。在同一底座、固定种子的实验中，两者结合减少了缺参误调用，同时保留了绝大部分正确调用。

**单次调用的干预边界。** CAD 判断一个字段能否由现有证据确定，无法检查执行策略实际填入的值。固定 CAD，将执行策略从 Vanilla GRPO 换成 DA-GRPO 后，缺参时发出多个调用的请求由 45 条减至 31 条，单次调用选错工具的由 13 条减至 6 条。两组各有 16 条选对工具却仍被错误放行。多调用占完整方法剩余误调用的 **31/53（58.49%）**。

在同一个活动搜索工具 `Events_3_FindEvents` 上，缺少城市时 DA-PDA 为 **12/13**，缺少活动类型时却只有 **1/29**。后者的 [28 次失败](results/paired/events.csv)都同时搜索了 `Music` 与 `Theater`，枚举了该字段的全部合法选项。这类输出绕过了只处理单次调用的 CAD。

查询可以发现有哪些活动，却无法由此得知用户想看哪一类。**当必要信息缺失时，哪些事实值得花费一次调用主动获取，哪些偏好必须向用户确认？** 这一区别把调用前的澄清决策延伸到多步交互中的信息获取与成本权衡。

## Getting Started

使用 Python 3.13 和标准库即可离线复算结果。完整依赖通过 `uv sync --locked` 安装。源码入口包括[数据构建](mindtheargs/data/prepare.py)、[策略训练](mindtheargs/grpo/train.py)、[CAD 训练](mindtheargs/cad/train.py)、[评测](mindtheargs/evaluation/run.py)和[绘图](scripts/figures.py)。

```bash
git clone https://github.com/CY-999/MindTheArgs.git
cd MindTheArgs
python3 -m mindtheargs report
```

## Acknowledgements

感谢 [Datawhale agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab/tree/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/toolrl) 提供训练与评测实现，以及 [ToolRL](https://github.com/qiancheng0/ToolRL) 团队公开奖励设计与训练数据。MindTheArgs 在此基础上实现 DA-GRPO 与 CAD，反事实训练对来自 [When2Call](https://huggingface.co/datasets/nvidia/When2Call) 与 [Glaive](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2)。

感谢 [System 1 Agents](https://huggingface.co/datasets/eltzanis/system1-agents-eval) 提供跨领域请求，感谢 [Gorilla / BFCL](https://proceedings.mlr.press/v267/patil25a.html) 团队公开工具调用基准及检查器。代码采用 [Apache-2.0](LICENSE) 许可。上游修改、数据版本与字体授权见 [NOTICE](NOTICE)。
