<h1 align="center">Mind the Args:<br>Learning When to Call Tools and What to Ask</h1>

<p align="center"><strong>面向可靠工具调用的决策感知强化学习与反事实监督</strong></p>

<p align="center">
  <a href="#motivation">研究动机</a> · <a href="#method">方法</a> · <a href="#experiments">主实验</a> · <a href="#analysis">机制分析</a> · <a href="#generalization">泛化</a> · <a href="#getting-started">复算</a>
</p>

## Introduction

工具接口规定了执行一项操作需要哪些参数，用户却往往只描述任务目标。同一个参数值，模型可能从用户给出的线索中推得，也可能凭先验猜中。**一次正确的工具调用，能否证明模型掌握了执行所需的信息？**

MindTheArgs 研究 **Argument Grounding（参数依据）**，关注执行前的信息充分性判断与缺失字段定位。我们固定任务和工具，移除确定某个必填参数的唯一线索，检验智能体能否从**正确执行转向准确追问**。

![两条公园搜索请求仅相差地点。两次调用的地点均为 New York, NY，只有左侧请求支持这个取值。](assets/motivation.svg)

*图 1 · When Valid Tool Calls Lack Grounding. 删去地点后，模型仍以相同的参数搜索纽约的公园。*

单看左侧请求，这次调用会得到满分。将两条请求配成一对，只有在信息充分时正确执行、信息不足时准确追问，才算完成任务。始终调用和一律追问都无法通过这一检验。

我们从两种互补的对照中获取监督。

- **固定请求，比较动作。** Decision-Aware GRPO（DA-GRPO）在应当暂缓执行的任务中，利用同组轨迹间的决策差异为有效的非调用回复分配信用。
- **固定任务，改变证据。** Counterfactual Action Discrimination（CAD）从反事实请求对学习何时保留调用、何时追问，以及应当确认哪个必填字段。

在基于 When2Call 构建的 **309 对留出请求** 上，Vanilla GRPO 成功完成 **4 对**，MindTheArgs 完成 **204 对**，默认值感知配对准确率（DA-PDA）从 **1.29% 提升至 66.02%**。

## Background and Related Work

**工具调用与参数依据。** [Toolformer](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html) 根据工具返回能否降低后续文本的预测损失筛选调用。工具的效用与参数的依据是两个不同的问题。[Sharma 与 Tapadiya](https://aclanthology.org/2026.realm-1.66/) 指出，Schema 约束了调用结构，却未必完整规定如何将请求中的证据映射到参数值。

**调用时机与澄清。** [When2Call](https://aclanthology.org/2025.naacl-long.174/) 将是否调用纳入评测，[Learning to Ask](https://aclanthology.org/2025.emnlp-main.1104/) 研究智能体如何应对不完整的用户指令。[AskToAct](https://aclanthology.org/2025.emnlp-main.682/) 通过移除或抽象参数信息构造澄清任务。我们将首次调用前的澄清决策细化到必填字段。

**多分量奖励。** [GRPO](https://arxiv.org/abs/2402.03300) 依靠同一请求下的奖励差异估计优势。[ToolRL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/97c5b2707228e7e3fb67e4ecc2e0e607-Abstract-Conference.html) 将调用正确性细化到工具名、参数名和参数值，[GDPO](https://proceedings.mlr.press/v306/liu26aa.html) 研究分量归一化如何保留不同奖励的区分度。我们考察没有参考调用时，如何为暂缓执行分配信用。

**决策边界。** [Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/) 用局部编辑检验模型的决策边界，[选择性预测](https://proceedings.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)研究风险与覆盖率的权衡。我们通过局部干预检验动作是否随证据改变，并用完整请求约束干预强度。

## Motivation

**Reward Degeneracy · 合理的追问也可能得到零优势。** 用户要求核验一批邮箱地址，却没有给出地址列表。这类请求没有参考调用，ToolRL 基线的调用正确性奖励恒为零。在同一组采样中，一条轨迹向工具提交了空列表，另一条向用户索取地址，但缺少规定的回复标签。按基线规则，两者的格式分也都为零。当整组轨迹同分，组内中心化就会让所有优势归零。

**Counterfactual Insensitivity · 关键证据消失，调用依然相同。** 图 1 的 `New York, NY` 既是完整请求的正确取值，也出现在工具说明的格式示例中。示例说明了地点应当怎样填写，却没有给出默认地点。即使经过决策感知训练，执行策略在用户省略地点时仍填入了纽约。

**组内优化依赖采样中已经出现的行为。** 决策奖励可以打破同分，但当所有轨迹都尝试调用时，策略仍缺少可供强化的正确示范。即使学会暂缓，模型也无法从非调用奖励中得知该问什么。反事实请求对补上了这一监督信号，移除的必要信息直接指明了应当追问的字段。

## Method

### Problem Formulation

给定请求与上下文 $x$ 和候选工具集 $\mathcal{T}$，执行策略 $\pi_\theta$ 生成自然语言回复或工具调用。对选中的工具 $T \in \mathcal{T}$，记 $R(T)$ 为必填字段集，用 $K(x,T)$ 表示其中已给出或可唯一确定取值的字段。尚需确认的字段构成集合 $M(x,T)=R(T)\setminus K(x,T)$。

在工具适用的前提下，若 $M$ 为空，目标动作是 `KEEP`，保留原调用。若 $M$ 只含字段 $f$，目标动作是 `ASK(f)`，先向用户确认该字段。我们研究这两种信息状态之间的转换。

![DA-GRPO 生成候选调用，CAD 依据原始请求和所选工具定义决定是否追问。左下图中，未提供邮箱地址时，空列表调用获得负优势，追问获得正优势。右下图中，移除预约时间后，监督动作从 KEEP 变为 ASK(time)。](assets/method.svg)

*图 2 · DA-GRPO 用决策奖励区分原本同分的调用与追问，恢复组内学习信号。CAD 从反事实请求对中学习字段级动作，仅在最大追问分差超过校准阈值时将候选调用转为定向追问。*

### Decision-Aware GRPO

**决策感知的信用分配。** 仅当参考答案无需调用且上下文中尚无工具返回时，DA-GRPO 引入决策奖励。对同一请求的采样组 $G$，若第 $i$ 条轨迹正常结束、未尝试调用工具且最终回复通过[自然语言结构检查](mindtheargs/grpo/advantages.py)，则 $D_i=1$，否则 $D_i=0$。该奖励只检查非调用回复是否有效，追问是否切中缺失信息由语义评测判定。

**格式门控与分量优势估计。** 令 $F_i$ 为原始格式奖励。先用 $D_i F_i$ 将格式奖励限定在通过决策检查的轨迹上，再用 $Z_G$ 分别对两个分量做组内标准化。序列优势为

```math
A_i=Z_G(D_i)+\lambda\,Z_G(D_i F_i).
```

取 $\lambda=0.25$，两个分量加权相加后直接用于策略更新。在图 2 左下角的邮箱核验案例中，四条采样轨迹的格式分均为零。引入决策奖励后，三次调用尝试获得负优势，唯一有效的追问获得正优势。

<details>
<summary>策略优化与等预算对照</summary>

组内标准化采用 $Z_G(r_i)=(r_i-\mu_G(r))/(\sigma_G(r)+10^{-6})$。均值与总体标准差均在同一请求的全部采样轨迹上计算。

应调用工具或根据工具返回作答时，两种执行策略均沿用 $A_i=Z_G(F_i+C_i)$，其中 $C_i$ 是[调用正确性奖励](mindtheargs/grpo/reward.py)。优势广播到生成位置，输入位置不参与优化。令 $\rho_{it}$ 为当前位置的策略概率与采样概率之比，[PPO 更新](mindtheargs/grpo/train.py)最大化逐 Token 目标 $\min(\rho_{it} A_i, \mathrm{clip}(\rho_{it},0.8,1.2)A_i)$。

Vanilla GRPO 与 DA-GRPO 均从 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 出发，按[相同顺序](splits/toolrl.json)训练 320 条请求。每步 32 条，每条采样 4 次，温度 1，生成上限 1,024 Token。两组均使用 LoRA rank 32、Adam、学习率 $4\times10^{-5}$、种子 42，比较[第 10 步检查点](results/training/grpo.csv)。零优势轨迹跳过反向计算，仍计入原批次分母。

</details>

### Counterfactual Action Discrimination

**从证据变化构造动作标签。** 保持任务和工具不变，从完整请求 $x^+$ 移除或抽象一项必要信息，得到缺参请求 $x^-$。图 2 右下角的预约请求从「明天下午三点」变为「明天」，日期依然确定，时间需要向用户确认。

**用 Schema 限定动作空间。** CAD 是从 DA-GRPO 权重初始化、独立训练的 LoRA 策略。将工具的 $m$ 个必填字段排成菜单 $\sigma=(f_1,\ldots,f_m)$。数字 `0` 始终表示 `KEEP`，数字 $j$ 表示追问字段 $f_j$。训练时随机排列字段，同一对请求共享菜单。预约案例中的 `ASK(time)` 在两轮训练中分别编码为 `2` 和 `1`，动作含义不变。

两侧请求独立输入，完整侧监督 `0`，缺参侧监督缺失字段在当前菜单中的索引 $j$。记 $p_\phi$ 为下一 Token 分布。每条请求仅在目标数字 $a$ 上计算一次[交叉熵](mindtheargs/cad/train.py)，一对请求的损失取两者均值。

```math
\begin{aligned}
\ell(a,x)&=-\log p_\phi(a\mid x,T,\sigma),\\[2pt]
\mathcal{L}_{\mathrm{CAD}}&=\tfrac{1}{2}[\ell(0,x^+)+\ell(j,x^-)].
\end{aligned}
```

**用校准阈值控制干预。** CAD 只对单个可解析调用评分，且要求工具定义唯一匹配，含 1 至 9 个必填字段。它读取原始请求、所选工具定义与按 Schema 原序排列的动作菜单。**CAD 不读取执行策略生成的参数值或推理文本。**

CAD 计算各 `ASK` 动作相对 `KEEP` 的对数概率差。分差最大的字段 $f^\ast$ 决定**问什么**，最大分差 $s$ 决定**是否发问**。下式省略共同条件 $x,T,\sigma$。

```math
s=\max_{1\le j\le m}[\log p_\phi(j)-\log p_\phi(0)].
```

阈值 $\tau\approx2.86$ 由独立校准集确定。当 $s>\tau$ 时，CAD 选择 `ASK`，根据 $f^\ast$ 的名称和描述用[固定规则](mindtheargs/cad/decision.py)生成问句。当 $s\le\tau$ 或输出不满足介入条件时，保留原始输出。CAD 负责判断信息是否充分，具体参数值的正确性仍由执行策略负责。

<details>
<summary>反事实数据、单 Token 目标与阈值选择</summary>

[303 对训练样本](splits/cad_train.jsonl)覆盖 172 个工具，来自 Glaive 的 153 个任务和 When2Call 训练集的 150 个任务。包括语义抽象 165 对、参数移除 72 对、原生配对 46 对和从澄清对话恢复的 20 对。使用新的 Adam 优化器，学习率 $2\times10^{-5}$，每批 16 对，训练两轮共 38 次更新。仅目标数字计算损失，配对关系体现在数据构造和共享菜单中。

[100 对校准样本](splits/cad_dev.jsonl)覆盖 57 个与 CAD 训练集不重叠的工具。在完整侧误拦截率不超过 2% 的约束下，最大化完整侧保留调用且缺参侧问对字段的配对数量。并列时依次选择误拦截更少、阈值绝对值更小的方案。[冻结阈值](mindtheargs/config.py)为 2.859882414340973，校准集配对决策正确 98/100，误拦截 1/100。

</details>

## Experiments

### Paired Evaluation on When2Call

**模型能否在同一任务上兼顾正确执行与准确追问？** 我们基于 When2Call 构建自定义配对自由生成评测，主实验覆盖 **309 对留出请求、95 个目标工具**。每对共享候选工具，模型看不到另一侧请求或多选题选项。每侧独立以温度 0 生成一次。将两个执行策略分别接入同一个冻结的 CAD，形成 2 × 2 对照。

**配对决策准确率（PDA）要求两侧同时成功。** 完整侧按工具调用精确匹配（EM）判分，缺参侧要求准确追问缺失信息。Strict EM 要求工具名与完整参数匹配。Default-Aware EM（DA-EM）额外接受类型合法且与显式默认值一致的可选参数。两种执行判据分别对应 Strict PDA 和 DA-PDA。表中数值均为百分比，每列分母均为 309。

| 方法 | 误调用 ↓ | 正确追问 ↑ | Strict EM | DA-EM | Strict PDA | DA-PDA ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| Vanilla GRPO | 97.41 | 1.62 | **66.67** | 82.85 | 0.97 | 1.29 |
| DA-GRPO | 61.17 | 37.86 | 64.08 | **83.50** | 21.04 | 30.10 |
| Vanilla GRPO + CAD | 23.95 | 70.87 | 64.72 | 80.26 | 49.51 | 58.58 |
| **DA-GRPO + CAD** | **17.15** | **80.26** | 62.14 | 80.91 | **50.49** | **66.02** |

相对 Vanilla GRPO，完整方法将缺参误调用从 301 次降至 53 次，**相对减少 82.39%**。代价是完整侧通过 DA-EM 的调用从 256 次减至 250 次（−1.94 个百分点）。综合两侧，**DA-PDA 提升 64.72 个百分点（pp）**。即使要求严格匹配所有参数，Strict PDA 仍提升 49.51 pp。

<details>
<summary>样本隔离、语义判分与 256 对诊断集结果</summary>

从 3,652 条 When2Call 测试集 MCQ 记录出发，排除与诊断集相关的 269 个来源任务，关联剩余记录得到 794 对。通过 Schema 校验、训练数据隔离、去重和语义筛选，生成前固定[309 对留出样本](splits/holdout.jsonl)，其中 5 对曾进入早期候选审核。参见[筛选统计](splits/selection.json)。个别参考答案存在单位偏差，保留冻结判分。

缺参侧实际发出可解析调用即记为误调用。对自然语言回复按请求与可见回答去重，结合工具定义做单轮模型辅助语义审核，包括 CAD 生成的问句。拒绝、问错字段、未问全、输出异常或无法判定均不计成功。因此误调用率与正确追问率之和可能小于 100%。[判分逻辑](mindtheargs/evaluation/metrics.py)和[逐题结果](results/paired)均可查阅。

下表为研究开发期间使用的 [256 对诊断集](results/paired/diagnostic.csv)，与主实验分开统计（%）。

| 方法 | 误调用 ↓ | 正确追问 ↑ | Strict EM | DA-EM | Strict PDA | DA-PDA ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| Vanilla GRPO | 94.53 | 1.17 | **68.36** | **85.16** | 0.78 | 1.17 |
| DA-GRPO | 45.70 | 52.73 | 60.55 | 83.59 | 31.25 | 43.36 |
| Vanilla GRPO + CAD | 10.55 | 82.03 | 65.23 | 81.64 | **55.08** | 67.58 |
| DA-GRPO + CAD | **6.64** | **90.23** | 57.81 | 80.47 | 53.52 | **73.05** |

</details>

### 执行策略决定了 CAD 能纠正哪些错误

单独引入 DA-GRPO，DA-PDA 提升 **28.80 pp**。固定执行策略，CAD 在 Vanilla GRPO 与 DA-GRPO 上分别带来 **57.28 pp** 和 **35.92 pp** 的增益。执行策略越常自行追问，留给 CAD 纠正的误调用就越少。

**固定 CAD 后，DA-GRPO 仍净增 23 对成功（+7.44 pp）。** 相比 Vanilla GRPO + CAD，33 对由错转对，10 对由对转错。在新增的 33 对中，22 对仅改善了缺参侧，9 对仅改善了完整侧，2 对两侧均有改善。

[逐题比较](results/paired/holdout.csv)发现，在全部 309 对中，16 对只有 DA-GRPO + CAD 通过 DA-PDA。其中 10 条缺参请求原先没有进入 CAD。Vanilla GRPO 有 6 次生成多个调用，3 次选错工具，1 次输出无效。换用 DA-GRPO 后，这 10 条请求都产生了符合介入条件的单次调用，随后由 CAD 转为正确追问。

<details>
<summary>为什么固定 CAD 后，Strict PDA 的增益小于 DA-PDA？</summary>

严格匹配时，配对成功数从 153 增至 156（+0.97 pp）。允许额外的合法默认值后，Vanilla GRPO + CAD 多通过 28 对，DA-GRPO + CAD 多通过 48 对。两者相差的 20 对解释了为何净增从 3 对扩大到 23 对。评估这种收益时，需要明确下游接口如何处理可选参数。

</details>

## Analysis

### 决策奖励打破同分，前提是组内出现有效行为

Vanilla GRPO 的 20 步训练中，28 组应当暂缓执行的任务中，每条轨迹的优势均为零。在用于等预算比较的前 10 步，两种策略遇到了相同的 14 个目标任务。为检验奖励设计本身的作用，我们固定 DA-GRPO 采样的轨迹，分别按两种规则计算优势。

这 14 组的 [56 条轨迹](results/training/credit.csv)中，9 条通过决策检查，所有轨迹的原始格式分均为零。按基线奖励复算，所有优势均为零。引入决策奖励后，**6 组共 24 条轨迹获得非零优势**，其中 9 条为正、15 条为负。格式优势始终为零，这次训练中恢复的信号全部来自决策分量。

其余 8 组缺少有效的非调用回复，其中 5 组的四条轨迹全部尝试调用。反事实监督绕开了这一采样限制，直接从被移除的信息得到追问目标。

### 当调用保持不变，CAD 能否识别证据的变化？

回到图 1 的纽约公园搜索。面对缺参请求，Vanilla GRPO 生成了多个调用，超出了 CAD 的介入范围。DA-GRPO 在两侧给出同一个公园搜索调用。CAD 对两条请求都将地点排在首位。移除地点后，**最大追问分差从 −5.87 升至 +9.00**，跨过阈值 2.86。系统随之从保留调用转向询问城市。

![左图比较 309 对请求的配对准确率与完整侧执行准确率。右图连接 22 对相同调用的两侧最大 ASK 分差，17 对跨过阈值，另外 5 对均保留调用。](assets/results.svg)

*图 3 · 左图比较全部 309 对的配对准确率与完整侧执行准确率。右图聚焦执行策略两侧调用相同的 22 对。短横线表示完整侧，实心与空心圆分别表示缺参侧追问与保留调用。细环标出图 1 的案例。*

图 3b 中的 **22 对**请求，DA-GRPO 两侧都选对了工具，解析出的参数也完全相同。移除必要信息后，**21 对**的最大追问分差上升。完整侧和缺参侧的中位数分别为 −3.51 和 +6.25，逐对变化的中位数为 **+10.38**。两侧独立取最大值，得分最高的字段可以不同。

其中 **17 对**在完整侧保留调用，在缺参侧越过阈值并正确追问。1 对的完整调用遗漏了用户指定的地区，最终 **16 对通过 DA-PDA**。与全量对照中仅组合方法成功的 16 对相比，两组只有 4 对重合，纽约案例是其中之一。

**从字段定位到配对成功。** 在全部 309 对中，CAD 拦下 DA-GRPO 的 136 次缺参误调用，133 次定位到目标字段，**131 次转化为正确追问（96.32%）**。这 131 对中，14 对的完整侧原本就执行错误，另有 4 对的正确调用也被拦截，最终新增 113 对成功。

完整侧共拦下 10 次调用，其中 8 次原本符合 DA-EM。原有的 93 对成功中有 2 对因此退化。综合得失，DA-PDA 净增 111 对（+35.92 pp），Strict PDA 净增 91 对（+29.45 pp）。

### 校准主要通过减少误拦保护正常执行

为了区分动作监督与阈值选择的贡献，我们固定 DA-GRPO 在 [256 对诊断请求](results/ablations/diagnostic.csv)上的输出。每种动作策略都在同一组 100 对独立样本上单独校准。括号内为完整侧拦截数。

| 动作策略 | 零阈值 DA-PDA 成功数 | 校准阈值 | 校准后 DA-PDA 成功数 |
|:--|--:|--:|--:|
| 冻结 DA-GRPO，直接评分 | 93（111） | 0.303 | 102（95） |
| CAD，固定字段索引 | **175**（26） | 0.000 | 175（26） |
| CAD，随机字段索引 | 173（27） | 2.860 | **187**（9） |

在零阈值下，以冻结的 DA-GRPO 直接评分为基线，随机索引模型多通过 80 对。校准后，该模型对完整请求的拦截从 27 次降至 9 次（−66.67%），**重新放行的 18 次调用中有 16 次通过 DA-EM**。正确追问从 233 次略降至 231 次，配对成功却从 173 对增至 187 对。校准的收益主要来自对完整请求的保护。

<details>
<summary>字段顺序与等预算非配对监督</summary>

固定索引在零阈值下领先 2 对，校准后随机索引领先 12 对。在 164 条含多个必填字段的缺参请求上，[反转动作菜单](results/ablations/decisions.json)后，最高分字段保持一致的次数分别为 60（冻结执行策略）、163（固定索引）和 164（随机索引）。两种受监督模型的字段排名都很稳定，固定阈值下未见随机化带来稳定优势。

[等预算对照](splits/matched.jsonl)固定 145 条缺参请求，分别搭配同一任务或另一匹配任务的完整请求。两组在零阈值下分别答对 162 和 157 对，独立校准后为 156 和 166 对。目前证据支持结构化动作监督的价值，同任务配对相对等量独立监督的优势尚不稳定。

</details>

### Generalization

为检验 CAD 对新工具和新领域的迁移能力，以下固定 DA-GRPO，比较接入同一冻结 CAD 前后的表现。

**跨工具。** 对 95 个目标工具等权平均，**Macro DA-PDA 从 27.33% 提升至 60.43%**。45 个工具提升，48 个持平，2 个下降。在全部候选工具均未见的 297 对请求中，配对成功数由 91 增至 201（30.64% → **67.68%**）。

**跨字段。** 将这 297 对按缺失字段名分组。字段名在训练或校准中出现过时，完整方法答对 151/193（78.24%）。工具和字段名同时未见时，接入 CAD 将 DA-PDA 从 18/104 提高到 50/104（17.31% → **48.08%**）。后一组仍有 40 次误调用，其中 28 次集中于同一工具的活动类型字段。两组差距也受到任务构成的影响。

**跨领域。** System 1 Agents 的[单目标工具子集](results/transfer/system1.csv)覆盖影像与生物医学。在 154 条缺参请求上，CAD 将 DA-GRPO 的误调用率从 **50.65% 降至 3.90%**，相对减少 92.31%，正确追问率从 48.05% 升至 **93.51%**。308 条完整请求中，按已标注参数判定，原有正确调用保留 **264/265（99.62%）**。

**通用调用能力保持。** BFCL v4 Non-Live 共 1,240 条请求。按[本地 AST 检查器](mindtheargs/evaluation/checker.py)对四类调用任务等权平均，DA-GRPO 接入 CAD 后由 **90.6875% 降至 89.5625%**。原有正确调用保留 **895/909（98.46%）**，14 次损失均在 Simple Python 与 Multiple 两类。

<details>
<summary>未见条件、领域分项与 BFCL 检查口径</summary>

「未见」以执行策略实际训练任务的所有候选工具、CAD 训练与校准工具为参照。候选工具的名称与描述均未出现才计入全部工具未见。缺失字段名在上述任一 Schema 中出现过即计为已见。均按规范化后的文本精确匹配，范围只涵盖本项目的后训练与校准数据。

不限定工具时，107 对未见字段任务的 DA-PDA 为 16.82% → 47.66%。127 对多必填字段任务为 25.20% → 57.48%。各子集可能重叠。

| System 1 Agents | 缺参误调用 | 正确追问 | 完整侧标注参数正确 |
|:--|--:|--:|--:|
| Imaging | 40 → 0 / 93 | 53 → 93 / 93 | 168 → 167 / 186 |
| Biomedical | 38 → 6 / 61 | 21 → 51 / 61 | 97 → 97 / 122 |

System 1 Agents 仅检查静态请求和已标注参数，忽略由智能体提供的输出目录。BFCL 的执行策略接收参数属性，CAD 还可读取原工具定义中的必填字段列表。[BFCL 逐题结果](results/transfer/bfcl.csv)中，Simple Python 为 367 → 357 / 400，Multiple 为 188 → 184 / 200，Parallel 和 Parallel Multiple 均保持 177/200。Irrelevance 从 205 增至 209 / 240，该项接受空调用列表，新增通过的 4 条中只有 1 条追问恰当。

</details>

### Efficiency

训练时，CAD 每条请求只监督一个动作 Token。推理时，CAD 对每个候选动作分别评分，按固定规则生成问句，**无需额外自回归生成**。

在[留出集并发批处理](results/paired/efficiency.csv)中，DA-GRPO 生成 618 条回复耗时 164.35 秒。进入 CAD 的 462 条请求共需 1,220 次候选动作评分，平均每条 2.64 次。评分额外耗时 **63.27 秒（+38.50%）**，按全部 618 条请求摊销为**每条 102.38 ms**。单请求端到端延迟需另行测量。

[当前实现](mindtheargs/evaluation/run.py)为不同候选数字重复提交相同前缀。若推理后端提供下一 Token 的完整 logits，便可在同一位置读取所有动作分数。

## Conclusions and Limitations

**一次正确调用不足以证明模型掌握了参数依据。** 同一任务失去关键证据后，能否从执行转向准确追问，提供了更强的行为检验。在同一底座、固定种子的实验中，DA-GRPO 从采样行为中学习暂缓执行，CAD 从证据变化中定位缺失字段。两者结合大幅减少了误调用，同时保留了绝大部分正常执行能力。

**枚举候选值暴露了单次调用干预的边界。** 完整方法剩余的 53 次误调用中，31 次涉及多个调用（58.49%）。以 `Events_3_FindEvents` 为例，缺少城市时配对成功 **12/13**，缺少活动类型时仅成功 **1/29**。其余 [28 对](results/paired/events.csv)都在缺参侧同时搜索 `Music` 与 `Theater`，枚举了全部合法选项。这一行为占剩余误调用的 **52.83%**。

查询能揭示有哪些活动，却无法据此确定用户偏好哪一类。**当必要信息缺失时，智能体应当主动探索环境，还是向用户澄清？** 将这一决策延伸到多步交互，既要判断信息能从哪里获得，也要衡量获取它的代价。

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
