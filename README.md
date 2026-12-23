<h1 align="center">Mind the Args: <br>Learning When to Call Tools and What to Ask</h1>

<p align="center"><strong>面向可靠工具调用的决策感知强化学习与反事实参数澄清</strong></p>

<p align="center">
  <a href="#method">方法</a> · <a href="#main-results">主实验</a> · <a href="#ablation-studies">消融</a> · <a href="#generalization">泛化</a> · <a href="#getting-started">复现</a> · <a href="#related-work">相关工作</a>
</p>

**从「帮我找纽约免费开放、适合孩子的公园」中删去「纽约」，智能体的下一步应该怎样改变？**

模型两次都选对了公园搜索工具，地点都填了 `New York, NY`。这个值也出现在工具文档的格式示例中。两次调用都能通过类型检查，只有第一条请求提供了搜索纽约的依据。

![同一公园搜索请求删去地点后，执行策略仍填入纽约。CAD 的地点分差由 −5.87 变为 +9.00，跨过 2.86 的干预阈值。](assets/motivation.svg)

*图 1 · Same Call, Different Evidence. 删去地点后，执行策略仍给出相同调用，CAD 则转而询问城市。*

**结构合法的调用也可能缺乏依据。** 工具接口规定哪些值可以填入，用户请求与上下文决定哪些值有理由填入。我们关心的是 **Argument Grounding（参数依据）**。一旦智能体发出调用，对缺失信息的猜测就会成为外部系统实际执行的条件。

**MindTheArgs** 研究两个相互关联的决策。**Decision-Aware GRPO（DA-GRPO）** 让执行策略在强化学习中学会何时暂缓调用。**Counterfactual Action Discrimination（CAD）** 通过成对请求学习辨别还缺哪项信息，在必要时将调用改为定向追问。

在 When2Call 的 **309 对留出请求** 上，我们要求模型在信息完整时正确调用，在删去一项必要信息后准确追问。满足这两个条件的请求对从 Vanilla GRPO 的 **4 对增至 204 对**，默认值感知配对准确率从 **1.29% 提升至 66.02%**。

## Motivation

**为什么调用与暂缓执行会得到相同的奖励？** 在 ToolRL 的[基线奖励](mindtheargs/grpo/reward.py)中，没有参考调用的任务只能得到格式奖励。一条未使用指定标签的合理追问，可能与一次错误调用同得零分。当同一请求的所有采样得分相同，GRPO 的组内中心化就会消去整组的学习信号。

在 20 步基线训练中，[28 组调用前应暂缓执行的任务](results/training/groups.csv)全部出现零优势。112 条轨迹中，81 条发出了可解析的错误调用。这个现象促使我们把「是否应该调用」直接纳入组内信用分配。

**移除一项必要信息，模型的动作会随之改变吗？** 我们固定工具与任务目标，只改变用户是否提供某个必填参数。DA-GRPO 在留出集的 22 对请求上仍给出了[相同的非空调用](results/paired/holdout.csv)。加入 CAD 后，其中 17 对在完整侧保留调用、在缺参侧问对了字段，16 对同时通过执行与澄清检查。这个差异说明，问对字段和执行正确需要分别验证。

## Method

![上部展示一组真实轨迹及分量优势，中部展示预约时间的反事实训练对，底部展示冻结的执行策略与 CAD 在推理时如何协作。](assets/method.svg)

*图 2 · MindTheArgs. 执行策略比较同一请求的多条轨迹，CAD 学习区分同一任务的两种信息状态。*

### DA-GRPO · Abstention-Aware Credit Assignment

训练时，根据参考动作和历史观测区分工具调用、调用前暂缓执行和工具返回后作答。仅当参考答案无需调用且历史中尚无工具返回时，DA-GRPO 改变优势估计。

**决策条件下的格式门控。** 对同一请求的第 $i$ 条轨迹，令 $F_i$ 为原始格式奖励。若模型正常结束生成、没有尝试调用工具，并给出通过[结构检查](mindtheargs/grpo/advantages.py)的自然语言回答，则 $D_i=1$，否则为零。格式分量取 $D_i F_i$。决策奖励区分模型是否暂缓执行，追问的语义准确性单独评测。

**分量优势估计。** 用 $Z_G$ 表示组内标准化，分别计算决策优势与门控后的格式优势。两项相加后直接用于策略更新。

```math
Z_G(r_i)=\frac{r_i-\mu_G(r)}{\sigma_G(r)+10^{-6}},\qquad
A_i=Z_G(D_i)+0.25\,Z_G(D_i F_i).
```

**实际起作用的信号来自哪里？** 在与基线匹配的 10 步训练中，DA-GRPO 生成 1,280 条轨迹，其中 14 组、56 条属于上述任务。9 条通过决策检查，全部 56 条的原始格式奖励均为零。对[同一批轨迹](results/training/credit.csv)按原始奖励复算，14 组优势全为零。加入决策奖励后，**6 组的 24 条轨迹获得非零优势**，其中 9 条为正、15 条为负。本次训练中，格式分量对这些轨迹的优势贡献为零。

<details>
<summary>策略更新与训练设置</summary>

$G$ 包含同一请求的 4 条采样，$\sigma_G$ 使用总体标准差。其余两类任务沿用 $A_i=Z_G(F_i+C_i)$，其中 $C_i$ 为原始调用正确性奖励。将序列优势广播到生成位置，屏蔽输入。以 $\rho_{it}$ 表示新策略与采样策略在位置 $t$ 上的概率比，[PPO 更新](mindtheargs/grpo/train.py)最大化逐 Token 目标

```math
\min\left(\rho_{it} A_i,\ \mathrm{clip}(\rho_{it},0.8,1.2)A_i\right).
```

两种执行策略均以 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 为底座，使用 rank 32 的 LoRA、Adam、学习率 $4\times10^{-5}$、种子 42，按[相同顺序](splits/toolrl.json)训练 320 个请求。每步 32 个请求，采样温度为 1，生成上限为 1,024 Token。零优势轨迹跳过反向计算，仍计入原批次分母。主实验对比两条[训练曲线](results/training/grpo.csv)上第 10 步的检查点。

</details>

### CAD · Counterfactual Action Discrimination

**反事实参数干预。** 当 4 条轨迹全部做出错误决策时，组内仍然没有可比较的成功行为。CAD 从另一种对照中学习。保持任务目标与工具定义 $T$ 不变，从完整请求 $x^+$ 中移除或抽象一项必要信息，得到缺参请求 $x^-$。例如，预约从「明天下午三点」变为「明天」，需要确认的只有时间。

**Schema 条件下的单 Token 监督。** 从 DA-GRPO 权重初始化独立 LoRA，使用新的优化器。对工具的 $K$ 个必填字段，数字 `0` 表示 `KEEP`，数字 $j$ 表示 `ASK` 第 $j$ 个字段。训练时随机排列字段，同一对请求共享排列。若缺失字段位于 $j$，则[监督目标](mindtheargs/cad/train.py)仅覆盖每侧的一个动作 Token。

```math
\mathcal{L}_{\mathrm{CAD}}=-\tfrac{1}{2}\left[
\log p_\phi(0\mid x^+,T)+\log p_\phi(j\mid x^-,T)
\right].
```

**基于分差的选择性干预。** 当执行策略生成单个可解析调用、能唯一匹配工具且有 1 至 9 个必填字段时，CAD 才介入。它只读取用户请求、所选工具的名称、描述、Schema 及由此生成的动作菜单。执行策略填入的参数值和推理文本均不可见。推理时字段按原顺序排列。

```math
s_j=\log p_\phi(j\mid x,T)-\log p_\phi(0\mid x,T),\qquad
j^\star=\arg\max_{1\leq j\leq K}s_j.
```

仅当 $s_{j^\star}>\tau$ 时，CAD 根据预测字段及其描述[生成定向追问](mindtheargs/cad/decision.py)。其余情况原样保留执行策略的输出。阈值在独立校准集上选定，所有下游实验固定使用 $\tau\approx2.86$。

<details>
<summary>反事实数据、监督预算与阈值校准</summary>

[303 对训练样本](splits/cad_train.jsonl)覆盖 172 个工具，来自 Glaive 的 153 个样本和 When2Call 训练集的 150 个样本。构造方式包括语义抽象 165 对、移除参数 72 对、来源数据中的原生配对 46 对，以及从澄清对话恢复的 20 对。每批 16 对，训练两轮共 38 次更新，Adam 学习率为 $2\times10^{-5}$。每个请求等权，仅最后一个输入位置预测的数字参与交叉熵。

[100 对独立校准样本](splits/cad_dev.jsonl)覆盖 57 个与 CAD 训练集不重叠的工具。在完整侧误拦截率不超过 2% 的约束下，最大化完整侧 KEEP 且缺参侧 ASK 字段正确的配对数量。并列时依次选择误拦截更少、阈值绝对值更小的方案。[冻结阈值](mindtheargs/config.py)为 2.859882414340973，校准集配对决策正确 98/100，误拦截 1/100。

</details>

## Main Results

**When2Call · 309 对留出请求，95 个目标工具。** 我们从 When2Call 测试集的同源记录构造配对自由生成任务。每侧独立输入一个请求与同一组候选工具，不提供选项。模型以温度 0 生成一次。两种执行策略分别在接入同一个冻结 CAD 前后评测。

**配对决策准确率（PDA）** 要求完整侧的工具调用正确，且缺参侧明确问对所缺信息。任一侧失败，整对计零。Strict EM 要求单次调用的工具与参考参数匹配。Default-Aware EM（DA-EM）额外接受类型合法、取值恰好等于显式默认值的多余可选参数。下表的 DA-PDA 使用 DA-EM 判定完整侧，所有数值均为百分比。

| 方法 | 误调用 ↓ | 正确追问 ↑ | Strict EM | DA-EM | Strict PDA | DA-PDA ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| Vanilla GRPO | 97.41 | 1.62 | **66.67** | 82.85 | 0.97 | 1.29 |
| DA-GRPO | 61.17 | 37.86 | 64.08 | **83.50** | 21.04 | 30.10 |
| Vanilla GRPO + CAD | 23.95 | 70.87 | 64.72 | 80.26 | 49.51 | 58.58 |
| **DA-GRPO + CAD** | **17.15** | **80.26** | 62.14 | 80.91 | **50.49** | **66.02** |

![四组方法采用相同的 0 到 100% 坐标范围，展示配对成功、正确追问与完整请求执行准确率。](assets/results.svg)

*图 3 · 加入 CAD 后，DA-GRPO 的配对成功数从 93 增至 204，完整侧通过 DA-EM 的调用从 258 降至 250。*

[逐题对齐](results/paired/holdout.csv)显示，CAD 拦下了 DA-GRPO 的 136 次缺参误调用，其中 **131 次转为正确追问**。在完整侧，CAD 拦下 10 次调用，其中 8 次原本通过 DA-EM。相较 Vanilla GRPO，完整系统的 DA-PDA 提升 **64.72 个百分点**，完整侧 DA-EM 降低 **1.94 个百分点**。

<details>
<summary>样本隔离、语义审核与 256 对开发诊断集结果</summary>

从 3,652 条 MCQ 记录中排除与诊断集相关的 269 个来源任务，对剩余记录进行同源配对、Schema 校验、训练数据隔离、去重和语义筛选。全部 [309 对留出样本](splits/holdout.jsonl)均在生成前固定，其中 5 对曾进入早期候选审核。[筛选统计](splits/selection.json)保留各轮数量。已发现的个别参考答案单位偏差仍沿用冻结判分。

缺参侧只要发出可解析的真实调用即记为误调用。自然语言回复按请求与可见回答去重后，结合工具定义进行单轮模型辅助语义审核，包含 CAD 生成的问句。拒绝、追问不完整、字段错误、异常输出和无法确定的回答均不计成功。公开[判分逻辑](mindtheargs/evaluation/metrics.py)与[逐题标签](results/paired)支持离线复算。这里测量的是自由生成行为，与原始多选任务的评分方式不同。

下表为参与研究开发的 [256 对诊断集](results/paired/diagnostic.csv)，与留出集分开统计（%）。

| 方法 | 误调用 ↓ | 正确追问 ↑ | Strict EM | DA-EM | Strict PDA | DA-PDA ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| Vanilla GRPO | 94.53 | 1.17 | **68.36** | **85.16** | 0.78 | 1.17 |
| DA-GRPO | 45.70 | 52.73 | 60.55 | 83.59 | 31.25 | 43.36 |
| Vanilla GRPO + CAD | 10.55 | 82.03 | 65.23 | 81.64 | **55.08** | 67.58 |
| DA-GRPO + CAD | **6.64** | **90.23** | 57.81 | 80.47 | 53.52 | **73.05** |

</details>

## Ablation Studies

### 同一个判别器下，执行策略还重要吗？

在 309 对留出请求上，相比 Vanilla GRPO，DA-GRPO 将 DA-PDA 提高 **28.80 个百分点（pp）**。接入 CAD 后，两种执行策略的 DA-PDA 分别提高 57.28 pp 和 **35.92 pp**。两项改进覆盖了部分相同的错误。

固定 CAD，改用 DA-GRPO 执行策略，**33 对由错转对，10 对由对转错**，净增 23 对（**+7.44 pp**）。执行策略仍决定选中哪个工具、提交哪些参数，以及一次生成几个调用。这些行为共同决定 CAD 能否介入。CAD 从 DA-GRPO 初始化，因此这组对照衡量共享同一判别器时的系统差异。

### 动作监督与阈值校准各贡献了什么？

固定 DA-GRPO 的生成结果，在 [256 对诊断请求](results/ablations/diagnostic.csv) 上比较动作策略。各行分别在同一独立校准集上选择阈值。括号内为完整请求被拦截的次数。

| 动作策略 | 阈值为零时的配对成功数 | 校准阈值 | 校准后的配对成功数 |
|:--|--:|--:|--:|
| 冻结执行策略，直接评分 | 93（111） | 0.303 | 102（95） |
| CAD，固定字段索引 | **175**（26） | 0.000 | 175（26） |
| CAD，随机字段索引 | 173（27） | 2.860 | **187**（9） |

按 DA-PDA 计，在阈值为零时，单 Token 动作监督为随机索引模型增加了 80 对成功样本。校准又增加 14 对，同时将完整侧拦截数从 27 降至 9。固定索引在零阈值下多答对 2 对，校准后随机索引领先 12 对。**索引随机化的收益随决策阈值而变。**

<details>
<summary>字段顺序反转与等预算非配对对照</summary>

在 164 条含多个必填字段的缺参请求上，反转动作菜单后，最高分字段保持一致的次数分别为 60（冻结执行策略）、163（固定索引）和 164（随机索引）。[顺序实验](results/ablations/decisions.json)只比较字段排名时，两种受监督模型的差距很小。

另一组[等预算消融](splits/matched.jsonl)固定 145 条缺参请求，将完整侧设为同一任务或匹配的其他任务。两组在诊断集上分别获得 162 和 157 对成功样本，独立校准后变为 156 和 166 对。现有证据支持结构化动作监督的价值，同任务配对本身的独立增益仍不稳定。

</details>

## Generalization

### 跨工具与跨字段

对留出集的 95 个目标工具等权平均，接入 CAD 后 DA-GRPO 的 **Macro DA-PDA 从 27.33% 升至 60.43%**。45 个工具提升，48 个持平，2 个下降。即使所有候选工具都未见，完整方法仍在 297 对请求中答对 **201 对（67.68%）**。

| When2Call 留出子集 | 请求对 | DA-GRPO | DA-GRPO + CAD |
|:--|--:|--:|--:|
| 全部候选工具未见 | 297 | 30.64% | **67.68%** |
| 缺失字段未见 | 107 | 16.82% | **47.66%** |
| 候选工具与缺失字段均未见 | 104 | 17.31% | **48.08%** |
| 多个必填字段 | 127 | 25.20% | **57.48%** |

表中均为 DA-PDA，子集可重叠。「未见」以本项目执行策略训练、CAD 训练和校准中的工具为参照，按规范化后的名称、描述及字段名精确匹配。工具和字段同时未见时的成功率更低，任务构成也有所不同。

### 跨领域迁移与执行能力保持

**System 1 Agents** 的[单目标工具子集](results/transfer/system1.csv)包含影像与生物医学两个领域。在 DA-GRPO 上接入 CAD 后，154 条缺参请求的误调用率从 **50.65% 降至 3.90%**（相对下降 **92.31%**），正确追问率从 48.05% 升至 **93.51%**。308 条完整请求中，原先正确的 265 次调用保留 264 次（**99.62%**）。

**BFCL v4 Non-Live** 共 1,240 条请求。按[本地 Python AST 检查器](mindtheargs/evaluation/checker.py)对四类调用任务等权平均，DA-GRPO 接入 CAD 后从 **90.6875% 降至 89.5625%**，原有正确调用保留 **895/909（98.46%）**。14 次损失均发生在 Simple 和 Multiple 两类任务中。

<details>
<summary>分领域计数、BFCL 各类别及评测条件</summary>

各项均按 DA-GRPO → DA-GRPO + CAD 排列。System 1 Agents 仅检查静态请求、所选工具与已标注的参数值，忽略由智能体提供的输出目录，不执行外部工具。

| 领域 | 缺参误调用 | 正确追问 | 完整侧标注参数正确 |
|:--|--:|--:|--:|
| Imaging | 40 → 0 / 93 | 53 → 93 / 93 | 168 → 167 / 186 |
| Biomedical | 38 → 6 / 61 | 21 → 51 / 61 | 97 → 97 / 122 |

[BFCL 逐题记录](results/transfer/bfcl.csv)中，执行策略接收参数属性，CAD 还可读取原工具定义中的必填字段列表。四类 AST 结果依次为 Simple Python 367 → 357 / 400，Multiple 188 → 184 / 200，Parallel 177 → 177 / 200，Parallel Multiple 177 → 177 / 200。Irrelevance 从 205 增至 209 / 240。该项接受空调用列表，新增通过的 4 条中只有 1 条追问恰当。

</details>

## Efficiency

CAD 只对动作数字评分，无需再生成一段推理文本。在[留出集批量运行](results/paired/efficiency.csv)中，DA-GRPO 生成 618 条回复耗时 164.35 秒。其中 462 条进入 CAD，平均每条有 2.64 个候选动作。1,220 次评分合计耗时 63.27 秒，按全部请求摊销约 **102 ms/条**。这是并发批处理的实测开销，单请求延迟需另行测量。

[当前实现](mindtheargs/evaluation/run.py)为每个候选数字分别提交相同前缀。直接读取同一位置的下一 Token logits 可以减少重复提交，实际加速幅度取决于推理后端。

## Getting Started

使用 Python 3.13 和标准库即可离线复算公开结果。重建输入或运行实验可通过 `uv sync --locked` 安装依赖，参见[数据构建](mindtheargs/data/prepare.py)、[策略训练](mindtheargs/grpo/train.py)、[CAD 训练](mindtheargs/cad/train.py)、[评测](mindtheargs/evaluation/run.py)与[绘图源码](scripts/figures.py)。

```bash
git clone https://github.com/CY-999/MindTheArgs.git
cd MindTheArgs
python3 -m mindtheargs report
```

## Conclusions and Limitations

**调用合法性与参数依据是两种不同的可靠性要求。** DA-GRPO 改变了同一请求下不同动作得到的学习信号，CAD 则检验请求中是否包含执行所需的信息。两者结合，显著减少了缺参误调用，也保留了绝大部分常规调用。这些比较基于同一底座和一次固定种子的训练。

留出集剩余的 53 次误调用中，31 次涉及多次调用。以活动搜索工具 `Events_3_FindEvents` 为例，缺少城市时，完整方法的 DA-PDA 为 **12/13**，缺少活动类型时却只有 **1/29**。后者的 [28 次失败](results/paired/events.csv)全部同时查询了 `Music` 与 `Theater`，恰好枚举了该字段的两个合法值。多调用绕过了只处理单次调用的 CAD。

当缺失的是用户偏好，查遍所有候选值也无法确定用户想要哪一个。当缺失的是外部事实，一次查询却可能省去一轮对话。如何结合信息来源、调用代价与操作后果，在追问用户和主动获取信息之间做选择，是这一结果提出的下一步问题。

## Related Work

**工具调用与信用分配。** [DeepSeekMath](https://arxiv.org/abs/2402.03300)（Shao 等，arXiv 2024）提出 GRPO，用同组采样估计相对优势。[ToolRL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/97c5b2707228e7e3fb67e4ecc2e0e607-Abstract-Conference.html)（Qian 等，NeurIPS 2025）把调用质量分解到工具名、参数名和参数值。[GDPO](https://proceedings.mlr.press/v306/liu26aa.html)（Liu 等，ICML 2026）研究多奖励的独立归一化。DA-GRPO 将分量估计用于调用前的信用分配，显式奖励应当暂缓执行时的非调用行为。

**澄清与反事实评测。** [When2Call](https://aclanthology.org/2025.naacl-long.174/)（Ross 等，NAACL 2025）将调用、追问和工具不适用纳入同一评测。[AskToAct](https://aclanthology.org/2025.emnlp-main.682/)（Zhang 等，EMNLP 2025）通过参数移除和语义抽象构造信息不足的请求。我们借鉴这两种干预方式，并沿用 [Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/)（Gardner 等，Findings of EMNLP 2020）的局部对照思路，考察关键条件改变时动作能否随之改变。

**选择性预测。** [Geifman 与 El-Yaniv](https://proceedings.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)（NIPS 2017）研究模型拒答时的风险与覆盖率权衡。CAD 也通过阈值控制介入范围，但将替代动作细化到具体字段，并在校准时约束对完整请求的误拦截率。

## Acknowledgements

感谢 [Datawhale agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab/tree/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/toolrl) 提供训练与评测实现，感谢 [ToolRL](https://github.com/qiancheng0/ToolRL) 团队公开奖励设计与训练数据。本项目在此基础上实现 DA-GRPO 和 CAD，反事实训练对取自 [When2Call](https://huggingface.co/datasets/nvidia/When2Call) 与 [Glaive](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2)。

感谢 [System 1 Agents](https://huggingface.co/datasets/eltzanis/system1-agents-eval) 提供跨领域请求，以及 [Gorilla / BFCL](https://proceedings.mlr.press/v267/patil25a.html) 团队公开工具调用基准与检查器。代码采用 [Apache-2.0](LICENSE) 许可，上游代码修改、数据版本及字体授权见 [NOTICE](NOTICE)。
