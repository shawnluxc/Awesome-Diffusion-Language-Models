# 连续流模型

[English](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [中文首页](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [Models / 模型](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) · [Evaluation / 评测](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation)

学习速度场，把连续状态沿路径推进到文本表征。

[基础理论与目标函数 (4)](#topic-foundations) · [模型家族与预训练 (10)](#topic-models) · [对齐、蒸馏与推理训练 (3)](#topic-training) · [采样与推理系统 (8)](#topic-inference) · [评测与分析 (1)](#topic-evaluation) · [应用 (2)](#topic-applications)

<a id="topic-foundations"></a>

## 基础理论与目标函数

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [One-Step Generalization in Continuous Flows for Categorical Data](https://arxiv.org/abs/2612.31842) | arXiv 2026 | [代码](https://github.com/MananAg007/flm_memorization) |
| [ConvergeFlow: Language Flow with Provable Convergence to Token Embeddings](https://arxiv.org/abs/2608.23551) | arXiv 2026 | [代码](https://github.com/Na-Li66/ConvergeFlow) |
| [Language Modeling with Hyperspherical Flows](https://arxiv.org/abs/2605.11125) | arXiv 2026 | [代码](https://github.com/jdeschena/s-flm) · [权重](https://huggingface.co/jdeschena/s-flm) |
| [Flow Map Language Models: One-step Language Modeling via Continuous Denoising](https://arxiv.org/abs/2602.16813) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152052) | [代码](https://github.com/david3684/flm) · [权重](https://huggingface.co/david3684/FMLM-B-OWT) |

<details>
<summary>逐篇导读</summary>

- **One-Step Flow Generalization** — 将类别序列嵌入连续空间，推导最优流映射，再直接训练神经网络近似该映射，以排除 ODE 积分的影响；包含受控文法和排列实验。
- **ConvergeFlow** — 把预测端点约束在词嵌入的凸包中，并分析生成轨迹收敛到合法词元的条件。
- **S-FLM** — 在低维超球面上学习词向量的旋转轨迹，减小显式词表独热表示的开销。
- **FMLM** — 把独热词表示上的连续流蒸馏成流映射，实现单步或少步序列生成。

</details>

<a id="topic-models"></a>

## 模型家族与预训练

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [PITA: Unified Multimodal Flow Modeling in Raw Pixel Space](https://arxiv.org/abs/2612.30448) | arXiv 2026 | — |
| [Unified Continuous Diffusion for Multimodal Modeling](https://arxiv.org/abs/2612.06732) | arXiv 2026 | — |
| [Towards Training Your Language Flow Model from Scratch](https://arxiv.org/abs/2612.06003) | arXiv 2026 | [代码](https://huggingface.co/black-forest-labs/flung-8b/blob/main/modeling_flung.py) · [权重](https://huggingface.co/black-forest-labs/flung-8b) |
| [SwaFlow: A Fully Open Suite for Studying Riemannian Flow Language Models Across Training and Scale](https://arxiv.org/abs/2611.38244) | arXiv 2026 | [代码](https://github.com/swallow-llm/swaflow-suite) · [权重](https://huggingface.co/tokyotech-llm/SwaFlow-3B-EMA) |
| [CoRe: Jointly Learning Contextual Representations for Understanding and Generation](https://arxiv.org/abs/2611.31397) | arXiv 2026 | — |
| [Large Flow Language Models](https://arxiv.org/abs/2610.28559) | arXiv 2026 | [代码](https://github.com/lafa-gh/large-flow-lms) · [权重](https://huggingface.co/lafa-hf/lafa-0.5B) |
| [Masked Language Flow Models](https://arxiv.org/abs/2606.27617) | arXiv 2026 | [代码](https://github.com/imbirik/mlfm) |
| [ELF: Embedded Language Flows](https://arxiv.org/abs/2605.10938) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/148278) | [代码](https://github.com/lillian039/ELF) · [权重](https://huggingface.co/embedded-language-flows/ELF-B-owt) |
| [TextLDM: Language Modeling with Continuous Latent Diffusion](https://arxiv.org/abs/2605.07748) | arXiv 2026 | — |
| [LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling](https://arxiv.org/abs/2604.11748) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/150769) | [代码](https://github.com/nealchen2003/LangFlow) · [权重](https://huggingface.co/Continuous-Rivals-Discrete/langflow-owt) |

<details>
<summary>逐篇导读</summary>

- **PITA** — 同一流 Transformer 建模连续文字嵌入和原始图像像素。用置信度门控的并行文本解码把演化中的嵌入转为离散词元；推理不使用视觉编解码器。
- **Unified Continuous Diffusion** — 同一个去噪器对图像潜变量和冻结的 T5 文本嵌入做流匹配。在受控预训练中比较不同文本目标；生成前需指定文本长度。
- **FLUNG 8B** — 从头用变分流匹配训练连续词元嵌入去噪的语言流模型，再进行流映射蒸馏和对话后训练。公开研究检查点附推理实现。
- **SwaFlow** — 在连续超球面上演化文本表征。发布训练状态和同数据的自回归对照，使用干净前缀补训练可改善模型按已知文本生成的能力。
- **CoRe** — 从头联合学习图像和文本的上下文表征，将高斯噪声输运到相应空间；图生文先演化连续文本状态，再读出词元。
- **Lafa** — 将分块流模型扩展到 80 亿参数，块间读取因果上下文，块内异步生成。
- **MLFM** — 沿连续插值路径更新部分遮蔽的序列，让模型可以重新生成选定的词元。
- **ELF** — 沿连续词嵌入轨迹生成，只在末步读出离散词元，读出与流模型共享权重。
- **TextLDM** — 用冻结语言模型对齐文本变分自编码器，再用流匹配训练潜空间 Transformer。
- **LangFlow** — 在词嵌入空间做流匹配，结合可学习的噪声日程和基于常微分方程的似然界。

</details>

<a id="topic-training"></a>

## 对齐、蒸馏与推理训练

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [GLaD: Global Latent Diffusion for Flexible Reasoning](https://arxiv.org/abs/2612.20502) | arXiv 2026 | — |
| [Self-Regularized Flow Language Models](https://arxiv.org/abs/2610.37115) | arXiv 2026 | — |
| [Rectified Language Flow](https://arxiv.org/abs/2610.33811) | arXiv 2026 | — |

<details>
<summary>逐篇导读</summary>

- **GLaD** — 把推理链压缩成高斯潜变量块，并在线性噪声到数据路径上学习速度场。生成的潜变量块为文本解码器提供条件；文中加速比为估算，并非完整测试集的计时。
- **SERF** — 教师读取同一插值路径上更干净的位置，为带噪输入补充蒸馏监督。
- **ReLF** — 结合固定词嵌入、带正则的再流训练和促使轨迹落到合法词元的输出分数。

</details>

<a id="topic-inference"></a>

## 采样与推理系统

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Lock Settled Tokens: Accelerating Continuous Diffusion Language Models by Decoupling State Evolution from Recomputation](https://arxiv.org/abs/2612.32271) | arXiv 2026 | — |
| [AdaELF: Adaptive Sampling for Efficient Embedded Language Flows via Convergence-Aware Early Stopping and x̂₀-Decoding](https://arxiv.org/abs/2612.23806) | AAAI 2027 (accepted) | — |
| [BCT: Bayes-Consistent Tempering for Flow Language Models](https://arxiv.org/abs/2610.27641) | arXiv 2026 | [代码](https://github.com/daioba/bct) · [权重](https://huggingface.co/daisuk30ba/BCT) |
| [Improving Few-Step Language Flows with Untied Self-Conditioning](https://arxiv.org/abs/2608.22244) | arXiv 2026 | — |
| [Self-conditioned Flow Map Language Models via Fixed-point Flows](https://arxiv.org/abs/2607.00714) | arXiv 2026 | [代码](https://github.com/Ugness/self-conditioned-fmlm) · [权重](https://huggingface.co/wonjKim/self-conditioned-fmlm) |
| [Posterior Refinement: Fast Language Generation via Any-Order Flow Maps](https://arxiv.org/abs/2606.24773) | arXiv 2026 | [代码](https://github.com/MananAg007/posterior-refinement) |
| [FlowLM: Few-Step Language Modeling via Diffusion-to-Flow Adaptation](https://arxiv.org/abs/2605.20199) | arXiv 2026 | — |
| [Categorical Flow Maps](https://arxiv.org/abs/2602.12233) | [ICML 2026](https://proceedings.mlr.press/v306/roos26a.html) | [代码](https://github.com/olsdavis/semicat) |

<details>
<summary>逐篇导读</summary>

- **Lock Settled Tokens** — ELF 的各位置在干净预测趋稳后停止重新计算，复用表征但连续状态仍随采样器演化。打包仍活跃的位置，而不是直接冻结噪声状态。
- **AdaELF** — 监测连续两次干净嵌入估计的变化，趋稳后按样本提前结束 ELF 轨迹并从估计值解码。区分评估次数减少与实际耗时加速。
- **BCT** — 调整语言流采样温度时，同时修正带噪状态的概率和相应的传输动力学。
- **Untied Self-Conditioning** — 分开建模语言流中的自条件作用，检验这种设计在少步推理时的效果。
- **Self-conditioned Flow Maps** — 将自条件解释为不动点迭代，并把这种迭代引入少步语言流映射。
- **FMLM+** — 先用流映射一次提出整段序列，再按词元与全局的一致性选择需修正的位置。
- **FlowLM** — 将已有扩散语言模型微调为路径更直的流匹配模型，以减少文本生成步数。
- **Categorical Flow Maps** — 将通往概率单纯形的连续路径自蒸馏为少步生成器，并在文本等类别数据上评估。

</details>

<a id="topic-evaluation"></a>

## 评测与分析

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [A Dominant Self-Conditioning Direction Drives Repetition in Unconditional Continuous Diffusion Language Models](https://arxiv.org/abs/2607.00588) | arXiv 2026 | [代码](https://github.com/ZhangShuai1230/ACE-DLM) |

<details>
<summary>逐篇导读</summary>

- **ACE** — 将重复生成追溯到自条件信号中的特定方向，并检验采样时的干预效果。

</details>

<a id="topic-applications"></a>

## 应用

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [ELF-REG: Scaling Continuous Diffusion Language Models to Reasoning Tasks](https://arxiv.org/abs/2609.29102) | arXiv 2026 | [代码](https://github.com/lizeyu090312/scaling_dLM) · [权重](https://huggingface.co/zl310/elf-reg) |
| [LanguageFlow: Advancing Diffusion Language Generation with Probabilistic Flows](https://arxiv.org/abs/2403.16995) | [NAACL 2024](https://aclanthology.org/2024.naacl-long.215/) | — |

<details>
<summary>逐篇导读</summary>

- **ELF-REG** — 将嵌入空间语言流用于数学推理与代码生成，用冻结的自回归特征监督去噪器。
- **Language Rectified Flow** — 学习从源表示到目标文本的常微分方程，用于可控生成和文本编辑。

</details>
