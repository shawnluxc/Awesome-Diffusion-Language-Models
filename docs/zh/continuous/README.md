# 连续扩散

[English](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [中文首页](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [Models / 模型](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) · [Evaluation / 评测](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation)

在词嵌入、单纯形上的连续表示或编码器潜空间中对实数向量去噪。

[基础理论与目标函数 (14)](#topic-foundations) · [模型家族与预训练 (19)](#topic-models) · [对齐、蒸馏与推理训练 (6)](#topic-training) · [采样与推理系统 (7)](#topic-inference) · [评测与分析 (5)](#topic-evaluation) · [应用 (6)](#topic-applications)

<a id="topic-foundations"></a>

## 基础理论与目标函数

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Spherical Brownian Diffusion for Language Modeling](https://arxiv.org/abs/2610.35101) | arXiv 2026 | — |
| [CoBit: Language Modeling with Bitstream Diffusion](https://arxiv.org/abs/2605.07013) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/151917) | [代码](https://github.com/GBATZOLIS/BitstreamDiffusion) · [权重](https://huggingface.co/gbatzolis/CoBit) |
| [Unlocking Continuous Diffusion Language Models via Discrete Stochastic Localization](https://arxiv.org/abs/2602.16169) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153666) | — |
| [CANDI: Hybrid Discrete-Continuous Diffusion Models](https://arxiv.org/abs/2510.22510) | [ICML 2026](https://proceedings.mlr.press/v306/pynadath26a.html) | — |
| [Coevolutionary Continuous Discrete Diffusion: Make Your Diffusion Language Model a Latent Reasoner](https://arxiv.org/abs/2510.03206) | [ICML 2026](https://proceedings.mlr.press/v306/zhou26bd.html) | [代码](https://github.com/zhouc20/CCDD) |
| [Continuously Augmented Discrete Diffusion model for Categorical Generative Modeling](https://arxiv.org/abs/2510.01329) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/39b77b5e422b4e070e2811b73ea9bcf7-Abstract-Conference.html) | [代码](https://github.com/apple-aiml-research/ml-cadd) · [权重](https://huggingface.co/apple/CADD-Base-7B) |
| [Unifying Continuous and Discrete Text Diffusion with Non-simultaneous Diffusion Processes](https://arxiv.org/abs/2505.22165) | [ACL 2025](https://aclanthology.org/2025.acl-long.565/) | — |
| [Smoothie: Smoothing Diffusion on Token Embeddings for Text Generation](https://arxiv.org/abs/2505.18853) | [ICML 2026](https://proceedings.mlr.press/v306/shabalin26a.html) | [代码](https://github.com/ashaba1in/smoothie) |
| [Continuous Diffusion Model for Language Modeling](https://arxiv.org/abs/2502.11564) | [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/117701) | [代码](https://github.com/harryjo97/RDLM) |
| [Likelihood-Based Diffusion Language Models](https://arxiv.org/abs/2305.18619) | [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/35b5c175e139bff5f22a5361270fce87-Abstract-Conference.html) | [代码](https://github.com/igul222/plaid) · [权重](https://github.com/igul222/plaid/releases/tag/v1.0.0) |
| [Continuous diffusion for categorical data](https://arxiv.org/abs/2211.15089) | arXiv 2022 | — |
| [Self-conditioned Embedding Diffusion for Text Generation](https://arxiv.org/abs/2211.04236) | arXiv 2022 | — |
| [Analog Bits: Generating Discrete Data using Diffusion Models with Self-Conditioning](https://arxiv.org/abs/2208.04202) | [ICLR 2023](https://iclr.cc/virtual/2023/poster/11907) | [代码](https://github.com/google-research/pix2seq) |
| [Diffusion-LM Improves Controllable Text Generation](https://arxiv.org/abs/2205.14217) | [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/1be5bc25d50895ee656b8c2d9eb89d6a-Abstract-Conference.html) | [代码](https://github.com/XiangLi1999/Diffusion-LM) |

<details>
<summary>逐篇导读</summary>

- **SBD** — 用球面布朗运动定义前向噪声，并比较同一几何空间中的多种反向采样器。
- **CoBit** — 用定长二进制位表示词元，对连续带噪的位值去噪，并学习依赖上下文的修正项。
- **DSL** — 用单位球面的词元嵌入和连续随机局部化通道建模；同一去噪器只读取带噪状态，可用于连续或离散与连续混合的采样日程。
- **CANDI** — 混合模型把离散类别身份的破坏与连续类别排序的退化分开建模。
- **CCDD** — 将离散序列更新与持续演化的连续潜状态耦合，让中间推理信息跨步保留。
- **CADD** — 为被遮蔽的离散词元保留带噪连续提示，使信息可以跨去噪步传递。
- **NeoDiff** — 以泊松过程加噪，并预测各词元的反向时间，使同一句子中的词以不同速率去噪。
- **Smoothie** — 前向过程按语义相似度逐步平滑词元表示，兼顾语义结构与最终解码。
- **RDLM** — 根据类别分布的几何结构构造连续扩散，并分析其与离散加噪过程的联系。
- **Plaid** — 联合学习词嵌入、噪声日程与去噪器，并用似然界评价语言建模。
- **CDCD** — 对受高斯噪声扰动的表示预测类别，并通过时间变换给不同噪声难度分配训练量。
- **SED** — 将上一步估计的干净词向量送回去噪器，研究自条件对无条件和条件生成的作用。
- **Analog Bits** — 对二进制编码的实值版本做自条件扩散，文本输出实验包括图像描述生成。
- **Diffusion-LM** — 在词向量上加噪，用梯度引导去噪过程，控制生成句子的句法等属性。

</details>

<a id="topic-models"></a>

## 模型家族与预训练

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Continuous Diffusion Language Models Can Beat GPTs on Intelligence Tasks](https://arxiv.org/abs/2612.40371) | arXiv 2026 | — |
| [Into the Continuum: Efficient Semi-Continuous Diffusion LLMs](https://arxiv.org/abs/2612.16310) | arXiv 2026 | [代码](https://github.com/xyangzhou/SC-dLLM) · [权重](https://huggingface.co/xyangzhou/SC-dLLM) |
| [LLaCO: Continuous Diffusion for Large Language Models with Competition-Aware Semantic Scheduling](https://arxiv.org/abs/2610.32604) | arXiv 2026 | [代码](https://github.com/WhenGIX/LLaCO) · [权重](https://huggingface.co/escapist413/LLaCO-8B) |
| [Cola2: Co-Adaptive Hierarchical Language Modeling with Continuous Semantic Compression and Balanced Discrete Generation](https://arxiv.org/abs/2610.31305) | arXiv 2026 | — |
| [Denoising Blocks, Not Tokens: Efficient Compressed Continuous Diffusion with Branching Token Realization](https://arxiv.org/abs/2610.09311) | ICLR 2027 (accepted) | — |
| [Denoising Hierarchical Representations: Joint Continuous Diffusion for Language Modeling](https://arxiv.org/abs/2610.08738) | arXiv 2026 | [代码](https://github.com/matol-16/HCDLM) · [权重](https://huggingface.co/matol-16/hcdlm) |
| [Large Language Continuous Diffusion Models](https://arxiv.org/abs/2610.02665) | arXiv 2026 | [代码](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B/blob/main/modeling_nemotron_labs_sigma.py) · [权重](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B) |
| [AURORA-LM: Autoencoding Unified Representation for Continuous-Latent Diffusion Language Modeling](https://arxiv.org/abs/2608.02602) | arXiv 2026 | [代码](https://github.com/fyv587/AURORA-LM) · [权重](https://huggingface.co/fyv587/aurora-gpt2-owt) |
| [DSL-LLaDA: Scaling Continuous Denoising to 8B Masked Diffusion LMs](https://arxiv.org/abs/2606.01024) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2101/) | [代码](https://github.com/fengsxy/DSL-LLaDA) · [权重](https://huggingface.co/liddlefish/DSL-LLaDA-Beta1) |
| [BitLM: Unlocking Multi-Token Language Generation with Bitwise Continuous Diffusion](https://arxiv.org/abs/2605.11577) | arXiv 2026 | — |
| [Continuous Latent Diffusion Language Model](https://arxiv.org/abs/2605.06548) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154716) | [代码](https://github.com/ByteDance-Seed/Cola-DLM) · [权重](https://huggingface.co/ByteDance-Seed/Cola-DLM) |
| [CoDAR: Continuous Diffusion Language Models are More Powerful Than You Think](https://arxiv.org/abs/2603.02547) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1007/) | — |
| [TESS 2: A Large-Scale Generalist Diffusion Language Model](https://arxiv.org/abs/2502.13917) | [ACL 2025](https://aclanthology.org/2025.acl-long.1029/) | [代码](https://github.com/hamishivi/tess-2) · [权重](https://huggingface.co/hamishivi/tess2-v0.3) |
| [Large Concept Models: Language Modeling in a Sentence Representation Space](https://arxiv.org/abs/2412.08821) | arXiv 2024 | [代码](https://github.com/facebookresearch/large_concept_model) |
| [AR-Diffusion: Auto-Regressive Diffusion Model for Text Generation](https://arxiv.org/abs/2305.09515) | [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/7d866abba506e5a56335e4644ebe18f9-Abstract-Conference.html) | [代码](https://github.com/microsoft/ProphetNet/tree/master/AR-diffusion) |
| [TESS: Text-to-Text Self-Conditioned Simplex Diffusion](https://arxiv.org/abs/2305.08379) | [EACL 2024](https://aclanthology.org/2024.eacl-long.144/) | [代码](https://github.com/allenai/tess-diffusion) |
| [Text Generation with Diffusion Language Models: A Pre-training Approach with Continuous Paragraph Denoise](https://arxiv.org/abs/2212.11685) | [ICML 2023](https://proceedings.mlr.press/v202/lin23d.html) | [代码](https://github.com/microsoft/ProphetNet/tree/master/GENIE) |
| [Latent Diffusion for Language Generation](https://arxiv.org/abs/2212.09462) | [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b2a2bd5d5051ff6af52e1ef60aefd255-Abstract-Conference.html) | [代码](https://github.com/justinlovelace/latent-diffusion-for-language) |
| [SSD-LM: Semi-autoregressive Simplex-based Diffusion Language Model for Text Generation and Modular Control](https://arxiv.org/abs/2210.17432) | [ACL 2023](https://aclanthology.org/2023.acl-long.647/) | [代码](https://github.com/xhan77/ssd-lm) · [权重](https://huggingface.co/xhan77/ssdlm) |

<details>
<summary>逐篇导读</summary>

- **Flow MoT / IAC** — 在 Qwen3-0.6B 上适配因果前缀编码器与独立块去噪器，去噪状态为高斯加噪的连续词元嵌入。IAC 按置信度提交前部词元，不需另做 AR 校验；另评估推测式验证。
- **SC-dLLM** — 把自回归检查点改造成分块生成：每块从掩码开始，未定位置跨步保留随机连续嵌入，高置信度预测则提交为离散词元。公开实现包含训练和推理。
- **LLaCO** — 测量噪声使最近词元发生变化的时点，利用候选词元的竞争关系设计噪声日程。
- **Cola2** — 学习可变长度语义片段，平衡连续压缩表示的生成与离散文本重建。
- **BLD** — 每个文本块只保留一个去噪状态，再用局部自回归分支并行展开各块。
- **H-CoBit** — 联合去噪词元身份和预训练词嵌入的粗粒度簇，让不同语义粒度协同生成。
- **Nemotron-Labs-Sigma** — 从自回归权重初始化分块高斯扩散模型，研究连续去噪在推理和代码生成中的表现。
- **AURORA-LM** — 分别学习可高保真解码的文本表示，以及负责生成这些表示的扩散先验。
- **DSL-LLaDA** — 用高斯噪声和软嵌入混合将 8B 掩码模型改为连续去噪，各位置的实值向量共同演化，最后才选离散词元。
- **BitLM** — 每块内用按位扩散头同时还原多个词元的编码，块间保留因果注意力。
- **Cola DLM** — 将多个词元压缩为潜向量，在压缩空间生成，再由因果解码器还原离散文本。
- **CoDAR** — 分析连续状态舍入为词元时的误差，并让带上下文的自回归解码器负责读出。
- **TESS 2** — 将预训练因果语言模型改造成通用单纯形扩散模型，并研究后续指令微调。
- **Large Concept Models** — 其中的扩散变体预测下一句的多语句向量，再由独立解码器还原该句文本。
- **AR-Diffusion** — 给序列位置分配不同的噪声水平，使前面的词比后面的词更早确定。
- **TESS** — 利用上一步的词概率做自条件，在单纯形扩散模型上处理文本到文本任务。
- **GENIE** — 预训练条件编码器与扩散解码器，以连续去噪生成整段文本。
- **Latent Diffusion for Language Generation** — 在压缩的连续潜序列上去噪，再由预训练语言解码器还原文本。
- **SSD-LM** — 块内并行去噪连续词表分数，块间自回归接续，以支持长文本和模块化控制。

</details>

<a id="topic-training"></a>

## 对齐、蒸馏与推理训练

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Designing Transformers for Continuous Diffusion Language Models](https://arxiv.org/abs/2610.22330) | arXiv 2026 | — |
| [One Latent, Many Tokens: Jointly Learning Compressed Embeddings for Efficient Language Diffusion](https://arxiv.org/abs/2609.33698) | arXiv 2026 | [代码](https://github.com/infiniteYuanyl/JPEG-DLM) · [权重](https://huggingface.co/Seele-Yuan/JPEG-DLM) |
| [How to Train Your Latent Diffusion Language Model Jointly With the Latent Space](https://arxiv.org/abs/2605.07933) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155226) | [代码](https://github.com/MeshchaninovViacheslav/ldlm) · [权重](https://drive.google.com/drive/folders/1_TzSeJ5PZGdiNNCoNgakIdinHWR_Q6I2) |
| [Cosmos: Compressed and Smooth Latent Space for Text Diffusion Modeling](https://arxiv.org/abs/2506.21170) | [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/117983) | [代码](https://github.com/MeshchaninovViacheslav/cosmos) |
| [DINOISER: Diffused Conditional Sequence Learning by Manipulating Noises](https://arxiv.org/abs/2302.10025) | [TACL 2024](https://github.com/yegcjs/DINOISER) | [代码](https://github.com/yegcjs/DINOISER) |
| [Empowering Diffusion Models on the Embedding Space for Text Generation](https://arxiv.org/abs/2212.09412) | [NAACL 2024](https://aclanthology.org/2024.naacl-long.261/) | [代码](https://github.com/zhjgao/difformer) · [权重](https://drive.google.com/drive/folders/1XpF6sPd7EPcnz9uEA8-dplRvOAqeUlx1) |

<details>
<summary>逐篇导读</summary>

- **LangDiT** — 系统比较归一化、噪声条件与梯度传递方式对连续语言扩散 Transformer 的影响。
- **JPEG-DLM** — 为多个词元联合学习一个压缩向量，以及在这些向量上生成的扩散过程。
- **LDLM** — 联合训练编码器、去噪器和解码器，并控制扩散损失传回编码器的时机。
- **Cosmos** — 将压缩自编码器与冻结编码器的特征对齐，构造更适合扩散的平滑潜空间。
- **DINOISER** — 调整训练中的噪声范围，并加强序列条件生成时对源文本的利用。
- **Difformer** — 分析词嵌入扩散的训练问题，并调整加噪与解码设计以改善条件序列生成。

</details>

<a id="topic-inference"></a>

## 采样与推理系统

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [CDLM-Solver: Continuous Diffusion Language Models Can Generate One Thousand Tokens in 16 Steps](https://arxiv.org/abs/2612.41338) | arXiv 2026 | [代码](https://github.com/polyadic-research/cdlm_solver) |
| [A Step in the Right Place: Understanding and Optimizing Timestep Placement in Continuous Diffusion Language Models](https://arxiv.org/abs/2610.15527) | arXiv 2026 | — |
| [FastDiSS: Few-step Match Many-step Diffusion Language Model on Sequence-to-Sequence Generation](https://arxiv.org/abs/2604.05551) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.870/) | — |
| [DLM-One: Diffusion Language Models for One-Step Sequence Generation](https://arxiv.org/abs/2506.00290) | arXiv 2025 | — |
| [DiffuSeq-v2: Bridging Discrete and Continuous Text Spaces for Accelerated Seq2Seq Diffusion Models](https://arxiv.org/abs/2310.05793) | [Findings of EMNLP 2023](https://aclanthology.org/2023.findings-emnlp.660/) | [代码](https://github.com/Shark-NLP/DiffuSeq) |
| [David helps Goliath: Inference-Time Collaboration Between Small Specialized and Large General Diffusion LMs](https://arxiv.org/abs/2305.14771) | [NAACL 2024](https://aclanthology.org/2024.naacl-long.464/) | — |
| [Diffusion Language Models Generation Can Be Halted Early](https://arxiv.org/abs/2305.10818) | arXiv 2023 | — |

<details>
<summary>逐篇导读</summary>

- **CDLM-Solver** — 外推连续去噪模型预测的变化，增强位置之间的反馈，并把评估集中在词元相互影响较强的噪声区间。沿用预训练权重，公开代码实现采样。
- **StepTune** — 在总步数固定时选择去噪器的调用时刻，比较不同时间网格的生成质量。
- **FastDiSS** — 训练时扰动自条件输入，模拟少步采样产生的误差，提高条件生成的稳定性。
- **DLM-One** — 在词嵌入或单纯形空间做分数蒸馏，把多步教师压缩为单步序列生成器。
- **DiffuSeq-v2** — 在词嵌入空间引入软吸收态，并用扩散常微分方程求解器加快条件生成。
- **SSD-2** — 在生成时组合小型任务专用扩散模型与较大的通用扩散语言模型。
- **Stopping Criteria** — 估计生成何时趋于稳定，在 Plaid、SSD 和 CDCD 上验证自适应提前停止。

</details>

<a id="topic-evaluation"></a>

## 评测与分析

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Representing Text for Continuous Diffusion Language Models](https://arxiv.org/abs/2612.08555) | arXiv 2026 | — |
| [Open CDLM: A Benchmark and Library for Continuous Diffusion Language Models](https://arxiv.org/abs/2611.27536) | arXiv 2026 | [代码](https://github.com/polyadic-research/open_cdlm) |
| [Scaling and Distilling Text Embeddings for Better Diffusibility](https://arxiv.org/abs/2610.01016) | arXiv 2026 | [代码](https://github.com/la0ka1/diffusing-scaled-text-embeddings) · [权重](https://huggingface.co/la0ka1/T5Gemma-2-270M-OWTdistilled) |
| [Continuous Diffusion Scales Competitively with Discrete Diffusion for Language](https://arxiv.org/abs/2605.18530) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152067) | — |
| [TEncDM: Understanding the Properties of the Diffusion Model in the Space of Language Model Encodings](https://arxiv.org/abs/2402.19097) | [AAAI 2025](https://doi.org/10.1609/aaai.v39i23.34696) | [代码](https://github.com/M0RJIQUE/tencdm) |

<details>
<summary>逐篇导读</summary>

- **Representing Text for Continuous DLMs** — 梳理词元对齐特征、词表索引或比特表示、以及片段潜变量，区分可准确还原文本和适合生成去噪。
- **Open CDLM** — 演示重复采样同一段文本也能得到看似理想的困惑度与词熵，再从语料集合层面比较生成文本和真实文本。
- **Diffusibility** — 比较不同文本编码器形成的扩散空间，并检验小编码器能否通过蒸馏继承其几何结构。
- **RePlaid** — 更新 Plaid 架构，在对齐模型设计与计算规模的条件下比较连续和离散扩散。
- **TEncDM** — 比较预训练语言编码器表示的不同特性，检验它们对扩散文本生成的影响。

</details>

<a id="topic-applications"></a>

## 应用

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Distilled Continuous Diffusion Language Models Can Write Code in Few Steps—or One](https://arxiv.org/abs/2609.04531) | arXiv 2026 | [权重](https://huggingface.co/fredzzp/plaidq-0.7b-1step) |
| [Segment-Level Diffusion: A Framework for Controllable Long-Form Generation with Diffusion Language Models](https://arxiv.org/abs/2412.11333) | [ACL 2025](https://aclanthology.org/2025.acl-long.210/) | [代码](https://github.com/SpaceHunterInf/Segment_Level_Diffusion) |
| [Diffusion Guided Language Modeling](https://arxiv.org/abs/2408.04220) | [Findings of ACL 2024](https://aclanthology.org/2024.findings-acl.887/) | [代码](https://github.com/justinlovelace/Diffusion-Guided-LM) |
| [PLANNER: Generating Diversified Paragraph via Latent Language Diffusion Model](https://arxiv.org/abs/2306.02531) | [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fdba5e0a9b57fce03e89cc0cad0a24e9-Abstract-Conference.html) | [代码](https://github.com/apple-aiml-research/ml-planner) |
| [SeqDiffuSeq: Text Diffusion with Encoder-Decoder Transformers](https://arxiv.org/abs/2212.10325) | [NAACL 2024](https://aclanthology.org/2024.naacl-long.2/) | [代码](https://github.com/Yuanhy1997/SeqDiffuSeq) |
| [DiffuSeq: Sequence to Sequence Text Generation with Diffusion Models](https://arxiv.org/abs/2210.08933) | [ICLR 2023](https://iclr.cc/virtual/2023/poster/11561) | [代码](https://github.com/Shark-NLP/DiffuSeq) · [权重](https://drive.google.com/drive/folders/1lHPp-T-ytp-YVptiokeYK-Lth48EGQ12) |

<details>
<summary>逐篇导读</summary>

- **PlaidQ** — 对词嵌入空间的代码生成器做蒸馏，分别通过分布匹配和配对轨迹训练少步与单步学生模型。
- **SLD** — 以片段潜向量表示长文本，在片段层引导扩散，再自回归生成各片段的词元。
- **DGLM** — 用引导式潜扩散生成计划，再用计划控制自回归文本生成器的输出属性。
- **PLANNER** — 用潜扩散规划多样化段落，再以语言解码器将计划展开成文本。
- **SeqDiffuSeq** — 将编码器－解码器、自条件与自适应噪声日程用于条件序列生成。
- **DiffuSeq** — 固定源句，对目标序列的词向量去噪，用同一架构处理多种文本转换任务。

</details>
