# 离散扩散

[English](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [中文首页](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [Models / 模型](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) · [Evaluation / 评测](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation)

加噪后的状态是词元编号、掩码或其他离散取值。

[基础理论与目标函数 (17)](#topic-foundations) · [模型家族与预训练 (44)](#topic-models) · [对齐、蒸馏与推理训练 (47)](#topic-training) · [采样与推理系统 (115)](#topic-inference) · [评测与分析 (16)](#topic-evaluation) · [应用 (13)](#topic-applications)

<a id="topic-foundations"></a>

## 基础理论与目标函数

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Reveal Policies in Diffusion Language Models](https://arxiv.org/abs/2612.37904) | arXiv 2026 | — |
| [Rethinking Tokenization for Discrete Diffusion Language Models](https://arxiv.org/abs/2612.33198) | arXiv 2026 | — |
| [Finite-Round Theory of Discrete Diffusion: Dependency Depth and Space-Time Information Bounds](https://arxiv.org/abs/2612.09773) | AAAI 2027 | — |
| [A Minimal Masked Diffusion Language Model as an Associative Memory](https://arxiv.org/abs/2611.36479) | arXiv 2026 | — |
| [SemanticDLM+: Improving Diffusion LLMs through Bias-variance Trade-off in Transition Kernel Design](https://arxiv.org/abs/2606.15327) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149281) | — |
| [The Diffusion Duality](https://arxiv.org/abs/2506.10892) | [ICML 2025](https://proceedings.mlr.press/v267/sahoo25a.html) | [代码](https://github.com/s-sahoo/duo) · [权重](https://huggingface.co/s-sahoo/duo) |
| [Generalized Interpolating Discrete Diffusion](https://arxiv.org/abs/2503.04482) | [ICML 2025](https://proceedings.mlr.press/v267/von-rutte25a.html) | [代码](https://github.com/dvruette/gidd) · [权重](https://huggingface.co/dvruette/gidd-base-p_unif-0.1) |
| [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) | [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb0b13cc515724ab8015bc978fdde0ad-Abstract-Conference.html) | [代码](https://github.com/kuleshov-group/mdlm) · [权重](https://huggingface.co/kuleshov-group/mdlm-owt) |
| [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329) | [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/bad233b9849f019aead5e5cc60cef70f-Abstract-Conference.html) | [代码](https://github.com/google-deepmind/md4) |
| [Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data](https://arxiv.org/abs/2406.03736) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a365e37c18fb91af547a2f0012a89e98-Abstract-Conference.html) | [代码](https://github.com/ML-GSAI/RADD) · [权重](https://huggingface.co/JingyangOu/radd-lambda-dce) |
| [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834) | [ICML 2024](https://proceedings.mlr.press/v235/lou24a.html) | [代码](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion) · [权重](https://huggingface.co/louaaron/sedd-medium) |
| [A Reparameterized Discrete Diffusion Model for Text Generation](https://arxiv.org/abs/2302.05737) | [COLM 2024](https://proceedings.colm.cc/paper_files/paper/2024/hash/2ea07a4acbf7e38913062fd69a70805f-Abstract-Conference.html) | [代码](https://github.com/hkunlp/reparam-discrete-diffusion) |
| [A Continuous Time Framework for Discrete Denoising Models](https://arxiv.org/abs/2205.14987) | [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b5b528767aa35f5b1a60fe0aaeca0563-Abstract-Conference.html) | [代码](https://github.com/andrew-cr/tauLDR) |
| [Autoregressive Diffusion Models](https://arxiv.org/abs/2110.02037) | [ICLR 2022](https://openreview.net/forum?id=Lm8T39vLDTE) | [代码](https://github.com/google-research/google-research/tree/master/autoregressive_diffusion) |
| [Beyond In-Place Corruption: Insertion and Deletion In Denoising Probabilistic Models](https://arxiv.org/abs/2107.07675) | [ICML 2021 INNF+ workshop](https://openreview.net/forum?id=cAsVBUe1Rnj) | [代码](https://github.com/google-research/google-research/tree/master/d3pm/insertdelete) |
| [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006) | [NeurIPS 2021](https://papers.nips.cc/paper_files/paper/2021/hash/958c530554f78bcd8e97125b70e6973d-Abstract.html) | [代码](https://github.com/google-research/google-research/tree/master/d3pm) |
| [Argmax Flows and Multinomial Diffusion: Learning Categorical Distributions](https://arxiv.org/abs/2102.05379) | [NeurIPS 2021](https://papers.nips.cc/paper_files/paper/2021/hash/67d96d458abdef21792e6d8e590244e7-Abstract.html) | [代码](https://github.com/didriknielsen/argmax_flows) |

<details>
<summary>逐篇导读</summary>

- **Reveal Policies** — 刻画在条件分布不相容时，同一掩码词元预测如何因揭示策略不同而产生不同答案分布，并在模型评估预算下优化最终效用。
- **Rethinking Tokenization** — 按相互作用阶数分解并行采样的因子化误差，指出等长度无损分词仍可能具有不同条件依赖，并比较 BPE、WordPiece、Unigram 与 WPMI 合并策略。
- **Finite-Round Theory of Discrete Diffusion** — 将连续时间跨度与顺序去噪轮数分开，分析分层依赖及局部采样器跨图割传递信息的限制。
- **Associative Memory** — 以单层去噪器和二进制训练序列分析：给定部分可见词元时，掩码扩散何时会像联想记忆一样取回训练样本。
- **SemDLM+** — 研究语义邻域转移核，并引入全局转移与采样惩罚以保持多样性。
- **Duo** — 建立均匀离散扩散与底层高斯过程的联系，用于课程训练与一致性蒸馏。
- **GIDD** — 推广前向转移核，支持已填入词元在后续步骤被替换。
- **MDLM** — 推导简化的掩码预测损失，并在逆向步骤中直接保留可见词元。
- **MD4** — 将掩码扩散目标化为加权交叉熵，并推导依赖词元类别的掩码日程。
- **RADD** — 将吸收态扩散的分数拆为时间项和干净词元的条件分布。
- **SEDD** — 用分数熵损失学习相邻离散状态之间的概率比。
- **Reparameterized discrete diffusion** — 将逆向更新重新参数化，分别决定修改哪些位置以及填入什么词元。
- **CTDD** — 用连续时间跳跃过程描述离散符号，并推导逆向跳转率和批量跳跃采样。
- **ARDM** — 统一不依赖固定顺序的自回归与吸收态扩散，并根据生成预算安排并行更新。
- **Insertion/deletion diffusion** — 定义可计算的序列插入与删除噪声，并检验在 text8 上训练后能否修正拼写。
- **D3PM** — 比较均匀替换、吸收态和结构化转移矩阵，并在文本上验证离散扩散。
- **Multinomial Diffusion** — 用均匀类别噪声破坏字符，再学习逆向转移来生成文本。

</details>

<a id="topic-models"></a>

## 模型家族与预训练

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training](https://arxiv.org/abs/2612.37545) | arXiv 2026 | [代码](https://github.com/Rhine-AI-Lab/basil) · [权重](https://huggingface.co/collections/Rhine-AI/basil) |
| [DiffuMamba-H-8B: Efficient Diffusion Language Modeling with a Hybrid State-Space Backbone](https://arxiv.org/abs/2612.36106) | arXiv 2026 | — |
| [SelfBlock: Self-Block Diffusion for Sequence Modeling](https://arxiv.org/abs/2612.36030) | arXiv 2026 | — |
| [HALO: Hybrid Attention-Linear Block Diffusion Language Models](https://arxiv.org/abs/2612.33231) | arXiv 2026 | — |
| [DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models](https://arxiv.org/abs/2612.30417) | arXiv 2026 | — |
| [TriAD: A Tri-Mode Autoregressive-Diffusion Language Model](https://arxiv.org/abs/2612.29567) | arXiv 2026 | [代码](https://github.com/GATECH-EIC/TriAD) · [权重](https://huggingface.co/GaTech-EIC/Qwen3-8B-TriAD) |
| [Don't Restart the Loop: Carrying State in Looped Diffusion Language Models](https://arxiv.org/abs/2612.24815) | arXiv 2026 | — |
| [Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling](https://arxiv.org/abs/2612.05460) | arXiv 2026 | — |
| [Clover-35B-A3B-Preview Technical Report](https://arxiv.org/abs/2611.24636) | arXiv 2026 | [代码](https://github.com/DiffuSpace/Clover-35B-A3B-Preview) · [权重](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) |
| [Zarya: A Hybrid Autoregressive--Masked Diffusion Language Model with Flexible Training and Dual-Mode Inference](https://arxiv.org/abs/2609.19868) | arXiv 2026 | [代码](https://github.com/ai-forever/zarya) · [权重](https://huggingface.co/ai-forever/Zarya-1.7B) |
| [LLaDA MoE v2: Scaling Mixture-of-Experts Diffusion Language Models](https://arxiv.org/abs/2608.03457) | arXiv 2026 | [代码](https://huggingface.co/GSAI-ML/LLaDA-MoE-v2-30B-A3B-Base/blob/main/modeling_lladamoe_v2.py) · [权重](https://huggingface.co/GSAI-ML/LLaDA-MoE-v2-30B-A3B-Base) |
| [DiffusionGemma Technical Report](https://arxiv.org/abs/2608.00146) | arXiv 2026 | [代码](https://github.com/huggingface/transformers/tree/main/src/transformers/models/diffusion_gemma) · [权重](https://huggingface.co/google/diffusiongemma-26B-A4B-it) |
| [Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding](https://arxiv.org/abs/2607.05722) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2416/) | [代码](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B/blob/main/modeling_nemotron_labs_diffusion.py) · [权重](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B) |
| [Set Diffusion: Interpolating Token Orderings Between Autoregression and Diffusion for Fast and Flexible Decoding](https://arxiv.org/abs/2607.01775) | [ICML 2026](https://proceedings.mlr.press/v306/arriola26a.html) | [代码](https://github.com/kuleshov-group/setdlms) · [权重](https://huggingface.co/kuleshov-group/setdlm-gsm8k-smax8) |
| [Multi-Block Diffusion Language Models](https://arxiv.org/abs/2606.29215) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1971/) | [代码](https://github.com/SJTU-DENG-Lab/mbd-lms) · [权重](https://huggingface.co/SJTU-DENG-Lab/MBD-Math-SDAR-8B-Chat-b4) |
| [Nemotron-Labs-TwoTower: Diffusion Language Modeling with Pretrained Autoregressive Context](https://arxiv.org/abs/2606.26493) | arXiv 2026 | [代码](https://huggingface.co/nvidia/Nemotron-Labs-TwoTower-30B-A3B-Base-BF16/blob/main/modeling_nemotron_twotower.py) · [权重](https://huggingface.co/nvidia/Nemotron-Labs-TwoTower-30B-A3B-Base-BF16) |
| [Improved Large Language Diffusion Models](https://arxiv.org/abs/2606.25331) | arXiv 2026 | [代码](https://github.com/ML-GSAI/LLaDA) · [权重](https://huggingface.co/GSAI-ML/iLLaDA-8B-Base) |
| [Sumi: Open Uniform Diffusion Language Model from Scratch](https://arxiv.org/abs/2606.19005) | arXiv 2026 | [代码](https://github.com/tohoku-nlp/sumi) · [权重](https://huggingface.co/tohoku-nlp/sumi-7b) |
| [Dynamic Chunking for Diffusion Language Models](https://arxiv.org/abs/2605.15676) | arXiv 2026 | — |
| [Edit-Based Refinement for Parallel Masked Diffusion Language Models](https://arxiv.org/abs/2605.09603) | [ICML 2026](https://proceedings.mlr.press/v306/ren26t.html) | [代码](https://github.com/renhouxing/ME-DLM) · [权重](https://huggingface.co/renhouxing/ME-DLM-Stage3) |
| [Rethinking Token Prediction: Tree-Structured Diffusion Language Model](https://arxiv.org/abs/2604.03537) | arXiv 2026 | — |
| [LLaDA2.1: Speeding Up Text Diffusion via Token Editing](https://arxiv.org/abs/2602.08676) | arXiv 2026 | [代码](https://huggingface.co/inclusionAI/LLaDA2.1-flash/blob/main/modeling_llada2_moe.py) · [权重](https://huggingface.co/inclusionAI/LLaDA2.1-flash) |
| [Residual Context Diffusion Language Models](https://arxiv.org/abs/2601.22954) | [ICML 2026](https://proceedings.mlr.press/v306/hu26as.html) | [代码](https://github.com/yuezhouhu/residual-context-diffusion) · [权重](https://huggingface.co/yuezhouhu/RCD-LLaDA-8B-Instruct) |
| [Causal Autoregressive Diffusion Language Model](https://arxiv.org/abs/2601.22031) | arXiv 2026 | — |
| [LLaDA2.2: Enabling Agentic Diffusion Language Models via Levenshtein Editing](https://github.com/inclusionAI/LLaDA2.X/blob/main/LLaDA2_2_tech_report.pdf) | Technical report | [代码](https://huggingface.co/inclusionAI/LLaDA2.2-flash/blob/main/modeling_llada2_moe.py) · [权重](https://huggingface.co/inclusionAI/LLaDA2.2-flash) |
| [WeDLM: Reconciling Diffusion Language Models with Standard Causal Attention for Fast Inference](https://arxiv.org/abs/2512.22737) | [ICML 2026](https://proceedings.mlr.press/v306/liu26av.html) | [代码](https://github.com/Tencent/WeDLM) · [权重](https://huggingface.co/tencent/WeDLM-8B-Instruct) |
| [LLaDA2.0: Scaling Up Diffusion Language Models to 100B](https://arxiv.org/abs/2512.15745) | arXiv 2025 | [代码](https://huggingface.co/inclusionAI/LLaDA2.0-flash/blob/main/modeling_llada2_moe.py) · [权重](https://huggingface.co/inclusionAI/LLaDA2.0-flash) |
| [ReFusion: A Diffusion Large Language Model with Parallel Autoregressive Decoding](https://arxiv.org/abs/2512.13586) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/585979c057a1b30796cf317063559638-Abstract-Conference.html) | [代码](https://github.com/ML-GSAI/ReFusion) · [权重](https://huggingface.co/GSAI-ML/ReFusion) |
| [TiDAR: Think in Diffusion, Talk in Autoregression](https://arxiv.org/abs/2511.08923) | arXiv 2025 | — |
| [Variational Masked Diffusion Models](https://arxiv.org/abs/2510.23606) | arXiv 2025 | — |
| [Soft-Masked Diffusion Language Models](https://arxiv.org/abs/2510.17206) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ac6bd5acdf0c9446389e56e919f62ff0-Abstract-Conference.html) | [代码](https://github.com/IBM/soft-masked-diffusion-language-models) |
| [Next Semantic Scale Prediction via Hierarchical Diffusion Language Models](https://arxiv.org/abs/2510.08632) | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b3d7aafe5f36995a8320059a858e4b9-Abstract-Conference.html) | [代码](https://github.com/zhouc20/HDLM) |
| [SDAR: A Synergistic Diffusion-AutoRegression Paradigm for Scalable Sequence Generation](https://arxiv.org/abs/2510.06303) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.1110/) | [代码](https://github.com/JetAstra/SDAR) · [权重](https://huggingface.co/JetLM/SDAR-8B-Chat) |
| [Fast-dLLM v2: Efficient Block-Diffusion LLM](https://arxiv.org/abs/2509.26328) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d0865cbe51d35ec322f9af9db7806fc7-Abstract-Conference.html) | [代码](https://github.com/NVlabs/Fast-dLLM) · [权重](https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_7B) |
| [LLaDA-MoE: A Sparse MoE Diffusion Language Model](https://arxiv.org/abs/2509.24389) | arXiv 2025 | [代码](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct/blob/main/modeling_lladamoe.py) · [权重](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct) |
| [Sequential Diffusion Language Models](https://arxiv.org/abs/2509.24007) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2288/) | [代码](https://github.com/OpenGVLab/SDLM) · [权重](https://huggingface.co/OpenGVLab/SDLM-32B-D4) |
| [Any-Order Flexible Length Masked Diffusion](https://arxiv.org/abs/2509.01025) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4364fbe773a77fb373df5c7f1d4cbb53-Abstract-Conference.html) | [代码](https://github.com/brianlck/FlexMDM) |
| [Dream 7B: Diffusion Large Language Models](https://arxiv.org/abs/2508.15487) | arXiv 2025 | [代码](https://github.com/DreamLM/Dream) · [权重](https://huggingface.co/Dream-org/Dream-v0-Base-7B) |
| [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7ede97c3e082c6df10a8d6103a2eebd2-Abstract-Conference.html) | [代码](https://github.com/kuleshov-group/bd3lms) · [权重](https://huggingface.co/kuleshov-group/bd3lm-owt-block_size16) |
| [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html) | [代码](https://github.com/ML-GSAI/LLaDA) · [权重](https://huggingface.co/GSAI-ML/LLaDA-8B-Base) |
| [Energy-Based Diffusion Language Models for Text Generation](https://arxiv.org/abs/2410.21357) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/535baca36883a4e0450423b26b150a48-Abstract-Conference.html) | [代码](https://github.com/MinkaiXu/Energy-Diffusion-LLM) |
| [Think While You Generate: Discrete Diffusion with Planned Denoising](https://arxiv.org/abs/2410.06264) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/cbf883a744952d4a40591271a58ab9d0-Abstract-Conference.html) | [代码](https://github.com/liusulin/DDPD) · [权重](https://huggingface.co/sulinliu/ddpd) |
| [DiffusionBERT: Improving Generative Masked Language Models with Diffusion Models](https://arxiv.org/abs/2211.15029) | [ACL 2023](https://aclanthology.org/2023.acl-long.248/) | [代码](https://github.com/Hzfinfdu/Diffusion-BERT) |
| [DiffusER: Discrete Diffusion via Edit-based Reconstruction](https://arxiv.org/abs/2210.16886) | [ICLR 2023](https://openreview.net/forum?id=nG9RF9z1yy3) | — |

<details>
<summary>逐篇导读</summary>

- **Basil 1B** — 每个 32 词元块从均匀类别噪声开始，单次前向内部重复执行五层共享核心。模型从头训练，公开代码涵盖训练与推理，基础版及 TSD 版均有实际权重。
- **DiffuMamba-H-8B** — 从头训练块掩码语言模型，采用 26 层双向 Mamba-2 与 6 层注意力。多数层保留定长递归状态，互补掩码视图与干净上下文在一次前向中监督所有块。
- **SelfBlock** — 对临近块使用分段局部干净上下文编码器，对远端分段则跨读取层共享去噪器末层 KV。训练由掩码参考文本构造远端缓存，采样复用每块最终揭示之前的状态。
- **HALO** — 通过分解式双向 DeltaNet 更新和独立的前步预测记忆，把注意力与 Gated DeltaNet 混合骨干适配为块掩码模型，并保留紧凑前缀状态。
- **DiffAR** — 双向编码掩码块，再由因果解码器逐词元生成，双流目标兼顾去噪与精确 next-token 监督。词元刷新和块刷新共享权重；输出并非完全并行。
- **TriAD** — 在冻结 AR 模型中增加可切换低秩适配器及独立归一化参数，用于离散块去噪或自推测解码，保持 AR 校验不变。公开的是适配器及归一化、嵌入和输出头，不是新主干的完整权重。
- **Carrying State in Looped DLMs** — 区分去噪器调用内部循环深度与掩码词元去噪轨迹。跨去噪步传递隐藏状态、预测或末轮循环状态，而非仅保留更新后的离散画布。
- **LaLanD** — 将吸收掩码扩散与各自独立的正、反向 RWKV-7 结合，每轮都对更新后的离散词元序列做预测。
- **Clover-35B-A3B-Preview** — 将门控 Delta 网络用于块扩散，用循环记忆读取历史，用双向注意力处理当前块。
- **Zarya** — 在同一网络中融合自回归与掩码扩散训练，支持两种解码方式。
- **LLaDA MoE v2** — 研究算力与专家分配的扩展规律，并训练总计 30B、激活 3B 参数的模型。
- **DiffusionGemma** — 用离散扩散生成每个 256 词元的块，并蒸馏去噪采样器。
- **Nemotron-Labs-Diffusion** — 联合训练自回归与扩散目标，使同一模型支持自回归、扩散和自推测解码。
- **Set Diffusion** — 用集合因果注意力训练，让参与生成的位置分组和组间顺序都可变化。
- **Multi-Block Diffusion** — 联合训练多个尚未填完的块，使并行预测能跨越块边界。
- **Nemotron-Labs-TwoTower** — 冻结预训练自回归上下文塔，为独立的扩散去噪塔提供条件。
- **iLLaDA** — 在 12T 词元上进行全双向掩码预训练，指令微调沿用同一目标。 所链接的作者代码用于推理和评测，Base 和 Instruct 均有公开权重。
- **Sumi** — 从头训练 7B 均匀替换扩散模型，采样时可以改写已经可见的词元。
- **DCDM** — 用可学习的语义分块和块级因果注意力替代固定位置的扩散块。
- **ME-DLM** — 学习用插入、删除与替换操作修订并行生成的完整草稿。
- **Tree-structured diffusion** — 以词表树节点表示中间预测，降低每一步对完整词表打分的开销。
- **LLaDA2.1** — 同时训练掩码填充与词元替换，让模型可以修改已经生成的内容。
- **RCD** — 把前序去噪步骤的中间表示作为后续预测的上下文。
- **CARD** — 将因果注意力、软尾掩码日程和基于置信度的变长并行解码结合起来。
- **LLaDA2.2** — 训练块扩散模型执行保留、替换、删除与插入，并用环境反馈优化编辑决策。
- **WeDLM** — 重排位置，使标准因果注意力也能并行去噪并复用缓存。
- **LLaDA2.0** — 将已有混合专家模型转换为块扩散模型，规模扩展到 100B 参数。
- **ReFusion** — 用扩散选择片段槽位，在槽内自回归填词，并重排已完成片段以复用缓存。
- **TiDAR** — 训练一个网络并行提出扩散候选词元，再用同一网络做自回归验证。
- **VMD** — 向掩码扩散引入隐变量，建模同步预测词元之间的依赖。
- **Soft-Masked Diffusion** — 将候选词元的加权嵌入传到下一步仍被遮盖的位置。
- **HDLM** — 沿词表语义层级去噪，从粗粒度类别逐步细化到词元。
- **SDAR** — 将已有的稠密与混合专家自回归模型转换为块内离散扩散模型。
- **Fast-dLLM v2** — 调整注意力并做块扩散微调，将自回归模型转换为可并行解码的模型。
- **LLaDA-MoE** — 从头训练使用稀疏专家路由的掩码扩散语言模型。
- **SDLM** — 在固定掩码块内按置信度确定连续子序列，每步可以输出不同数量的词元。
- **FlexMDM** — 学习插入掩码并以任意顺序填词，让模型自行决定输出长度。
- **Dream 7B** — 从自回归权重出发训练 7B 掩码扩散模型，并行预测多个缺失词元。
- **BD3-LM** — 跨块自回归生成、块内并行去噪，可按需延长输出序列。
- **LLaDA** — 从头预训练 8B 掩码扩散模型，并在指令微调中继续使用扩散目标。
- **EDLM** — 引入序列级能量函数，建模同一步去噪中多个词元之间的依赖。
- **DDPD** — 由规划器选择更新位置，再由去噪器预测这些位置的词元。
- **DiffusionBERT** — 用 BERT 逆转吸收态噪声，并根据词元的信息量安排加噪。
- **DiffusER** — 学习逆转编辑操作，使中间文本能在重建过程中改变长度。

</details>

<a id="topic-training"></a>

## 对齐、蒸馏与推理训练

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Flexible Reveal-Orders for Reinforcement Learning of Masked Diffusion Language Models](https://arxiv.org/abs/2612.35007) | arXiv 2026 | — |
| [REPRISE: Efficient Long-Context Diffusion Inference via Distillation through Reused KV Caches](https://arxiv.org/abs/2612.34146) | ICLR 2027 (accepted) | — |
| [Student Anchoring for Few-Step Distillation of Unified Masked Diffusion Models](https://arxiv.org/abs/2612.32009) | arXiv 2026 | — |
| [Joint Discrete Diffusion](https://arxiv.org/abs/2612.29437) | ICLR 2027 (accepted) | [代码](https://github.com/yhsure/joint-discrete-diffusion) · [权重](https://github.com/yhsure/joint-discrete-diffusion/releases/tag/v1.0.1) |
| [Focused Diffusion: Improving Diffusion Vision-Language Models through Modality-Aware Masking](https://arxiv.org/abs/2612.27166) | arXiv 2026 | — |
| [Fast Block Diffusion Training via Multi-Mask Context Sharing](https://arxiv.org/abs/2612.26899) | arXiv 2026 | — |
| [Teaching Masked Diffusion Language Models to Say Nothing](https://arxiv.org/abs/2612.16095) | arXiv 2026 | [代码](https://github.com/JDevasier/token-abstention-training) · [权重](https://huggingface.co/anon-2027-tat/iLLaDA-8B-Instruct-TAT) |
| [The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse](https://arxiv.org/abs/2612.13531) | arXiv 2026 | [代码](https://github.com/Perseus037/FoldBlock) |
| [cd1: Reinforcing Causal Diffusion Language Models with Exact Likelihood Policy Optimization over Contiguous Parallel Decoding](https://arxiv.org/abs/2612.11346) | arXiv 2026 | — |
| [The Canvas Reads the Tail: Diagnosing and Fixing Stopping in Masked-Diffusion VLMs for Table-to-LaTeX](https://arxiv.org/abs/2612.08794) | arXiv 2026 | — |
| [Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor](https://arxiv.org/abs/2612.07364) | arXiv 2026 | [代码](https://github.com/Fenghaibo-git/ReAnchor) |
| [Distilling Language Knowledge Across Generative Processes](https://arxiv.org/abs/2612.03006) | arXiv 2026 | — |
| [Looking Back to Forget: Self-Anchored Unlearning Along the Generation Trajectory of Diffusion Language Models](https://arxiv.org/abs/2612.02055) | arXiv 2026 | — |
| [Sampler Drift and Learning Error in Self-Distilled Masked Diffusion Language Models](https://arxiv.org/abs/2611.39463) | arXiv 2026 | — |
| [DiCALM: Converting Autoregressive Convolution-Attention Language Models into Discrete Diffusion Language Models](https://arxiv.org/abs/2611.33919) | EACL 2027 (accepted) | — |
| [Rethinking Knowledge Distillation for Diffusion Language Models](https://arxiv.org/abs/2611.33670) | arXiv 2026 | — |
| [TAP: Policy Interfaces for Diffusion Language Models](https://arxiv.org/abs/2611.30406) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2623/) | — |
| [ReMaRL: Learning to Unmask and Remask in Frozen Diffusion Language Models](https://arxiv.org/abs/2611.22576) | arXiv 2026 | [代码](https://github.com/EgorShibaev/remarl) |
| [Temporal Self-Distillation: Faster Inference in Discrete Diffusion Language Models](https://arxiv.org/abs/2609.15177) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | — |
| [OPTD: On-Policy Transition Distillation with Consistency-Guided Adaptive Compression for Few-Step Diffusion Language Models](https://arxiv.org/abs/2608.02942) | AAAI 2027 | — |
| [Trace-Based On-Policy Distillation for Masked Diffusion Language Models](https://arxiv.org/abs/2607.16872) | arXiv 2026 | — |
| [Mask-Aware Policy Gradients for Diffusion Language Models](https://arxiv.org/abs/2607.15200) | COLM 2026 | [代码](https://github.com/Haran71/mask-aware-policy-gradients) |
| [DiPOD: Diffusion Policy Optimization without Drifting Apart](https://arxiv.org/abs/2606.13795) | arXiv 2026 | [代码](https://github.com/Astro-Eric/DiPOD-release) |
| [Forward-Free Diffusion Language Models with BPTT-Free Looped Refinement](https://arxiv.org/abs/2606.08357) | arXiv 2026 | — |
| [Data-Efficient Autoregressive-to-Diffusion Language Models via On-Policy Distillation](https://arxiv.org/abs/2606.06712) | arXiv 2026 | [代码](https://github.com/divelab/OPDLM) · [权重](https://huggingface.co/divelab/OPDLM-0.6B) |
| [Beyond Mode-Seeking RL: Trajectory-Balance Post-Training for Diffusion Language Models](https://arxiv.org/abs/2605.13935) | arXiv 2026 | — |
| [Don't Retrain, Align: Adapting Autoregressive LMs to Diffusion LMs via Representation Alignment](https://arxiv.org/abs/2605.06885) | arXiv 2026 | [代码](https://github.com/pengzhangzhi/Open-dLLM) · [权重](https://huggingface.co/fredzzp/open-dcoder-0.5B) |
| [Consistent Diffusion Language Models](https://arxiv.org/abs/2605.00161) | [ICML 2026](https://proceedings.mlr.press/v306/amin26a.html) | — |
| [Turning the TIDE: Cross-Architecture Distillation for Diffusion Large Language Models](https://arxiv.org/abs/2604.26951) | arXiv 2026 | [代码](https://github.com/PKU-YuanGroup/TIDE) · [权重](https://huggingface.co/TIDE-dllm/distill-LLaDA2-TIDE_Cross) |
| [TRIMS: Trajectory-Ranked Instruction Masked Supervision for Diffusion Language Models](https://arxiv.org/abs/2604.00666) | arXiv 2026 | — |
| [Reinforcement Learning for Diffusion LLMs with Entropy-Guided Step Selection and Stepwise Advantages](https://arxiv.org/abs/2603.12554) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154650) | [代码](https://github.com/vishnutez/egspo-dllm-rl) · [权重](https://huggingface.co/fatemehdoudi97/egspo-llada-8b) |
| [Scaling Beyond Masked Diffusion Language Models](https://arxiv.org/abs/2602.15014) | [ICML 2026](https://proceedings.mlr.press/v306/sahoo26a.html) | [代码](https://github.com/s-sahoo/scaling-dllms) |
| [Loop-Distill: Refining Information Flow in Diffusion Language Models](https://www.preprints.org/manuscript/202612.2527) | Preprints.org (preprint) 2026 | — |
| [Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective](https://arxiv.org/abs/2512.03759) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0907335ecf28faf15be54485dbcbe70e-Abstract-Conference.html) | [代码](https://github.com/ML-GSAI/ESPO) · [权重](https://huggingface.co/GSAI-ML/ESPO-MATH) |
| [SPG: Sandwiched Policy Gradient for Masked Diffusion Language Models](https://arxiv.org/abs/2510.09541) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2a2de7a4dcda5c6aac2db8cd771e6a47-Abstract-Conference.html) | [代码](https://github.com/facebookresearch/SPG) |
| [Enhancing Reasoning for Diffusion LLMs via Distribution Matching Policy Optimization](https://arxiv.org/abs/2510.08233) | [ICML 2026](https://proceedings.mlr.press/v306/zhu26o.html) | [代码](https://github.com/yuchen-zhu-zyc/DMPO) |
| [Training Optimal Large Diffusion Language Models](https://arxiv.org/abs/2510.03280) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152102) | [代码](https://github.com/JinjieNi/Quokka) · [权重](https://huggingface.co/datasets/MDGA-2/quokka_ckpts/tree/main/compute_constrained_scaling_law_runs) |
| [Advancing Reasoning in Diffusion Language Models with Denoising Process Rewards](https://arxiv.org/abs/2510.01544) | [ACL 2026](https://aclanthology.org/2026.acl-long.1978/) | — |
| [Inpainting-Guided Policy Optimization for Diffusion Large Language Models](https://arxiv.org/abs/2509.10396) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0ac8748d8afc0745c30150f1a2076c72-Abstract-Conference.html) | — |
| [Blockwise SFT for Diffusion Language Models: Reconciling Bidirectional Attention and Autoregressive Decoding](https://arxiv.org/abs/2508.19529) | arXiv 2025 | [代码](https://github.com/Bowen-Sun-0728/Blockwise-SFT) |
| [MDPO: Overcoming the Training-Inference Divide of Masked Diffusion Language Models](https://arxiv.org/abs/2508.13148) | arXiv 2025 | [代码](https://github.com/autonomousvision/mdpo) |
| [wd1: Weighted Policy Optimization for Reasoning in Diffusion Language Models](https://arxiv.org/abs/2507.08838) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f381114cf5aba4e45552869863deaaa7-Abstract-Conference.html) | [代码](https://github.com/xiaohangt/wd1) |
| [LLaDA 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models](https://arxiv.org/abs/2505.19223) | [ACL 2026](https://aclanthology.org/2026.acl-long.524/) | [代码](https://github.com/ML-GSAI/LLaDA/blob/main/generate.py) · [权重](https://huggingface.co/GSAI-ML/LLaDA-1.5) |
| [Reinforcing the Diffusion Chain of Lateral Thought with Diffusion Language Models](https://arxiv.org/abs/2505.10446) | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/dffd1c523512e557f4e75e8309049213-Abstract-Conference.html) | [代码](https://github.com/maple-research-lab/LLaDOU) · [权重](https://huggingface.co/maple-research-lab/LLaDOU-v0-Math) |
| [d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning](https://arxiv.org/abs/2504.12216) | [NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/52190a0362148d179f1cbd9080956872-Abstract-Conference.html) | [代码](https://github.com/dllm-reasoning/d1) |
| [Scaling up Masked Diffusion Models on Text](https://arxiv.org/abs/2410.18514) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ce1c1ff5d94079dea348a2317a889281-Abstract-Conference.html) | [代码](https://github.com/ML-GSAI/SMDM) · [权重](https://huggingface.co/nieshen/SMDM) |
| [Scaling Diffusion Language Models via Adaptation from Autoregressive Models](https://arxiv.org/abs/2410.17891) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/0fa81c3f0d57f95b8776de3a248ef0ed-Abstract-Conference.html) | [代码](https://github.com/HKUNLP/DiffuLLaMA) · [权重](https://huggingface.co/diffusionfamily/diffullama-gsm) |

<details>
<summary>逐篇导读</summary>

- **Flexible Reveal-Orders** — 把掩码序列精确对数似然梯度视为揭示顺序后验上的平均，以置信度分布在均匀顺序与单条轨迹的代理目标间插值，用于强化学习。
- **REPRISE** — 用稠密教师蒸馏采用稀疏注意力和 KV 复用的掩码扩散学生。选择性回放只重建所选后续块损失依赖的缓存计算，推理分别调度提示与生成缓存刷新。
- **Student Anchoring** — 统一掩码图文模型少步蒸馏中，用随学生演化的轻量统计估计器替代独立全参数辅助模型，并分析跨任务迁移。
- **JoDD** — 给冻结的扩散主干加上低秩线性链条件随机场头，对缺失的离散词元联合采样。用一次揭示所有缺失位置的目标训练该头；作者公开训练和采样代码，另有头部检查点，并非新的主干权重。
- **Focused Diffusion** — 用自回归教师估计词元的多模态重要性，提高相应目标的掩码概率；验证离散块扩散 VLM 转换及专用任务微调。
- **Multi-Mask Training** — 在一次稀疏注意力前向中，让同一离散词元序列的多个独立掩码副本共享干净上下文。副本之间不可互相注意；以每个上下文见到更多掩码，换取较少的不同序列。
- **Token Abstention Training** — 让掩码模型在不用填写的位置输出空词元，从而不改变画布长度也能填充稀疏模板。
- **FoldBlock** — 分析关联事实跨块后出现的反向推断失败。微调用单流反向视图，推理时保留原分块因果解码器和前缀缓存。
- **cd1 / ELPO** — 因果扩散每次连续提交一段词元，不跳过左侧未定位置；在同一解码策略下使用精确轨迹似然进行强化学习。
- **Canvas-Decoupled Tail** — 发现掩码画布的长度会偏置 LLaDA-V 表格转 LaTeX 的停止位置；用随机化训练填充长度来纠正，不改解码器。
- **ReAnchor** — 把自回归检查点迁移到分块扩散时，保留首块中一个只关注自身的锚点。作者实现包含复现实验与评测脚本。
- **CrossDLM** — 对学生补全的候选序列用因果教师评分，给可见掩码两侧上下文的学生提供训练信号。
- **SATU** — 用冻结模型在轨迹前段、掩码更多时的预测作为遗忘训练目标，在 LLaDA 和 Dream 上验证。
- **Sampler Drift** — 把独立并行提交带来的分布偏移和拟合自生成语料的误差分开衡量；多轮自蒸馏会改变结束词元的位置。
- **DiCALM** — 通过双向卷积与自回归、扩散联合训练，将 LFM2 系列混合架构转成掩码扩散模型。
- **Rethinking dLM Distillation** — 先用教师样本做离策略训练，再沿学生自身轨迹蒸馏，用教师置信度调整权重，并约束蒸馏目标的变化。
- **TAP-DiLM** — 在回答文本逐步去噪时，让带类型的策略槽或独立预测头决定回答、等待还是澄清，并对比这些接口。
- **ReMaRL** — 冻结语言模型，用最终答案奖励训练轻量策略选择揭示、保留或重新掩码的位置。
- **TSD** — 沿学生采样的离散去噪轨迹，将早期预测蒸馏到同一模型提交词元时的分布，用于提升激进并行解码。
- **OPTD** — 从学生轨迹采集掩码状态，把不改变教师续跑结果的最长一段未来动作压缩成一个学生步。v2 分开报告前向次数减少与多次训练平均准确率小幅下降。
- **Trace-based on-policy distillation** — 沿学生自身的去噪轨迹对齐教师预测，用反向 KL 散度做蒸馏。
- **Mask-aware policy gradients** — 分别对选择词元值和选择掩码位置这两种决策计算策略梯度。
- **DiPOD** — 在策略更新中穿插自蒸馏，分别在语言与控制任务上检验该方法。
- **FReDA** — 无需预设前向加噪过程，也无需沿整个循环反传，即可学习迭代修订。
- **OPDLM** — 在学生采样出的去噪轨迹上接受教师监督，把自回归模型转换为扩散语言模型。
- **TraFL** — 以冻结策略为参考，通过轨迹平衡保留多个能获得奖励的解法。
- **REPR-ALIGN** — 将掩码扩散学生的中间表征与预训练自回归教师对齐，以复用原有语言表征。
- **CDLM** — 训练同一个去噪器，让不同精确随机桥接路径下的预测在期望上一致，不需要教师或独立的一致性蒸馏阶段。
- **TIDE** — 在架构或分词器不同的去噪器间蒸馏，随噪声水平调整教师监督的权重。
- **TRIMS** — 借助自回归教师排列词元揭示顺序，为掩码监督微调提供轨迹信号。
- **EGSPO** — 根据熵选择参与策略更新的去噪步，用一步去噪估计中间优势。
- **Scaling beyond masks** — 在统一的语言模型扩展实验中比较掩码、均匀替换及其插值噪声。
- **Loop-Distill** — 只在训练时用停止梯度的教师循环复用块掩码学生的部分浅层，精炼掩码表示并将其蒸馏回推理时的单遍结构。
- **ESPO** — 把完整序列视作一个动作，用证据下界近似其似然。
- **SPG** — 在掩码扩散的策略优化中同时利用序列对数似然的上下界。
- **DMPO** — 用加权交叉熵让策略拟合经奖励重加权的目标分布。
- **Quokka** — 研究掩码扩散语言模型在算力最优与数据受限条件下的训练配置。
- **Denoising process rewards** — 估计各段去噪过程对最终答案的贡献，并据此提供过程监督。
- **IGPO** — 在采样过程中填入部分参考推理，以探索能提供有效奖励的轨迹。
- **Blockwise SFT** — 微调时保留前缀，在当前块内加噪，并隐藏后续块。
- **MDPO** — 让策略在实际生成时逐步揭示词元的状态上训练。
- **wd1** — 将策略更新改写为加权似然目标，省去对新旧策略概率比的估计。
- **LLaDA 1.5** — 降低掩码扩散偏好目标的估计方差，用偏好数据做对齐。 所列代码用于推理。
- **DCoLT** — 在 SEDD 上优化去噪轨迹，在 LLaDA 上用最终答案奖励训练解除掩码的顺序。
- **d1** — 先做掩码监督微调，再用无需价值网络的强化学习训练推理能力。
- **SMDM** — 研究掩码扩散随训练算力的扩展规律，并将无监督无分类器引导用于文本生成。
- **DiffuLLaMA** — 通过续训和逐步改变注意力掩码，把已有的 GPT-2 和 LLaMA 权重转成扩散语言模型。

</details>

<a id="topic-inference"></a>

## 采样与推理系统

[并行揭示与词元顺序 (33)](#sampling-order) · [缓存、稀疏注意力与部署 (28)](#sampling-cache) · [重新掩码与纠错 (13)](#sampling-edit) · [块大小、输出长度与停止条件 (13)](#sampling-length) · [推测解码与轨迹搜索 (18)](#sampling-search) · [蒸馏与少步采样 (5)](#sampling-fewstep) · [其他采样方法 (5)](#sampling-other)

<a id="sampling-order"></a>

### 并行揭示与词元顺序

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [DP-Diffuse: Differentially Private Inference for Masked Diffusion Language Models](https://arxiv.org/abs/2612.33609) | arXiv 2026 | [代码](https://github.com/rushil-thareja/dp-diffuse-official) |
| [Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models](https://arxiv.org/abs/2612.30508) | ICLR 2027 (accepted) | — |
| [DADR: Dependence-Aware Drafting and Revision for Sampling Text from Masked Diffusion Language Models](https://arxiv.org/abs/2612.18366) | arXiv 2026 | [代码](https://github.com/YixiaJack/dadr) |
| [From Coupling to Adaptation: Proxy Guided Test-Time Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2612.14222) | arXiv 2026 | — |
| [RIPPLE: Exploiting Token Stability Propagation for Efficient Diffusion LLM Decoding](https://arxiv.org/abs/2612.09434) | arXiv 2026 | — |
| [Training-Free Correlation-Aware Parallel Decoding for Diffusion Language Models](https://arxiv.org/abs/2612.08309) | arXiv 2026 | — |
| [Multi-Hop Attention Graph Sampling for Masked Diffusion LLMs](https://arxiv.org/abs/2612.06029) | arXiv 2026 | — |
| [Look Before You Commit: Visual-Evidence-Guided Decoding for Multimodal Diffusion Language Models](https://arxiv.org/abs/2611.31677) | arXiv 2026 | — |
| [Measured Coupling for Parallel Decoding in Diffusion Language Models](https://arxiv.org/abs/2611.08307) | arXiv 2026 | — |
| [What Makes a Good Unmasking Policy? A Controlled Study of Learned Unmasking in Diffusion Language Models](https://arxiv.org/abs/2610.31576) | arXiv 2026 | [代码](https://github.com/jinya1013/ontrack) · [权重](https://huggingface.co/jinyas/ontrack) |
| [Mean-Field Parallel Decoding for Discrete Diffusion Language Models](https://arxiv.org/abs/2606.15805) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/151707) | — |
| [Fast-dLLM++: Fréchet Profile Decoding for Faster Diffusion LLM Inference](https://arxiv.org/abs/2606.02955) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154725) | [代码](https://github.com/Ringo-Star/FastdLLM_plusplus) |
| [Attention-Based Sampler for Diffusion Language Models](https://arxiv.org/abs/2604.08564) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149963) | — |
| [Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](https://arxiv.org/abs/2604.02560) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/151486) | — |
| [DOS: Dependency-Oriented Sampler for Masked Diffusion Language Models](https://arxiv.org/abs/2603.15340) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.861/) | — |
| [Improving Sampling for Masked Diffusion Models via Information Gain](https://arxiv.org/abs/2602.18176) | [ICML 2026](https://proceedings.mlr.press/v306/yang26bx.html) | [代码](https://github.com/yks23/Information-Gain-Sampler) |
| [DAWN: Dependency-Aware Fast Inference for Diffusion LLMs](https://arxiv.org/abs/2602.06953) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153138) | [代码](https://github.com/lizhuo-luo/DAWN) |
| [FourierSampler: Unlocking Non-Autoregressive Potential in Diffusion Language Models via Frequency-Guided Generation](https://arxiv.org/abs/2601.23182) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1851/) | — |
| [Rethinking Diffusion Decoding via Structural Commitment](https://neurips.cc/virtual/2026/poster/151740) | NeurIPS 2026 | — |
| [LUGS: Latent-aware Guidance for Efficient Unmasking in Diffusion Large Language Models](https://icml.cc/virtual/2026/poster/61065) | [ICML 2026](https://proceedings.mlr.press/v306/shan26a.html) | — |
| [ConGO: Consistency-guided Optimization for Parallel Decoding in Discrete Diffusion Models](https://research.ibm.com/publications/congo-consistency-guided-optimization-for-parallel-decoding-in-discrete-diffusion-models) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | — |
| [Learning Unmasking Policies for Diffusion Language Models](https://arxiv.org/abs/2512.09106) | [ICML 2026](https://proceedings.mlr.press/v306/jazbec26a.html) | — |
| [From Bits to Rounds: Parallel Decoding with Exploration for Diffusion Language Models](https://arxiv.org/abs/2511.21103) | [ICML 2026](https://proceedings.mlr.press/v306/fu26h.html) | — |
| [Accelerating Diffusion LLM Inference via Local Determinism Propagation](https://arxiv.org/abs/2510.07081) | arXiv 2025 | [代码](https://github.com/friedrichor/LocalLeap) |
| [CreditDecoding: Accelerating Parallel Decoding in Diffusion Large Language Models with Trace Credit](https://arxiv.org/abs/2510.06133) | [ACL 2026](https://aclanthology.org/2026.acl-long.509/) | — |
| [Demystifying MaskGIT Sampler and Beyond: Adaptive Order Selection in Masked Diffusion](https://arxiv.org/abs/2510.04525) | [ICML 2026](https://icml.cc/virtual/2026/poster/68828) | — |
| [DiffuTester: Accelerating Unit Test Generation for Diffusion LLMs via Mining Structural Pattern](https://arxiv.org/abs/2509.24975) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1046/) | [代码](https://github.com/THU-Agent/DiffuTester) |
| [Enabling Approximate Joint Sampling in Diffusion LMs](https://arxiv.org/abs/2509.22738) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149410) | — |
| [Reward-Weighted Sampling: Enhancing Non-Autoregressive Characteristics in Masked Diffusion LLMs](https://arxiv.org/abs/2509.00707) | [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1754/) | — |
| [Empirical Analysis of Decoding Biases in Masked Diffusion Models](https://arxiv.org/abs/2508.13021) | [ACL 2026](https://aclanthology.org/2026.acl-long.311/) | [代码](https://github.com/NEUIR/Uncode) |
| [Accelerating Diffusion Large Language Models with SlowFast Sampling: The Three Golden Principles](https://arxiv.org/abs/2506.10848) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/08487598819cba9feca884ef0d442950-Abstract-Conference.html) | [代码](https://github.com/LiangrunFlora/Slow-Fast-Sampling) |
| [Accelerating Diffusion LLMs via Adaptive Parallel Decoding](https://arxiv.org/abs/2506.00413) | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4c7d31b2da05a17f15101db5b37a1e24-Abstract-Conference.html) | [代码](https://github.com/danielmisrael/apd) |
| [Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking](https://arxiv.org/abs/2505.24857) | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/510e22f4a2da5212a64f1591736e2eaf-Abstract-Conference.html) | — |

<details>
<summary>逐篇导读</summary>

- **DP-Diffuse** — 对每步提交的离散词元取值与位置选择分别进行差分隐私处理，并对发布的去噪轨迹进行组合记账。代码实现采样与隐私记账。
- **OSE** — 用 Plackett–Luce 策略扰动揭示排名，保持默认词元采样，汇总不同路径的答案；另在 RL rollout 中评估顺序探索。
- **DADR** — 用拟合的两两依赖代价选择同一轮提交的掩码位置，再对间隔分组的离散词元重新采样。公开实现含解码与评测；主要收益来自开放式采样，不适用于文中的贪心数学推理对比。
- **Proxy-Guided Test-Time Decoding** — 区分揭示位置的选择误差与词元取值的预测误差，用解码早期可观测的指标调整去掩码调度。
- **RIPPLE** — 当一个词元的预测连续几轮趋稳时，让附近位置（包括当前块之外）进入可提前解码的候选。
- **CAPDEC** — 选择并行提交位置时，用隐藏状态相似度得到成对惩罚，与预测置信度一起打分；不增加模型前向次数。
- **GRID** — 用注意力图上的有效电阻考虑掩码位置间的间接依赖；Dep-Bench 则改变依赖链的深度。
- **CD-APC** — 通过成对前向区分图像证据支持的置信度与语言先验产生的置信度，再据此调整提交的词元。
- **Measured Coupling** — 在单次前向传播中探测确定一个词元对其他位置的影响，指导并行更新。
- **OnTrack** — 把置信度和隐藏状态用于轻量揭掩策略；公开权重只包含用于冻结 LLaDA 和 Dream 的策略头，不含底座。
- **Mean-Field Parallel Decoding** — 根据预测分布之间的成对相互作用修正各位置的确定分数。
- **Fast-dLLM++** — 利用每步完整的置信度排序曲线选择可并行确定的词元集合。
- **Attn-Sampler** — 从注意力矩阵的列和推导去掩码顺序。
- **Dependency-Guided Parallel Decoding** — 用掩码位置间的依赖估计决定哪些词元可一起提交，并在 Dream-7B 上检验速度和质量的取舍。
- **DOS** — 由注意力矩阵估计词元间依赖，再选择本轮更新的位置。
- **Info-Gain Sampler** — 同时考虑候选位置自身的不确定性，以及揭示该位置能为其余掩码提供的信息。
- **DAWN** — 提取不同位置的依赖关系，判断哪些词元适合同时解码。
- **FourierSampler** — 从隐状态的频域结构提取局部和全局信息，用于引导采样。
- **SCCE** — 按依赖关系扩展候选词元集合，在接近闭合时成组确定词元。
- **LUGS** — 用模型隐状态引导搜索，决定下一步揭示哪些掩码位置。
- **ConGO** — 利用候选词元位置和值间的兼容性，把并行提交选择建模为两两优化问题。IBM 公开摘要报告函数评估次数，而非实际延迟。
- **Learned unmasking policies** — 用强化学习训练决定下一步揭示哪些掩码位置的策略。
- **Explore-Then-Exploit** — 从信息论角度分析并行解码轮数，并据此设定先探索后利用的采样策略。
- **LocalLeap** — 从高置信锚点向邻近位置扩展，依据预测一致性随距离衰减的规律决定并行范围。
- **CreditDecoding** — 结合历史预测和当前 logits，使稳定但置信度偏低的词元更早被揭示。
- **Adaptive Order** — 将位置选择与词元采样分开，分析自适应确定揭示顺序的方法。
- **DiffuTester** — 利用同一方法的多个单元测试共有的语法树结构，并行解码对应词元。
- **ADJUST** — 近似联合采样，以处理同一步并行揭示的多个位置之间的依赖。
- **RWS** — 用外部奖励模型引导词元选择和去掩码顺序。
- **UNCODE (PC-Sampler)** — 用位置轨迹与词元信息量先验校准基于不确定性的揭示顺序，不重新训练。作者实现包含 LLaDA 和 Dream 解码及评测；由 @passionate11 在 PR #1 提议收录。
- **SlowFast Sampling** — 根据各位置预测的确定性和跨步稳定性，在探索与快速解码之间切换。
- **APD** — 在扩散语言模型的每一步动态选择同时采样的词元数。
- **EB-Sampler** — 按熵界和目标误差容限决定一次前向传播揭示多少词元。

</details>

<a id="sampling-cache"></a>

### 缓存、稀疏注意力与部署

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Exploiting Token-Expert Affinity for Efficient Distributed DLM-MoE Inference](https://arxiv.org/abs/2612.34507) | arXiv 2026 | — |
| [Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion Language Models](https://arxiv.org/abs/2612.27657) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | [代码](https://github.com/VanHoann/dllm_project) |
| [TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models](https://arxiv.org/abs/2612.26137) | AAAI 2027 | [代码](https://github.com/mmjinn/TideCache) |
| [ChronoServe: High-Throughput Serving for Block-Diffusion Large Language Models](https://arxiv.org/abs/2612.21600) | arXiv 2026 | — |
| [Remember, but Drop the Clocks: Training-Free Denoising Residuals for Multimodal Diffusion Language Models](https://arxiv.org/abs/2612.11920) | arXiv 2026 | — |
| [Sillage: Fast Serving of Block-Diffusion Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.10463) | arXiv 2026 | — |
| [Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models](https://arxiv.org/abs/2612.07680) | arXiv 2026 | [代码](https://github.com/RISE-X-Lab/Rider) |
| [Temporal Expert Caching for Accelerating Inference in MoE Diffusion Language Models](https://arxiv.org/abs/2611.36634) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | — |
| [Flash-dLLM: IO-Aware KV Caching and Parallel Decoding for Fast, Memory-Efficient Diffusion LLMs](https://arxiv.org/abs/2609.26796) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152191) | [代码](https://github.com/VILA-Lab/Flash-dLLM) |
| [Polestar: Drift-Aware Cache Calibration and Token Commitment for Efficient Inference of Diffusion LLMs](https://arxiv.org/abs/2607.14107) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154799) | [代码](https://github.com/gt-synergy-lab/Polestar) |
| [Dynamic-dLLM: Dynamic Cache-Budget and Adaptive Parallel Decoding for Training-Free Acceleration of Diffusion LLM](https://arxiv.org/abs/2606.26120) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6cdd4ce9330025967dd1ed0bed3010f5-Abstract-Conference.html) | [代码](https://github.com/TianyiWu233/DYNAMIC-DLLM) |
| [Prefilling-dLLM: Predictive Prefilling for Long-Context Inference in Diffusion Language Models](https://arxiv.org/abs/2606.10537) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.426/) | [代码](https://github.com/menik1126/Prefilling-dLLM) |
| [Enabling KV Caching of Shared Prefix for Diffusion Language Models](https://arxiv.org/abs/2606.07571) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.116/) | [代码](https://github.com/OSSS-KU/BiCache) |
| [EntropyCache: Decoded Token Entropy Guided KV Caching for Diffusion Language Models](https://arxiv.org/abs/2603.18489) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152767) | — |
| [Singular Proxies for Adaptive Caching in Diffusion Language Models](https://arxiv.org/abs/2602.02544) | [ICML 2026](https://proceedings.mlr.press/v306/sun26ao.html) | [代码](https://github.com/wenhao728/spa-cache) |
| [Focus-dLLM: Accelerating Long-Context Diffusion LLM Inference via Confidence-Guided Context Focusing](https://arxiv.org/abs/2602.02159) | [ACL 2026](https://aclanthology.org/2026.acl-long.556/) | [代码](https://github.com/Longxmas/Focus-dLLM) |
| [FOCUS: DLLMs Know How to Tame Their Compute Bound](https://arxiv.org/abs/2601.23278) | [ICML 2026](https://proceedings.mlr.press/v306/liang26v.html) | [代码](https://github.com/sands-lab/FOCUS) |
| [Structured sparse attention for accelerating long-context diffusion language models](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1993541/full) | Frontiers in Artificial Intelligence 2026 | — |
| [Taming the Memory Footprint Crisis: System Design for Production Diffusion LLM Serving](https://arxiv.org/abs/2512.17077) | arXiv 2025 | [代码](https://github.com/chosen-ox/dLLM-Serve) |
| [Orchestrating Dual-Boundaries: An Arithmetic Intensity Inspired Acceleration Framework for Diffusion Language Models](https://arxiv.org/abs/2511.21759) | arXiv 2025 | [代码](https://github.com/PKU-SEC-Lab/ODB-dLLM) |
| [Attention Is All You Need for KV Cache in Diffusion LLMs](https://arxiv.org/abs/2510.14973) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3afaa2102fb8ea44cbadc13e45bba718-Abstract-Conference.html) | [代码](https://github.com/VILA-Lab/Elastic-Cache) |
| [Mask Tokens as Prophet: Fine-Grained Cache Eviction for Efficient dLLM Inference](https://arxiv.org/abs/2510.09309) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.170/) | — |
| [dInfer: An Efficient Inference Framework for Diffusion Language Models](https://arxiv.org/abs/2510.08666) | arXiv 2025 | [代码](https://github.com/inclusionAI/dInfer) |
| [d²Cache: Accelerating Diffusion-Based LLMs via Dual Adaptive Caching](https://arxiv.org/abs/2509.23094) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/de4f2e3b8263aff39f0dd7571a8dc4b1-Abstract-Conference.html) | [代码](https://github.com/Kamichanw/d2Cache) |
| [Sparse-dLLM: Accelerating Diffusion LLMs with Dynamic Cache Eviction](https://arxiv.org/abs/2508.02558) | arXiv 2025 | [代码](https://github.com/OpenMOSS/Sparse-dLLM) |
| [dLLM-Cache: Accelerating Diffusion Large Language Models with Adaptive Caching](https://arxiv.org/abs/2506.06295) | [ICML 2026](https://proceedings.mlr.press/v306/liu26fi.html) | [代码](https://github.com/maomaocun/dLLM-Cache) |
| [Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding](https://arxiv.org/abs/2505.22618) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5d8d4e6061c3ba96c240b7fa1ae3471d-Abstract-Conference.html) | [代码](https://github.com/NVlabs/Fast-dLLM) |
| [dKV-Cache: The Cache for Diffusion Language Models](https://arxiv.org/abs/2505.15781) | [NeurIPS 2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/db0ee27cb50dd9087b133f6e7d28a90e-Abstract-Conference.html) | [代码](https://github.com/horseee/dKV-Cache) |

<details>
<summary>逐篇导读</summary>

- **Token–Expert Affinity** — 利用词元路由相关性与专家共同激活关系，协调块扩散 MoE 的分布式专家放置、词元分配及运行时调整。
- **Phase-MoE** — 在块去噪中根据掩码数限制可用专家，并对相近去噪阶段的请求合批以复用专家。预填充阶段路由不受此限制。
- **TideCache** — 插入或删除离散词元导致位置移动时，把缓存键旋转到新位置，并刷新已经过时的内容表征。公开实现提供 DreamOn 推理，沿用已有主干权重。
- **ChronoServe** — 将提示块与去噪块合批，并在 GPU 内利用预分配的 KV 页切换块。主机在请求到达或完成时重新调度；优化的是服务吞吐，不改变离散词元状态或采样规则。
- **Denoising Residuals** — 将注意力激活传到下一去噪步，先分别去除掩码和已提交词元的进度信号；跨步复用的是激活，去噪词元状态仍是离散的。
- **Sillage** — 面向分块扩散 MoE 推理，把提交判断留在设备上，跳过 KV 已稳定的位置，并降低专家通信开销。
- **Rider** — 暂时缓存稳定位置并周期性刷新，词元发生修改后恢复局部计算，使缓存不妨碍回滚。公开实现包含解码和评测。
- **Temporal Expert Caching** — 显存放不下完整模型时，复用变化小的词元对应的专家输出，并根据上一步的路由提前加载权重。
- **Flash-dLLM** — 将缓存管理与由扩散模型自身执行的草拟和验证过程结合。
- **Polestar** — 以表示漂移同时识别过期缓存和当前可以确定的词元。
- **Dynamic-dLLM** — 结合分层缓存更新与动态置信度阈值，以提高并行解码效率。
- **Prefilling-dLLM** — 按块预填充长前缀并缓存其 KV 状态，减轻去噪时的重复编码。
- **BiCache** — 在考虑双向注意力影响的前提下，跨请求复用公共前缀的 KV 状态。
- **EntropyCache** — 用新解码词元分布中的最大熵决定何时重算 KV 缓存。
- **SPA-Cache** — 在低维奇异子空间中找出 KV 状态最需要刷新的词元。
- **Focus-dLLM** — 依据此前的置信度预测可解码区域，剪除冗余注意力并保留注意力汇聚位置。
- **FOCUS** — 根据注意力估计位置重要性，在大批量推理中把计算集中在当前可解码的位置。
- **Structured Sparse Attention** — 选择并复用几何稀疏注意力模式，在不重新训练的情况下加速 UltraLLaDA 和 Dream 的长上下文推理。
- **dLLM-Serve** — 协调激活内存、请求调度与稀疏注意力，以支持扩散大模型在线服务。
- **ODB** — 协调预填充与解码阶段的边界，减少扩散推理中的冗余计算。
- **Elastic-Cache** — 根据各层词元表示在去噪中的变化，自适应安排缓存刷新。
- **MaskKV** — 用掩码位置的查询注意力打分，为各注意力头筛选要保留的提示 KV。
- **dInfer** — 在 dLLM 推理引擎中分别实现扩散迭代、解码策略与缓存管理。
- **d²Cache** — 分两阶段选择需要更新的词元，其余位置复用已有 KV 状态。
- **Sparse-dLLM** — 追踪持续重要的词元，将动态缓存淘汰与稀疏注意力结合。
- **dLLM-Cache** — 低频刷新静态提示的 KV 缓存，对变化中的回复部分选择性更新。
- **Fast-dLLM** — 跨去噪步骤复用 KV 状态，同时并行确定多个高置信度词元。
- **dKV-Cache** — 依据词元状态的稳定性延迟写入 KV 缓存，并在去噪时选择性复用。

</details>

<a id="sampling-edit"></a>

### 重新掩码与纠错

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [MCMC-Guided Remasking for Discrete Diffusion: Bias-Controlled Parallel Inference](https://arxiv.org/abs/2612.39913) | arXiv 2026 | — |
| [When Does Blocking a Copy Repair Code in Masked Diffusion Language Models?](https://arxiv.org/abs/2612.37294) | arXiv 2026 | — |
| [Closing Performance Gap for Diffusion Language Models under Low Inference Budgets](https://arxiv.org/abs/2611.25763) | arXiv 2026 | — |
| [Learning When Diffusion Language Models Should Regenerate](https://arxiv.org/abs/2611.17320) | arXiv 2026 | [代码](https://github.com/minhaeoh/DiVR) |
| [When Should Diffusion Language Models Reconsider Their Commitments?](https://arxiv.org/abs/2611.11551) | arXiv 2026 | — |
| [Test-time Scaling for Diffusion Language Models with Frequency-Aware Remasking](https://arxiv.org/abs/2611.10486) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155012) | — |
| [CoDR: Training-Free Confidence-Drift Remasking for Diffusion Language Models](https://arxiv.org/abs/2610.08833) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1230/) | [代码](https://github.com/YueWu0301/CoDR) |
| [CORE: Context-Robust Remasking for Diffusion Language Models](https://arxiv.org/abs/2602.04096) | [ICML 2026](https://proceedings.mlr.press/v306/zhai26b.html) | [代码](https://github.com/UCF-CRCV/core) |
| [Reversible Diffusion Decoding for Diffusion Language Models](https://arxiv.org/abs/2602.00150) | arXiv 2026 | — |
| [Renoise Consistency: Unlocking Efficient Self-Correction for Diffusion Large Language Models](https://neurips.cc/virtual/2026/poster/151651) | NeurIPS 2026 | — |
| [Saber: Efficient Sampling with Adaptive Acceleration and Backtracking Enhanced Remasking for Diffusion Language Model in Code Generation](https://arxiv.org/abs/2510.18165) | [ACL 2026](https://aclanthology.org/2026.acl-long.165/) | [代码](https://github.com/zhaoyMa/Saber) |
| [Don't Settle Too Early: Self-Reflective Remasking for Diffusion Language Models](https://arxiv.org/abs/2509.23653) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5d8bc24ef15b7a808b6dc403c01583e2-Abstract-Conference.html) | [代码](https://github.com/maple-research-lab/RemeDi) · [权重](https://huggingface.co/maple-research-lab/RemeDi-Instruct) |
| [Remasking Discrete Diffusion Models with Inference-Time Scaling](https://arxiv.org/abs/2503.00307) | [NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/d877ea0dd78bdbe54830670618c1de09-Abstract-Conference.html) | [代码](https://github.com/kuleshov-group/remdm) |

<details>
<summary>逐篇导读</summary>

- **BReSC** — 用坐标级细致平衡约束词元重掩码转移，并通过陈旧性代理控制并行更新。理论偏差分析建立在理想化假设下。
- **Blocking a Copy** — 分析错误代码重掩码后被原样复制的原因，推导抑制选定位置原词元的阈值，并在明确前向预算下比较局部修补与完整重试。
- **CaRR** — 利用可编辑扩散模型已有的前向步骤重新掩码部分修改，并从历史候选中恢复词元。
- **DiVR** — 根据轨迹最终正确性训练验证器，让它决定何时重生成块以及保留哪个候选。
- **PURL** — 联合学习要修改的可见位置、要揭示的掩码位置和对应词元取值。
- **Frequency-Aware Remasking** — 用跨去噪步骤的预测频率指导测试时扩展中的重新掩码。
- **CoDR** — 在后续上下文补全后重新评估置信度，对置信度下降的词元重新掩码。
- **CORE** — 识别预测会随上下文扰动而改变的位置，并重新掩码修订。
- **RDD** — 通过解码回退和对不确定位置重新掩码，纠正过早确定的词元。
- **Renoise Consistency** — 将中间预测重新加噪，让已有解码器能够重新审视先前的决策。
- **Saber** — 按局部难度调整采样速度，并通过回溯重新掩码结构化输出中的错误。
- **RemeDi** — 通过显式训练重新掩码能力，让掩码扩散模型能主动修订已有词元。
- **ReMDM** — 推导可对已揭示词元重新掩码的采样器，适用于预训练离散扩散模型。

</details>

<a id="sampling-length"></a>

### 块大小、输出长度与停止条件

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models](https://arxiv.org/abs/2612.16437) | AAAI 2027 | [代码](https://github.com/Yumo199/Suppress-Release-Decoding) |
| [PACE-dLLM: Elastic Block Decoding via Confidence Cliff Estimation for Diffusion Language Models](https://arxiv.org/abs/2609.26249) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149141) | [代码](https://github.com/shawnluxc/PACE-dLLM) |
| [CARVE: Verified Expansion for Variable-Length Generation in Diffusion Language Models](https://arxiv.org/abs/2608.30922) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2411/) | [代码](https://github.com/wailji/CARVE) |
| [Survival-Guided Length Control for Efficient Diffusion Language Models](https://arxiv.org/abs/2608.26374) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.17/) | — |
| [Length-Adaptive Decoding for Masked Diffusion Machine Translation](https://arxiv.org/abs/2608.22274) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.623/) | [代码](https://github.com/Entropy-Valley/Entropy-Valley) · [权重](https://huggingface.co/YanZhanPKU/Entropy-Valley-LLaDA-8B-En2Zh) |
| [When to Change the Canvas? Safe Adaptive Variable-Length Decoding for Diffusion Language Models](https://aclanthology.org/2026.findings-emnlp.2224/) | Findings of EMNLP 2026 | — |
| [Predict, Don’t Iterate: Efficient Adaptive-Length Infilling for Diffusion Language Models](https://aclanthology.org/2026.emnlp-main.1053/) | EMNLP 2026 | [代码](https://github.com/Hsu1023/PILL) · [权重](https://github.com/Hsu1023/PILL/tree/main/checkpoints) |
| [Improving the Throughput of Diffusion-based Large Language Models via a Training-Free Confidence-Aware Calibration](https://arxiv.org/abs/2512.07173) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.478/) | [代码](https://github.com/juchengshen/CadLLM) |
| [Fast-Decoding Diffusion Language Models via Progress-Aware Confidence Schedules](https://arxiv.org/abs/2512.02892) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.1782/) | [代码](https://github.com/amr-mohamedd/SchED) |
| [Diffusion LLM with Native Variable Generation Lengths: Let [EOS] Lead the Way](https://arxiv.org/abs/2510.24605) | arXiv 2025 | [代码](https://github.com/maomaocun/dLLM-Var) · [权重](https://huggingface.co/maomaocun/dLLM-Var) |
| [Rainbow Padding: Mitigating Early Termination in Instruction-Tuned Diffusion LLMs](https://arxiv.org/abs/2510.03680) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/203221ce5041eddbe0800cef81bfb987-Abstract-Conference.html) | [代码](https://github.com/quasar529/rainbow-padding) · [权重](https://huggingface.co/quasar529/rainbow-padding-llada) |
| [AdaBlock-dLLM: Semantic-Aware Diffusion LLM Inference via Adaptive Block Size](https://arxiv.org/abs/2509.26432) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e2eeb89acc98e8e506d719e330cbc43a-Abstract-Conference.html) | [代码](https://github.com/lgxi24/AdaBlock-dLLM) |
| [Diffusion Language Models Know the Answer Before Decoding](https://arxiv.org/abs/2508.19982) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/daadbff4d4ea884ca3d9d389a1dfc61c-Abstract-Conference.html) | [代码](https://github.com/pixeli99/Prophet) |

<details>
<summary>逐篇导读</summary>

- **Suppress-Release Decoding** — 在去噪早期压低远端位置的置信度，后期再释放；对比全局解码的提前停止和分块解码的重复续写。公开实现包含解码和评测。
- **PACE-dLLM** — 拟合当前窗口内置信度的陡降位置，自适应确定解码块的前瞻范围。 公开实现仅用于 LLaDA 和 Dream 的推理，沿用原主干权重。
- **CARVE** — 试探性扩大画布，通过对比两种画布上的预测判断是否接受扩展。
- **Survival-Guided Length Control** — 将序列终止建模为离散时间生存过程，用于预测输出长度。
- **Entropy-Valley** — 在掩码扩散机器翻译中研究基于熵的揭示顺序与目标长度选择。
- **SACD** — 保守调整输出画布，减少对去噪轨迹中已稳定区域的干扰。
- **PILL** — 用探针估计缺口所需的词元数，以支持无需预设长度的文本填充。
- **CadLLM** — 根据块内置信度调整解码块大小、每步揭示量和确定词元的阈值。
- **SchED** — 汇总输出区间的 logit 间隔，决定何时提前结束去噪。
- **dLLM-Var** — 训练模型准确预测序列结束标记，同时保留双向块生成。
- **Rainbow Padding** — 轮换不同的填充词元，缓解序列结束标记概率过高的问题。
- **AdaBlock-dLLM** — 根据词元置信度的波动区间调整半自回归解码的块大小。
- **Prophet** — 检测答案是否已提前收敛，以决定何时一次确定剩余词元。

</details>

<a id="sampling-search"></a>

### 推测解码与轨迹搜索

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [SoloSpec: Turning Any LLM into Its Own Diffusion Drafter](https://arxiv.org/abs/2612.23239) | arXiv 2026 | — |
| [Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models](https://arxiv.org/abs/2612.13589) | arXiv 2026 | — |
| [LoopD: Diffusion Drafting for Looped Language Models](https://arxiv.org/abs/2612.03418) | arXiv 2026 | — |
| [Trajectory-Level Speculative Decoding for Diffusion Language Models](https://arxiv.org/abs/2608.27514) | [ICML 2026](https://proceedings.mlr.press/v306/pan26e.html) | — |
| [BlockBatch: Multi-Scale Consensus Decoding for Efficient Diffusion Language Model Inference](https://arxiv.org/abs/2605.29233) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1492/) | [代码](https://github.com/Laurence-Wu/BlockBatch) |
| [Free Lunch for Pass@k? Low Cost Diverse Sampling for Diffusion Language Models](https://arxiv.org/abs/2603.04893) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/148432) | [代码](https://github.com/sean-lamont/odd) |
| [dVoting: Fast Voting for dLLMs](https://arxiv.org/abs/2602.12153) | arXiv 2026 | [代码](https://github.com/fscdc/dVoting) |
| [UnMaskFork: Test-Time Scaling for Masked Diffusion via Deterministic Action Branching](https://arxiv.org/abs/2602.04344) | [ICML 2026](https://proceedings.mlr.press/v306/misaki26a.html) | — |
| [Efficient Test-Time Scaling via Hierarchical Search and Self-Verification for Discrete Diffusion Language Models](https://arxiv.org/abs/2602.01842) | [ICML 2026](https://icml.cc/virtual/2026/poster/64102) | [代码](https://github.com/viiika/Prism) |
| [Improving Diffusion Language Model Decoding through Joint Search in Generation Order and Token Space](https://arxiv.org/abs/2601.20339) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.24/) | — |
| [LoPA: Scaling dLLM Inference via Lookahead Parallel Decoding](https://arxiv.org/abs/2512.16229) | arXiv 2025 | [代码](https://github.com/SJTU-DENG-Lab/LoPA) |
| [Beyond Confidence: Adaptive and Coherent Decoding for Diffusion Language Models](https://arxiv.org/abs/2512.02044) | [ICML 2026](https://proceedings.mlr.press/v306/chen26ci.html) | — |
| [Lookahead Unmasking Elicits Accurate Decoding in Diffusion Language Models](https://arxiv.org/abs/2511.05563) | [ICML 2026](https://icml.cc/virtual/2026/poster/64337) | — |
| [Self Speculative Decoding for Diffusion Large Language Models](https://arxiv.org/abs/2510.04147) | arXiv 2025 | — |
| [Self-Speculative Masked Diffusions](https://arxiv.org/abs/2510.03929) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c87c05d73d61cf5b636293e9284bdd80-Abstract-Conference.html) | — |
| [Free Draft-and-Verification: Toward Lossless Parallel Decoding for Diffusion Large Language Models](https://arxiv.org/abs/2510.00294) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153859) | [代码](https://github.com/cychomatica/FreeDave) |
| [Structuring The Future: Diffusion LLM Speculative Decoding via Calibrated Draft Graphs](https://arxiv.org/abs/2509.18085) | [SPIGM Workshop at ICML 2026](https://spigmworkshop2026.github.io/papers/) | — |
| [Wide-In, Narrow-Out: Revokable Decoding for Efficient and Effective DLLMs](https://arxiv.org/abs/2507.18578) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/435cce71b4007699041dfffa4f034079-Abstract-Conference.html) | [代码](https://github.com/Feng-Hong/WINO-DLLM) |

<details>
<summary>逐篇导读</summary>

- **SoloSpec** — 开启注意力 LoRA 后以双向方式起草一块离散词元，再关掉 LoRA，用同一冻结主干和缓存做因果校验。扩散用于起草，不替换验证模型的输出分布。
- **ReTrace** — 把一条去噪轨迹后期显现的证据用于另一条轨迹的早期干预，再在不看参考答案的条件下筛选候选。
- **LoopD** — 用低秩参数把浅层循环改成离散扩散草稿器，在深层循环验证先前词元时并行起草后续块；目标解码仍是自回归。
- **Trajectory-Level SD** — 以多词元更新轨迹为投机对象，同时考虑更新位置与揭示顺序。
- **BlockBatch** — 并行运行块大小不同的解码轨迹，并利用各轨迹间的预测互补性。
- **Low-Cost Diverse Sampling** — 在批内使中间样本远离此前样本的特征，提升多样性。
- **dVoting** — 比较同一提示的多个样本，对各样本预测有分歧的位置重新细化。
- **UnMaskFork** — 将去掩码轨迹组织为搜索树，并用蒙特卡洛树搜索探索。
- **LLaDA-S** — 通过分层搜索与验证在多条去噪轨迹间分配测试时计算。
- **Order-Token Search** — 联合搜索去掩码顺序和词元取值，用估计似然剪枝生成轨迹。
- **LoPA** — 并行探索多个词元填充顺序，选择后续并行空间更大的分支。
- **Coherent Contextual Decoding** — 借助历史上下文估计词元边缘分布，及早排除不连贯的解码路径。
- **Lookahead Unmasking** — 提出多条去掩码路径，并按序列不确定性选择后续轨迹。
- **SSD** — 由同一个扩散模型起草并验证多个位置的更新。
- **Self-Speculative Masked Diffusions** — 在最后一层注意力中使用因果掩码，以草拟并验证多个掩码位置的联合预测。
- **FreeDave** — 将对未来位置的预测当作草稿，在后续扩散步骤中自行验证。
- **Spiffy** — 离线校准草稿图、在线剪枝，以实现块扩散模型的自投机解码。
- **WINO** — 并行起草多个位置，再利用双向上下文验证预测，对可疑词元重新掩码。

</details>

<a id="sampling-fewstep"></a>

### 蒸馏与少步采样

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [SPEED: Sharpened-Teacher Distillation for Parallel Decoding of Diffusion Language Models](https://icml.cc/virtual/2026/poster/62409) | [ICML 2026](https://proceedings.mlr.press/v306/shen26z.html) | — |
| [dParallel: Learnable Parallel Decoding for dLLMs](https://arxiv.org/abs/2509.26488) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/57250222014c35949476f3f272c322d2-Abstract-Conference.html) | [代码](https://github.com/czg1225/dParallel) · [权重](https://huggingface.co/Zigeng/dParallel-LLaDA-8B-instruct) |
| [Learning to Parallel: Accelerating Diffusion Large Language Models via Learnable Parallel Decoding](https://arxiv.org/abs/2509.25188) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86b1472b3eb0e1111cb9e496bdb3baf3-Abstract-Conference.html) | [代码](https://github.com/ims-kdks/Learning-to-Parallel-Decoding) |
| [Learnable Sampler Distillation for Discrete Diffusion Models](https://arxiv.org/abs/2509.19962) | [NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/657a088c0d3a985a2ef017240c2ad40d-Abstract-Conference.html) | [代码](https://github.com/feiyangfu/LSD) |
| [Jump Your Steps: Optimizing Sampling Schedule of Discrete Diffusion Models](https://arxiv.org/abs/2410.07761) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f00aa3e7878d109618f5edeb36e2c6d3-Abstract-Conference.html) | [代码](https://github.com/sony/jys) |

<details>
<summary>逐篇导读</summary>

- **SPEED** — 蒸馏时锐化教师分布，以扩大每步可可靠并行解码的词元集合。
- **dParallel** — 蒸馏模型本身的采样轨迹，让多个掩码位置更早达到高置信度。
- **Learn2PD** — 训练轻量过滤器，预测当前位置的词元能否保持到最终输出。
- **LSD** — 对齐多步离散扩散教师的分数轨迹，训练少步采样器。
- **Jump Your Steps** — 优化采样日程，减少并行更新多个离散变量带来的误差。

</details>

<a id="sampling-other"></a>

### 其他采样方法

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [GLUQuant: Leveraging Expert Activation Geometry for 2-Bit Diffusion MoEs](https://arxiv.org/abs/2612.40315) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | — |
| [Two-Stage Hidden-State Safety Monitoring for Masked Diffusion Language Models](https://arxiv.org/abs/2612.28745) | arXiv 2026 | — |
| [CommitQuant: Commitment-Aware Quantization for Multimodal Diffusion Language Models](https://arxiv.org/abs/2611.35760) | arXiv 2026 | — |
| [On the Importance of Hidden-State Refinement in Masked Diffusion Language Models](https://arxiv.org/abs/2611.32416) | arXiv 2026 | — |
| [Quantizing Diffusion LLMs under Parallel Decoding: Commitment Risk and the Parallelism Tax](https://arxiv.org/abs/2611.30587) | arXiv 2026 | — |

<details>
<summary>逐篇导读</summary>

- **GLUQuant** — 依据 DiffusionGemma 专家 gate/up 的共享激活子空间与各专家独立 down 投影分配量化位宽。调整的是模型权重量化，并非离散去噪状态。
- **Two-Stage Safety Monitor** — 用初始掩码画布的隐状态探针与完成后画布的第二阶段探针进行安全监测；第二阶段额外一次前向，并非实际延迟测量。
- **CommitQuant** — 校准多模态模型的量化时，优先保持全精度模型提交的位置与词元值，而不只比较特征误差。
- **CSRR** — 在相邻去噪步之间传递停止梯度的末层特征，同时保留离散的掩码词元更新。
- **DECAL** — 在带缓存的置信度阈值采样下研究 W4A4：量化会改变被迫提交的词元，也可能在首选词元不变时增加前向次数。

</details>

<a id="topic-evaluation"></a>

## 评测与分析

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Does the Denoising Trajectory Reveal the Source of Uncertainty in Diffusion Language Models?](https://arxiv.org/abs/2612.40478) | ICLR 2027 (accepted) | [代码](https://github.com/SimeonAllmendinger/soul) |
| [SpanBench: When Does Bidirectional Generation Help? Masked Diffusion for Multi-Span Infilling and Local Editing](https://arxiv.org/abs/2612.34167) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | [代码](https://github.com/moonshot-s/spanbench) |
| [When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving](https://arxiv.org/abs/2612.29041) | arXiv 2026 | — |
| [Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness](https://arxiv.org/abs/2612.28946) | arXiv 2026 | — |
| [Where, When, and How to Steer Diffusion Language Models](https://arxiv.org/abs/2612.11158) | arXiv 2026 | — |
| [Separating Rate from Signal in Per-Token Masking Schedules in Diffusion Language Models](https://arxiv.org/abs/2612.07723) | NeurIPS 2026 PriGM Workshop | — |
| [Coordination or Conditioning? What Parallel Decoding Loses in Diffusion Language Models](https://arxiv.org/abs/2612.06600) | arXiv 2026 | — |
| [Logical Equivariance in Diffusion Language Models](https://arxiv.org/abs/2611.39068) | arXiv 2026 | — |
| [Pitfalls of Dependency-Ready Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2611.33823) | arXiv 2026 | — |
| [How Much Dependency Can a Marginal Rule See? Total Correlation in Diffusion LM Parallel Decoding](https://arxiv.org/abs/2611.31990) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | [代码](https://github.com/DovudAsadov/dllm-total-correlation) |
| [The Answer Is Not the State: Trajectory-Level Corrigibility in Diffusion Language Models](https://arxiv.org/abs/2611.29937) | arXiv 2026 | — |
| [Revisiting the 16x Pretraining Compute Gap between Diffusion and Autoregressive Language Models](https://arxiv.org/abs/2610.17590) | arXiv 2026 | — |
| [Subliminal Clocks: Latent Time Modelling in Diffusion Language Models](https://arxiv.org/abs/2607.01774) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1749/) | — |
| [ParallelBench: Understanding the Trade-offs of Parallel Decoding in Diffusion LLMs](https://arxiv.org/abs/2510.04767) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9156b0f6dfa9bbd18c79cc459ef5d61c-Abstract-Conference.html) | [代码](https://github.com/furiosa-ai/ParallelBench) |
| [Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions](https://arxiv.org/abs/2502.06768) | [ICML 2025](https://proceedings.mlr.press/v267/kim25ah.html) | — |
| [Masked Diffusion Models are Secretly Time-Agnostic Masked Models and Exploit Inaccurate Categorical Sampling](https://arxiv.org/abs/2409.02908) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/9e3b203e72c4e058de26d02a92a81844-Abstract-Conference.html) | — |

<details>
<summary>逐篇导读</summary>

- **SOUL** — 考察离散掩码画布中位置与去噪步的不确定性信号能否区分意图歧义、知识缺失等来源。公开基准及轨迹分析代码。
- **SpanBench** — 用控制长度提示及代码编辑任务，比较 Dream-Coder 多段离散掩码填充与其自回归初始化模型，区分共享名称填充和开放编辑的适用性。公开代码用于评测。
- **Stopping Semantics** — 研究 MoE 去噪批处理时冻结已完成样本如何改变其他请求的输出。区分原始词元停止行为与任务平均准确率，并对比固定批次和单样本解码。
- **Sparse Token Informativeness** — 利用后期掩码区的熵，以及某些词元提交后其余掩码位置的不确定性变化，从单次去噪中检测幻觉，不另训练检测器。
- **Diffusion Activation Steering** — 在匹配设置下对比提示、已提交和掩码位置的激活干预，将干预位置、时机和强度分开分析。
- **Per-Token Masking Schedule Controls** — 用匹配的掩码调度区分平均掩码率、权重离散程度和给具体词元分配权重三种因素。
- **Coordination vs. Conditioning** — 区分同时采样各位置的独立性损失与提交后未刷新预测的条件信息缺口，并用匹配顺序的逐位置解码作对照。
- **Logical Equivariance** — 成对构造逻辑等价的推理题，将题目呈现方式的影响与采样波动分开，再测试推理状态掩码和呈现方式随机化。
- **Dependency-Ready Audit** — 检验基于注意力的依赖式排序何时接近从左到右，并给出揭示其他词元能否改变高间隔预测的界限。
- **Total Correlation** — 测量固定位置集合的条件总相关性，检验各位置的边缘分布能解释多少依赖。作者仓库提供测量和分析代码。
- **Trajectory Corrigibility** — 对比只重掩码答案和同时重掩码推理过程：证据变化后，保留的旧推理仍可能让模型重建原答案。
- **Revisiting the compute gap** — 沿实际生成顺序估计似然，并检验架构与块大小如何影响预训练算力比较。
- **Subliminal Clocks** — 在没有显式时间步输入时，探查模型隐藏状态是否仍编码去噪时间。
- **ParallelBench** — 用可控任务改变解码并行度，测量词元依赖何时会降低准确率。
- **Train for the Worst, Plan for the Best** — 区分训练时对填词顺序的覆盖与推理时自适应选序，并在推理任务上检验。
- **Time-agnostic masked models** — 分析有限精度类别采样如何改变文本多样性、影响生成困惑度的比较。

</details>

<a id="topic-applications"></a>

## 应用

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models](https://arxiv.org/abs/2612.26721) | arXiv 2026 | [代码](https://github.com/TalOved1/RtR) |
| [TIDEmark: Joint Token Watermarking for Diffusion Language Models via Multi-Marginal Optimal Transport](https://arxiv.org/abs/2611.39168) | arXiv 2026 | [代码](https://github.com/omerlux/TIDEmark) |
| [StreamDLM: Streaming Video Understanding with Diffusion Large Language Model](https://arxiv.org/abs/2611.38688) | arXiv 2026 | — |
| [Diffuse to Compress: Leveraging Diffusion LMs for Lossless Compression](https://arxiv.org/abs/2608.11249) | arXiv 2026 | — |
| [Stoicheia: Character-Level Masked Diffusion for Ancient Greek Textual Restoration, Parsing, and Metrical Scansion](https://arxiv.org/abs/2608.07249) | arXiv 2026 | [代码](https://github.com/ericu9500/stoicheia) · [权重](https://huggingface.co/Ericu950/Stoicheia-doc_clean) |
| [Diffusion-Proof: Recipe for Formal Theorem Proving Beyond Auto-Regressive Generation](https://arxiv.org/abs/2606.19315) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1367/) | — |
| [Detect, Remask, Repair: Diffusion Editing for Faithful Summarization of Evolving Contexts](https://arxiv.org/abs/2606.12807) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1876/) | — |
| [Diffusion Language Models for Speech Recognition](https://arxiv.org/abs/2604.14001) | arXiv 2026 | — |
| [Stable-DiffCoder: Pushing the Frontier of Code Diffusion Large Language Model](https://arxiv.org/abs/2601.15892) | arXiv 2026 | [代码](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Base/blob/main/modeling_stable_diffcoder.py) · [权重](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Base) |
| [Dream-Coder 7B: An Open Diffusion Language Model for Code](https://arxiv.org/abs/2509.01142) | arXiv 2025 | [代码](https://github.com/DreamLM/Dream-Coder) · [权重](https://huggingface.co/Dream-org/Dream-Coder-v0-Base-7B) |
| [Seed Diffusion: A Large-Scale Diffusion Language Model with High-Speed Inference](https://arxiv.org/abs/2508.02193) | arXiv 2025 | — |
| [DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation](https://arxiv.org/abs/2506.20639) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1a5b00e59818e4be1c89855a8b921903-Abstract-Conference.html) | [代码](https://github.com/apple-aiml-research/ml-diffucoder) · [权重](https://huggingface.co/apple/DiffuCoder-7B-cpGRPO) |
| [Diffusion-NAT: Self-Prompting Discrete Diffusion for Non-Autoregressive Text Generation](https://arxiv.org/abs/2305.04044) | [EACL 2024](https://aclanthology.org/2024.eacl-long.86/) | [代码](https://github.com/RUCAIBox/DiffusionNAT) |

<details>
<summary>逐篇导读</summary>

- **Remask to Repair** — 用掩码重建定位可疑代码行，由学习的长度不限补全器局部修改，未通过可见测试时才回退至重写；另比较 AR 中间填充变体。
- **TIDEmark** — 用多边缘最优传输给并行生成的词元块联合添加水印，作者发布了生成与检测实现。
- **StreamDLM** — 先用门控决定是否回答，再用块扩散生成文本；视频上下文在块内固定、块间刷新。
- **Diffuse to Compress** — 用扩散语言模型选择可并行编码的符号，并评估无损文本压缩。
- **Stoicheia** — 在字符层做掩码扩散，用于残缺古希腊文本的复原，并评估结构标注任务。
- **Diffusion-Proof** — 结合整篇形式化证明生成与局部块扩散纠错。
- **Detect, Remask, Repair** — 随来源内容变化定位旧摘要中过时的片段，再重新掩码并填入更新内容。
- **Diffusion LMs for ASR** — 用离散扩散给语音识别候选文本重新打分，并将均匀状态扩散与 CTC 联合解码。
- **Stable-DiffCoder** — 在匹配实验条件下，对比块扩散与自回归续训对代码生成的影响。
- **Dream-Coder 7B** — 将代码模型改为掩码扩散，同时支持代码生成与利用两侧上下文的补全。
- **Seed Diffusion Preview** — 报告面向代码的离散扩散模型，并在编程任务上评测并行生成。
- **DiffuCoder** — 分析掩码代码模型如何选择生成顺序，并在强化学习时使用互补掩码。
- **Diffusion-NAT** — 将 BART 去噪器与迭代自提示结合，用于有条件的文本生成。

</details>
