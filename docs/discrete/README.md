# Discrete diffusion

[English](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [中文首页](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [Models / 模型](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) · [Evaluation / 评测](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation)

The noisy state is a token ID, a mask or another categorical value.

[Foundations and objectives (17)](#topic-foundations) · [Model families and pretraining (44)](#topic-models) · [Alignment, distillation and reasoning (47)](#topic-training) · [Sampling and serving (115)](#topic-inference) · [Evaluation and analysis (16)](#topic-evaluation) · [Applications (13)](#topic-applications)

<a id="topic-foundations"></a>

## Foundations and objectives

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Reveal Policies in Diffusion Language Models](https://arxiv.org/abs/2612.37904) | arXiv 2026 | — |
| [Rethinking Tokenization for Discrete Diffusion Language Models](https://arxiv.org/abs/2612.33198) | arXiv 2026 | — |
| [Finite-Round Theory of Discrete Diffusion: Dependency Depth and Space-Time Information Bounds](https://arxiv.org/abs/2612.09773) | AAAI 2027 | — |
| [A Minimal Masked Diffusion Language Model as an Associative Memory](https://arxiv.org/abs/2611.36479) | arXiv 2026 | — |
| [SemanticDLM+: Improving Diffusion LLMs through Bias-variance Trade-off in Transition Kernel Design](https://arxiv.org/abs/2606.15327) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149281) | — |
| [The Diffusion Duality](https://arxiv.org/abs/2506.10892) | [ICML 2025](https://proceedings.mlr.press/v267/sahoo25a.html) | [Code](https://github.com/s-sahoo/duo) · [Weights](https://huggingface.co/s-sahoo/duo) |
| [Generalized Interpolating Discrete Diffusion](https://arxiv.org/abs/2503.04482) | [ICML 2025](https://proceedings.mlr.press/v267/von-rutte25a.html) | [Code](https://github.com/dvruette/gidd) · [Weights](https://huggingface.co/dvruette/gidd-base-p_unif-0.1) |
| [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) | [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb0b13cc515724ab8015bc978fdde0ad-Abstract-Conference.html) | [Code](https://github.com/kuleshov-group/mdlm) · [Weights](https://huggingface.co/kuleshov-group/mdlm-owt) |
| [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329) | [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/bad233b9849f019aead5e5cc60cef70f-Abstract-Conference.html) | [Code](https://github.com/google-deepmind/md4) |
| [Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data](https://arxiv.org/abs/2406.03736) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a365e37c18fb91af547a2f0012a89e98-Abstract-Conference.html) | [Code](https://github.com/ML-GSAI/RADD) · [Weights](https://huggingface.co/JingyangOu/radd-lambda-dce) |
| [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834) | [ICML 2024](https://proceedings.mlr.press/v235/lou24a.html) | [Code](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion) · [Weights](https://huggingface.co/louaaron/sedd-medium) |
| [A Reparameterized Discrete Diffusion Model for Text Generation](https://arxiv.org/abs/2302.05737) | [COLM 2024](https://proceedings.colm.cc/paper_files/paper/2024/hash/2ea07a4acbf7e38913062fd69a70805f-Abstract-Conference.html) | [Code](https://github.com/hkunlp/reparam-discrete-diffusion) |
| [A Continuous Time Framework for Discrete Denoising Models](https://arxiv.org/abs/2205.14987) | [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b5b528767aa35f5b1a60fe0aaeca0563-Abstract-Conference.html) | [Code](https://github.com/andrew-cr/tauLDR) |
| [Autoregressive Diffusion Models](https://arxiv.org/abs/2110.02037) | [ICLR 2022](https://openreview.net/forum?id=Lm8T39vLDTE) | [Code](https://github.com/google-research/google-research/tree/master/autoregressive_diffusion) |
| [Beyond In-Place Corruption: Insertion and Deletion In Denoising Probabilistic Models](https://arxiv.org/abs/2107.07675) | [ICML 2021 INNF+ workshop](https://openreview.net/forum?id=cAsVBUe1Rnj) | [Code](https://github.com/google-research/google-research/tree/master/d3pm/insertdelete) |
| [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006) | [NeurIPS 2021](https://papers.nips.cc/paper_files/paper/2021/hash/958c530554f78bcd8e97125b70e6973d-Abstract.html) | [Code](https://github.com/google-research/google-research/tree/master/d3pm) |
| [Argmax Flows and Multinomial Diffusion: Learning Categorical Distributions](https://arxiv.org/abs/2102.05379) | [NeurIPS 2021](https://papers.nips.cc/paper_files/paper/2021/hash/67d96d458abdef21792e6d8e590244e7-Abstract.html) | [Code](https://github.com/didriknielsen/argmax_flows) |

<details>
<summary>Reading notes</summary>

- **Reveal Policies** — Characterizes how reveal policies using the same masked-token conditionals induce different final answer distributions when conditionals are incompatible, and optimizes terminal utility under evaluation budgets.
- **Rethinking Tokenization** — Decomposes parallel factorization error by interaction order, showing equally long lossless tokenizations can differ in their conditional dependence and comparing BPE, WordPiece, Unigram and WPMI merges.
- **Finite-Round Theory of Discrete Diffusion** — Separates continuous-time horizon from sequential denoising rounds; studies layered dependencies and information transfer across cuts in local samplers.
- **Associative Memory** — Uses a single-layer denoiser and binary training sequences to analyze when masked diffusion retrieves memorized examples from partial observations.
- **SemDLM+** — Studies semantic corruption kernels and adds global transitions and a sampling penalty to preserve diversity.
- **Duo** — Connects uniform-state discrete diffusion to an underlying Gaussian process for curriculum training and distillation.
- **GIDD** — Generalizes the forward transition family, including noise that allows already sampled tokens to change.
- **MDLM** — Derives a simplified masked-token loss and a substitution parameterization that carries visible tokens forward.
- **MD4** — Derives a weighted cross-entropy objective for masked diffusion and extends it to state-dependent masking schedules.
- **RADD** — Factorizes the absorbing-state score into a time term and a conditional distribution over clean tokens.
- **SEDD** — Trains discrete scores as probability ratios between neighboring states with a score-entropy loss.
- **Reparameterized discrete diffusion** — Reparameterizes denoising updates to expose which tokens change and what replaces them.
- **CTDD** — Describes discrete symbols with a continuous-time jump process and derives reverse rates and a tau-leaping sampler.
- **ARDM** — Unifies order-agnostic autoregression and absorbing diffusion, with parallel updates chosen to fit a generation budget.
- **Insertion/deletion diffusion** — Defines tractable insertion and deletion noise on sequences and tests spelling repair after training on text8.
- **D3PM** — Compares uniform, absorbing and structured transition matrices for discrete data, including text.
- **Multinomial Diffusion** — Uses uniform corruption and learns categorical reverse transitions for character-level text.

</details>

<a id="topic-models"></a>

## Model families and pretraining

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training](https://arxiv.org/abs/2612.37545) | arXiv 2026 | [Code](https://github.com/Rhine-AI-Lab/basil) · [Weights](https://huggingface.co/collections/Rhine-AI/basil) |
| [DiffuMamba-H-8B: Efficient Diffusion Language Modeling with a Hybrid State-Space Backbone](https://arxiv.org/abs/2612.36106) | arXiv 2026 | — |
| [SelfBlock: Self-Block Diffusion for Sequence Modeling](https://arxiv.org/abs/2612.36030) | arXiv 2026 | — |
| [HALO: Hybrid Attention-Linear Block Diffusion Language Models](https://arxiv.org/abs/2612.33231) | arXiv 2026 | — |
| [DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models](https://arxiv.org/abs/2612.30417) | arXiv 2026 | — |
| [TriAD: A Tri-Mode Autoregressive-Diffusion Language Model](https://arxiv.org/abs/2612.29567) | arXiv 2026 | [Code](https://github.com/GATECH-EIC/TriAD) · [Weights](https://huggingface.co/GaTech-EIC/Qwen3-8B-TriAD) |
| [Don't Restart the Loop: Carrying State in Looped Diffusion Language Models](https://arxiv.org/abs/2612.24815) | arXiv 2026 | — |
| [Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling](https://arxiv.org/abs/2612.05460) | arXiv 2026 | — |
| [Clover-35B-A3B-Preview Technical Report](https://arxiv.org/abs/2611.24636) | arXiv 2026 | [Code](https://github.com/DiffuSpace/Clover-35B-A3B-Preview) · [Weights](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) |
| [Zarya: A Hybrid Autoregressive--Masked Diffusion Language Model with Flexible Training and Dual-Mode Inference](https://arxiv.org/abs/2609.19868) | arXiv 2026 | [Code](https://github.com/ai-forever/zarya) · [Weights](https://huggingface.co/ai-forever/Zarya-1.7B) |
| [LLaDA MoE v2: Scaling Mixture-of-Experts Diffusion Language Models](https://arxiv.org/abs/2608.03457) | arXiv 2026 | [Code](https://huggingface.co/GSAI-ML/LLaDA-MoE-v2-30B-A3B-Base/blob/main/modeling_lladamoe_v2.py) · [Weights](https://huggingface.co/GSAI-ML/LLaDA-MoE-v2-30B-A3B-Base) |
| [DiffusionGemma Technical Report](https://arxiv.org/abs/2608.00146) | arXiv 2026 | [Code](https://github.com/huggingface/transformers/tree/main/src/transformers/models/diffusion_gemma) · [Weights](https://huggingface.co/google/diffusiongemma-26B-A4B-it) |
| [Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding](https://arxiv.org/abs/2607.05722) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2416/) | [Code](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B/blob/main/modeling_nemotron_labs_diffusion.py) · [Weights](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B) |
| [Set Diffusion: Interpolating Token Orderings Between Autoregression and Diffusion for Fast and Flexible Decoding](https://arxiv.org/abs/2607.01775) | [ICML 2026](https://proceedings.mlr.press/v306/arriola26a.html) | [Code](https://github.com/kuleshov-group/setdlms) · [Weights](https://huggingface.co/kuleshov-group/setdlm-gsm8k-smax8) |
| [Multi-Block Diffusion Language Models](https://arxiv.org/abs/2606.29215) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1971/) | [Code](https://github.com/SJTU-DENG-Lab/mbd-lms) · [Weights](https://huggingface.co/SJTU-DENG-Lab/MBD-Math-SDAR-8B-Chat-b4) |
| [Nemotron-Labs-TwoTower: Diffusion Language Modeling with Pretrained Autoregressive Context](https://arxiv.org/abs/2606.26493) | arXiv 2026 | [Code](https://huggingface.co/nvidia/Nemotron-Labs-TwoTower-30B-A3B-Base-BF16/blob/main/modeling_nemotron_twotower.py) · [Weights](https://huggingface.co/nvidia/Nemotron-Labs-TwoTower-30B-A3B-Base-BF16) |
| [Improved Large Language Diffusion Models](https://arxiv.org/abs/2606.25331) | arXiv 2026 | [Code](https://github.com/ML-GSAI/LLaDA) · [Weights](https://huggingface.co/GSAI-ML/iLLaDA-8B-Base) |
| [Sumi: Open Uniform Diffusion Language Model from Scratch](https://arxiv.org/abs/2606.19005) | arXiv 2026 | [Code](https://github.com/tohoku-nlp/sumi) · [Weights](https://huggingface.co/tohoku-nlp/sumi-7b) |
| [Dynamic Chunking for Diffusion Language Models](https://arxiv.org/abs/2605.15676) | arXiv 2026 | — |
| [Edit-Based Refinement for Parallel Masked Diffusion Language Models](https://arxiv.org/abs/2605.09603) | [ICML 2026](https://proceedings.mlr.press/v306/ren26t.html) | [Code](https://github.com/renhouxing/ME-DLM) · [Weights](https://huggingface.co/renhouxing/ME-DLM-Stage3) |
| [Rethinking Token Prediction: Tree-Structured Diffusion Language Model](https://arxiv.org/abs/2604.03537) | arXiv 2026 | — |
| [LLaDA2.1: Speeding Up Text Diffusion via Token Editing](https://arxiv.org/abs/2602.08676) | arXiv 2026 | [Code](https://huggingface.co/inclusionAI/LLaDA2.1-flash/blob/main/modeling_llada2_moe.py) · [Weights](https://huggingface.co/inclusionAI/LLaDA2.1-flash) |
| [Residual Context Diffusion Language Models](https://arxiv.org/abs/2601.22954) | [ICML 2026](https://proceedings.mlr.press/v306/hu26as.html) | [Code](https://github.com/yuezhouhu/residual-context-diffusion) · [Weights](https://huggingface.co/yuezhouhu/RCD-LLaDA-8B-Instruct) |
| [Causal Autoregressive Diffusion Language Model](https://arxiv.org/abs/2601.22031) | arXiv 2026 | — |
| [LLaDA2.2: Enabling Agentic Diffusion Language Models via Levenshtein Editing](https://github.com/inclusionAI/LLaDA2.X/blob/main/LLaDA2_2_tech_report.pdf) | Technical report | [Code](https://huggingface.co/inclusionAI/LLaDA2.2-flash/blob/main/modeling_llada2_moe.py) · [Weights](https://huggingface.co/inclusionAI/LLaDA2.2-flash) |
| [WeDLM: Reconciling Diffusion Language Models with Standard Causal Attention for Fast Inference](https://arxiv.org/abs/2512.22737) | [ICML 2026](https://proceedings.mlr.press/v306/liu26av.html) | [Code](https://github.com/Tencent/WeDLM) · [Weights](https://huggingface.co/tencent/WeDLM-8B-Instruct) |
| [LLaDA2.0: Scaling Up Diffusion Language Models to 100B](https://arxiv.org/abs/2512.15745) | arXiv 2025 | [Code](https://huggingface.co/inclusionAI/LLaDA2.0-flash/blob/main/modeling_llada2_moe.py) · [Weights](https://huggingface.co/inclusionAI/LLaDA2.0-flash) |
| [ReFusion: A Diffusion Large Language Model with Parallel Autoregressive Decoding](https://arxiv.org/abs/2512.13586) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/585979c057a1b30796cf317063559638-Abstract-Conference.html) | [Code](https://github.com/ML-GSAI/ReFusion) · [Weights](https://huggingface.co/GSAI-ML/ReFusion) |
| [TiDAR: Think in Diffusion, Talk in Autoregression](https://arxiv.org/abs/2511.08923) | arXiv 2025 | — |
| [Variational Masked Diffusion Models](https://arxiv.org/abs/2510.23606) | arXiv 2025 | — |
| [Soft-Masked Diffusion Language Models](https://arxiv.org/abs/2510.17206) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ac6bd5acdf0c9446389e56e919f62ff0-Abstract-Conference.html) | [Code](https://github.com/IBM/soft-masked-diffusion-language-models) |
| [Next Semantic Scale Prediction via Hierarchical Diffusion Language Models](https://arxiv.org/abs/2510.08632) | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b3d7aafe5f36995a8320059a858e4b9-Abstract-Conference.html) | [Code](https://github.com/zhouc20/HDLM) |
| [SDAR: A Synergistic Diffusion-AutoRegression Paradigm for Scalable Sequence Generation](https://arxiv.org/abs/2510.06303) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.1110/) | [Code](https://github.com/JetAstra/SDAR) · [Weights](https://huggingface.co/JetLM/SDAR-8B-Chat) |
| [Fast-dLLM v2: Efficient Block-Diffusion LLM](https://arxiv.org/abs/2509.26328) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d0865cbe51d35ec322f9af9db7806fc7-Abstract-Conference.html) | [Code](https://github.com/NVlabs/Fast-dLLM) · [Weights](https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_7B) |
| [LLaDA-MoE: A Sparse MoE Diffusion Language Model](https://arxiv.org/abs/2509.24389) | arXiv 2025 | [Code](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct/blob/main/modeling_lladamoe.py) · [Weights](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct) |
| [Sequential Diffusion Language Models](https://arxiv.org/abs/2509.24007) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2288/) | [Code](https://github.com/OpenGVLab/SDLM) · [Weights](https://huggingface.co/OpenGVLab/SDLM-32B-D4) |
| [Any-Order Flexible Length Masked Diffusion](https://arxiv.org/abs/2509.01025) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4364fbe773a77fb373df5c7f1d4cbb53-Abstract-Conference.html) | [Code](https://github.com/brianlck/FlexMDM) |
| [Dream 7B: Diffusion Large Language Models](https://arxiv.org/abs/2508.15487) | arXiv 2025 | [Code](https://github.com/DreamLM/Dream) · [Weights](https://huggingface.co/Dream-org/Dream-v0-Base-7B) |
| [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7ede97c3e082c6df10a8d6103a2eebd2-Abstract-Conference.html) | [Code](https://github.com/kuleshov-group/bd3lms) · [Weights](https://huggingface.co/kuleshov-group/bd3lm-owt-block_size16) |
| [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html) | [Code](https://github.com/ML-GSAI/LLaDA) · [Weights](https://huggingface.co/GSAI-ML/LLaDA-8B-Base) |
| [Energy-Based Diffusion Language Models for Text Generation](https://arxiv.org/abs/2410.21357) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/535baca36883a4e0450423b26b150a48-Abstract-Conference.html) | [Code](https://github.com/MinkaiXu/Energy-Diffusion-LLM) |
| [Think While You Generate: Discrete Diffusion with Planned Denoising](https://arxiv.org/abs/2410.06264) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/cbf883a744952d4a40591271a58ab9d0-Abstract-Conference.html) | [Code](https://github.com/liusulin/DDPD) · [Weights](https://huggingface.co/sulinliu/ddpd) |
| [DiffusionBERT: Improving Generative Masked Language Models with Diffusion Models](https://arxiv.org/abs/2211.15029) | [ACL 2023](https://aclanthology.org/2023.acl-long.248/) | [Code](https://github.com/Hzfinfdu/Diffusion-BERT) |
| [DiffusER: Discrete Diffusion via Edit-based Reconstruction](https://arxiv.org/abs/2210.16886) | [ICLR 2023](https://openreview.net/forum?id=nG9RF9z1yy3) | — |

<details>
<summary>Reading notes</summary>

- **Basil 1B** — Starts each 32-token block with uniform categorical noise and refines it using a shared five-block core repeated inside each forward. Trained from scratch; public code supports training and inference, and the base and TSD checkpoints contain actual weights.
- **DiffuMamba-H-8B** — Trains a block-masked LM from scratch using 26 bidirectional Mamba-2 and six attention layers. Most layers retain fixed-size recurrent state; complementary masked views and clean context supervise all blocks in one forward.
- **SelfBlock** — Uses a chunk-local clean context encoder for adjacent blocks and reuses denoiser-produced final-layer KV across reader layers for distant chunks. Training builds those distant states from masked reference text; sampling uses states from before the final block reveal.
- **HALO** — Adapts hybrid attention/Gated DeltaNet backbones to block masking via decomposed bidirectional updates and a separate memory of prior denoising predictions, preserving compact prefix state.
- **DiffAR** — Bidirectionally encodes masked blocks but emits their tokens with a causal decoder under dual denoising and exact next-token supervision. Token refresh and block refresh use the same weights; emission is not fully parallel.
- **TriAD** — Adds switchable low-rank adapters and separate norms to a frozen AR model for discrete block denoising or self-speculation, with unchanged AR verification. Published adapter weights include norms, embeddings and output head rather than a full new backbone.
- **Carrying State in Looped DLMs** — Distinguishes recurrent depth inside a denoiser call from the masked-token denoising trajectory. Transfers hidden states, predictions or final loop state across denoising steps rather than retaining only the updated categorical canvas.
- **LaLanD** — Combines absorbing-mask diffusion with separate forward and reverse RWKV-7 streams; the recurrent backbone sees the updated token canvas each round.
- **Clover-35B-A3B-Preview** — Adapts gated delta networks to block diffusion, combining recurrent history with bidirectional attention inside each block.
- **Zarya** — Combines autoregressive and masked diffusion training in one network with two decoding modes.
- **LLaDA MoE v2** — Studies training-compute and expert-allocation scaling, then trains a 30B model with 3B active parameters.
- **DiffusionGemma** — Generates 256-token blocks using discrete diffusion and distills the denoising sampler.
- **Nemotron-Labs-Diffusion** — Jointly trains autoregressive and diffusion objectives for autoregressive, diffusion and self-speculative decoding.
- **Set Diffusion** — Uses set-causal attention to train over flexible groups and orderings of generated positions.
- **Multi-Block Diffusion** — Trains on multiple partially filled blocks so tokens can be predicted concurrently across block boundaries.
- **Nemotron-Labs-TwoTower** — Conditions a diffusion denoiser on a frozen pretrained autoregressive context tower.
- **iLLaDA** — Scales fully bidirectional masked pretraining on 12T tokens and retains the same objective for instruction tuning. The linked author code is for inference and evaluation; both Base and Instruct checkpoints are available.
- **Sumi** — Trains a 7B uniform-replacement diffusion LM from scratch, allowing visible tokens to change during sampling.
- **DCDM** — Replaces fixed-position diffusion blocks with learned semantic chunks and a chunk-causal attention mask.
- **ME-DLM** — Learns minimal insertions, deletions and replacements to refine complete parallel-generation drafts.
- **Tree-structured diffusion** — Represents intermediate predictions as vocabulary-tree nodes, reducing the need to score the full vocabulary.
- **LLaDA2.1** — Trains for both mask filling and token replacement so generation can revise committed tokens.
- **RCD** — Reuses intermediate representations from previous denoising steps as context for later predictions.
- **CARD** — Combines strictly causal attention with soft-tailed masking and confidence-based variable-length parallel decoding.
- **LLaDA2.2** — Trains block diffusion with keep, substitute, delete and insert actions and reinforces edits with environment feedback.
- **WeDLM** — Reorders positions so a standard causal-attention implementation can support parallel denoising and reuse cached states.
- **LLaDA2.0** — Scales block diffusion to 100B parameters by converting pretrained mixture-of-experts models.
- **ReFusion** — Uses diffusion to choose slots, then fills each selected slot autoregressively and reorders it for cache reuse.
- **TiDAR** — Trains a single network to draft tokens in parallel with diffusion and verify them autoregressively.
- **VMD** — Introduces latent variables into masked diffusion to represent dependencies between simultaneously predicted tokens.
- **Soft-Masked Diffusion** — Feeds a weighted mixture of candidate embeddings into still-masked positions across denoising steps.
- **HDLM** — Uses a hierarchy over the vocabulary to denoise from coarse semantic categories to individual tokens.
- **SDAR** — Converts pretrained dense and mixture-of-experts autoregressive models to blockwise discrete diffusion.
- **Fast-dLLM v2** — Converts an autoregressive model to block diffusion with block-specific attention and fine-tuning.
- **LLaDA-MoE** — Trains a sparse mixture-of-experts masked diffusion language model from scratch.
- **SDLM** — Commits confidence-selected consecutive subsequences within fixed mask blocks, allowing variable progress per step.
- **FlexMDM** — Learns to insert mask tokens and fill them in any order, enabling variable-length generation.
- **Dream 7B** — Adapts an autoregressive initializer into a 7B masked diffusion model with parallel token prediction.
- **BD3-LM** — Generates blocks autoregressively while denoising tokens in parallel within each block.
- **LLaDA** — Pretrains an 8B masked diffusion LM from scratch and keeps the diffusion objective for instruction tuning.
- **EDLM** — Adds a sequence-level energy function to represent dependencies between tokens within a denoising step.
- **DDPD** — Separates the planner that selects positions from the denoiser that predicts their next values.
- **DiffusionBERT** — Uses BERT as an absorbing-state denoiser and schedules corruption according to token information.
- **DiffusER** — Learns to reverse edits so intermediate sequences can change length during text reconstruction.

</details>

<a id="topic-training"></a>

## Alignment, distillation and reasoning

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Flexible Reveal-Orders for Reinforcement Learning of Masked Diffusion Language Models](https://arxiv.org/abs/2612.35007) | arXiv 2026 | — |
| [REPRISE: Efficient Long-Context Diffusion Inference via Distillation through Reused KV Caches](https://arxiv.org/abs/2612.34146) | ICLR 2027 (accepted) | — |
| [Student Anchoring for Few-Step Distillation of Unified Masked Diffusion Models](https://arxiv.org/abs/2612.32009) | arXiv 2026 | — |
| [Joint Discrete Diffusion](https://arxiv.org/abs/2612.29437) | ICLR 2027 (accepted) | [Code](https://github.com/yhsure/joint-discrete-diffusion) · [Weights](https://github.com/yhsure/joint-discrete-diffusion/releases/tag/v1.0.1) |
| [Focused Diffusion: Improving Diffusion Vision-Language Models through Modality-Aware Masking](https://arxiv.org/abs/2612.27166) | arXiv 2026 | — |
| [Fast Block Diffusion Training via Multi-Mask Context Sharing](https://arxiv.org/abs/2612.26899) | arXiv 2026 | — |
| [Teaching Masked Diffusion Language Models to Say Nothing](https://arxiv.org/abs/2612.16095) | arXiv 2026 | [Code](https://github.com/JDevasier/token-abstention-training) · [Weights](https://huggingface.co/anon-2027-tat/iLLaDA-8B-Instruct-TAT) |
| [The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse](https://arxiv.org/abs/2612.13531) | arXiv 2026 | [Code](https://github.com/Perseus037/FoldBlock) |
| [cd1: Reinforcing Causal Diffusion Language Models with Exact Likelihood Policy Optimization over Contiguous Parallel Decoding](https://arxiv.org/abs/2612.11346) | arXiv 2026 | — |
| [The Canvas Reads the Tail: Diagnosing and Fixing Stopping in Masked-Diffusion VLMs for Table-to-LaTeX](https://arxiv.org/abs/2612.08794) | arXiv 2026 | — |
| [Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor](https://arxiv.org/abs/2612.07364) | arXiv 2026 | [Code](https://github.com/Fenghaibo-git/ReAnchor) |
| [Distilling Language Knowledge Across Generative Processes](https://arxiv.org/abs/2612.03006) | arXiv 2026 | — |
| [Looking Back to Forget: Self-Anchored Unlearning Along the Generation Trajectory of Diffusion Language Models](https://arxiv.org/abs/2612.02055) | arXiv 2026 | — |
| [Sampler Drift and Learning Error in Self-Distilled Masked Diffusion Language Models](https://arxiv.org/abs/2611.39463) | arXiv 2026 | — |
| [DiCALM: Converting Autoregressive Convolution-Attention Language Models into Discrete Diffusion Language Models](https://arxiv.org/abs/2611.33919) | EACL 2027 (accepted) | — |
| [Rethinking Knowledge Distillation for Diffusion Language Models](https://arxiv.org/abs/2611.33670) | arXiv 2026 | — |
| [TAP: Policy Interfaces for Diffusion Language Models](https://arxiv.org/abs/2611.30406) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2623/) | — |
| [ReMaRL: Learning to Unmask and Remask in Frozen Diffusion Language Models](https://arxiv.org/abs/2611.22576) | arXiv 2026 | [Code](https://github.com/EgorShibaev/remarl) |
| [Temporal Self-Distillation: Faster Inference in Discrete Diffusion Language Models](https://arxiv.org/abs/2609.15177) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | — |
| [OPTD: On-Policy Transition Distillation with Consistency-Guided Adaptive Compression for Few-Step Diffusion Language Models](https://arxiv.org/abs/2608.02942) | AAAI 2027 | — |
| [Trace-Based On-Policy Distillation for Masked Diffusion Language Models](https://arxiv.org/abs/2607.16872) | arXiv 2026 | — |
| [Mask-Aware Policy Gradients for Diffusion Language Models](https://arxiv.org/abs/2607.15200) | COLM 2026 | [Code](https://github.com/Haran71/mask-aware-policy-gradients) |
| [DiPOD: Diffusion Policy Optimization without Drifting Apart](https://arxiv.org/abs/2606.13795) | arXiv 2026 | [Code](https://github.com/Astro-Eric/DiPOD-release) |
| [Forward-Free Diffusion Language Models with BPTT-Free Looped Refinement](https://arxiv.org/abs/2606.08357) | arXiv 2026 | — |
| [Data-Efficient Autoregressive-to-Diffusion Language Models via On-Policy Distillation](https://arxiv.org/abs/2606.06712) | arXiv 2026 | [Code](https://github.com/divelab/OPDLM) · [Weights](https://huggingface.co/divelab/OPDLM-0.6B) |
| [Beyond Mode-Seeking RL: Trajectory-Balance Post-Training for Diffusion Language Models](https://arxiv.org/abs/2605.13935) | arXiv 2026 | — |
| [Don't Retrain, Align: Adapting Autoregressive LMs to Diffusion LMs via Representation Alignment](https://arxiv.org/abs/2605.06885) | arXiv 2026 | [Code](https://github.com/pengzhangzhi/Open-dLLM) · [Weights](https://huggingface.co/fredzzp/open-dcoder-0.5B) |
| [Consistent Diffusion Language Models](https://arxiv.org/abs/2605.00161) | [ICML 2026](https://proceedings.mlr.press/v306/amin26a.html) | — |
| [Turning the TIDE: Cross-Architecture Distillation for Diffusion Large Language Models](https://arxiv.org/abs/2604.26951) | arXiv 2026 | [Code](https://github.com/PKU-YuanGroup/TIDE) · [Weights](https://huggingface.co/TIDE-dllm/distill-LLaDA2-TIDE_Cross) |
| [TRIMS: Trajectory-Ranked Instruction Masked Supervision for Diffusion Language Models](https://arxiv.org/abs/2604.00666) | arXiv 2026 | — |
| [Reinforcement Learning for Diffusion LLMs with Entropy-Guided Step Selection and Stepwise Advantages](https://arxiv.org/abs/2603.12554) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154650) | [Code](https://github.com/vishnutez/egspo-dllm-rl) · [Weights](https://huggingface.co/fatemehdoudi97/egspo-llada-8b) |
| [Scaling Beyond Masked Diffusion Language Models](https://arxiv.org/abs/2602.15014) | [ICML 2026](https://proceedings.mlr.press/v306/sahoo26a.html) | [Code](https://github.com/s-sahoo/scaling-dllms) |
| [Loop-Distill: Refining Information Flow in Diffusion Language Models](https://www.preprints.org/manuscript/202612.2527) | Preprints.org (preprint) 2026 | — |
| [Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective](https://arxiv.org/abs/2512.03759) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0907335ecf28faf15be54485dbcbe70e-Abstract-Conference.html) | [Code](https://github.com/ML-GSAI/ESPO) · [Weights](https://huggingface.co/GSAI-ML/ESPO-MATH) |
| [SPG: Sandwiched Policy Gradient for Masked Diffusion Language Models](https://arxiv.org/abs/2510.09541) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2a2de7a4dcda5c6aac2db8cd771e6a47-Abstract-Conference.html) | [Code](https://github.com/facebookresearch/SPG) |
| [Enhancing Reasoning for Diffusion LLMs via Distribution Matching Policy Optimization](https://arxiv.org/abs/2510.08233) | [ICML 2026](https://proceedings.mlr.press/v306/zhu26o.html) | [Code](https://github.com/yuchen-zhu-zyc/DMPO) |
| [Training Optimal Large Diffusion Language Models](https://arxiv.org/abs/2510.03280) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152102) | [Code](https://github.com/JinjieNi/Quokka) · [Weights](https://huggingface.co/datasets/MDGA-2/quokka_ckpts/tree/main/compute_constrained_scaling_law_runs) |
| [Advancing Reasoning in Diffusion Language Models with Denoising Process Rewards](https://arxiv.org/abs/2510.01544) | [ACL 2026](https://aclanthology.org/2026.acl-long.1978/) | — |
| [Inpainting-Guided Policy Optimization for Diffusion Large Language Models](https://arxiv.org/abs/2509.10396) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0ac8748d8afc0745c30150f1a2076c72-Abstract-Conference.html) | — |
| [Blockwise SFT for Diffusion Language Models: Reconciling Bidirectional Attention and Autoregressive Decoding](https://arxiv.org/abs/2508.19529) | arXiv 2025 | [Code](https://github.com/Bowen-Sun-0728/Blockwise-SFT) |
| [MDPO: Overcoming the Training-Inference Divide of Masked Diffusion Language Models](https://arxiv.org/abs/2508.13148) | arXiv 2025 | [Code](https://github.com/autonomousvision/mdpo) |
| [wd1: Weighted Policy Optimization for Reasoning in Diffusion Language Models](https://arxiv.org/abs/2507.08838) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f381114cf5aba4e45552869863deaaa7-Abstract-Conference.html) | [Code](https://github.com/xiaohangt/wd1) |
| [LLaDA 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models](https://arxiv.org/abs/2505.19223) | [ACL 2026](https://aclanthology.org/2026.acl-long.524/) | [Code](https://github.com/ML-GSAI/LLaDA/blob/main/generate.py) · [Weights](https://huggingface.co/GSAI-ML/LLaDA-1.5) |
| [Reinforcing the Diffusion Chain of Lateral Thought with Diffusion Language Models](https://arxiv.org/abs/2505.10446) | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/dffd1c523512e557f4e75e8309049213-Abstract-Conference.html) | [Code](https://github.com/maple-research-lab/LLaDOU) · [Weights](https://huggingface.co/maple-research-lab/LLaDOU-v0-Math) |
| [d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning](https://arxiv.org/abs/2504.12216) | [NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/52190a0362148d179f1cbd9080956872-Abstract-Conference.html) | [Code](https://github.com/dllm-reasoning/d1) |
| [Scaling up Masked Diffusion Models on Text](https://arxiv.org/abs/2410.18514) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ce1c1ff5d94079dea348a2317a889281-Abstract-Conference.html) | [Code](https://github.com/ML-GSAI/SMDM) · [Weights](https://huggingface.co/nieshen/SMDM) |
| [Scaling Diffusion Language Models via Adaptation from Autoregressive Models](https://arxiv.org/abs/2410.17891) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/0fa81c3f0d57f95b8776de3a248ef0ed-Abstract-Conference.html) | [Code](https://github.com/HKUNLP/DiffuLLaMA) · [Weights](https://huggingface.co/diffusionfamily/diffullama-gsm) |

<details>
<summary>Reading notes</summary>

- **Flexible Reveal-Orders** — Views the exact masked-sequence log-likelihood gradient as a posterior average over reveal orders and interpolates between uniform and single-trajectory surrogates with confidence-based order distributions for RL.
- **REPRISE** — Distills a dense teacher into a sparse-attention masked diffusion student using reused KV. Selective replay reconstructs only cache computations needed for chosen later-block losses; deployment uses separate prompt and generation refresh schedules.
- **Student Anchoring** — Distills unified masked text/image models into fewer steps using a lightweight estimator anchored to the evolving student instead of an independent full-parameter auxiliary model. Studies cross-task transfer.
- **JoDD** — Adds a low-rank linear-chain CRF head to sample missing discrete tokens jointly on frozen diffusion backbones. A reveal-all objective trains the head; the authors release training and sampling code as well as head checkpoints, not new backbone weights.
- **Focused Diffusion** — Raises the masking probability of target tokens selected using multimodal importance scores from an AR teacher. Tests conversion to discrete block-diffusion VLMs and task-specific finetuning.
- **Multi-Mask Training** — Shares one clean context across several independently masked copies of a token sequence in one sparse-attention pass. The masked copies cannot attend to each other; the trade-off is fewer distinct sequences for more mask patterns per context.
- **Token Abstention Training** — Trains a masked model to emit a null token for unused positions, allowing sparse template infilling without changing the canvas size.
- **FoldBlock** — Diagnoses reversal failures when related facts cross block boundaries. Fine-tunes with single-stream reverse views while retaining the native block-causal decoder and prefix cache at inference.
- **cd1 / ELPO** — Commits a contiguous run per pass in causal diffusion, avoiding jumps over undecided left context. Uses exact trajectory likelihood for RL under that decoding policy.
- **Canvas-Decoupled Tail** — Shows that the masked canvas length biases termination in table-to-LaTeX with LLaDA-V; randomizes the training padding extent rather than changing the decoder.
- **ReAnchor** — Keeps a singleton attention anchor in the first denoising block when transferring an autoregressive checkpoint to block diffusion. The author release includes reproduction and evaluation scripts.
- **CrossDLM** — Uses a causal teacher’s sequence scores over student-generated completions to supervise candidates given context on both sides of a mask.
- **SATU** — Uses a frozen copy at earlier, more heavily masked states as a target for unlearning on the generation trajectory, tested on LLaDA and Dream.
- **Sampler Drift** — Separates the distribution shift caused by independent parallel commits from the error of fitting a self-generated corpus; successive self-distillation changes end-token placement.
- **DiCALM** — Converts LFM2-family convolution-attention models to masked diffusion with bidirectional convolutions and joint training.
- **Rethinking dLM Distillation** — Combines off-policy learning from teacher samples with on-policy trajectory distillation, weighting predictions by teacher confidence and anchoring the moving target.
- **TAP-DiLM** — Compares typed policy slots and separate heads that decide whether to answer, wait or clarify while a masked response is denoised.
- **ReMaRL** — Uses final-answer rewards to train a small policy that selects positions to reveal, keep or remask in a frozen LM.
- **TSD** — Distills early predictions along student-sampled discrete denoising trajectories toward the same model’s distribution at the token’s commitment step, aiming to improve aggressive parallel decoding.
- **OPTD** — Samples masked states from the student trajectory and compresses the longest verified prefix of future teacher actions that preserves the teacher rollout outcome. The v2 report distinguishes fewer forwards from a modest mean accuracy decline across runs.
- **Trace-based on-policy distillation** — Aligns teacher predictions to the positions in a student’s own denoising trace for reverse-KL distillation.
- **Mask-aware policy gradients** — Separates the policy gradient for choosing token values from the gradient for choosing positions to mask.
- **DiPOD** — Interleaves self-distillation with policy updates and tests the same principle on language and control tasks.
- **FReDA** — Learns iterative denoising without a prescribed forward corruption process or backpropagation through the full loop.
- **OPDLM** — Converts an autoregressive model into a diffusion LM using teacher supervision on the student’s sampled trajectories.
- **TraFL** — Uses trajectory balance to preserve multiple rewarded solutions under a frozen reference policy.
- **REPR-ALIGN** — Aligns student representations to a pretrained autoregressive teacher while adapting its architecture to masked diffusion.
- **CDLM** — Trains one denoiser to agree in expectation across exact stochastic bridge paths, without a teacher or separate consistency distillation stage.
- **TIDE** — Distills across denoisers with different architectures or tokenizers and varies teacher weight with noise level.
- **TRIMS** — Uses an autoregressive teacher to rank token reveal orders for masked supervised fine-tuning.
- **EGSPO** — Selects denoising steps for policy updates using entropy and estimates intermediate advantages from one step.
- **Scaling beyond masks** — Compares masking, uniform replacement and interpolating noise under a shared language-model scaling study.
- **Loop-Distill** — Uses a training-only stop-gradient teacher that repeats selected shallow layers of a block-masked student to refine masked representations and distills those states back into the deployed single-pass architecture.
- **ESPO** — Treats a generated sequence as one action and uses an ELBO surrogate to estimate its likelihood.
- **SPG** — Uses upper and lower bounds on sequence log-likelihood in policy optimization for masked diffusion.
- **DMPO** — Matches the policy to a reward-tilted target using a weighted cross-entropy objective.
- **Quokka** — Studies compute-optimal and data-constrained training of large masked diffusion language models.
- **Denoising process rewards** — Estimates how intervals of denoising affect the final answer and uses those estimates for process supervision.
- **IGPO** — Inserts partial reference reasoning into rollouts to help the policy explore paths with informative rewards.
- **Blockwise SFT** — Corrupts an active block while preserving its prefix and withholding future blocks during fine-tuning.
- **MDPO** — Optimizes the policy on the progressively revealed states it encounters while generating.
- **wd1** — Rewrites the policy update as a weighted likelihood objective that avoids estimating a ratio of policies.
- **LLaDA 1.5** — Reduces variance in estimates of the preference objective for masked diffusion alignment. The linked code runs inference.
- **DCoLT** — Uses final-answer rewards to train denoising trajectories in SEDD and an unmasking-order policy in LLaDA.
- **d1** — Combines masked supervised fine-tuning with critic-free reinforcement learning on reasoning tasks.
- **SMDM** — Studies how masked diffusion scales with training compute and applies unsupervised classifier-free guidance to text.
- **DiffuLLaMA** — Adapts autoregressive GPT-2 and LLaMA checkpoints to diffusion using continued training and an attention-mask transition.

</details>

<a id="topic-inference"></a>

## Sampling and serving

[Choosing which tokens to reveal (33)](#sampling-order) · [Caching, sparse attention and serving (28)](#sampling-cache) · [Remasking and revision (13)](#sampling-edit) · [Block size, output length and stopping (13)](#sampling-length) · [Speculative decoding and trajectory search (18)](#sampling-search) · [Distillation and fewer sampling steps (5)](#sampling-fewstep) · [Other sampling methods (5)](#sampling-other)

<a id="sampling-order"></a>

### Choosing which tokens to reveal

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [DP-Diffuse: Differentially Private Inference for Masked Diffusion Language Models](https://arxiv.org/abs/2612.33609) | arXiv 2026 | [Code](https://github.com/rushil-thareja/dp-diffuse-official) |
| [Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models](https://arxiv.org/abs/2612.30508) | ICLR 2027 (accepted) | — |
| [DADR: Dependence-Aware Drafting and Revision for Sampling Text from Masked Diffusion Language Models](https://arxiv.org/abs/2612.18366) | arXiv 2026 | [Code](https://github.com/YixiaJack/dadr) |
| [From Coupling to Adaptation: Proxy Guided Test-Time Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2612.14222) | arXiv 2026 | — |
| [RIPPLE: Exploiting Token Stability Propagation for Efficient Diffusion LLM Decoding](https://arxiv.org/abs/2612.09434) | arXiv 2026 | — |
| [Training-Free Correlation-Aware Parallel Decoding for Diffusion Language Models](https://arxiv.org/abs/2612.08309) | arXiv 2026 | — |
| [Multi-Hop Attention Graph Sampling for Masked Diffusion LLMs](https://arxiv.org/abs/2612.06029) | arXiv 2026 | — |
| [Look Before You Commit: Visual-Evidence-Guided Decoding for Multimodal Diffusion Language Models](https://arxiv.org/abs/2611.31677) | arXiv 2026 | — |
| [Measured Coupling for Parallel Decoding in Diffusion Language Models](https://arxiv.org/abs/2611.08307) | arXiv 2026 | — |
| [What Makes a Good Unmasking Policy? A Controlled Study of Learned Unmasking in Diffusion Language Models](https://arxiv.org/abs/2610.31576) | arXiv 2026 | [Code](https://github.com/jinya1013/ontrack) · [Weights](https://huggingface.co/jinyas/ontrack) |
| [Mean-Field Parallel Decoding for Discrete Diffusion Language Models](https://arxiv.org/abs/2606.15805) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/151707) | — |
| [Fast-dLLM++: Fréchet Profile Decoding for Faster Diffusion LLM Inference](https://arxiv.org/abs/2606.02955) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154725) | [Code](https://github.com/Ringo-Star/FastdLLM_plusplus) |
| [Attention-Based Sampler for Diffusion Language Models](https://arxiv.org/abs/2604.08564) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149963) | — |
| [Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](https://arxiv.org/abs/2604.02560) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/151486) | — |
| [DOS: Dependency-Oriented Sampler for Masked Diffusion Language Models](https://arxiv.org/abs/2603.15340) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.861/) | — |
| [Improving Sampling for Masked Diffusion Models via Information Gain](https://arxiv.org/abs/2602.18176) | [ICML 2026](https://proceedings.mlr.press/v306/yang26bx.html) | [Code](https://github.com/yks23/Information-Gain-Sampler) |
| [DAWN: Dependency-Aware Fast Inference for Diffusion LLMs](https://arxiv.org/abs/2602.06953) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153138) | [Code](https://github.com/lizhuo-luo/DAWN) |
| [FourierSampler: Unlocking Non-Autoregressive Potential in Diffusion Language Models via Frequency-Guided Generation](https://arxiv.org/abs/2601.23182) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1851/) | — |
| [Rethinking Diffusion Decoding via Structural Commitment](https://neurips.cc/virtual/2026/poster/151740) | NeurIPS 2026 | — |
| [LUGS: Latent-aware Guidance for Efficient Unmasking in Diffusion Large Language Models](https://icml.cc/virtual/2026/poster/61065) | [ICML 2026](https://proceedings.mlr.press/v306/shan26a.html) | — |
| [ConGO: Consistency-guided Optimization for Parallel Decoding in Discrete Diffusion Models](https://research.ibm.com/publications/congo-consistency-guided-optimization-for-parallel-decoding-in-discrete-diffusion-models) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | — |
| [Learning Unmasking Policies for Diffusion Language Models](https://arxiv.org/abs/2512.09106) | [ICML 2026](https://proceedings.mlr.press/v306/jazbec26a.html) | — |
| [From Bits to Rounds: Parallel Decoding with Exploration for Diffusion Language Models](https://arxiv.org/abs/2511.21103) | [ICML 2026](https://proceedings.mlr.press/v306/fu26h.html) | — |
| [Accelerating Diffusion LLM Inference via Local Determinism Propagation](https://arxiv.org/abs/2510.07081) | arXiv 2025 | [Code](https://github.com/friedrichor/LocalLeap) |
| [CreditDecoding: Accelerating Parallel Decoding in Diffusion Large Language Models with Trace Credit](https://arxiv.org/abs/2510.06133) | [ACL 2026](https://aclanthology.org/2026.acl-long.509/) | — |
| [Demystifying MaskGIT Sampler and Beyond: Adaptive Order Selection in Masked Diffusion](https://arxiv.org/abs/2510.04525) | [ICML 2026](https://icml.cc/virtual/2026/poster/68828) | — |
| [DiffuTester: Accelerating Unit Test Generation for Diffusion LLMs via Mining Structural Pattern](https://arxiv.org/abs/2509.24975) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1046/) | [Code](https://github.com/THU-Agent/DiffuTester) |
| [Enabling Approximate Joint Sampling in Diffusion LMs](https://arxiv.org/abs/2509.22738) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149410) | — |
| [Reward-Weighted Sampling: Enhancing Non-Autoregressive Characteristics in Masked Diffusion LLMs](https://arxiv.org/abs/2509.00707) | [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1754/) | — |
| [Empirical Analysis of Decoding Biases in Masked Diffusion Models](https://arxiv.org/abs/2508.13021) | [ACL 2026](https://aclanthology.org/2026.acl-long.311/) | [Code](https://github.com/NEUIR/Uncode) |
| [Accelerating Diffusion Large Language Models with SlowFast Sampling: The Three Golden Principles](https://arxiv.org/abs/2506.10848) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/08487598819cba9feca884ef0d442950-Abstract-Conference.html) | [Code](https://github.com/LiangrunFlora/Slow-Fast-Sampling) |
| [Accelerating Diffusion LLMs via Adaptive Parallel Decoding](https://arxiv.org/abs/2506.00413) | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4c7d31b2da05a17f15101db5b37a1e24-Abstract-Conference.html) | [Code](https://github.com/danielmisrael/apd) |
| [Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking](https://arxiv.org/abs/2505.24857) | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/510e22f4a2da5212a64f1591736e2eaf-Abstract-Conference.html) | — |

<details>
<summary>Reading notes</summary>

- **DP-Diffuse** — Applies differential privacy to both discrete token values and the selection of positions committed each step, composing the privacy accounting over the released denoising trajectory. Code implements sampling and accounting.
- **OSE** — Perturbs the reveal ranking with a Plackett–Luce policy while retaining default token sampling; aggregates diverse answer paths and also evaluates order exploration in RL rollouts.
- **DADR** — Uses a fitted pairwise cost to choose which masked positions to commit together, then resamples spaced groups of discrete tokens. The implementation covers decoding and evaluation; the reported gains are for open-ended sampling, not greedy math reasoning.
- **Proxy-Guided Test-Time Decoding** — Separates errors from choosing positions and errors from predicting their values; uses early decoding proxies to adapt the unmasking schedule.
- **RIPPLE** — When a token prediction stabilizes across rounds, considers adjacent positions, including beyond the active block, for early decoding.
- **CAPDEC** — Balances confidence against a pairwise penalty derived from hidden-state similarity when choosing positions to commit; requires no extra model forward pass.
- **GRID** — Uses effective resistance on an attention graph to account for indirect dependencies between masks; Dep-Bench varies dependency depth.
- **CD-APC** — Uses paired forwards to distinguish confidence supported by an image from confidence driven by the language prior, then adjusts which tokens are committed.
- **Measured Coupling** — Probes the effect of committing one token on other positions inside a forward pass to guide parallel updates.
- **OnTrack** — Distills a lightweight unmasking policy that reads confidence and hidden states; released checkpoints contain only the policy heads for frozen LLaDA and Dream denoisers.
- **Mean-Field Parallel Decoding** — Refines per-position commitment scores using pairwise interactions between predictive distributions.
- **Fast-dLLM++** — Selects the parallel commit set from the full sorted confidence profile at each denoising step.
- **Attn-Sampler** — Derives an unmasking order based on column sums of the attention matrix.
- **Dependency-Guided Parallel Decoding** — Uses a model of dependencies among masked positions to select which tokens can be committed together; tests the trade-off on Dream-7B.
- **DOS** — Uses attention matrices to estimate inter-token dependencies before choosing positions to update.
- **Info-Gain Sampler** — Ranks candidate reveals by their own uncertainty and the information they provide about other masks.
- **DAWN** — Extracts dependencies between positions to choose which tokens to decode together.
- **FourierSampler** — Uses frequency-domain structure in hidden states to guide sampling across local details and global context.
- **SCCE** — Expands token groups until they are approximately closed under dependencies, then commits the group.
- **LUGS** — Uses internal hidden states to guide the search over which masked positions to reveal next.
- **ConGO** — Selects discrete token updates using compatibility between candidate positions and values, formulating parallel selection as a pairwise optimization problem. The IBM abstract distinguishes function evaluations from actual latency.
- **Learned unmasking policies** — Uses reinforcement learning to train the policy that selects which masked positions to reveal.
- **Explore-Then-Exploit** — Uses an information-theoretic analysis of decoding rounds to derive an explore-then-exploit schedule.
- **LocalLeap** — Reveals tokens around high-confidence anchors using the spatial decay of local prediction consistency.
- **CreditDecoding** — Combines a token's prediction history with its current logits to reveal stable, underconfident tokens earlier.
- **Adaptive Order** — Separates position selection from token sampling and studies adaptive rules for ordering reveals.
- **DiffuTester** — Uses syntax-tree patterns shared by unit tests for the same method to decode matching tokens together.
- **ADJUST** — Approximates joint token sampling to account for dependencies between positions revealed in parallel.
- **RWS** — Uses an external reward model to guide token selection and steer the unmasking order.
- **UNCODE (PC-Sampler)** — Calibrates uncertainty-based reveal order using priors for positional trajectories and token informativeness without retraining. The author implementation includes decoding and evaluation for LLaDA and Dream; suggested by @passionate11 in PR #1.
- **SlowFast Sampling** — Switches between exploratory and fast decoding as token predictions stabilize across positions and steps.
- **APD** — Dynamically adjusts the number of tokens sampled together in a diffusion language model.
- **EB-Sampler** — Chooses how many tokens to reveal in one pass using an entropy bound and a target error tolerance.

</details>

<a id="sampling-cache"></a>

### Caching, sparse attention and serving

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Exploiting Token-Expert Affinity for Efficient Distributed DLM-MoE Inference](https://arxiv.org/abs/2612.34507) | arXiv 2026 | — |
| [Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion Language Models](https://arxiv.org/abs/2612.27657) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | [Code](https://github.com/VanHoann/dllm_project) |
| [TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models](https://arxiv.org/abs/2612.26137) | AAAI 2027 | [Code](https://github.com/mmjinn/TideCache) |
| [ChronoServe: High-Throughput Serving for Block-Diffusion Large Language Models](https://arxiv.org/abs/2612.21600) | arXiv 2026 | — |
| [Remember, but Drop the Clocks: Training-Free Denoising Residuals for Multimodal Diffusion Language Models](https://arxiv.org/abs/2612.11920) | arXiv 2026 | — |
| [Sillage: Fast Serving of Block-Diffusion Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.10463) | arXiv 2026 | — |
| [Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models](https://arxiv.org/abs/2612.07680) | arXiv 2026 | [Code](https://github.com/RISE-X-Lab/Rider) |
| [Temporal Expert Caching for Accelerating Inference in MoE Diffusion Language Models](https://arxiv.org/abs/2611.36634) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | — |
| [Flash-dLLM: IO-Aware KV Caching and Parallel Decoding for Fast, Memory-Efficient Diffusion LLMs](https://arxiv.org/abs/2609.26796) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152191) | [Code](https://github.com/VILA-Lab/Flash-dLLM) |
| [Polestar: Drift-Aware Cache Calibration and Token Commitment for Efficient Inference of Diffusion LLMs](https://arxiv.org/abs/2607.14107) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154799) | [Code](https://github.com/gt-synergy-lab/Polestar) |
| [Dynamic-dLLM: Dynamic Cache-Budget and Adaptive Parallel Decoding for Training-Free Acceleration of Diffusion LLM](https://arxiv.org/abs/2606.26120) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6cdd4ce9330025967dd1ed0bed3010f5-Abstract-Conference.html) | [Code](https://github.com/TianyiWu233/DYNAMIC-DLLM) |
| [Prefilling-dLLM: Predictive Prefilling for Long-Context Inference in Diffusion Language Models](https://arxiv.org/abs/2606.10537) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.426/) | [Code](https://github.com/menik1126/Prefilling-dLLM) |
| [Enabling KV Caching of Shared Prefix for Diffusion Language Models](https://arxiv.org/abs/2606.07571) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.116/) | [Code](https://github.com/OSSS-KU/BiCache) |
| [EntropyCache: Decoded Token Entropy Guided KV Caching for Diffusion Language Models](https://arxiv.org/abs/2603.18489) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152767) | — |
| [Singular Proxies for Adaptive Caching in Diffusion Language Models](https://arxiv.org/abs/2602.02544) | [ICML 2026](https://proceedings.mlr.press/v306/sun26ao.html) | [Code](https://github.com/wenhao728/spa-cache) |
| [Focus-dLLM: Accelerating Long-Context Diffusion LLM Inference via Confidence-Guided Context Focusing](https://arxiv.org/abs/2602.02159) | [ACL 2026](https://aclanthology.org/2026.acl-long.556/) | [Code](https://github.com/Longxmas/Focus-dLLM) |
| [FOCUS: DLLMs Know How to Tame Their Compute Bound](https://arxiv.org/abs/2601.23278) | [ICML 2026](https://proceedings.mlr.press/v306/liang26v.html) | [Code](https://github.com/sands-lab/FOCUS) |
| [Structured sparse attention for accelerating long-context diffusion language models](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1993541/full) | Frontiers in Artificial Intelligence 2026 | — |
| [Taming the Memory Footprint Crisis: System Design for Production Diffusion LLM Serving](https://arxiv.org/abs/2512.17077) | arXiv 2025 | [Code](https://github.com/chosen-ox/dLLM-Serve) |
| [Orchestrating Dual-Boundaries: An Arithmetic Intensity Inspired Acceleration Framework for Diffusion Language Models](https://arxiv.org/abs/2511.21759) | arXiv 2025 | [Code](https://github.com/PKU-SEC-Lab/ODB-dLLM) |
| [Attention Is All You Need for KV Cache in Diffusion LLMs](https://arxiv.org/abs/2510.14973) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3afaa2102fb8ea44cbadc13e45bba718-Abstract-Conference.html) | [Code](https://github.com/VILA-Lab/Elastic-Cache) |
| [Mask Tokens as Prophet: Fine-Grained Cache Eviction for Efficient dLLM Inference](https://arxiv.org/abs/2510.09309) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.170/) | — |
| [dInfer: An Efficient Inference Framework for Diffusion Language Models](https://arxiv.org/abs/2510.08666) | arXiv 2025 | [Code](https://github.com/inclusionAI/dInfer) |
| [d²Cache: Accelerating Diffusion-Based LLMs via Dual Adaptive Caching](https://arxiv.org/abs/2509.23094) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/de4f2e3b8263aff39f0dd7571a8dc4b1-Abstract-Conference.html) | [Code](https://github.com/Kamichanw/d2Cache) |
| [Sparse-dLLM: Accelerating Diffusion LLMs with Dynamic Cache Eviction](https://arxiv.org/abs/2508.02558) | arXiv 2025 | [Code](https://github.com/OpenMOSS/Sparse-dLLM) |
| [dLLM-Cache: Accelerating Diffusion Large Language Models with Adaptive Caching](https://arxiv.org/abs/2506.06295) | [ICML 2026](https://proceedings.mlr.press/v306/liu26fi.html) | [Code](https://github.com/maomaocun/dLLM-Cache) |
| [Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding](https://arxiv.org/abs/2505.22618) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5d8d4e6061c3ba96c240b7fa1ae3471d-Abstract-Conference.html) | [Code](https://github.com/NVlabs/Fast-dLLM) |
| [dKV-Cache: The Cache for Diffusion Language Models](https://arxiv.org/abs/2505.15781) | [NeurIPS 2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/db0ee27cb50dd9087b133f6e7d28a90e-Abstract-Conference.html) | [Code](https://github.com/horseee/dKV-Cache) |

<details>
<summary>Reading notes</summary>

- **Token–Expert Affinity** — Groups correlated token-routing patterns and co-activated experts to coordinate distributed placement, token assignment and runtime adaptation for block diffusion MoEs.
- **Phase-MoE** — Constrains available experts by the number of masks during block denoising and schedules requests with similar denoising phases to improve expert reuse. Prefill routing remains unrestricted.
- **TideCache** — When discrete token insertions or deletions move positions, re-rotates cached keys to the new indices and refreshes stale content representations. The release implements inference with DreamOn using existing backbone weights.
- **ChronoServe** — Co-batches prompt and denoising blocks and handles block transitions on the GPU using pre-leased KV pages. The host reschedules on request arrival or completion; serving gains do not change the discrete token state or sampling rule.
- **Denoising Residuals** — Carries attention activations across denoising steps after subtracting progress signals estimated separately for masked and committed tokens; hidden-state reuse does not make the token state continuous.
- **Sillage** — Serves block-diffusion MoE models by keeping commit decisions on device, skipping positions whose KV has stabilized and reducing expert communication overhead.
- **Rider** — Temporarily caches stable positions, periodically refreshes them and restores local recomputation after edits so rollback remains possible. Public code covers decoding and benchmarking.
- **Temporal Expert Caching** — Reuses expert outputs for stable tokens and prefetches expert weights from previous-step routing when the full model cannot fit on the GPU.
- **Flash-dLLM** — Couples cache management with a draft-and-verify procedure driven by the diffusion model itself.
- **Polestar** — Uses representation drift to identify stale cache entries and decide which tokens are ready to commit.
- **Dynamic-dLLM** — Combines layer-aware cache updates with a confidence threshold that adapts during parallel decoding.
- **Prefilling-dLLM** — Prefills a long prefix in chunks and caches its KV states to reduce repeated encoding during denoising.
- **BiCache** — Reuses shared-prefix KV states across requests while accounting for bidirectional attention.
- **EntropyCache** — Triggers KV-cache recomputation using the maximum entropy among newly decoded token distributions.
- **SPA-Cache** — Uses a low-dimensional singular subspace to find tokens whose KV states most need refreshing.
- **Focus-dLLM** — Predicts decodable regions from previous confidence scores and prunes attention while preserving attention sinks.
- **FOCUS** — Uses attention-derived importance to focus computation on decodable positions in large-batch inference.
- **Structured Sparse Attention** — Selects and reuses geometric sparse attention patterns for long-context inference in UltraLLaDA and Dream without retraining.
- **dLLM-Serve** — Coordinates activation memory, request scheduling and sparse attention for serving diffusion LLMs.
- **ODB** — Coordinates separate boundaries for prefill and decoding to reduce unnecessary diffusion computation.
- **Elastic-Cache** — Adapts the cache-refresh schedule by layer as token representations change over denoising steps.
- **MaskKV** — Uses attention from masked queries to score the prompt KV entries retained by each head.
- **dInfer** — Separates diffusion iteration, decoding policy and cache management in an inference engine for dLLMs.
- **d²Cache** — Selects tokens in two stages to refresh some KV states while reusing the remainder.
- **Sparse-dLLM** — Combines dynamic cache eviction with sparse attention by tracking persistently important tokens.
- **dLLM-Cache** — Caches the static prompt at long intervals and selectively refreshes the changing response.
- **Fast-dLLM** — Reuses KV states across denoising steps and commits several high-confidence tokens in parallel.
- **dKV-Cache** — Delays KV caching according to token stability and selectively reuses states during denoising.

</details>

<a id="sampling-edit"></a>

### Remasking and revision

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [MCMC-Guided Remasking for Discrete Diffusion: Bias-Controlled Parallel Inference](https://arxiv.org/abs/2612.39913) | arXiv 2026 | — |
| [When Does Blocking a Copy Repair Code in Masked Diffusion Language Models?](https://arxiv.org/abs/2612.37294) | arXiv 2026 | — |
| [Closing Performance Gap for Diffusion Language Models under Low Inference Budgets](https://arxiv.org/abs/2611.25763) | arXiv 2026 | — |
| [Learning When Diffusion Language Models Should Regenerate](https://arxiv.org/abs/2611.17320) | arXiv 2026 | [Code](https://github.com/minhaeoh/DiVR) |
| [When Should Diffusion Language Models Reconsider Their Commitments?](https://arxiv.org/abs/2611.11551) | arXiv 2026 | — |
| [Test-time Scaling for Diffusion Language Models with Frequency-Aware Remasking](https://arxiv.org/abs/2611.10486) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155012) | — |
| [CoDR: Training-Free Confidence-Drift Remasking for Diffusion Language Models](https://arxiv.org/abs/2610.08833) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1230/) | [Code](https://github.com/YueWu0301/CoDR) |
| [CORE: Context-Robust Remasking for Diffusion Language Models](https://arxiv.org/abs/2602.04096) | [ICML 2026](https://proceedings.mlr.press/v306/zhai26b.html) | [Code](https://github.com/UCF-CRCV/core) |
| [Reversible Diffusion Decoding for Diffusion Language Models](https://arxiv.org/abs/2602.00150) | arXiv 2026 | — |
| [Renoise Consistency: Unlocking Efficient Self-Correction for Diffusion Large Language Models](https://neurips.cc/virtual/2026/poster/151651) | NeurIPS 2026 | — |
| [Saber: Efficient Sampling with Adaptive Acceleration and Backtracking Enhanced Remasking for Diffusion Language Model in Code Generation](https://arxiv.org/abs/2510.18165) | [ACL 2026](https://aclanthology.org/2026.acl-long.165/) | [Code](https://github.com/zhaoyMa/Saber) |
| [Don't Settle Too Early: Self-Reflective Remasking for Diffusion Language Models](https://arxiv.org/abs/2509.23653) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5d8bc24ef15b7a808b6dc403c01583e2-Abstract-Conference.html) | [Code](https://github.com/maple-research-lab/RemeDi) · [Weights](https://huggingface.co/maple-research-lab/RemeDi-Instruct) |
| [Remasking Discrete Diffusion Models with Inference-Time Scaling](https://arxiv.org/abs/2503.00307) | [NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/d877ea0dd78bdbe54830670618c1de09-Abstract-Conference.html) | [Code](https://github.com/kuleshov-group/remdm) |

<details>
<summary>Reading notes</summary>

- **BReSC** — Balances token remasking transitions with coordinate-wise detailed balance and controls simultaneous updates using a staleness proxy. The theoretical bias analysis uses idealized assumptions.
- **Blocking a Copy** — Analyzes why remasked buggy code is often copied back, derives thresholds for suppressing the original token at selected sites, and evaluates local fallbacks versus retries under explicit call budgets.
- **CaRR** — Remasks selected edits and recovers earlier candidates using an editable model's existing forward passes.
- **DiVR** — Trains a verifier on end-of-trajectory correctness to decide when to regenerate a block and which candidate to keep.
- **PURL** — Learns which visible positions to revise, which masks to reveal and which token values to predict.
- **Frequency-Aware Remasking** — Uses prediction frequencies across denoising steps to guide remasking during test-time scaling.
- **CoDR** — Remasks committed tokens whose confidence falls as later context becomes available.
- **CORE** — Finds tokens whose predictions change under context perturbations and remasks them for revision.
- **RDD** — Rolls decoding back and remasks uncertain positions to recover from early commitment errors.
- **Renoise Consistency** — Returns intermediate predictions to noisy states so a pretrained decoder can revisit earlier decisions.
- **Saber** — Adapts sampling speed to local difficulty and backtracks to remask mistakes in structured outputs.
- **RemeDi** — Trains masked diffusion models to revise existing tokens through remask-aware fine-tuning.
- **ReMDM** — Derives a sampler that can remask previously revealed tokens in pretrained discrete diffusion models.

</details>

<a id="sampling-length"></a>

### Block size, output length and stopping

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models](https://arxiv.org/abs/2612.16437) | AAAI 2027 | [Code](https://github.com/Yumo199/Suppress-Release-Decoding) |
| [PACE-dLLM: Elastic Block Decoding via Confidence Cliff Estimation for Diffusion Language Models](https://arxiv.org/abs/2609.26249) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149141) | [Code](https://github.com/shawnluxc/PACE-dLLM) |
| [CARVE: Verified Expansion for Variable-Length Generation in Diffusion Language Models](https://arxiv.org/abs/2608.30922) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2411/) | [Code](https://github.com/wailji/CARVE) |
| [Survival-Guided Length Control for Efficient Diffusion Language Models](https://arxiv.org/abs/2608.26374) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.17/) | — |
| [Length-Adaptive Decoding for Masked Diffusion Machine Translation](https://arxiv.org/abs/2608.22274) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.623/) | [Code](https://github.com/Entropy-Valley/Entropy-Valley) · [Weights](https://huggingface.co/YanZhanPKU/Entropy-Valley-LLaDA-8B-En2Zh) |
| [When to Change the Canvas? Safe Adaptive Variable-Length Decoding for Diffusion Language Models](https://aclanthology.org/2026.findings-emnlp.2224/) | Findings of EMNLP 2026 | — |
| [Predict, Don’t Iterate: Efficient Adaptive-Length Infilling for Diffusion Language Models](https://aclanthology.org/2026.emnlp-main.1053/) | EMNLP 2026 | [Code](https://github.com/Hsu1023/PILL) · [Weights](https://github.com/Hsu1023/PILL/tree/main/checkpoints) |
| [Improving the Throughput of Diffusion-based Large Language Models via a Training-Free Confidence-Aware Calibration](https://arxiv.org/abs/2512.07173) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.478/) | [Code](https://github.com/juchengshen/CadLLM) |
| [Fast-Decoding Diffusion Language Models via Progress-Aware Confidence Schedules](https://arxiv.org/abs/2512.02892) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.1782/) | [Code](https://github.com/amr-mohamedd/SchED) |
| [Diffusion LLM with Native Variable Generation Lengths: Let [EOS] Lead the Way](https://arxiv.org/abs/2510.24605) | arXiv 2025 | [Code](https://github.com/maomaocun/dLLM-Var) · [Weights](https://huggingface.co/maomaocun/dLLM-Var) |
| [Rainbow Padding: Mitigating Early Termination in Instruction-Tuned Diffusion LLMs](https://arxiv.org/abs/2510.03680) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/203221ce5041eddbe0800cef81bfb987-Abstract-Conference.html) | [Code](https://github.com/quasar529/rainbow-padding) · [Weights](https://huggingface.co/quasar529/rainbow-padding-llada) |
| [AdaBlock-dLLM: Semantic-Aware Diffusion LLM Inference via Adaptive Block Size](https://arxiv.org/abs/2509.26432) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e2eeb89acc98e8e506d719e330cbc43a-Abstract-Conference.html) | [Code](https://github.com/lgxi24/AdaBlock-dLLM) |
| [Diffusion Language Models Know the Answer Before Decoding](https://arxiv.org/abs/2508.19982) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/daadbff4d4ea884ca3d9d389a1dfc61c-Abstract-Conference.html) | [Code](https://github.com/pixeli99/Prophet) |

<details>
<summary>Reading notes</summary>

- **Suppress-Release Decoding** — Downweights confidence far ahead early in denoising and later releases those positions; contrasts premature stopping in global decoding with repetition across blocks. The release has decoding and evaluation code.
- **PACE-dLLM** — Fits the drop in confidence across the current window to adapt the block's look-ahead horizon. The release implements inference for LLaDA and Dream with existing backbone weights.
- **CARVE** — Tests a larger canvas and accepts expansion only when that counterfactual supports it.
- **Survival-Guided Length Control** — Models sequence termination as a discrete-time survival process to predict output length.
- **Entropy-Valley** — Studies entropy-based revealing and target-length selection in masked diffusion machine translation.
- **SACD** — Edits the output canvas conservatively to avoid disrupting stable regions of a denoising trajectory.
- **PILL** — Probes the model to estimate the length needed to infill a gap without a preset length.
- **CadLLM** — Uses block confidence to adapt the block size, step size and commit threshold during decoding.
- **SchED** — Aggregates logit margins across the output span to decide when to stop denoising early.
- **dLLM-Var** — Trains the model to predict the end-of-sequence token while retaining bidirectional block generation.
- **Rainbow Padding** — Cycles through distinct padding tokens to reduce excessive end-of-sequence probability.
- **AdaBlock-dLLM** — Uses a volatility band in token confidence to choose block sizes during semi-autoregressive decoding.
- **Prophet** — Detects early answer convergence to decide when the remaining tokens can be committed together.

</details>

<a id="sampling-search"></a>

### Speculative decoding and trajectory search

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [SoloSpec: Turning Any LLM into Its Own Diffusion Drafter](https://arxiv.org/abs/2612.23239) | arXiv 2026 | — |
| [Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models](https://arxiv.org/abs/2612.13589) | arXiv 2026 | — |
| [LoopD: Diffusion Drafting for Looped Language Models](https://arxiv.org/abs/2612.03418) | arXiv 2026 | — |
| [Trajectory-Level Speculative Decoding for Diffusion Language Models](https://arxiv.org/abs/2608.27514) | [ICML 2026](https://proceedings.mlr.press/v306/pan26e.html) | — |
| [BlockBatch: Multi-Scale Consensus Decoding for Efficient Diffusion Language Model Inference](https://arxiv.org/abs/2605.29233) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1492/) | [Code](https://github.com/Laurence-Wu/BlockBatch) |
| [Free Lunch for Pass@k? Low Cost Diverse Sampling for Diffusion Language Models](https://arxiv.org/abs/2603.04893) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/148432) | [Code](https://github.com/sean-lamont/odd) |
| [dVoting: Fast Voting for dLLMs](https://arxiv.org/abs/2602.12153) | arXiv 2026 | [Code](https://github.com/fscdc/dVoting) |
| [UnMaskFork: Test-Time Scaling for Masked Diffusion via Deterministic Action Branching](https://arxiv.org/abs/2602.04344) | [ICML 2026](https://proceedings.mlr.press/v306/misaki26a.html) | — |
| [Efficient Test-Time Scaling via Hierarchical Search and Self-Verification for Discrete Diffusion Language Models](https://arxiv.org/abs/2602.01842) | [ICML 2026](https://icml.cc/virtual/2026/poster/64102) | [Code](https://github.com/viiika/Prism) |
| [Improving Diffusion Language Model Decoding through Joint Search in Generation Order and Token Space](https://arxiv.org/abs/2601.20339) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.24/) | — |
| [LoPA: Scaling dLLM Inference via Lookahead Parallel Decoding](https://arxiv.org/abs/2512.16229) | arXiv 2025 | [Code](https://github.com/SJTU-DENG-Lab/LoPA) |
| [Beyond Confidence: Adaptive and Coherent Decoding for Diffusion Language Models](https://arxiv.org/abs/2512.02044) | [ICML 2026](https://proceedings.mlr.press/v306/chen26ci.html) | — |
| [Lookahead Unmasking Elicits Accurate Decoding in Diffusion Language Models](https://arxiv.org/abs/2511.05563) | [ICML 2026](https://icml.cc/virtual/2026/poster/64337) | — |
| [Self Speculative Decoding for Diffusion Large Language Models](https://arxiv.org/abs/2510.04147) | arXiv 2025 | — |
| [Self-Speculative Masked Diffusions](https://arxiv.org/abs/2510.03929) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c87c05d73d61cf5b636293e9284bdd80-Abstract-Conference.html) | — |
| [Free Draft-and-Verification: Toward Lossless Parallel Decoding for Diffusion Large Language Models](https://arxiv.org/abs/2510.00294) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153859) | [Code](https://github.com/cychomatica/FreeDave) |
| [Structuring The Future: Diffusion LLM Speculative Decoding via Calibrated Draft Graphs](https://arxiv.org/abs/2509.18085) | [SPIGM Workshop at ICML 2026](https://spigmworkshop2026.github.io/papers/) | — |
| [Wide-In, Narrow-Out: Revokable Decoding for Efficient and Effective DLLMs](https://arxiv.org/abs/2507.18578) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/435cce71b4007699041dfffa4f034079-Abstract-Conference.html) | [Code](https://github.com/Feng-Hong/WINO-DLLM) |

<details>
<summary>Reading notes</summary>

- **SoloSpec** — Switches on an attention LoRA to draft a block of discrete tokens bidirectionally, then switches it off to verify causally with the same frozen backbone and cache. Diffusion is used for drafting, not to replace the verifier distribution.
- **ReTrace** — Uses evidence that arrives late in one denoising run to intervene earlier in another, then checks alternatives without access to reference answers.
- **LoopD** — Adapts a shallow loop with low-rank parameters to draft future tokens in parallel while deeper loops verify earlier tokens. The target decoder remains autoregressive.
- **Trajectory-Level SD** — Speculates over trajectories of multi-token denoising updates, including their positions and reveal order.
- **BlockBatch** — Runs several block-size trajectories concurrently and exploits their complementary predictions.
- **Low-Cost Diverse Sampling** — Encourages batch diversity by repelling intermediate samples from the features of earlier samples.
- **dVoting** — Compares samples of the same prompt and refines the positions where their token predictions disagree.
- **UnMaskFork** — Builds a search tree over unmasking trajectories and explores it with Monte Carlo tree search.
- **LLaDA-S** — Allocates test-time compute across denoising trajectories with hierarchical search and verification.
- **Order-Token Search** — Searches jointly over unmasking order and token values, using estimated likelihoods to prune trajectories.
- **LoPA** — Explores alternative token-filling orders in parallel and selects branches with greater future parallelism.
- **Coherent Contextual Decoding** — Reuses historical contexts to estimate token marginals and reject incoherent decoding paths early.
- **Lookahead Unmasking** — Proposes alternative unmasking paths and uses their sequence uncertainty to select the next trajectory.
- **SSD** — Uses the same diffusion model to draft and verify updates to several token positions.
- **Self-Speculative Masked Diffusions** — Uses a causal mask in the final attention layer to draft and validate joint predictions over masked positions.
- **FreeDave** — Treats future token predictions as drafts and verifies them in subsequent diffusion passes.
- **Spiffy** — Calibrates draft graphs offline and prunes them online for self-speculative block diffusion decoding.
- **WINO** — Drafts several positions in parallel, then verifies and remasks suspicious tokens using bidirectional context.

</details>

<a id="sampling-fewstep"></a>

### Distillation and fewer sampling steps

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [SPEED: Sharpened-Teacher Distillation for Parallel Decoding of Diffusion Language Models](https://icml.cc/virtual/2026/poster/62409) | [ICML 2026](https://proceedings.mlr.press/v306/shen26z.html) | — |
| [dParallel: Learnable Parallel Decoding for dLLMs](https://arxiv.org/abs/2509.26488) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/57250222014c35949476f3f272c322d2-Abstract-Conference.html) | [Code](https://github.com/czg1225/dParallel) · [Weights](https://huggingface.co/Zigeng/dParallel-LLaDA-8B-instruct) |
| [Learning to Parallel: Accelerating Diffusion Large Language Models via Learnable Parallel Decoding](https://arxiv.org/abs/2509.25188) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86b1472b3eb0e1111cb9e496bdb3baf3-Abstract-Conference.html) | [Code](https://github.com/ims-kdks/Learning-to-Parallel-Decoding) |
| [Learnable Sampler Distillation for Discrete Diffusion Models](https://arxiv.org/abs/2509.19962) | [NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/657a088c0d3a985a2ef017240c2ad40d-Abstract-Conference.html) | [Code](https://github.com/feiyangfu/LSD) |
| [Jump Your Steps: Optimizing Sampling Schedule of Discrete Diffusion Models](https://arxiv.org/abs/2410.07761) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f00aa3e7878d109618f5edeb36e2c6d3-Abstract-Conference.html) | [Code](https://github.com/sony/jys) |

<details>
<summary>Reading notes</summary>

- **SPEED** — Uses a sharpened teacher distribution during distillation to increase the size of reliable parallel decoding groups.
- **dParallel** — Distills a model's sampling trajectories to make multiple masked positions confident earlier.
- **Learn2PD** — Trains a lightweight filter to predict which current token predictions will survive to the final output.
- **LSD** — Trains a few-step sampler by matching score trajectories from a many-step discrete diffusion teacher.
- **Jump Your Steps** — Optimizes the sampling schedule to reduce the error introduced by simultaneous discrete updates.

</details>

<a id="sampling-other"></a>

### Other sampling methods

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [GLUQuant: Leveraging Expert Activation Geometry for 2-Bit Diffusion MoEs](https://arxiv.org/abs/2612.40315) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | — |
| [Two-Stage Hidden-State Safety Monitoring for Masked Diffusion Language Models](https://arxiv.org/abs/2612.28745) | arXiv 2026 | — |
| [CommitQuant: Commitment-Aware Quantization for Multimodal Diffusion Language Models](https://arxiv.org/abs/2611.35760) | arXiv 2026 | — |
| [On the Importance of Hidden-State Refinement in Masked Diffusion Language Models](https://arxiv.org/abs/2611.32416) | arXiv 2026 | — |
| [Quantizing Diffusion LLMs under Parallel Decoding: Commitment Risk and the Parallelism Tax](https://arxiv.org/abs/2611.30587) | arXiv 2026 | — |

<details>
<summary>Reading notes</summary>

- **GLUQuant** — Quantizes DiffusionGemma expert matrices based on shared gate/up activation subspaces and expert-specific down projections, distinguishing shared and private directions under a bit budget. Changes weights, not the categorical denoising state.
- **Two-Stage Safety Monitor** — Uses a hidden-state probe on the initial masked canvas and a second probe on the completed canvas to monitor safety; the second stage adds a forward pass, not a measured latency figure.
- **CommitQuant** — Calibrates decoder quantization to preserve which positions and values the full-precision model commits, rather than using feature error alone.
- **CSRR** — Carries detached final-layer features from one denoising step into the next while retaining discrete masked-token updates.
- **DECAL** — Studies W4A4 under cached confidence-threshold decoding: quantization can change forced commits and increase forward passes even when top predictions are unchanged.

</details>

<a id="topic-evaluation"></a>

## Evaluation and analysis

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Does the Denoising Trajectory Reveal the Source of Uncertainty in Diffusion Language Models?](https://arxiv.org/abs/2612.40478) | ICLR 2027 (accepted) | [Code](https://github.com/SimeonAllmendinger/soul) |
| [SpanBench: When Does Bidirectional Generation Help? Masked Diffusion for Multi-Span Infilling and Local Editing](https://arxiv.org/abs/2612.34167) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | [Code](https://github.com/moonshot-s/spanbench) |
| [When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving](https://arxiv.org/abs/2612.29041) | arXiv 2026 | — |
| [Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness](https://arxiv.org/abs/2612.28946) | arXiv 2026 | — |
| [Where, When, and How to Steer Diffusion Language Models](https://arxiv.org/abs/2612.11158) | arXiv 2026 | — |
| [Separating Rate from Signal in Per-Token Masking Schedules in Diffusion Language Models](https://arxiv.org/abs/2612.07723) | NeurIPS 2026 PriGM Workshop | — |
| [Coordination or Conditioning? What Parallel Decoding Loses in Diffusion Language Models](https://arxiv.org/abs/2612.06600) | arXiv 2026 | — |
| [Logical Equivariance in Diffusion Language Models](https://arxiv.org/abs/2611.39068) | arXiv 2026 | — |
| [Pitfalls of Dependency-Ready Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2611.33823) | arXiv 2026 | — |
| [How Much Dependency Can a Marginal Rule See? Total Correlation in Diffusion LM Parallel Decoding](https://arxiv.org/abs/2611.31990) | [NeurIPS 2026 DiffuLM Workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) | [Code](https://github.com/DovudAsadov/dllm-total-correlation) |
| [The Answer Is Not the State: Trajectory-Level Corrigibility in Diffusion Language Models](https://arxiv.org/abs/2611.29937) | arXiv 2026 | — |
| [Revisiting the 16x Pretraining Compute Gap between Diffusion and Autoregressive Language Models](https://arxiv.org/abs/2610.17590) | arXiv 2026 | — |
| [Subliminal Clocks: Latent Time Modelling in Diffusion Language Models](https://arxiv.org/abs/2607.01774) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1749/) | — |
| [ParallelBench: Understanding the Trade-offs of Parallel Decoding in Diffusion LLMs](https://arxiv.org/abs/2510.04767) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9156b0f6dfa9bbd18c79cc459ef5d61c-Abstract-Conference.html) | [Code](https://github.com/furiosa-ai/ParallelBench) |
| [Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions](https://arxiv.org/abs/2502.06768) | [ICML 2025](https://proceedings.mlr.press/v267/kim25ah.html) | — |
| [Masked Diffusion Models are Secretly Time-Agnostic Masked Models and Exploit Inaccurate Categorical Sampling](https://arxiv.org/abs/2409.02908) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/9e3b203e72c4e058de26d02a92a81844-Abstract-Conference.html) | — |

<details>
<summary>Reading notes</summary>

- **SOUL** — Examines whether position-by-step uncertainty signals from a masked token canvas separate ambiguity, missing knowledge and other sources of uncertainty. Releases benchmark and trajectory analysis code.
- **SpanBench** — Compares Dream-Coder multi-span discrete mask infilling with its autoregressive initializer under controlled length hints and code-editing tasks; reports the limits of generalizing from shared-name infilling to open-ended edits. Public code covers evaluation.
- **Stopping Semantics** — Measures how freezing completed rows during batched MoE denoising can change other requests’ outputs. Separates raw-token stopping behavior from aggregate task accuracy and compares fixed batches with solo decoding.
- **Sparse Token Informativeness** — Uses late masked-region entropy and large uncertainty shifts after particular token commitments to detect hallucinations from one denoising run, without fitting an auxiliary detector.
- **Diffusion Activation Steering** — Compares interventions on prompt, committed and masked positions under matched settings; separates steering location, timing and strength.
- **Per-Token Masking Schedule Controls** — Uses matched masking schedules to separate average masking rate, weight dispersion and assigning weights to particular tokens.
- **Coordination vs. Conditioning** — Separates the cost of independently sampling simultaneous positions from using predictions that were not refreshed after earlier commits; compares against a matched sequential order.
- **Logical Equivariance** — Pairs equivalent versions of reasoning problems to separate presentation effects from sampling variance, then tests reasoning-state masking and presentation randomization.
- **Dependency-Ready Audit** — Checks when attention-based dependency ordering approaches left-to-right decoding and bounds whether revealing other tokens can overturn a high-margin prediction.
- **Total Correlation** — Measures conditional total correlation for fixed sets of positions and tests how much per-position marginals predict it. The repository provides measurement and analysis code.
- **Trajectory Corrigibility** — Compares remasking answer tokens alone with remasking the rationale too; retained rationale can reconstruct an old answer after evidence changes.
- **Revisiting the compute gap** — Measures likelihood along generated orders and tests how architecture and block size affect pretraining comparisons.
- **Subliminal Clocks** — Probes whether hidden states encode denoising time when the model receives no explicit timestep input.
- **ParallelBench** — Varies decoding parallelism over controlled tasks to measure where token dependencies reduce accuracy.
- **Train for the Worst, Plan for the Best** — Separates training-time order coverage from adaptive generation order on reasoning tasks.
- **Time-agnostic masked models** — Shows how finite-precision categorical sampling changes token diversity and distorts generative-perplexity comparisons.

</details>

<a id="topic-applications"></a>

## Applications

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models](https://arxiv.org/abs/2612.26721) | arXiv 2026 | [Code](https://github.com/TalOved1/RtR) |
| [TIDEmark: Joint Token Watermarking for Diffusion Language Models via Multi-Marginal Optimal Transport](https://arxiv.org/abs/2611.39168) | arXiv 2026 | [Code](https://github.com/omerlux/TIDEmark) |
| [StreamDLM: Streaming Video Understanding with Diffusion Large Language Model](https://arxiv.org/abs/2611.38688) | arXiv 2026 | — |
| [Diffuse to Compress: Leveraging Diffusion LMs for Lossless Compression](https://arxiv.org/abs/2608.11249) | arXiv 2026 | — |
| [Stoicheia: Character-Level Masked Diffusion for Ancient Greek Textual Restoration, Parsing, and Metrical Scansion](https://arxiv.org/abs/2608.07249) | arXiv 2026 | [Code](https://github.com/ericu9500/stoicheia) · [Weights](https://huggingface.co/Ericu950/Stoicheia-doc_clean) |
| [Diffusion-Proof: Recipe for Formal Theorem Proving Beyond Auto-Regressive Generation](https://arxiv.org/abs/2606.19315) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1367/) | — |
| [Detect, Remask, Repair: Diffusion Editing for Faithful Summarization of Evolving Contexts](https://arxiv.org/abs/2606.12807) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1876/) | — |
| [Diffusion Language Models for Speech Recognition](https://arxiv.org/abs/2604.14001) | arXiv 2026 | — |
| [Stable-DiffCoder: Pushing the Frontier of Code Diffusion Large Language Model](https://arxiv.org/abs/2601.15892) | arXiv 2026 | [Code](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Base/blob/main/modeling_stable_diffcoder.py) · [Weights](https://huggingface.co/ByteDance-Seed/Stable-DiffCoder-8B-Base) |
| [Dream-Coder 7B: An Open Diffusion Language Model for Code](https://arxiv.org/abs/2509.01142) | arXiv 2025 | [Code](https://github.com/DreamLM/Dream-Coder) · [Weights](https://huggingface.co/Dream-org/Dream-Coder-v0-Base-7B) |
| [Seed Diffusion: A Large-Scale Diffusion Language Model with High-Speed Inference](https://arxiv.org/abs/2508.02193) | arXiv 2025 | — |
| [DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation](https://arxiv.org/abs/2506.20639) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1a5b00e59818e4be1c89855a8b921903-Abstract-Conference.html) | [Code](https://github.com/apple-aiml-research/ml-diffucoder) · [Weights](https://huggingface.co/apple/DiffuCoder-7B-cpGRPO) |
| [Diffusion-NAT: Self-Prompting Discrete Diffusion for Non-Autoregressive Text Generation](https://arxiv.org/abs/2305.04044) | [EACL 2024](https://aclanthology.org/2024.eacl-long.86/) | [Code](https://github.com/RUCAIBox/DiffusionNAT) |

<details>
<summary>Reading notes</summary>

- **Remask to Repair** — Locates suspicious lines with masked reconstruction, fills local edits using a learned length-free filler and falls back to rewriting if visible tests fail. Also compares an autoregressive fill-in-the-middle variant.
- **TIDEmark** — Uses multi-marginal optimal transport to watermark jointly generated token blocks, with author implementations for generation and detection.
- **StreamDLM** — Decides when to respond with a gate, then denoises text blocks while holding the video context fixed inside each block and refreshing it between blocks.
- **Diffuse to Compress** — Chooses which symbols to encode in parallel with a diffusion LM used for lossless text compression.
- **Stoicheia** — Uses character-level masked diffusion to restore damaged Ancient Greek text and studies structural annotations.
- **Diffusion-Proof** — Pairs whole-proof generation with a block-diffusion corrector that rewrites local proof spans.
- **Detect, Remask, Repair** — Locates stale spans in an existing summary and refills them when new source material arrives.
- **Diffusion LMs for ASR** — Rescores recognition hypotheses with discrete diffusion and combines a uniform-state LM with CTC during joint decoding.
- **Stable-DiffCoder** — Tests block diffusion continued pretraining for code against an autoregressive counterpart under matched conditions.
- **Dream-Coder 7B** — Adapts a code LM to masked diffusion for both code generation and bidirectional infilling.
- **Seed Diffusion Preview** — Reports a code-focused discrete diffusion model and benchmarks its parallel generation on programming tasks.
- **DiffuCoder** — Studies how a masked code model chooses generation order and pairs complementary masks during reinforcement learning.
- **Diffusion-NAT** — Combines a BART denoiser with iterative self-prompting for conditional text generation.

</details>
