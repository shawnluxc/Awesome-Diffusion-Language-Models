# Continuous diffusion

[English](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [中文首页](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [Models / 模型](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) · [Evaluation / 评测](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation)

The noisy state is a real-valued vector, such as a token embedding, simplex logit or encoded latent.

[Foundations and objectives (14)](#topic-foundations) · [Model families and pretraining (19)](#topic-models) · [Alignment, distillation and reasoning (6)](#topic-training) · [Sampling and serving (7)](#topic-inference) · [Evaluation and analysis (5)](#topic-evaluation) · [Applications (6)](#topic-applications)

<a id="topic-foundations"></a>

## Foundations and objectives

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Spherical Brownian Diffusion for Language Modeling](https://arxiv.org/abs/2610.35101) | arXiv 2026 | — |
| [CoBit: Language Modeling with Bitstream Diffusion](https://arxiv.org/abs/2605.07013) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/151917) | [Code](https://github.com/GBATZOLIS/BitstreamDiffusion) · [Weights](https://huggingface.co/gbatzolis/CoBit) |
| [Unlocking Continuous Diffusion Language Models via Discrete Stochastic Localization](https://arxiv.org/abs/2602.16169) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153666) | — |
| [CANDI: Hybrid Discrete-Continuous Diffusion Models](https://arxiv.org/abs/2510.22510) | [ICML 2026](https://proceedings.mlr.press/v306/pynadath26a.html) | — |
| [Coevolutionary Continuous Discrete Diffusion: Make Your Diffusion Language Model a Latent Reasoner](https://arxiv.org/abs/2510.03206) | [ICML 2026](https://proceedings.mlr.press/v306/zhou26bd.html) | [Code](https://github.com/zhouc20/CCDD) |
| [Continuously Augmented Discrete Diffusion model for Categorical Generative Modeling](https://arxiv.org/abs/2510.01329) | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/39b77b5e422b4e070e2811b73ea9bcf7-Abstract-Conference.html) | [Code](https://github.com/apple-aiml-research/ml-cadd) · [Weights](https://huggingface.co/apple/CADD-Base-7B) |
| [Unifying Continuous and Discrete Text Diffusion with Non-simultaneous Diffusion Processes](https://arxiv.org/abs/2505.22165) | [ACL 2025](https://aclanthology.org/2025.acl-long.565/) | — |
| [Smoothie: Smoothing Diffusion on Token Embeddings for Text Generation](https://arxiv.org/abs/2505.18853) | [ICML 2026](https://proceedings.mlr.press/v306/shabalin26a.html) | [Code](https://github.com/ashaba1in/smoothie) |
| [Continuous Diffusion Model for Language Modeling](https://arxiv.org/abs/2502.11564) | [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/117701) | [Code](https://github.com/harryjo97/RDLM) |
| [Likelihood-Based Diffusion Language Models](https://arxiv.org/abs/2305.18619) | [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/35b5c175e139bff5f22a5361270fce87-Abstract-Conference.html) | [Code](https://github.com/igul222/plaid) · [Weights](https://github.com/igul222/plaid/releases/tag/v1.0.0) |
| [Continuous diffusion for categorical data](https://arxiv.org/abs/2211.15089) | arXiv 2022 | — |
| [Self-conditioned Embedding Diffusion for Text Generation](https://arxiv.org/abs/2211.04236) | arXiv 2022 | — |
| [Analog Bits: Generating Discrete Data using Diffusion Models with Self-Conditioning](https://arxiv.org/abs/2208.04202) | [ICLR 2023](https://iclr.cc/virtual/2023/poster/11907) | [Code](https://github.com/google-research/pix2seq) |
| [Diffusion-LM Improves Controllable Text Generation](https://arxiv.org/abs/2205.14217) | [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/1be5bc25d50895ee656b8c2d9eb89d6a-Abstract-Conference.html) | [Code](https://github.com/XiangLi1999/Diffusion-LM) |

<details>
<summary>Reading notes</summary>

- **SBD** — Uses Brownian motion on a sphere to define a forward process and compares samplers for its reverse process.
- **CoBit** — Represents tokens by fixed-width bits and denoises their continuous noisy values with contextual corrections.
- **DSL** — Uses unit-sphere token embeddings and a continuous localization channel; a denoiser that reads the noisy state supports both continuous and hybrid schedules.
- **CANDI** — A hybrid process separates discrete identity corruption from continuous degradation of category ranks.
- **CCDD** — Couples discrete sequence updates to an evolving continuous latent state used across reasoning steps.
- **CADD** — Pairs masked discrete tokens with noisy continuous hints that carry information between denoising steps.
- **NeoDiff** — Uses a Poisson forward process and per-token time prediction so words can denoise at different rates.
- **Smoothie** — Gradually smooths token representations according to semantic similarity during the forward process.
- **RDLM** — Constructs a continuous diffusion on the geometry of categorical distributions and connects it to discrete noising.
- **Plaid** — Optimizes a likelihood bound jointly over token embeddings, noise schedule and denoiser.
- **CDCD** — Learns a categorical denoiser over Gaussian-corrupted representations and warps diffusion time to allocate training effort.
- **SED** — Feeds previous clean-embedding estimates back into the denoiser to improve unconditional and conditional generation.
- **Analog Bits** — Diffuses real-valued versions of binary codes with self-conditioning, including a text-output image-captioning experiment.
- **Diffusion-LM** — Diffuses word vectors and steers the denoising path with gradients for constraints such as syntax.

</details>

<a id="topic-models"></a>

## Model families and pretraining

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Continuous Diffusion Language Models Can Beat GPTs on Intelligence Tasks](https://arxiv.org/abs/2612.40371) | arXiv 2026 | — |
| [Into the Continuum: Efficient Semi-Continuous Diffusion LLMs](https://arxiv.org/abs/2612.16310) | arXiv 2026 | [Code](https://github.com/xyangzhou/SC-dLLM) · [Weights](https://huggingface.co/xyangzhou/SC-dLLM) |
| [LLaCO: Continuous Diffusion for Large Language Models with Competition-Aware Semantic Scheduling](https://arxiv.org/abs/2610.32604) | arXiv 2026 | [Code](https://github.com/WhenGIX/LLaCO) · [Weights](https://huggingface.co/escapist413/LLaCO-8B) |
| [Cola2: Co-Adaptive Hierarchical Language Modeling with Continuous Semantic Compression and Balanced Discrete Generation](https://arxiv.org/abs/2610.31305) | arXiv 2026 | — |
| [Denoising Blocks, Not Tokens: Efficient Compressed Continuous Diffusion with Branching Token Realization](https://arxiv.org/abs/2610.09311) | ICLR 2027 (accepted) | — |
| [Denoising Hierarchical Representations: Joint Continuous Diffusion for Language Modeling](https://arxiv.org/abs/2610.08738) | arXiv 2026 | [Code](https://github.com/matol-16/HCDLM) · [Weights](https://huggingface.co/matol-16/hcdlm) |
| [Large Language Continuous Diffusion Models](https://arxiv.org/abs/2610.02665) | arXiv 2026 | [Code](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B/blob/main/modeling_nemotron_labs_sigma.py) · [Weights](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B) |
| [AURORA-LM: Autoencoding Unified Representation for Continuous-Latent Diffusion Language Modeling](https://arxiv.org/abs/2608.02602) | arXiv 2026 | [Code](https://github.com/fyv587/AURORA-LM) · [Weights](https://huggingface.co/fyv587/aurora-gpt2-owt) |
| [DSL-LLaDA: Scaling Continuous Denoising to 8B Masked Diffusion LMs](https://arxiv.org/abs/2606.01024) | [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2101/) | [Code](https://github.com/fengsxy/DSL-LLaDA) · [Weights](https://huggingface.co/liddlefish/DSL-LLaDA-Beta1) |
| [BitLM: Unlocking Multi-Token Language Generation with Bitwise Continuous Diffusion](https://arxiv.org/abs/2605.11577) | arXiv 2026 | — |
| [Continuous Latent Diffusion Language Model](https://arxiv.org/abs/2605.06548) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154716) | [Code](https://github.com/ByteDance-Seed/Cola-DLM) · [Weights](https://huggingface.co/ByteDance-Seed/Cola-DLM) |
| [CoDAR: Continuous Diffusion Language Models are More Powerful Than You Think](https://arxiv.org/abs/2603.02547) | [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1007/) | — |
| [TESS 2: A Large-Scale Generalist Diffusion Language Model](https://arxiv.org/abs/2502.13917) | [ACL 2025](https://aclanthology.org/2025.acl-long.1029/) | [Code](https://github.com/hamishivi/tess-2) · [Weights](https://huggingface.co/hamishivi/tess2-v0.3) |
| [Large Concept Models: Language Modeling in a Sentence Representation Space](https://arxiv.org/abs/2412.08821) | arXiv 2024 | [Code](https://github.com/facebookresearch/large_concept_model) |
| [AR-Diffusion: Auto-Regressive Diffusion Model for Text Generation](https://arxiv.org/abs/2305.09515) | [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/7d866abba506e5a56335e4644ebe18f9-Abstract-Conference.html) | [Code](https://github.com/microsoft/ProphetNet/tree/master/AR-diffusion) |
| [TESS: Text-to-Text Self-Conditioned Simplex Diffusion](https://arxiv.org/abs/2305.08379) | [EACL 2024](https://aclanthology.org/2024.eacl-long.144/) | [Code](https://github.com/allenai/tess-diffusion) |
| [Text Generation with Diffusion Language Models: A Pre-training Approach with Continuous Paragraph Denoise](https://arxiv.org/abs/2212.11685) | [ICML 2023](https://proceedings.mlr.press/v202/lin23d.html) | [Code](https://github.com/microsoft/ProphetNet/tree/master/GENIE) |
| [Latent Diffusion for Language Generation](https://arxiv.org/abs/2212.09462) | [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b2a2bd5d5051ff6af52e1ef60aefd255-Abstract-Conference.html) | [Code](https://github.com/justinlovelace/latent-diffusion-for-language) |
| [SSD-LM: Semi-autoregressive Simplex-based Diffusion Language Model for Text Generation and Modular Control](https://arxiv.org/abs/2210.17432) | [ACL 2023](https://aclanthology.org/2023.acl-long.647/) | [Code](https://github.com/xhan77/ssd-lm) · [Weights](https://huggingface.co/xhan77/ssdlm) |

<details>
<summary>Reading notes</summary>

- **Flow MoT / IAC** — Adapts Qwen3-0.6B with a causal prefix encoder and a separate block denoiser operating on Gaussian-corrupted continuous token embeddings. Intrinsic Adaptive Commitment commits a confident leading span without separate AR verification; speculative verification is also evaluated.
- **SC-dLLM** — Converts autoregressive checkpoints to blockwise generation: each block starts masked, unresolved positions retain stochastic continuous embeddings, and confident predictions become discrete tokens. The release includes training and inference.
- **LLaCO** — Measures when noisy embeddings switch their nearest token and uses those competitions to shape the noise schedule.
- **Cola2** — Learns variable semantic spans and balances compressed continuous generation against discrete reconstruction.
- **BLD** — Denoises one latent per text block, then realizes the blocks in parallel with local autoregressive branches.
- **H-CoBit** — Jointly denoises token identities and coarse clusters of pretrained embeddings at different semantic resolutions.
- **Nemotron-Labs-Sigma** — Warm-starts blockwise Gaussian embedding diffusion from autoregressive weights and studies reasoning and code generation.
- **AURORA-LM** — Separately learns a decodable text representation and the diffusion prior that generates those representations.
- **DSL-LLaDA** — Adapts an 8B masked model with Gaussian noise over soft embedding mixtures. All positions evolve as continuous vectors before final token selection.
- **BitLM** — Runs a bitwise diffusion head over several token codes per block while retaining causal attention across blocks.
- **Cola DLM** — Compresses groups of tokens into latent vectors and recovers discrete text with a causal decoder.
- **CoDAR** — Investigates token-rounding errors and uses a contextual autoregressive decoder to read out continuous diffusion states.
- **TESS 2** — Adapts pretrained causal language models to general-purpose simplex diffusion and downstream instruction tuning.
- **Large Concept Models** — The diffusion variant predicts the next multilingual sentence embedding, which a separate decoder renders as text.
- **AR-Diffusion** — Assigns positions different noise levels so that earlier words become reliable before later words.
- **TESS** — Uses previous token probabilities for self-conditioning during simplex diffusion on text-to-text tasks.
- **GENIE** — Pretrains a source encoder and a diffusion decoder to generate complete passages by continuous denoising.
- **Latent Diffusion for Language Generation** — Diffuses a compressed sequence of continuous latents, then uses a pretrained language decoder to realize text.
- **SSD-LM** — Diffuses continuous vocabulary logits within a block and extends the sequence autoregressively across blocks.

</details>

<a id="topic-training"></a>

## Alignment, distillation and reasoning

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Designing Transformers for Continuous Diffusion Language Models](https://arxiv.org/abs/2610.22330) | arXiv 2026 | — |
| [One Latent, Many Tokens: Jointly Learning Compressed Embeddings for Efficient Language Diffusion](https://arxiv.org/abs/2609.33698) | arXiv 2026 | [Code](https://github.com/infiniteYuanyl/JPEG-DLM) · [Weights](https://huggingface.co/Seele-Yuan/JPEG-DLM) |
| [How to Train Your Latent Diffusion Language Model Jointly With the Latent Space](https://arxiv.org/abs/2605.07933) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155226) | [Code](https://github.com/MeshchaninovViacheslav/ldlm) · [Weights](https://drive.google.com/drive/folders/1_TzSeJ5PZGdiNNCoNgakIdinHWR_Q6I2) |
| [Cosmos: Compressed and Smooth Latent Space for Text Diffusion Modeling](https://arxiv.org/abs/2506.21170) | [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/117983) | [Code](https://github.com/MeshchaninovViacheslav/cosmos) |
| [DINOISER: Diffused Conditional Sequence Learning by Manipulating Noises](https://arxiv.org/abs/2302.10025) | [TACL 2024](https://github.com/yegcjs/DINOISER) | [Code](https://github.com/yegcjs/DINOISER) |
| [Empowering Diffusion Models on the Embedding Space for Text Generation](https://arxiv.org/abs/2212.09412) | [NAACL 2024](https://aclanthology.org/2024.naacl-long.261/) | [Code](https://github.com/zhjgao/difformer) · [Weights](https://drive.google.com/drive/folders/1XpF6sPd7EPcnz9uEA8-dplRvOAqeUlx1) |

<details>
<summary>Reading notes</summary>

- **LangDiT** — Studies how normalization, conditioning and gradient routing affect transformers trained for embedding diffusion.
- **JPEG-DLM** — Jointly learns a compressed embedding for several tokens with the diffusion process that models those embeddings.
- **LDLM** — Jointly trains encoder, denoiser and decoder while controlling when the diffusion loss reaches the encoder.
- **Cosmos** — Aligns a compressed autoencoder to frozen encoder features, shaping a smoother latent space for diffusion.
- **DINOISER** — Adjusts the training noise range and strengthens source conditioning for diffusion-based sequence learning.
- **Difformer** — Analyzes embedding-space training pathologies and changes the noise and decoding design for sequence generation.

</details>

<a id="topic-inference"></a>

## Sampling and serving

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [CDLM-Solver: Continuous Diffusion Language Models Can Generate One Thousand Tokens in 16 Steps](https://arxiv.org/abs/2612.41338) | arXiv 2026 | [Code](https://github.com/polyadic-research/cdlm_solver) |
| [A Step in the Right Place: Understanding and Optimizing Timestep Placement in Continuous Diffusion Language Models](https://arxiv.org/abs/2610.15527) | arXiv 2026 | — |
| [FastDiSS: Few-step Match Many-step Diffusion Language Model on Sequence-to-Sequence Generation](https://arxiv.org/abs/2604.05551) | [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.870/) | — |
| [DLM-One: Diffusion Language Models for One-Step Sequence Generation](https://arxiv.org/abs/2506.00290) | arXiv 2025 | — |
| [DiffuSeq-v2: Bridging Discrete and Continuous Text Spaces for Accelerated Seq2Seq Diffusion Models](https://arxiv.org/abs/2310.05793) | [Findings of EMNLP 2023](https://aclanthology.org/2023.findings-emnlp.660/) | [Code](https://github.com/Shark-NLP/DiffuSeq) |
| [David helps Goliath: Inference-Time Collaboration Between Small Specialized and Large General Diffusion LMs](https://arxiv.org/abs/2305.14771) | [NAACL 2024](https://aclanthology.org/2024.naacl-long.464/) | — |
| [Diffusion Language Models Generation Can Be Halted Early](https://arxiv.org/abs/2305.10818) | arXiv 2023 | — |

<details>
<summary>Reading notes</summary>

- **CDLM-Solver** — Extrapolates changes in continuous denoiser predictions to strengthen feedback between positions, concentrating evaluations in noise ranges where inter-token influence is strong. The same pretrained checkpoints are used; code implements inference.
- **StepTune** — At a fixed step budget, optimizes where the sampler evaluates the denoiser along its trajectory.
- **FastDiSS** — Perturbs the self-conditioning input during training to mimic the errors made by few-step conditional samplers.
- **DLM-One** — Distills a pretrained diffusion teacher into a one-step generator in embedding or simplex space.
- **DiffuSeq-v2** — Introduces a soft absorbing state in embedding space and uses a diffusion ODE solver for conditional generation.
- **SSD-2** — Combines small task-specialized diffusion models with a larger general diffusion LM at generation time.
- **Stopping Criteria** — Estimates when generation has stabilized and tests adaptive early stopping on Plaid, SSD and CDCD.

</details>

<a id="topic-evaluation"></a>

## Evaluation and analysis

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Representing Text for Continuous Diffusion Language Models](https://arxiv.org/abs/2612.08555) | arXiv 2026 | — |
| [Open CDLM: A Benchmark and Library for Continuous Diffusion Language Models](https://arxiv.org/abs/2611.27536) | arXiv 2026 | [Code](https://github.com/polyadic-research/open_cdlm) |
| [Scaling and Distilling Text Embeddings for Better Diffusibility](https://arxiv.org/abs/2610.01016) | arXiv 2026 | [Code](https://github.com/la0ka1/diffusing-scaled-text-embeddings) · [Weights](https://huggingface.co/la0ka1/T5Gemma-2-270M-OWTdistilled) |
| [Continuous Diffusion Scales Competitively with Discrete Diffusion for Language](https://arxiv.org/abs/2605.18530) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152067) | — |
| [TEncDM: Understanding the Properties of the Diffusion Model in the Space of Language Model Encodings](https://arxiv.org/abs/2402.19097) | [AAAI 2025](https://doi.org/10.1609/aaai.v39i23.34696) | [Code](https://github.com/M0RJIQUE/tencdm) |

<details>
<summary>Reading notes</summary>

- **Representing Text for Continuous DLMs** — Surveys token-aligned features, vocabulary-indexed or bitwise states, and span latents; distinguishes faithful reconstruction from suitability for generative denoising.
- **Open CDLM** — Shows how duplicate samples can look good under perplexity and unigram entropy, then compares generated and real text collections.
- **Diffusibility** — Compares text encoders as diffusion spaces and tests whether a smaller encoder can inherit their useful geometry.
- **RePlaid** — Modernizes Plaid and compares continuous and discrete diffusion under matched architectures and scaling budgets.
- **TEncDM** — Tests which properties of pretrained language-encoder representations help diffusion-based text generation.

</details>

<a id="topic-applications"></a>

## Applications

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Distilled Continuous Diffusion Language Models Can Write Code in Few Steps—or One](https://arxiv.org/abs/2609.04531) | arXiv 2026 | [Weights](https://huggingface.co/fredzzp/plaidq-0.7b-1step) |
| [Segment-Level Diffusion: A Framework for Controllable Long-Form Generation with Diffusion Language Models](https://arxiv.org/abs/2412.11333) | [ACL 2025](https://aclanthology.org/2025.acl-long.210/) | [Code](https://github.com/SpaceHunterInf/Segment_Level_Diffusion) |
| [Diffusion Guided Language Modeling](https://arxiv.org/abs/2408.04220) | [Findings of ACL 2024](https://aclanthology.org/2024.findings-acl.887/) | [Code](https://github.com/justinlovelace/Diffusion-Guided-LM) |
| [PLANNER: Generating Diversified Paragraph via Latent Language Diffusion Model](https://arxiv.org/abs/2306.02531) | [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fdba5e0a9b57fce03e89cc0cad0a24e9-Abstract-Conference.html) | [Code](https://github.com/apple-aiml-research/ml-planner) |
| [SeqDiffuSeq: Text Diffusion with Encoder-Decoder Transformers](https://arxiv.org/abs/2212.10325) | [NAACL 2024](https://aclanthology.org/2024.naacl-long.2/) | [Code](https://github.com/Yuanhy1997/SeqDiffuSeq) |
| [DiffuSeq: Sequence to Sequence Text Generation with Diffusion Models](https://arxiv.org/abs/2210.08933) | [ICLR 2023](https://iclr.cc/virtual/2023/poster/11561) | [Code](https://github.com/Shark-NLP/DiffuSeq) · [Weights](https://drive.google.com/drive/folders/1lHPp-T-ytp-YVptiokeYK-Lth48EGQ12) |

<details>
<summary>Reading notes</summary>

- **PlaidQ** — Distills an embedding-space code generator with distribution matching for few steps and paired trajectories for a single step.
- **SLD** — Models long text as a sequence of segment latents, applying guidance before autoregressive realization.
- **DGLM** — A guided latent diffusion model proposes a plan that controls the attributes of an autoregressive text generator.
- **PLANNER** — Uses latent diffusion to plan diverse paragraphs and a language decoder to turn the plan into words.
- **SeqDiffuSeq** — Combines encoder–decoder conditioning, self-conditioning and an adaptive noise schedule for sequence transduction.
- **DiffuSeq** — Holds the source sentence fixed while denoising target embeddings for conditional text generation.

</details>
