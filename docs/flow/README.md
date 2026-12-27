# Continuous flow models

[English](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [中文首页](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [Models / 模型](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) · [Evaluation / 评测](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation)

A learned velocity transports continuous states toward text representations.

[Foundations and objectives (4)](#topic-foundations) · [Model families and pretraining (10)](#topic-models) · [Alignment, distillation and reasoning (3)](#topic-training) · [Sampling and serving (8)](#topic-inference) · [Evaluation and analysis (1)](#topic-evaluation) · [Applications (2)](#topic-applications)

<a id="topic-foundations"></a>

## Foundations and objectives

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [One-Step Generalization in Continuous Flows for Categorical Data](https://arxiv.org/abs/2612.31842) | arXiv 2026 | [Code](https://github.com/MananAg007/flm_memorization) |
| [ConvergeFlow: Language Flow with Provable Convergence to Token Embeddings](https://arxiv.org/abs/2608.23551) | arXiv 2026 | [Code](https://github.com/Na-Li66/ConvergeFlow) |
| [Language Modeling with Hyperspherical Flows](https://arxiv.org/abs/2605.11125) | arXiv 2026 | [Code](https://github.com/jdeschena/s-flm) · [Weights](https://huggingface.co/jdeschena/s-flm) |
| [Flow Map Language Models: One-step Language Modeling via Continuous Denoising](https://arxiv.org/abs/2602.16813) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152052) | [Code](https://github.com/david3684/flm) · [Weights](https://huggingface.co/david3684/FMLM-B-OWT) |

<details>
<summary>Reading notes</summary>

- **One-Step Flow Generalization** — On categorical sequences embedded in continuous space, derives the optimal flow map and trains neural approximators directly on it to test generalization without ODE integration. Includes controlled grammar and permutation experiments.
- **ConvergeFlow** — Constrains the predicted endpoint to the convex hull of embeddings and analyzes convergence to valid tokens.
- **S-FLM** — Learns rotations of low-dimensional token vectors along a hypersphere, avoiding vocabulary-sized one-hot states.
- **FMLM** — Distills a continuous flow over one-hot embeddings into maps that can generate sequences in one or a few passes.

</details>

<a id="topic-models"></a>

## Model families and pretraining

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [PITA: Unified Multimodal Flow Modeling in Raw Pixel Space](https://arxiv.org/abs/2612.30448) | arXiv 2026 | — |
| [Unified Continuous Diffusion for Multimodal Modeling](https://arxiv.org/abs/2612.06732) | arXiv 2026 | — |
| [Towards Training Your Language Flow Model from Scratch](https://arxiv.org/abs/2612.06003) | arXiv 2026 | [Code](https://huggingface.co/black-forest-labs/flung-8b/blob/main/modeling_flung.py) · [Weights](https://huggingface.co/black-forest-labs/flung-8b) |
| [SwaFlow: A Fully Open Suite for Studying Riemannian Flow Language Models Across Training and Scale](https://arxiv.org/abs/2611.38244) | arXiv 2026 | [Code](https://github.com/swallow-llm/swaflow-suite) · [Weights](https://huggingface.co/tokyotech-llm/SwaFlow-3B-EMA) |
| [CoRe: Jointly Learning Contextual Representations for Understanding and Generation](https://arxiv.org/abs/2611.31397) | arXiv 2026 | — |
| [Large Flow Language Models](https://arxiv.org/abs/2610.28559) | arXiv 2026 | [Code](https://github.com/lafa-gh/large-flow-lms) · [Weights](https://huggingface.co/lafa-hf/lafa-0.5B) |
| [Masked Language Flow Models](https://arxiv.org/abs/2606.27617) | arXiv 2026 | [Code](https://github.com/imbirik/mlfm) |
| [ELF: Embedded Language Flows](https://arxiv.org/abs/2605.10938) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/148278) | [Code](https://github.com/lillian039/ELF) · [Weights](https://huggingface.co/embedded-language-flows/ELF-B-owt) |
| [TextLDM: Language Modeling with Continuous Latent Diffusion](https://arxiv.org/abs/2605.07748) | arXiv 2026 | — |
| [LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling](https://arxiv.org/abs/2604.11748) | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/150769) | [Code](https://github.com/nealchen2003/LangFlow) · [Weights](https://huggingface.co/Continuous-Rivals-Discrete/langflow-owt) |

<details>
<summary>Reading notes</summary>

- **PITA** — Uses a single flow Transformer over continuous text embeddings and raw image pixels. Confidence-gated parallel text decoding converts the evolving text representations back into discrete tokens; no visual codec is used at inference.
- **Unified Continuous Diffusion** — Uses flow matching for both image latents and frozen T5 text embeddings in one denoiser. Compares alternative text objectives under controlled pretraining; text length is supplied before generation.
- **FLUNG 8B** — Trains a language flow model from scratch with variational flow matching over noisy continuous token embeddings, then distills flow maps and post-trains for chat. The public research checkpoint includes inference implementation.
- **SwaFlow** — Evolves text representations along continuous hyperspherical trajectories. Releases training states and matched autoregressive runs; the clean-prefix stage improves conditioning on observed text.
- **CoRe** — Learns contextual image and text representations jointly from scratch and flows Gaussian noise to either representation; the image-to-text path generates continuous states before text readout.
- **Lafa** — Scales a blockwise flow to 8B parameters with causal context across blocks and asynchronous flow within each block.
- **MLFM** — Transports a partially masked sequence through a continuous interpolant, allowing the model to revisit subsets of tokens.
- **ELF** — Keeps the trajectory in embedding space and shares network weights with the final readout into discrete tokens.
- **TextLDM** — Pairs a text VAE aligned to a frozen language model with a diffusion transformer trained by flow matching.
- **LangFlow** — Combines embedding-space flow matching with a learned noise schedule and an ODE-based likelihood bound.

</details>

<a id="topic-training"></a>

## Alignment, distillation and reasoning

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [GLaD: Global Latent Diffusion for Flexible Reasoning](https://arxiv.org/abs/2612.20502) | arXiv 2026 | — |
| [Self-Regularized Flow Language Models](https://arxiv.org/abs/2610.37115) | arXiv 2026 | — |
| [Rectified Language Flow](https://arxiv.org/abs/2610.33811) | arXiv 2026 | — |

<details>
<summary>Reading notes</summary>

- **GLaD** — Compresses reasoning chains into Gaussian latent blocks and learns a velocity along a linear noise-to-data path. The generated blocks condition a text decoder; reported inference speedups are estimates, not full-test timing.
- **SERF** — A teacher sees a cleaner point on the same interpolation path and supplies extra supervision for noisy inputs.
- **ReLF** — Combines fixed embeddings with regularized reflow and logits designed to settle onto a valid token.

</details>

<a id="topic-inference"></a>

## Sampling and serving

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Lock Settled Tokens: Accelerating Continuous Diffusion Language Models by Decoupling State Evolution from Recomputation](https://arxiv.org/abs/2612.32271) | arXiv 2026 | — |
| [AdaELF: Adaptive Sampling for Efficient Embedded Language Flows via Convergence-Aware Early Stopping and x̂₀-Decoding](https://arxiv.org/abs/2612.23806) | AAAI 2027 (accepted) | — |
| [BCT: Bayes-Consistent Tempering for Flow Language Models](https://arxiv.org/abs/2610.27641) | arXiv 2026 | [Code](https://github.com/daioba/bct) · [Weights](https://huggingface.co/daisuk30ba/BCT) |
| [Improving Few-Step Language Flows with Untied Self-Conditioning](https://arxiv.org/abs/2608.22244) | arXiv 2026 | — |
| [Self-conditioned Flow Map Language Models via Fixed-point Flows](https://arxiv.org/abs/2607.00714) | arXiv 2026 | [Code](https://github.com/Ugness/self-conditioned-fmlm) · [Weights](https://huggingface.co/wonjKim/self-conditioned-fmlm) |
| [Posterior Refinement: Fast Language Generation via Any-Order Flow Maps](https://arxiv.org/abs/2606.24773) | arXiv 2026 | [Code](https://github.com/MananAg007/posterior-refinement) |
| [FlowLM: Few-Step Language Modeling via Diffusion-to-Flow Adaptation](https://arxiv.org/abs/2605.20199) | arXiv 2026 | — |
| [Categorical Flow Maps](https://arxiv.org/abs/2602.12233) | [ICML 2026](https://proceedings.mlr.press/v306/roos26a.html) | [Code](https://github.com/olsdavis/semicat) |

<details>
<summary>Reading notes</summary>

- **Lock Settled Tokens** — Locks each ELF position when its clean prediction stabilizes, reusing stored representations while continuous states keep advancing with the sampler. Packs still-active positions rather than freezing the noisy state.
- **AdaELF** — Monitors changes in consecutive clean embedding estimates and ends each ELF trajectory once the estimate stabilizes, decoding from that estimate. Distinguishes reduced evaluations from wall-clock speedup.
- **BCT** — Adjusts both noisy-state probabilities and transport dynamics when changing the sampling temperature of a language flow.
- **Untied Self-Conditioning** — Separates self-conditioning roles in a flow model and measures their effect when inference uses very few steps.
- **Self-conditioned Flow Maps** — Interprets self-conditioning as a fixed-point iteration and incorporates it into few-step flow maps.
- **FMLM+** — Uses a flow map to propose an entire sequence, then scores token consistency to choose which positions to refine.
- **FlowLM** — Fine-tunes pretrained diffusion language models into straighter flow-matching trajectories for faster text sampling.
- **Categorical Flow Maps** — Self-distills continuous paths toward the probability simplex to generate categorical sequences in few steps.

</details>

<a id="topic-evaluation"></a>

## Evaluation and analysis

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [A Dominant Self-Conditioning Direction Drives Repetition in Unconditional Continuous Diffusion Language Models](https://arxiv.org/abs/2607.00588) | arXiv 2026 | [Code](https://github.com/ZhangShuai1230/ACE-DLM) |

<details>
<summary>Reading notes</summary>

- **ACE** — Traces repetitive generations to a direction in the self-conditioning signal and tests an intervention during sampling.

</details>

<a id="topic-applications"></a>

## Applications

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [ELF-REG: Scaling Continuous Diffusion Language Models to Reasoning Tasks](https://arxiv.org/abs/2609.29102) | arXiv 2026 | [Code](https://github.com/lizeyu090312/scaling_dLM) · [Weights](https://huggingface.co/zl310/elf-reg) |
| [LanguageFlow: Advancing Diffusion Language Generation with Probabilistic Flows](https://arxiv.org/abs/2403.16995) | [NAACL 2024](https://aclanthology.org/2024.naacl-long.215/) | — |

<details>
<summary>Reading notes</summary>

- **ELF-REG** — Tests embedded language flows on math and code, using frozen autoregressive features to supervise the denoiser.
- **Language Rectified Flow** — Learns an ODE transporting source representations into target text for controlled generation and text editing.

</details>
