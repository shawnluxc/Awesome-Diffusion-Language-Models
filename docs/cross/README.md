# Cross-family comparisons and reports

[English](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [中文首页](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [Models / 模型](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) · [Evaluation / 评测](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation)

Benchmarks, comparisons and technical reports spanning families or leaving the state unspecified.

[Model families and pretraining (1)](#topic-models) · [Alignment, distillation and reasoning (1)](#topic-training) · [Evaluation and analysis (4)](#topic-evaluation)

<a id="topic-models"></a>

## Model families and pretraining

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Mercury: Ultra-Fast Language Models Based on Diffusion](https://arxiv.org/abs/2506.17298) | arXiv 2025 | — |

<details>
<summary>Reading notes</summary>

- **Mercury Coder** — Reports coding evaluations and serving throughput for two proprietary diffusion models. The report leaves their internal noise representation unspecified.

</details>

<a id="topic-training"></a>

## Alignment, distillation and reasoning

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Diffusion of Thoughts: Chain-of-Thought Reasoning in Diffusion Language Models](https://arxiv.org/abs/2402.07754) | NeurIPS 2024 | [Code](https://github.com/hkunlp/diffusion-of-thoughts) |

<details>
<summary>Reading notes</summary>

- **Diffusion of Thoughts** — Trains reasoning traces with diffusion and compares continuous and discrete backbones on symbolic and math tasks.

</details>

<a id="topic-evaluation"></a>

## Evaluation and analysis

| Paper | Venue | Resources |
| :--- | :--- | :--- |
| [Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2612.26432) | arXiv 2026 | — |
| [Raster or Random? Let the Data Decide](https://arxiv.org/abs/2612.26031) | arXiv 2026 | [Code](https://github.com/shilianghe007/RasterOrRandom) |
| [Diffusion Large Language Models as Judges: Accuracy, Latency and Biases](https://arxiv.org/abs/2611.36705) | EACL 2027 (accepted) | [Code](https://github.com/epfl-mints/dllms-as-judges) |
| [Generative Frontiers: Why Evaluation Matters for Diffusion Language Models](https://arxiv.org/abs/2604.02718) | arXiv 2026 | — |

<details>
<summary>Reading notes</summary>

- **Auxiliary Tasks for Shortcut Learning** — Compares small masked-diffusion and autoregressive models on a synthetic location-tracking task, testing auxiliary graph supervision to reduce shortcut learning. The result is task-specific.
- **Raster or Random** — Controls token order independently of the training and inference architecture in a shared causal-attention setup. Uses reordered synthetic dependencies to study fixed versus random generation order across modalities.
- **dLLMs as Judges** — Compares diffusion judges with capability-matched autoregressive judges on human agreement, latency and nine biases. The code is for evaluation and analysis.
- **Generative Frontiers** — Relates sample entropy to generative perplexity and compares samplers across a range of settings.

</details>
