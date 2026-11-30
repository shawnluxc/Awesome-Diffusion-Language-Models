# 跨路线比较与报告

[English](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [中文首页](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [Models / 模型](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) · [Evaluation / 评测](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation)

比较多条路线的研究，以及开发者尚未披露内部状态的技术报告。

[模型家族与预训练 (1)](#topic-models) · [对齐、蒸馏与推理训练 (1)](#topic-training) · [评测与分析 (1)](#topic-evaluation)

<a id="topic-models"></a>

## 模型家族与预训练

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Mercury: Ultra-Fast Language Models Based on Diffusion](https://arxiv.org/abs/2506.17298) | arXiv 2025 | — |

<details>
<summary>逐篇导读</summary>

- **Mercury Coder** — 报告两款商用扩散代码模型的编程评测与服务吞吐，内部噪声表征未在报告中说明。

</details>

<a id="topic-training"></a>

## 对齐、蒸馏与推理训练

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Diffusion of Thoughts: Chain-of-Thought Reasoning in Diffusion Language Models](https://arxiv.org/abs/2402.07754) | NeurIPS 2024 | [代码](https://github.com/hkunlp/diffusion-of-thoughts) |

<details>
<summary>逐篇导读</summary>

- **Diffusion of Thoughts** — 用扩散训练推理轨迹，在符号与数学任务上比较连续和离散骨干模型。

</details>

<a id="topic-evaluation"></a>

## 评测与分析

| 论文 | 发表渠道 | 资源 |
| :--- | :--- | :--- |
| [Generative Frontiers: Why Evaluation Matters for Diffusion Language Models](https://arxiv.org/abs/2604.02718) | arXiv 2026 | — |

<details>
<summary>逐篇导读</summary>

- **Generative Frontiers** — 分析样本熵与生成困惑度的关系，并跨多个采样设置比较生成质量。

</details>
