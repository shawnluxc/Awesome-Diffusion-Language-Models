# 跨路线比较与报告

[English](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [中文首页](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [Models / 模型](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) · [Evaluation / 评测](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation)

比较多条路线的研究，以及开发者尚未披露内部状态的技术报告。

[模型家族与预训练 (1)](#topic-models) · [对齐、蒸馏与推理训练 (1)](#topic-training) · [评测与分析 (4)](#topic-evaluation)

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
| [Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2612.26432) | arXiv 2026 | — |
| [Raster or Random? Let the Data Decide](https://arxiv.org/abs/2612.26031) | arXiv 2026 | [代码](https://github.com/shilianghe007/RasterOrRandom) |
| [Diffusion Large Language Models as Judges: Accuracy, Latency and Biases](https://arxiv.org/abs/2611.36705) | EACL 2027 (accepted) | [代码](https://github.com/epfl-mints/dllms-as-judges) |
| [Generative Frontiers: Why Evaluation Matters for Diffusion Language Models](https://arxiv.org/abs/2604.02718) | arXiv 2026 | — |

<details>
<summary>逐篇导读</summary>

- **Auxiliary Tasks for Shortcut Learning** — 在合成位置跟踪任务上比较小型掩码扩散与自回归模型，测试辅助图监督能否减少捷径学习；结果限于该任务。
- **Raster or Random** — 在共享因果注意力框架中独立控制训练与推理的词元顺序，结合重排依赖关系的合成数据研究跨模态固定顺序与随机顺序。
- **dLLMs as Judges** — 将能力相匹配的扩散与自回归裁判对比，检查与人类的一致性、时延和九类偏差。作者代码用于评测与分析。
- **Generative Frontiers** — 分析样本熵与生成困惑度的关系，并跨多个采样设置比较生成质量。

</details>
