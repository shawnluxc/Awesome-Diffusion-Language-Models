# Models and checkpoints · 模型与权重

[English home](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [中文首页](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [All author resources / 完整资源索引](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/resources)

Choose a checkpoint by the experiment you want to run. The model card or release page lists the files, access conditions and license. 按实验目标选权重，下载条件和许可证见对应的模型卡或发布页。

## Small research models · 小规模研究模型

| Model | What to try / 实验入口 | Release / 资源 |
| --- | --- | --- |
| [MDLM](https://arxiv.org/abs/2406.07524) | Study masked diffusion on OpenWebText. 在 OpenWebText 上复现掩码扩散。 | [Weights](https://huggingface.co/kuleshov-group/mdlm-owt) · [Code](https://github.com/kuleshov-group/mdlm) |
| [SEDD](https://arxiv.org/abs/2310.16834) | Study learned ratios between categorical states. 研究离散状态之间的概率比。 | [Weights](https://huggingface.co/louaaron/sedd-medium) · [Code](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion) |

## Instruction, code and editing · 指令、代码与编辑

| Model | What to try / 实验入口 | Release / 资源 |
| --- | --- | --- |
| [LLaDA](https://arxiv.org/abs/2502.09992) | Compare the original base recipe with instruction tuning. 对照基础预训练与指令微调。 | [Weights](https://huggingface.co/GSAI-ML/LLaDA-8B-Base) · [Code](https://github.com/ML-GSAI/LLaDA) · [Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) |
| [Dream 7B](https://arxiv.org/abs/2508.15487) | Trace the conversion from an autoregressive initializer. 复现从自回归权重到掩码扩散的转换。 | [Weights](https://huggingface.co/Dream-org/Dream-v0-Base-7B) · [Code](https://github.com/DreamLM/Dream) · [Instruct](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B) |
| [DiffuCoder](https://arxiv.org/abs/2506.20639) | Use the code-specialized checkpoint trained with coupled-GRPO. 尝试经过 coupled-GRPO 训练的代码模型。 | [Weights](https://huggingface.co/apple/DiffuCoder-7B-cpGRPO) · [Code](https://github.com/apple-aiml-research/ml-diffucoder) |
| [LLaDA2.2](https://github.com/inclusionAI/LLaDA2.X/blob/main/LLaDA2_2_tech_report.pdf) | Inspect the keep, replace, delete and insert operations. 查看保留、替换、删除和插入操作。 | [Weights](https://huggingface.co/inclusionAI/LLaDA2.2-flash) · [Code](https://huggingface.co/inclusionAI/LLaDA2.2-flash/blob/main/modeling_llada2_moe.py) |
| [DiffusionGemma](https://arxiv.org/abs/2608.00146) | Inspect a released block-diffusion model and its sampler. 运行已发布的块扩散模型与采样器。 | [Weights](https://huggingface.co/google/diffusiongemma-26B-A4B-it) · [Code](https://github.com/huggingface/transformers/tree/main/src/transformers/models/diffusion_gemma) |

## Continuous diffusion · 连续扩散

| Model | What to try / 实验入口 | Release / 资源 |
| --- | --- | --- |
| [Plaid](https://arxiv.org/abs/2305.18619) | Reproduce a likelihood-based embedding diffusion model. 复现基于似然训练的词嵌入扩散。 | [Weights](https://github.com/igul222/plaid/releases/tag/v1.0.0) · [Code](https://github.com/igul222/plaid) |
| [SSD-LM](https://arxiv.org/abs/2210.17432) | Generate block by block via noisy vocabulary logits. 从加噪的词表 logits 逐块生成。 | [Weights](https://huggingface.co/xhan77/ssdlm) · [Code](https://github.com/xhan77/ssd-lm) |
| [TESS 2](https://arxiv.org/abs/2502.13917) | Try instruction tuning with simplex diffusion. 查看单纯形扩散的指令微调。 | [Weights](https://huggingface.co/hamishivi/tess2-v0.3) · [Code](https://github.com/hamishivi/tess-2) |
| [Nemotron-Labs-Sigma](https://arxiv.org/abs/2610.02665) | Inspect continuous block denoising from an AR initializer. 查看如何从自回归权重出发做连续向量块去噪。 | [Weights](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B) · [Code](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B/blob/main/modeling_nemotron_labs_sigma.py) |
| [PlaidQ](https://arxiv.org/abs/2609.04531) | Try a distilled continuous-space code generator. 尝试在连续空间去噪的蒸馏代码模型。 | [Weights](https://huggingface.co/fredzzp/plaidq-0.7b-1step) |

## Continuous flow · 连续流

| Model | What to try / 实验入口 | Release / 资源 |
| --- | --- | --- |
| [LangFlow](https://arxiv.org/abs/2604.11748) | Reproduce flow matching over token embeddings. 在词嵌入上复现流匹配。 | [Weights](https://huggingface.co/Continuous-Rivals-Discrete/langflow-owt) · [Code](https://github.com/nealchen2003/LangFlow) |
| [ELF](https://arxiv.org/abs/2605.10938) | Follow the embedding trajectory through the final token readout. 跟踪连续嵌入的生成轨迹，以及末步如何读回词元。 | [Weights](https://huggingface.co/embedded-language-flows/ELF-B-owt) · [Code](https://github.com/lillian039/ELF) |

## Hosted models · 托管模型

| Model | Public access / 已披露的发布形式 | Developer source / 开发者资料 |
| --- | --- | --- |
| Mercury Coder / Mercury 2.5 | Inception reports the coding models in a technical report and offers its later Mercury family via an API. Inception 在报告中介绍代码模型，后续 Mercury 系列提供 API。 | [Mercury Coder report](https://arxiv.org/abs/2506.17298) · [Mercury 2.5 release](https://www.inceptionlabs.ai/blog/introducing-mercury-2-5) |
| Gemini Diffusion | Google DeepMind describes this as an experimental text model. The developer page documents its generation behavior. Google DeepMind 将它列为实验性文本模型，官方页有生成示例。 | [Developer page](https://deepmind.google/models/gemini-diffusion/) |

These releases have separate entries because the public descriptions give fewer details about the intermediate noise state. 商用报告按开发者已披露的信息编目，具体噪声表征以技术资料为准。
