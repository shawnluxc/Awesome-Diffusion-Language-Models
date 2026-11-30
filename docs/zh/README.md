# 扩散语言模型论文与开源资源

[English](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [模型与权重](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) · [评测指南](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation) · [参与维护](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/blob/main/CONTRIBUTING.md)

扩散语言模型怎样从噪声生成一段话？这份目录从两条路线展开：一条在词元上做替换、掩码和恢复，另一条给词嵌入等连续表示加噪，再把去噪后的表示解码成文字。

> [!IMPORTANT]
> **AI 辅助整理，每周一核实更新。** 对照原论文、会议或期刊页面、作者仓库和模型卡核实新论文、录用信息、代码及权重，有实质变化就直接更新。

<!-- catalog:start -->

## 按加噪状态找论文

**248 篇论文与报告** · 166 篇有作者代码 · 74 篇有已发布权重 · 更新于 2026-11-30

| 研究路线 | 篇数 | 模型在处理什么？ |
| :--- | :--- | :--- |
| [离散扩散](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh/discrete) | 175 | 加噪后的状态是词元编号、掩码或其他离散取值。 |
| [连续扩散](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh/continuous) | 51 | 在词嵌入、单纯形上的连续表示或编码器潜空间中对实数向量去噪。 |
| [连续流模型](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh/flow) | 19 | 学习速度场，把连续状态沿路径推进到文本表征。 |
| [跨路线比较与报告](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh/cross) | 3 | 比较多条路线的研究，以及开发者尚未披露内部状态的技术报告。 |

[按研究问题浏览](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/topics) · [作者实现与权重](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/resources)

<!-- catalog:end -->

## 从哪里读起

| 想了解什么 | 阅读顺序 | 阅读时留意什么 |
| --- | --- | --- |
| 离散扩散怎样训练语言模型 | [D3PM](https://arxiv.org/abs/2107.03006) → [MDLM](https://arxiv.org/abs/2406.07524) → [LLaDA](https://arxiv.org/abs/2502.09992) | 先看词元怎么被替换，再理解掩码如何简化训练目标，最后看这个目标怎样用于训练 8B 语言模型。 |
| 连续向量怎样变回文字 | [Diffusion-LM](https://arxiv.org/abs/2205.14217) → [Plaid](https://arxiv.org/abs/2305.18619) → [RePlaid](https://arxiv.org/abs/2605.18530) | 顺着一个词元，跟踪嵌入、加噪、去噪和解码。三篇工作的差异在这些环节里最清楚。 |
| 并行生成到底有多快 | [ParallelBench](https://arxiv.org/abs/2510.04767) · [评测指南](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation) | 先看每步多生成几个词元时准确率怎么变，再在相同设备、批大小和输出长度下看延迟。 |
| 找个模型跑起来 | [公开模型与权重](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) | 可从小规模研究模型开始，也可以直接找指令模型或有作者实现的连续空间模型。 |

**连续时间和连续状态有什么区别？** SEDD 可以在连续时间上描述加噪，但每个位置保存的仍是词元或吸收符号。Diffusion-LM 在同一位置保存的是实数向量，生成结束时还需要把向量读回词元。目录按中间状态归类。 [SEDD](https://arxiv.org/abs/2310.16834) · [Diffusion-LM](https://arxiv.org/abs/2205.14217)

## 相关阅读

[Awesome Efficient dLLMs](https://github.com/MessiX77/Awesome-Efficient-dLLMs) 侧重推理效率，[Awesome DLMs](https://github.com/VILA-Lab/Awesome-DLMs) 配套综述覆盖更广，[Continuous LMs](https://continuous-lm.github.io/) 跟踪连续空间扩散与流模型。
