# Evaluating diffusion language models · 如何比较扩散语言模型

[English home](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models) · [中文首页](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [Models / 模型](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models)

| Research question / 问题 | What to report / 应报告什么 | Primary source |
| --- | --- | --- |
| How well does the model fit held-out text? 模型给验证文本多大概率？ | Identify the corpus, tokenizer, units and estimator. A variational upper bound on negative log-likelihood includes a gap that can differ between models. 标清语料、分词、单位和估计方法；负对数似然上界的松紧程度会影响排序。 | [Open CDLM](https://arxiv.org/abs/2611.27536) |
| Are generated texts both plausible and diverse? 样本是否既自然又多样？ | Name the reference LM used to score generated samples. Check diversity and coverage across independent draws and show the effect of sampler settings. 注明给生成文本打分的外部模型，并检查多次采样的多样性和覆盖。 | [Generative Frontiers](https://arxiv.org/abs/2604.02718) · [Open CDLM](https://arxiv.org/abs/2611.27536) |
| How much parallel decoding can a task tolerate? 并行度提高后，准确率怎样变化？ | Sweep the generation budget and plot task accuracy against realized tokens per model call. AUP integrates the accuracy–parallelism curve with a penalty for accuracy loss. 列出多个预算下的实测值，注明是否允许重掩码、验证或重试。 | [ParallelBench](https://arxiv.org/abs/2510.04767) · [AUP metric](https://haoailab.com/blogs/text-diffusion/) |
| Does it actually finish sooner? 用户多久能拿到答案？ | Pair quality with wall-clock latency and throughput. Match hardware, precision, batch size, prompt length and output-length policy. Include tokenizer, extra model calls and stopping rule. 同时记录延迟、吞吐、实际输出长度及额外验证开销。 | [ParallelBench implementation](https://github.com/furiosa-ai/ParallelBench) |

### Two common reading traps · 两个常见误读

**Perplexity.** Held-out perplexity scores reference text under the model being evaluated. Generative perplexity scores the model’s samples under a separate evaluator. Repeating one fluent passage can look good to the evaluator, so inspect diversity across complete samples. 验证集困惑度和生成困惑度衡量的是两个问题。只重复一段流畅文字，也可能得到好看的生成困惑度。 [Open CDLM](https://arxiv.org/abs/2611.27536)

**Steps.** A run that denoises a full sequence and a run that denoises one block can quote the same step count while doing different amounts of work. Report block length, total forward passes, emitted tokens, runtime and task score together. 比较按块生成与全序列生成时，把块长、总前向次数、最终输出词元数、用时和任务成绩放在一起。 [ParallelBench](https://arxiv.org/abs/2510.04767)
