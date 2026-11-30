# Awesome Diffusion Language Models

[中文](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/zh) · [Models & checkpoints](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) · [Evaluation](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation) · [Contribute](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/blob/main/CONTRIBUTING.md)

A reading guide to language models that generate text by denoising. Follow either branch from its first training objectives to runnable models, alignment methods and inference systems.

> [!IMPORTANT]
> **Weekly research update · AI-assisted.** Every Monday we check new papers, publication venues, author implementations and released weights against primary sources. Verified changes appear here.

<!-- catalog:start -->

## Browse by noisy state

**250 papers & reports** · 166 with author code · 74 with released weights · Updated 2026-11-30

| Research track | Papers | What is being modeled? |
| :--- | :--- | :--- |
| [Discrete diffusion](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/discrete) | 177 | The noisy state is a token ID, a mask or another categorical value. |
| [Continuous diffusion](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/continuous) | 51 | The noisy state is a real-valued vector, such as a token embedding, simplex logit or encoded latent. |
| [Continuous flow models](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/flow) | 19 | A learned velocity transports continuous states toward text representations. |
| [Cross-family comparisons and reports](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/cross) | 3 | Benchmarks, comparisons and technical reports spanning families or leaving the state unspecified. |

[By research question](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/topics) · [Author code and checkpoints](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/resources)

<!-- catalog:end -->

## Where to start

| If you want to… | Read in this order | What to look for |
| --- | --- | --- |
| Understand discrete diffusion | [D3PM](https://arxiv.org/abs/2107.03006) → [MDLM](https://arxiv.org/abs/2406.07524) → [LLaDA](https://arxiv.org/abs/2502.09992) | Start with categorical corruption, specialize it to masking, then see how the objective is used to train an 8B language model. |
| Understand continuous diffusion | [Diffusion-LM](https://arxiv.org/abs/2205.14217) → [Plaid](https://arxiv.org/abs/2305.18619) → [RePlaid](https://arxiv.org/abs/2605.18530) | Follow a token into embedding space. See how the model learns the embeddings, removes noise, and maps vectors back to words. |
| Compare generation speed | [ParallelBench](https://arxiv.org/abs/2510.04767) · [Evaluation guide](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/evaluation) | Compare accuracy as more tokens are decoded per step, then check end-to-end latency under the same serving conditions. |
| Try a checkpoint | [Models & checkpoints](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/tree/main/docs/models) | Pick a small research model, an instruction-tuned model, or a continuous-space model with a public implementation. |

**What does “continuous” mean here?** A discrete model can run on a continuous clock. In SEDD, for example, a position still holds a vocabulary item or an absorbing symbol. In Diffusion-LM, a position holds a noisy real-valued vector that must eventually be decoded into a word. This distinction determines which shelf a paper appears on. [SEDD](https://arxiv.org/abs/2310.16834) · [Diffusion-LM](https://arxiv.org/abs/2205.14217)

## Related collections

[Awesome Efficient dLLMs](https://github.com/MessiX77/Awesome-Efficient-dLLMs) tracks inference efficiency. [Awesome DLMs](https://github.com/VILA-Lab/Awesome-DLMs) accompanies a broader survey. [Continuous LMs](https://continuous-lm.github.io/) follows continuous-space diffusion and flow models.
