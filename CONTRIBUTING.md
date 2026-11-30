# Contributing · 参与维护

Corrections and additions are welcome. Link the paper and briefly explain what diffuses, how it produces text, and what a reader can learn from it. 欢迎补论文、正式录用信息、作者代码和已发布的权重。

1. Update `data/papers.json`. Give each work one entry, with the year of its first public version. Keep an updated arXiv version and its accepted version together.
2. Choose the track by the noisy state. Hybrid methods should explain which discrete and continuous states they use. For continuous flow or flow-map training, use the flow track. Pick one research topic for navigation. Discrete sampling papers can also use a sampling subcategory from the catalog builder.
3. Link a primary paper and the verified proceedings, journal or author acceptance notice when available. Use `arXiv` for entries for which that is the verified publication record. Link the authors’ implementation and actual checkpoint or adapter release where available. Leave unknown resource URLs empty.
4. Write one original reading note in English and one in Chinese. Run `python3 scripts/build_catalog.py` followed by `python3 scripts/build_catalog.py --check`, and include the regenerated pages with your change.

You can also open an issue with a paper, venue or release link. [Issues](https://github.com/shawnluxc/Awesome-Diffusion-Language-Models/issues)
