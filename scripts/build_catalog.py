"""Generate the bilingual diffusion LM catalog with the Python standard library."""
import argparse
import json
import posixpath
import re
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
TRACKS = {
    "discrete": ("Discrete diffusion", "离散扩散"),
    "continuous": ("Continuous diffusion", "连续扩散"),
    "flow": ("Continuous flow models", "连续流模型"),
    "cross": ("Cross-family comparisons and reports", "跨路线比较与报告"),
}
TOPICS = {
    "foundations": ("Foundations and objectives", "基础理论与目标函数"),
    "models": ("Model families and pretraining", "模型家族与预训练"),
    "training": ("Alignment, distillation and reasoning", "对齐、蒸馏与推理训练"),
    "inference": ("Sampling and serving", "采样与推理系统"),
    "evaluation": ("Evaluation and analysis", "评测与分析"),
    "applications": ("Applications", "应用"),
}
SAMPLING = {
    "order": ("Choosing which tokens to reveal", "并行揭示与词元顺序"),
    "cache": ("Caching, sparse attention and serving", "缓存、稀疏注意力与部署"),
    "edit": ("Remasking and revision", "重新掩码与纠错"),
    "length": ("Block size, output length and stopping", "块大小、输出长度与停止条件"),
    "search": ("Speculative decoding and trajectory search", "推测解码与轨迹搜索"),
    "fewstep": ("Distillation and fewer sampling steps", "蒸馏与少步采样"),
}
START, END = "<!-- catalog:start -->", "<!-- catalog:end -->"


def md(label, url):
    return f"[{label}]({url})"


def navurl(config, source, target, fragment=""):
    if config.get("repository"):
        base = config["repository"]
        url = base + "/tree/main/" + target if target else base
    else:
        url = posixpath.relpath(posixpath.join(target, "README.md"), source or ".")
    return url + ("#" + fragment if fragment else "")


def trackdir(track, lang):
    prefix = "docs/" if lang == 0 else "docs/zh/"
    return prefix + track


def navigation(config, source):
    return " · ".join(md(label, navurl(config, source, path)) for label, path in
                      [("English", ""), ("中文首页", "docs/zh"), ("Models / 模型", "docs/models"),
                       ("Evaluation / 评测", "docs/evaluation")])


def table(headings, rows):
    def line(row):
        return "| " + " | ".join(str(x).replace("|", "&#124;") for x in row) + " |"
    return [line(headings), line([":---"] * len(headings)), *(line(r) for r in rows)]


def validate(data):
    last = date.fromisoformat(data["updated"])
    seen_titles, seen_urls = set(), set()
    for p in data["papers"]:
        for key in ("name", "title", "venue", "paper", "en", "zh"):
            if not p[key].strip():
                raise ValueError(f"Missing {key} for {p['name']}")
        if p["track"] not in TRACKS or p["topic"] not in TOPICS:
            raise ValueError(f"Unrecognized track/topic for {p['name']}")
        if "focus" in p and (p["focus"] not in SAMPLING or (p["track"], p["topic"]) != ("discrete", "inference")):
            raise ValueError(f"Invalid sampling category for {p['name']}")
        if type(p["year"]) is not int or not 1900 < p["year"] <= last.year:
            raise ValueError(f"Invalid first public year for {p['name']}")
        paper = p["paper"]
        canonical = re.sub(r"v\d+$", "", paper.rstrip("/")) if "arxiv.org/" in paper else paper.rstrip("/")
        title = "".join(c for c in p["title"].casefold() if c.isalnum())
        if title in seen_titles or canonical in seen_urls:
            raise ValueError("Duplicate paper: " + p["title"])
        seen_titles.add(title)
        seen_urls.add(canonical)
        for key in ("paper", "venue_url", "code", "weights"):
            u = p[key]
            if u and (urlsplit(u).scheme != "https" or not urlsplit(u).netloc):
                raise ValueError(f"Invalid {key} for {p['name']}")
        if p["venue"] == "arXiv":
            if urlsplit(paper).hostname != "arxiv.org" or not re.search(r"/abs/\d{4}\.\d+", paper):
                raise ValueError(f"Missing arXiv abstract for {p['name']}")
        elif not p["venue_url"]:
            raise ValueError(f"Missing publication source for {p['name']}")


def venue(p):
    if p["venue"] == "arXiv":
        year = re.search(r"/abs/(\d{2})", p["paper"])[1]
        return "arXiv 20" + year
    return md(p["venue"], p["venue_url"]) if p["venue_url"] != p["paper"] else p["venue"]


def resources(p, lang):
    names = ("Code", "Weights") if lang == 0 else ("代码", "权重")
    links = [md(label, p[key]) for label, key in zip(names, ("code", "weights")) if p[key]]
    return " · ".join(links) or "—"


def paper_order(p):
    arxiv = re.search(r"/abs/(\d{4}\.\d+)", p["paper"])
    return p["year"], arxiv[1] if arxiv else "", p["name"].casefold()


def bounds():
    return [
        ("The noisy state is a token ID, a mask or another categorical value.", "加噪后的状态是词元编号、掩码或其他离散取值。"),
        ("The noisy state is a real-valued vector, such as a token embedding, simplex logit or encoded latent.", "在词嵌入、单纯形上的连续表示或编码器潜空间中对实数向量去噪。"),
        ("A learned velocity transports continuous states toward text representations.", "学习速度场，把连续状态沿路径推进到文本表征。"),
        ("Benchmarks, comparisons and technical reports spanning families or leaving the state unspecified.", "比较多条路线的研究，以及开发者尚未披露内部状态的技术报告。"),
    ]


def home_section(data, source, lang):
    papers = data["papers"]
    counts = Counter(p["track"] for p in papers)
    counts_code = sum(bool(p["code"]) for p in papers)
    counts_weights = sum(bool(p["weights"]) for p in papers)
    summary = (f"**{len(papers)} papers & reports** · {counts_code} with author code · {counts_weights} with released weights · Updated {data['updated']}" if lang == 0
               else f"**{len(papers)} 篇论文与报告** · {counts_code} 篇有作者代码 · {counts_weights} 篇有已发布权重 · 更新于 {data['updated']}")
    rows = []
    for (track, labels), desc in zip(TRACKS.items(), bounds()):
        if counts[track]:
            rows.append([md(labels[lang], navurl(data, source, trackdir(track, lang))), counts[track], desc[lang]])
    return ["## " + ("Browse by noisy state" if lang == 0 else "按加噪状态找论文"), "", summary, "",
            *table(["Research track", "Papers", "What is being modeled?"] if lang == 0 else
                   ["研究路线", "篇数", "模型在处理什么？"], rows), "",
            md(("By research question", "按研究问题浏览")[lang], navurl(data, source, "docs/topics")) + " · " +
            md(("Author code and checkpoints", "作者实现与权重")[lang], navurl(data, source, "docs/resources"))]


def paper_table(ps, lang):
    notes = "en" if lang == 0 else "zh"
    rows = [[md(p["title"], p["paper"]), venue(p), resources(p, lang)] for p in ps]
    return [*table(("Paper", "Venue", "Resources") if lang == 0 else ("论文", "发表渠道", "资源"), rows),
            "", "<details>", "<summary>" + ("Reading notes" if lang == 0 else "逐篇导读") + "</summary>", "",
            *("- **" + p["name"] + "** — " + p[notes] for p in ps), "", "</details>"]


def track_page(data, track, lang):
    source = trackdir(track, lang)
    group = [p for p in data["papers"] if p["track"] == track]
    groups = [(key, [p for p in group if p["topic"] == key]) for key in TOPICS]
    lines = ["# " + TRACKS[track][lang], "", navigation(data, source), "", bounds()[list(TRACKS).index(track)][lang], "",
             " · ".join(md(f"{TOPICS[key][lang]} ({len(rows)})", "#topic-" + key) for key, rows in groups if rows)]
    for key, ps in groups:
        if not ps:
            continue
        lines.extend(["", f'<a id="topic-{key}"></a>', "", "## " + TOPICS[key][lang], ""])
        if (track, key) == ("discrete", "inference"):
            labels = {**SAMPLING, "other": ("Other sampling methods", "其他采样方法")}
            sections = [(k, title[lang], [p for p in ps if p.get("focus", "other") == k]) for k, title in labels.items()]
            lines.append(" · ".join(md(f"{title} ({len(items)})", "#sampling-" + k) for k, title, items in sections if items))
            for k, title, items in sections:
                if items:
                    lines.extend(["", f'<a id="sampling-{k}"></a>', "", "### " + title, "", *paper_table(items, lang)])
        else:
            lines.extend(paper_table(ps, lang))
    return lines


def topics_page(data):
    source = "docs/topics"
    rows = []
    for key, (en, zh) in TOPICS.items():
        row = [en + " · " + zh]
        for track in TRACKS:
            n = sum(p["track"] == track and p["topic"] == key for p in data["papers"])
            if n:
                links = [md(label, navurl(data, source, trackdir(track, lang), "topic-" + key))
                         for lang, label in enumerate(("EN", "中"))]
                row.append(f"{n} · " + " / ".join(links))
            else:
                row.append("—")
        rows.append(row)
    return ["# Research questions · 研究问题", "", navigation(data, source), "",
            *table(["Question / 问题", "Discrete", "Continuous", "Flow", "Cross-family"], rows)]


def resource_page(data):
    lines = ["# Author implementations and weights · 作者代码与权重", "", navigation(data, "docs/resources"), "",
             "Each link belongs to the paper or an explicitly identified release. Sampler-only papers often need the baseline checkpoint named by the authors. "
             "代码与权重分列。纯采样方法所需的基础模型见论文说明。"]
    for track, labels in TRACKS.items():
        ps = [p for p in data["papers"] if p["track"] == track and (p["code"] or p["weights"])]
        if ps:
            rows = [[md(p["name"], p["paper"]), venue(p), md("Code", p["code"]) if p["code"] else "—",
                     md("Weights", p["weights"]) if p["weights"] else "—"] for p in ps]
            lines.extend(["", "## " + " · ".join(labels), "", *table(["Paper", "Venue", "Code", "Weights"], rows)])
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((ROOT / "data/papers.json").read_text(encoding="utf-8"))
    validate(data)
    data["papers"].sort(key=paper_order, reverse=True)
    docs = {"docs/topics": topics_page(data), "docs/resources": resource_page(data)}
    for lang, source in enumerate(("", "docs/zh")):
        text = (ROOT / source / "README.md").read_text(encoding="utf-8")
        if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
            raise ValueError("Incorrect home markers in " + source)
        pre, post = text.split(START)
        docs[source] = [pre.rstrip(), "", START, "", *home_section(data, source, lang), "", END,
                        "", post.split(END)[1].strip()]
        for track in dict.fromkeys(p["track"] for p in data["papers"]):
            docs[trackdir(track, lang)] = track_page(data, track, lang)
    outdated = []
    for source, lines in docs.items():
        path = ROOT / source / "README.md"
        content = "\n".join(lines) + "\n"
        if path.is_file() and path.read_text(encoding="utf-8") == content:
            continue
        if args.check:
            outdated.append(source or ".")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    if outdated:
        raise SystemExit("Run the catalog builder for: " + ", ".join(outdated))


if __name__ == "__main__":
    main()
