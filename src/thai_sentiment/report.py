"""Charts and error analysis from the files in reports/ (needs the dev group for matplotlib).

Writes docs/model_comparison.png, docs/confusion_matrices.png and docs/error_analysis.md,
and prints a Markdown results table for the README.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from thai_sentiment.config import DOCS_DIR, LABELS, REPORTS_DIR  # noqa: E402

MODELS = {"baseline": "TF-IDF + LogReg", "wangchanberta": "WangchanBERTa (fine-tuned)"}
COLORS = {"baseline": "#9aa5b1", "wangchanberta": "#2f6fdf"}


def load() -> dict[str, tuple[dict, pd.DataFrame]]:
    out = {}
    for key in MODELS:
        metrics_path = REPORTS_DIR / f"{key}_metrics.json"
        preds_path = REPORTS_DIR / f"{key}_test_predictions.parquet"
        if metrics_path.exists() and preds_path.exists():
            out[key] = (json.loads(metrics_path.read_text()), pd.read_parquet(preds_path))
    return out


def plot_comparison(results: dict) -> None:
    groups = ["macro-F1", *[f"F1 {name}" for name in LABELS]]
    x = np.arange(len(groups))
    width = 0.8 / len(results)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (key, (metrics, _)) in enumerate(results.items()):
        t = metrics["test"]
        values = [t["macro_f1"], *[t["per_class"][name]["f1"] for name in LABELS]]
        bars = ax.bar(x + (i - (len(results) - 1) / 2) * width, values, width, label=MODELS[key], color=COLORS[key])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test score")
    ax.set_title("Wisesight Sentiment test set (n=2,671)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)


def plot_confusion(results: dict) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.8), squeeze=False)
    for ax, (key, (metrics, _)) in zip(axes[0], results.items(), strict=True):
        cm = np.array(metrics["test"]["confusion_matrix"])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                ax.text(
                    j,
                    i,
                    f"{share[i, j]:.0%}\n({cm[i, j]})",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if share[i, j] > 0.5 else "black",
                )
        ax.set_xticks(range(len(LABELS)), LABELS)
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(MODELS[key], fontsize=10)
    fig.suptitle("Row-normalised confusion matrices (test)", fontsize=11)
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def _rows(df: pd.DataFrame, n: int, extra: list[str]) -> str:
    lines = ["| Text | True | Predicted | " + " | ".join(extra) + " |", "|---|---|---|" + "---:|" * len(extra)]
    for _, r in df.head(n).iterrows():
        text = str(r["text"]).replace("|", "/").replace("\n", " ")
        text = text if len(text) <= 120 else text[:117] + "..."
        cells = " | ".join(f"{r[c]:.2f}" for c in extra)
        lines.append(f"| {text} | {LABELS[r['label']]} | {LABELS[r['pred']]} | {cells} |")
    return "\n".join(lines)


def error_analysis(results: dict) -> str:
    key = "wangchanberta" if "wangchanberta" in results else "baseline"
    _, df = results[key]
    df = df.copy()
    df["confidence"] = df[[f"p_{name}" for name in LABELS]].max(axis=1)
    wrong = df[df["pred"] != df["label"]]

    pairs = (
        wrong.assign(
            pair=wrong["label"].map(dict(enumerate(LABELS))) + " → " + wrong["pred"].map(dict(enumerate(LABELS)))
        )
        .groupby("pair")
        .size()
        .sort_values(ascending=False)
    )
    parts = [
        "# Error analysis",
        "",
        f"Model: **{MODELS[key]}**. {len(wrong)} of {len(df)} test texts are misclassified "
        f"({len(wrong) / len(df):.1%}).",
        "",
        "## Most common mistakes (true → predicted)",
        "",
        "| Mistake | Count | Share of errors |",
        "|---|---:|---:|",
        *[f"| {pair} | {count} | {count / len(wrong):.0%} |" for pair, count in pairs.items()],
        "",
        "## Confident mistakes",
        "",
        "Wrong predictions with the highest confidence. Several are arguably label noise or need context the text "
        "does not have.",
        "",
        _rows(wrong.sort_values("confidence", ascending=False), 15, ["confidence"]),
        "",
    ]
    if {"baseline", "wangchanberta"} <= results.keys():
        base = results["baseline"][1].set_index("text")["pred"]
        both = df.assign(base_pred=df["text"].map(base))
        fixed = both[(both["pred"] == both["label"]) & (both["base_pred"] != both["label"])]
        broke = both[(both["pred"] != both["label"]) & (both["base_pred"] == both["label"])]
        parts += [
            "## Fine-tuned vs baseline",
            "",
            f"- The fine-tuned model fixes **{len(fixed)}** texts the baseline gets wrong.",
            f"- It gets **{len(broke)}** texts wrong that the baseline gets right.",
            "",
            "Texts it fixes, most confident first. Many use slang, stretched spellings or brand names "
            "the TF-IDF vocabulary handles poorly:",
            "",
            _rows(fixed.sort_values("confidence", ascending=False), 10, ["confidence"]),
            "",
        ]
    return "\n".join(parts)


def results_table(results: dict) -> str:
    lines = [
        "| Model | Test macro-F1 | Test accuracy | F1 pos | F1 neu | F1 neg | F1 q |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, (metrics, _) in results.items():
        t = metrics["test"]
        per = " | ".join(f"{t['per_class'][name]['f1']:.2f}" for name in LABELS)
        lines.append(f"| {MODELS[key]} | {t['macro_f1']:.3f} | {t['accuracy']:.3f} | {per} |")
    return "\n".join(lines)


def main() -> None:
    results = load()
    if not results:
        raise SystemExit("no reports found: run thai-sentiment-baseline / thai-sentiment-train first")
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    plot_comparison(results)
    plot_confusion(results)
    (DOCS_DIR / "error_analysis.md").write_text(error_analysis(results))
    print(results_table(results))


if __name__ == "__main__":
    main()
