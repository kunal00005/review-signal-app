"""Generate readable, reproducible comparison tables without review text."""

import json
from math import sqrt

from ml.data import ROOT


def interval(p, n):
    z = 1.96
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denominator
    return f"{center - radius:.1%}–{center + radius:.1%}"


def render():
    lines = [
        "# Review Signal evaluation",
        "",
        "Each table uses the same held-out reviews for every row. The bold model serves English predictions. BERT is available for single reviews. Training and evaluation details are in the [benchmark guide](benchmark.md).",
        "",
        "Recall cells show the percentage and the number of correct labels out of the actual class count. The intervals below each table are approximate 95% Wilson intervals for recall. They illustrate sampling variability within a set and do not account for dataset shift or model selection.",
        "",
    ]
    for mode in ("three", "binary"):
        info = json.loads((ROOT / "models/expanded" / f"{mode}.json").read_text())
        lines.extend(
            [
                "## " + ("Three classes" if mode == "three" else "Binary"),
                "",
                (
                    f"Training used {info['original_train']:,} Alexa reviews and {info['extra']:,} Electronics reviews. "
                    f"The selected model is {info['winner']} (version `{info['version']}`)."
                ),
                "",
            ]
        )
        for field, title in [("comparison", "Alexa"), ("external", "Electronics")]:
            table = info[field]
            lines.extend(
                [
                    "### " + title,
                    "",
                    "| Model | Macro F1 | Accuracy | Balanced accuracy | "
                    + " | ".join(k + " recall" for k in info["classes"])
                    + " |",
                    "|---|" + "---:|" * (3 + len(info["classes"])),
                ]
            )
            for name, row in sorted(
                table.items(), key=lambda item: -item[1]["macro_f1"]
            ):
                cells = ["**" + name + "**" if name == info["winner"] else name]
                cells.extend(
                    f"{row[k]:.1%}"
                    for k in ["macro_f1", "accuracy", "balanced_accuracy"]
                )
                for i, k in enumerate(info["classes"]):
                    label = row["report"][k]
                    cells.append(
                        f"{label['recall']:.1%} ({row['matrix'][i][i]}/{int(label['support'])})"
                    )
                lines.append("| " + " | ".join(cells) + " |")
            lines.extend(
                [
                    "",
                    "| Model | Class | Precision | Recall interval |",
                    "|---|---|---:|---:|",
                ]
            )
            for name in [info["winner"], "Multilingual BERT", "BERT · recall tuned"]:
                for k in info["classes"][:-1]:
                    row = table[name]["report"][k]
                    lines.append(
                        f"| {name} | {k} | {row['precision']:.1%} | {interval(row['recall'], row['support'])} |"
                    )
            lines.append("")
    (ROOT / "docs/results.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    render()
