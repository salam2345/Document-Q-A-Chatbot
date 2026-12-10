"""Turn the evaluation results into charts with Matplotlib.

Run evaluate.py first so there are results in results/, then:

    python plot_results.py

This reads the most recent baseline and improved runs and saves two charts
to charts/:

    charts/scores.png        - accuracy, retrieval hit rate and refusal
                               accuracy for each config, side by side
    charts/per_question.png  - which questions each config got right (green)
                               or wrong (red), so you can spot patterns
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only; no window needed (works in Codespaces)
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
CHARTS_DIR = ROOT / "charts"
CONFIG_ORDER = ["baseline", "improved"]
METRICS = [
    ("accuracy", "Answer accuracy"),
    ("retrieval_hit_rate", "Retrieval hit rate"),
    ("refusal_accuracy", "Refusal accuracy"),
]


def to_number(percent_text: str) -> float:
    """Convert a value like '76%' into 76.0 (and 'n/a' into 0.0)."""
    return float(percent_text.rstrip("%")) if percent_text.endswith("%") else 0.0


def latest_runs(results_dir: Path = RESULTS_DIR) -> dict[str, dict]:
    """Return the newest saved run for each config, keyed by config name.

    evaluate.py names files like 20261209-153000_improved.json, so sorting
    the file names also sorts them by time.
    """
    runs: dict[str, dict] = {}
    for path in sorted(results_dir.glob("*_*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        runs[run["summary"]["config"]] = run  # later files overwrite earlier ones
    return runs


def plot_scores(runs: dict[str, dict], out_path: Path) -> None:
    """Grouped bar chart: one group per metric, one bar per config."""
    configs = [c for c in CONFIG_ORDER if c in runs]
    bar_width = 0.8 / len(configs)
    positions = range(len(METRICS))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, config in enumerate(configs):
        values = [to_number(runs[config]["summary"][key]) for key, _ in METRICS]
        x = [p + i * bar_width for p in positions]
        bars = ax.bar(x, values, width=bar_width, label=config)
        ax.bar_label(bars, fmt="%.0f%%", padding=2)

    ax.set_xticks([p + bar_width * (len(configs) - 1) / 2 for p in positions])
    ax.set_xticklabels([label for _, label in METRICS])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Percent")
    ax.set_title("Document Q&A chatbot: baseline vs improved")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_question(runs: dict[str, dict], out_path: Path) -> None:
    """Grid of green (correct) and red (wrong) cells: rows are configs, columns are questions."""
    configs = [c for c in CONFIG_ORDER if c in runs]
    question_ids = [row["id"] for row in runs[configs[0]]["results"]]

    fig, ax = plt.subplots(figsize=(max(8, len(question_ids) * 0.4), 1.2 + len(configs) * 0.6))
    for y, config in enumerate(configs):
        for x, row in enumerate(runs[config]["results"]):
            colour = "#2e8b57" if row["correct"] else "#c0392b"
            ax.add_patch(plt.Rectangle((x, y), 0.9, 0.9, color=colour))

    ax.set_xlim(0, len(question_ids))
    ax.set_ylim(0, len(configs))
    ax.set_xticks([x + 0.45 for x in range(len(question_ids))])
    ax.set_xticklabels([f"Q{q}" for q in question_ids], rotation=90, fontsize=8)
    ax.set_yticks([y + 0.45 for y in range(len(configs))])
    ax.set_yticklabels(configs)
    ax.set_title("Per-question results (green = correct, red = wrong)")
    ax.set_frame_on(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    runs = latest_runs()
    if not runs:
        raise SystemExit("No results found. Run `python evaluate.py --config both` first.")

    CHARTS_DIR.mkdir(exist_ok=True)
    plot_scores(runs, CHARTS_DIR / "scores.png")
    plot_per_question(runs, CHARTS_DIR / "per_question.png")
    print(f"Saved charts to {CHARTS_DIR}/ (scores.png, per_question.png)")


if __name__ == "__main__":
    main()
