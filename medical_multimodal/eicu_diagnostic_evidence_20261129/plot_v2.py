"""Render the GRPO training and development curves from public aggregates."""

import json
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(input_path, output_path):
    data = json.loads(Path(input_path).read_text())
    training = data["training"]
    development = data["development"]
    best = data["selection"]["best_step"]
    blocks = [training[start:start + 10] for start in range(0, len(training), 10)]
    steps = [block[-1]["step"] for block in blocks]
    checkpoints = [row["step"] for row in development]
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, layout="constrained")
    reward, quality, separation, cost = axes.ravel()
    reward.plot(steps, [mean(row["mean_reward"] for row in block) for block in blocks],
                color="#00776a", marker="o", markersize=3)
    separation.plot(steps, [100 * sum(row["accepted"] for row in block) /
                           sum(row["attempts"] for row in block) for block in blocks],
                    color="#00776a", marker="o", markersize=3)
    for mode, label, color in (("plain", "Without guard", "#506586"),
                               ("guarded", "With guard", "#b94328")):
        quality.plot(checkpoints, [100 * row[mode]["macro_f1"] for row in development],
                     marker="o", label=label, color=color)
        cost.plot(checkpoints, [row[mode]["mean_requests"] for row in development],
                  marker="o", color=color)
    quality.axvline(best, color="#585858", linestyle=":", alpha=0.6)
    quality.legend(frameon=False, loc="upper left")
    reward.set(title="Sampled reward", ylabel="Mean per trajectory")
    separation.set(title="Groups with reward differences", ylabel="Share of attempts (%)", ylim=(98, 100.2))
    quality.set(title="Development macro-F1", ylabel="Macro-F1 (%)", ylim=(0, 50))
    cost.set(title="Development requests", ylabel="Mean per patient", ylim=(0, 5.2))
    for ax in axes.ravel():
        ax.set(xlim=(-3, 155), xticks=range(0, 151, 25))
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Optimizer step")
    figure.savefig(output_path, dpi=170, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main(*sys.argv[1:])
