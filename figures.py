"""Vẽ các hình của báo cáo từ lịch sử huấn luyện và kết quả đánh giá."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

INK = "#162F46"
MUTED = "#455F73"
TEAL = "#007969"
RED = "#B94924"
BLUE = "#285E97"


def plot_demo(X, y, trace, path):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1))
    fig.subplots_adjust(left=.04, right=.99, top=.82, bottom=.20, wspace=.18)
    weights = np.full(len(y), 1 / len(y))
    for ax, row in zip(axes, trace):
        split = row["threshold"]
        vertical = row["feature"] == "x"
        span = ax.axvspan if vertical else ax.axhspan
        line = ax.axvline if vertical else ax.axhline
        shades = ["#E3EFF9", "#FCE9DD"]
        left = row["left_label_01"]
        span(0, split, color=shades[left])
        span(split, 6, color=shades[1 - left])
        line(split, color=INK, lw=1.3, ls="--")
        ax.set(xlim=(.4, 5.6), ylim=(.4, 4.6), xticks=range(1, 6), yticks=range(1, 5))
        ax.set_aspect("equal")
        ax.tick_params(length=0, colors=MUTED, pad=5, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.grid(color="white", linewidth=1)
        for label, color, marker in [(-1, BLUE, "s"), (1, RED, "o")]:
            subset = y == label
            ax.scatter(*X[subset].T, s=weights[subset] * 1290,
                       marker=marker, c=color, edgecolors="white", lw=1, zorder=3)
        for i, (x, z) in enumerate(X, 1):
            ax.text(x, z, str(i), color="white", ha="center", va="center",
                    fontsize=8.5, weight="bold", zorder=4)
        ax.set_title(f"Vòng {row['T']}   ·   {row['feature']} = {split:.1f}".replace(".", ","),
                     fontsize=12, color=INK, weight="bold", pad=10)
        ax.set_xlabel("Cây đoán sai mẫu " + row["wrong_ids"].replace(" ", ", "),
                      color=MUTED, fontsize=10.5, labelpad=7)
        weights = np.array([row[f"w{i}"] for i in range(1, len(y) + 1)])
    fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def plot_curves(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    fig.subplots_adjust(left=.07, right=.98, top=.77, bottom=.16, wspace=.12)
    styles = [
        ("lecture", "Bản rút gọn", RED, "-", "s"),
        ("standard", "AdaBoost chuẩn", TEAL, "-", "o"),
        ("sklearn", "scikit-learn", "#63649C", "--", "^"),
    ]
    for ax, name in zip(axes, ("Banknote", "Ionosphere")):
        for method, title, color, line, marker in styles:
            series = [r for r in summary if r["dataset"] == name and r["method"] == method]
            rounds = [r["T"] for r in series]
            ticks = [t for t in [1, 3, 5, 11, 21, 51, 101] if t in rounds]
            ax.plot(rounds, [100 * r["accuracy_mean"] for r in series],
                    label=title, color=color, ls=line, lw=1.7, marker=marker,
                    markevery=[rounds.index(t) for t in ticks], markersize=5,
                    markeredgecolor="white", markeredgewidth=.6)
        ax.set_xscale("log")
        ax.set_xticks(ticks, labels=ticks)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set(ylim=(77, 101), yticks=[80, 85, 90, 95, 100])
        ax.set_title(name, color=INK, fontsize=12, pad=8, weight="bold")
        ax.set_xlabel("Số cây (thang logarit)", fontsize=10, color=MUTED)
        ax.grid(axis="y", color="#DAE3E8")
        ax.tick_params(length=0, colors=MUTED, labelsize=10)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Độ chính xác kiểm tra (%)", fontsize=10, color=MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, fontsize=10.5, labelcolor=INK)
    fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)
