import matplotlib.pyplot as plt
from torch import Tensor


def _setup_axes(ax, alphabet: list[str]) -> None:
    tick_positions = list(range(len(alphabet)))
    tick_labels = [alphabet[i] for i in tick_positions]
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=0)
    ax.set_yticklabels(tick_labels)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("next character")
    ax.set_ylabel("current character")


def save_heatmap(
    bigram_counts,
    index_to_char: dict[int, str]
) -> None:
    output_path: str = "bigram_heatmap.png"
    figsize: tuple[float, float] = (32, 32)
    dpi: int = 250
    annotate: bool = True
    show_pair_labels: bool = True
    value_fontsize: int = 10
    pair_fontsize: int = 10
    value_color: str = "dimgray"
    pair_color: str = "gray"

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(bigram_counts, cmap="Blues", interpolation="nearest")

    alphabet = list(index_to_char.values())
    alphabet_size = len(alphabet)

    _setup_axes(ax, alphabet)
    if annotate:
        for i in range(alphabet_size):
            for j in range(alphabet_size):
                if show_pair_labels:
                    chstr = index_to_char[i] + index_to_char[j]
                    ax.text(j, i, chstr, ha="center", va="bottom", color=pair_color, fontsize=pair_fontsize)
                    ax.text(
                        j,
                        i,
                        bigram_counts[i, j].item(),
                        ha="center",
                        va="top",
                        color=value_color,
                        fontsize=value_fontsize,
                    )
                else:
                    ax.text(
                        j,
                        i,
                        bigram_counts[i, j].item(),
                        ha="center",
                        va="center",
                        color=value_color,
                        fontsize=value_fontsize,
                    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def save_probability_heatmap(
    probabilities: Tensor,
    alphabet: list[str],
) -> None:
    output_path: str = "bigram_probabilities.png"
    figsize: tuple[float, float] = (32, 32)
    dpi: int = 250
    annotate: bool = True
    decimals: int = 2
    value_fontsize: int = 10
    value_color: str = "dimgray"

    alphabet_size = len(alphabet)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(probabilities, cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
    _setup_axes(ax, alphabet)

    if annotate:
        fmt = f"{{:.{decimals}f}}"
        for i in range(alphabet_size):
            for j in range(alphabet_size):
                ax.text(
                    j,
                    i,
                    fmt.format(float(probabilities[i, j])),
                    ha="center",
                    va="center",
                    color=value_color,
                    fontsize=value_fontsize,
                )

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")
