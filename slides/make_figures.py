"""Background diagrams for the slide deck (transparent PNGs in the deck's fonts).

    python slides/make_figures.py   # writes slides/figures/*.png
"""

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
for f in os.listdir(os.path.join(HERE, "fonts")):
    font_manager.fontManager.addfont(os.path.join(HERE, "fonts", f))
plt.rcParams.update({"font.family": ["Didact Gothic", "DejaVu Sans"], "savefig.transparent": True,
                     "font.size": 13, "text.color": "#1A1A1A"})

INK, MUTED, BLUE, RUST = "#1A1A1A", "#6B6B6B", "#2F5D8A", "#B5542D"


def box(ax, x, y, w, h, text, fc="white", ec=INK, size=13, color=INK, weight="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color,
            family="Old Standard TT" if weight == "bold" else None)


def arrow(ax, a, b, color=INK, lw=1.6, rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=16, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def transformer():
    """Three token lanes: MLPs act within a lane, attention moves information between lanes."""
    fig, ax = canvas(6.2, 3.4, (0, 10.4), (0, 5.6))
    tokens = ["state", "Dallas", "is"]
    ys = [4.4, 2.8, 1.2]
    for tok, y in zip(tokens, ys):
        ax.text(0.15, y, f'"{tok}"', ha="left", va="center", fontsize=13)
        arrow(ax, (1.55, y), (9.1, y), color=MUTED, lw=2.2)
        for x in (4.0, 7.4):
            box(ax, x, y, 1.15, 0.62, "MLP", fc="#EEF2F7", ec=BLUE, color=BLUE)
    for x, (src, dst), by in ((2.45, (1, 2), 2.0), (5.75, (0, 2), 3.6)):
        box(ax, x, by, 1.35, 0.62, "Attention", fc="#F7EEEA", ec=RUST, color=RUST, size=12)
        arrow(ax, (x, ys[src]), (x, by + 0.33), color=RUST, lw=1.6, style="-")
        arrow(ax, (x, by - 0.33), (x, ys[dst] + 0.05), color=RUST, lw=1.6)
    ax.text(9.25, ys[2], "Austin", ha="left", va="center", fontsize=15, family="Old Standard TT")
    ax.text(5.3, 0.25, "each arrow is the residual stream: one vector per token, added to by every layer",
            ha="center", fontsize=11, color=MUTED)
    save(fig, "transformer.png")


def superposition():
    """More features than neurons: five feature directions packed into a 2-D space."""
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    names = ["Texas", "rhymes with \"-it\"", "French text", "adding 6 + 9", "legal citation"]
    for i, name in enumerate(names):
        ang = np.pi / 2 + i * 2 * np.pi / len(names)
        v = np.array([np.cos(ang), np.sin(ang)])
        ax.add_patch(FancyArrowPatch((0, 0), tuple(v), arrowstyle="-|>", mutation_scale=16, lw=2,
                                     color=BLUE if i == 0 else INK))
        ax.text(*(v * 1.3), name, ha="center", va="center", fontsize=12,
                color=BLUE if i == 0 else INK)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.text(1.75, -0.12, "neuron 1", ha="right", va="top", fontsize=11, color=MUTED)
    ax.text(0.06, 1.75, "neuron 2", ha="left", va="top", fontsize=11, color=MUTED)
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.75, 1.8)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "superposition.png")


def transcoders():
    """Sparse autoencoder vs transcoder vs cross-layer transcoder."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4))
    titles = ["Sparse autoencoder", "Transcoder", "Cross-layer transcoder"]
    subs = ["rebuild an activation", "imitate one MLP layer", "a feature writes to every later layer"]
    for ax, t, s in zip(axes, titles, subs):
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 5.2)
        ax.axis("off")
        ax.text(2, 5.0, t, ha="center", fontsize=15, family="Old Standard TT")
        ax.text(2, 4.45, s, ha="center", fontsize=11.5, color=MUTED)

    def features(ax, y):
        for i, on in enumerate([0, 1, 0, 0, 1, 0, 0]):
            ax.add_patch(plt.Circle((0.65 + i * 0.45, y), 0.14, fc=BLUE if on else "white", ec=BLUE, lw=1.2))
        ax.text(2, y - 0.5, "sparse features", ha="center", fontsize=10.5, color=BLUE)

    ax = axes[0]
    box(ax, 2, 3.6, 2.6, 0.55, "activation", size=12)
    features(ax, 2.35)
    box(ax, 2, 0.75, 2.6, 0.55, "same activation (rebuilt)", size=12)
    arrow(ax, (2, 3.3), (2, 2.55))
    arrow(ax, (2, 1.65), (2, 1.05))

    ax = axes[1]
    box(ax, 2, 3.6, 2.6, 0.55, "MLP input", size=12)
    features(ax, 2.35)
    box(ax, 2, 0.75, 2.6, 0.55, "MLP output", size=12)
    arrow(ax, (2, 3.3), (2, 2.55))
    arrow(ax, (2, 1.65), (2, 1.05))

    ax = axes[2]
    ax.set_xlim(0, 4.2)
    box(ax, 1.0, 3.6, 1.7, 0.55, "layer 1 input", size=11.5)
    ax.add_patch(plt.Circle((1.0, 2.45), 0.2, fc=RUST, ec=RUST))
    ax.text(1.38, 2.45, "one feature", ha="left", va="center", fontsize=10.5, color=RUST)
    arrow(ax, (1.0, 3.3), (1.0, 2.68))
    for i, y in enumerate([1.45, 0.9, 0.35]):
        box(ax, 2.85, y, 2.1, 0.42, f"layer {i + 1} MLP output", size=10.5)
        arrow(ax, (1.1, 2.25), (1.78, y), color=RUST, lw=1.5, rad=0.15)
    fig.tight_layout(w_pad=1.5)
    save(fig, "transcoders.png")


def ground_truth():
    """The hand-built toy model for Demo 3."""
    fig, ax = canvas(3.6, 3.6, (0, 4), (0, 5.2))
    steps = [('"Dallas"', 4.6), ("MLP 1", 3.55), ("Texas", 2.5), ("MLP 2", 1.45), ("Austin", 0.4)]
    for text, y in steps:
        is_mlp = text.startswith("MLP")
        box(ax, 2, y, 2.3, 0.58, text, fc="#EEF2F7" if is_mlp else "white",
            ec=BLUE if is_mlp else INK, color=BLUE if is_mlp else INK, size=13,
            weight="normal" if is_mlp else "bold")
    for (_, a), (_, b) in zip(steps, steps[1:]):
        arrow(ax, (2, a - 0.3), (2, b + 0.3))
    ax.text(3.3, 3.55, "city → state", ha="left", va="center", fontsize=11, color=MUTED)
    ax.text(3.3, 1.45, "state → capital", ha="left", va="center", fontsize=11, color=MUTED)
    ax.set_xlim(0, 5.2)
    save(fig, "ground_truth.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    transformer()
    superposition()
    transcoders()
    ground_truth()
    print("wrote", sorted(os.listdir(OUT)))
