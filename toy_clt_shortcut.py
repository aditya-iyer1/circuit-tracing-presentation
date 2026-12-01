"""Toy break-test: do cross-layer transcoders hide intermediate steps?

Ground truth is a hand-built two-layer residual MLP whose mechanism we know
exactly:

    city embedding --MLP1--> state direction --MLP2--> capital direction

We train a per-layer transcoder (PLT) and a cross-layer transcoder (CLT) on its
activations, build attribution graphs for "Dallas", and then ask each graph to
predict the outcome of an intervention on the *real* model's intermediate
state representation.

Runs on CPU in about a minute. Usage:
    python toy_clt_shortcut.py            # headline graphs + sparsity sweep
    python toy_clt_shortcut.py --quick    # headline graphs only
"""

import argparse
import json
import os

import matplotlib
import numpy as np
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# Match the slide deck's body font when it's available (slides/fonts/).
_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slides", "fonts")
if os.path.isdir(_FONT_DIR):
    for _f in os.listdir(_FONT_DIR):
        font_manager.fontManager.addfont(os.path.join(_FONT_DIR, _f))
    plt.rcParams["font.family"] = ["Didact Gothic", "DejaVu Sans"]
plt.rcParams["savefig.transparent"] = True

STATES = {
    "Texas": ("Austin", ["Dallas", "Houston", "El Paso", "Lubbock"]),
    "California": ("Sacramento", ["Oakland", "Los Angeles", "San Diego", "Fresno"]),
    "Georgia": ("Atlanta", ["Savannah", "Macon", "Augusta", "Athens"]),
    "New York": ("Albany", ["Buffalo", "Rochester", "Syracuse", "Ithaca"]),
    "Florida": ("Tallahassee", ["Miami", "Orlando", "Tampa", "Jacksonville"]),
    "Washington": ("Olympia", ["Seattle", "Spokane", "Tacoma", "Yakima"]),
}
STATE_NAMES = list(STATES)
CAPITALS = [STATES[s][0] for s in STATE_NAMES]
CITIES = [c for s in STATE_NAMES for c in STATES[s][1]]
CITY_STATE = torch.tensor([i for i, s in enumerate(STATE_NAMES) for _ in STATES[s][1]])
D = 64
N_FEAT = 16
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


class GroundTruth:
    """x1 = x0 + MLP1(x0) writes the state; x2 = x1 + MLP2(x1) writes the capital."""

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        q, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
        n_c, n_s = len(CITIES), len(STATE_NAMES)
        self.E = q.T[:n_c]                       # city embeddings
        self.S = q.T[n_c:n_c + n_s]              # state directions
        self.K = q.T[n_c + n_s:n_c + 2 * n_s]    # capital (unembedding) directions

    def mlp1(self, x):
        # one neuron per city: fires 0.5 on its own city, writes 2 * state
        return torch.relu(x @ self.E.T - 0.5) @ (2 * self.S[CITY_STATE])

    def mlp2(self, x):
        # one neuron per state: fires 0.5 on its own state, writes 2 * capital
        return torch.relu(x @ self.S.T - 0.5) @ (2 * self.K)

    def forward(self, x0, edit_x1=None, add_m1=None, add_m2=None):
        m1 = self.mlp1(x0)
        if add_m1 is not None:
            m1 = m1 + add_m1
        x1 = x0 + m1
        if edit_x1 is not None:
            x1 = edit_x1(x1)
        m2 = self.mlp2(x1)
        if add_m2 is not None:
            m2 = m2 + add_m2
        x2 = x1 + m2
        return dict(x0=x0, m1=m1, x1=x1, m2=m2, x2=x2, logits=x2 @ self.K.T)


class Transcoder(nn.Module):
    """Layer-1 features read x0, layer-2 features read x1.

    A PLT's layer-1 features write only to MLP1's output. A CLT's layer-1
    features may also write to MLP2's output (dec12), the cross-layer path.
    """

    def __init__(self, cross_layer, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.cross_layer = cross_layer
        self.enc1 = nn.Linear(D, N_FEAT)
        self.enc2 = nn.Linear(D, N_FEAT)
        self.dec11 = nn.Parameter(0.1 * torch.randn(N_FEAT, D))
        self.dec22 = nn.Parameter(0.1 * torch.randn(N_FEAT, D))
        self.dec12 = nn.Parameter(0.1 * torch.randn(N_FEAT, D)) if cross_layer else None

    def encode(self, x0, x1):
        return torch.relu(self.enc1(x0)), torch.relu(self.enc2(x1))

    def decode(self, a1, a2):
        m1, m2 = a1 @ self.dec11, a2 @ self.dec22
        if self.cross_layer:
            m2 = m2 + a1 @ self.dec12
        return m1, m2

    def dec_norms(self):
        n1 = self.dec11.pow(2).sum(1)
        if self.cross_layer:
            n1 = n1 + self.dec12.pow(2).sum(1)
        return n1.sqrt(), self.dec22.norm(dim=1)

    def replacement_forward(self, x0):
        """Full replacement model: no error terms, layer 2 reads the reconstructed x1."""
        a1 = torch.relu(self.enc1(x0))
        m1 = a1 @ self.dec11
        a2 = torch.relu(self.enc2(x0 + m1))
        _, m2 = self.decode(a1, a2)
        return x0 + m1 + m2


def train(gt, cross_layer, lam, seed, steps=3000, c=4.0, noise=0.02):
    """MSE + lam * sum_i tanh(c * a_i * ||W_dec,i||), the sparsity penalty from the methods paper."""
    tc = Transcoder(cross_layer, seed)
    opt = torch.optim.Adam(tc.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(seed + 1000)
    for _ in range(steps):
        idx = torch.randint(len(CITIES), (512,), generator=gen)
        x0 = gt.E[idx] + noise * torch.randn(512, D, generator=gen)
        with torch.no_grad():
            run = gt.forward(x0)
        a1, a2 = tc.encode(run["x0"], run["x1"])
        m1_hat, m2_hat = tc.decode(a1, a2)
        n1, n2 = tc.dec_norms()
        mse = (m1_hat - run["m1"]).pow(2).sum(1).mean() + (m2_hat - run["m2"]).pow(2).sum(1).mean()
        sparsity = torch.tanh(c * a1 * n1).sum(1).mean() + torch.tanh(c * a2 * n2).sum(1).mean()
        loss = mse + lam * sparsity
        opt.zero_grad()
        loss.backward()
        opt.step()
    return tc


@torch.no_grad()
def local_replacement(gt, tc, x0, edit_x1=None):
    """Local replacement model: errors frozen at their clean values, as in attribution graphs."""
    clean = gt.forward(x0)
    a1, a2 = tc.encode(clean["x0"], clean["x1"])
    m1_hat, m2_hat = tc.decode(a1, a2)
    err1, err2 = clean["m1"] - m1_hat, clean["m2"] - m2_hat
    x1 = x0 + m1_hat + err1
    if edit_x1 is not None:
        x1 = edit_x1(x1)
        a2 = torch.relu(tc.enc2(x1))
        _, m2_hat = tc.decode(a1, a2)
    x2 = x1 + m2_hat + err2
    return dict(a1=a1, a2=a2, err1=err1, err2=err2, logits=x2 @ gt.K.T)


def swap_state(gt, src, dst):
    """Move the x1 component along state `src` onto state `dst` (the real-model intervention)."""
    s, t = gt.S[src], gt.S[dst]

    def edit(x1):
        coef = x1 @ s
        return x1 - coef[:, None] * s + coef[:, None] * t
    return edit


@torch.no_grad()
def evaluate(gt, tc):
    x0 = gt.E
    run = gt.forward(x0)
    a1, a2 = tc.encode(run["x0"], run["x1"])
    m1_hat, m2_hat = tc.decode(a1, a2)
    fve = 1 - ((m1_hat - run["m1"]).pow(2).sum() + (m2_hat - run["m2"]).pow(2).sum()) / (
        run["m1"].pow(2).sum() + run["m2"].pow(2).sum())
    l0 = ((a1 > 1e-3).sum(1) + (a2 > 1e-3).sum(1)).float().mean().item()
    agree = ((tc.replacement_forward(x0) @ gt.K.T).argmax(1) == run["logits"].argmax(1)).float().mean().item()

    # Direct contribution of each feature group to the correct capital's logit.
    u = gt.K[CITY_STATE]
    dec1_to_out = tc.dec11 + (tc.dec12 if tc.cross_layer else 0)
    via_l1 = ((a1 @ dec1_to_out) * u).sum(1)
    via_l2 = ((a2 @ tc.dec22) * u).sum(1)
    share_l2 = (via_l2 / (via_l1 + via_l2)).mean().item()

    # Intervention: swap each city's state at x1 to the next state.
    # Does the graph (local replacement) predict what the real model does?
    graph_right, real_flips = [], []
    for ci in range(len(CITIES)):
        src = CITY_STATE[ci].item()
        dst = (src + 1) % len(STATE_NAMES)
        edit = swap_state(gt, src, dst)
        real = gt.forward(x0[ci:ci + 1], edit_x1=edit)["logits"].argmax().item()
        pred = local_replacement(gt, tc, x0[ci:ci + 1], edit_x1=edit)["logits"].argmax().item()
        real_flips.append(real == dst)
        graph_right.append(pred == real)

    return dict(fve=fve.item(), l0=l0, output_agreement=agree, share_via_layer2=share_l2,
                real_model_flips=float(np.mean(real_flips)),
                graph_predicts_swap=float(np.mean(graph_right)))


@torch.no_grad()
def feature_steer_success(gt, tc):
    """Paper-style validation: in the real model, turn off the top layer-1 feature for a city and
    inject the top layer-1 feature of a city in the next state, via the decoders."""
    x0 = gt.E
    run = gt.forward(x0)
    a1, _ = tc.encode(run["x0"], run["x1"])
    wins = []
    for ci in range(len(CITIES)):
        src_state = CITY_STATE[ci].item()
        dst_state = (src_state + 1) % len(STATE_NAMES)
        cj = dst_state * 4
        fi, fj = a1[ci].argmax().item(), a1[cj].argmax().item()
        delta = a1[cj, fj] * tc.dec11[fj] - a1[ci, fi] * tc.dec11[fi]
        add_m2 = None
        if tc.cross_layer:
            add_m2 = (a1[cj, fj] * tc.dec12[fj] - a1[ci, fi] * tc.dec12[fi])[None]
        out = gt.forward(x0[ci:ci + 1], add_m1=delta[None], add_m2=add_m2)
        wins.append(out["logits"].argmax().item() == dst_state)
    return float(np.mean(wins))


@torch.no_grad()
def feature_labels(gt, tc):
    run = gt.forward(gt.E)
    a1, a2 = tc.encode(run["x0"], run["x1"])
    labels = {}
    for layer, acts in ((1, a1), (2, a2)):
        for f in range(N_FEAT):
            col = acts[:, f]
            if col.max() < 1e-3:
                continue
            fires = [i for i in range(len(CITIES)) if col[i] > 0.3 * col.max()]
            states = {CITY_STATE[i].item() for i in fires}
            if len(fires) == 1:
                reads = CITIES[fires[0]]
            elif len(states) == 1:
                state = STATE_NAMES[states.pop()]
                reads = f"{state} cities" if len(fires) == 4 else f"{len(fires)}/4 {state} cities"
            else:
                reads = ", ".join(CITIES[i] for i in fires[:2]) + ("…" if len(fires) > 2 else "")
            writes = []
            if layer == 1:
                st = (tc.dec11[f] @ gt.S.T)
                if st.abs().max() > 0.3:
                    writes.append(f"state {STATE_NAMES[st.argmax().item()]}")
                if tc.cross_layer:
                    cap = tc.dec12[f] @ gt.K.T
                    if cap.abs().max() > 0.3:
                        writes.append(f"say {CAPITALS[cap.argmax().item()]}")
            else:
                cap = tc.dec22[f] @ gt.K.T
                if cap.abs().max() > 0.3:
                    writes.append(f"say {CAPITALS[cap.argmax().item()]}")
            labels[(layer, f)] = reads + "".join(f"\n→ {w}" for w in writes)
    return labels


@torch.no_grad()
def draw_graph(gt, tc, city, title, path):
    """Attribution graph for one prompt: direct linear edges in the local replacement model."""
    ci = CITIES.index(city)
    x0 = gt.E[ci:ci + 1]
    loc = local_replacement(gt, tc, x0)
    a1, a2 = loc["a1"][0], loc["a2"][0]
    u = gt.K[CITY_STATE[ci]]
    labels = feature_labels(gt, tc)
    f1 = [f for f in range(N_FEAT) if a1[f] > 1e-3]
    f2 = [f for f in range(N_FEAT) if a2[f] > 1e-3]

    edges = []  # (src, dst, weight)
    for f in f1:
        edges.append((("emb", 0), (1, f), (x0[0] @ tc.enc1.weight[f]).item()))
        out_dec = tc.dec11[f] + (tc.dec12[f] if tc.cross_layer else 0)
        edges.append(((1, f), ("logit", 0), (a1[f] * (out_dec @ u)).item()))
        for g in f2:
            edges.append(((1, f), (2, g), (a1[f] * (tc.dec11[f] @ tc.enc2.weight[g])).item()))
    for g in f2:
        edges.append((("emb", 0), (2, g), (x0[0] @ tc.enc2.weight[g]).item()))
        edges.append(((2, g), ("logit", 0), (a2[g] * (tc.dec22[g] @ u)).item()))
    err = (loc["err1"][0] + loc["err2"][0]) @ u
    edges.append((("err", 0), ("logit", 0), err.item()))

    wmax = max(abs(w) for *_, w in edges)
    edges = [e for e in edges if abs(e[2]) > 0.05 * wmax]
    used = {n for s, d, _ in edges for n in (s, d)}
    f1 = [f for f in f1 if (1, f) in used]
    f2 = [g for g in f2 if (2, g) in used]

    col_x = [0, 1.25, 2.7, 3.75]  # uneven spacing leaves room for the wider feature boxes
    pos = {("emb", 0): (col_x[0], 0.5), ("logit", 0): (col_x[3], 0.5), ("err", 0): (col_x[2], 0.12)}
    for col, feats in ((1, f1), (2, f2)):
        for k, f in enumerate(feats):
            pos[(col, f)] = (col_x[col], (k + 1) / (len(feats) + 1))

    fig, ax = plt.subplots(figsize=(5.8, 1.9 + 0.55 * max(len(f1), len(f2), 1)))
    ax.set_xlim(-0.45, 4.15)
    ax.set_ylim(0.05, 1.08)
    ax.axis("off")
    node_text = {("emb", 0): f'"{city}"', ("logit", 0): CAPITALS[CITY_STATE[ci]],
                 ("err", 0): f"error\n({err.item():+.2f})"}
    boxes = {}
    for n, (x, y) in pos.items():
        if n not in used:
            continue
        text = node_text.get(n, labels.get(n, ""))
        boxes[n] = ax.text(x, y, text, ha="center", va="center", fontsize=13.5, color="#1A1A1A", zorder=3,
                           linespacing=1.25, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#1A1A1A", lw=1))
    for col, name in ((0, "input"), (1, "layer 1"), (2, "layer 2"), (3, "output")):
        ax.text(col_x[col], 1.02, name, ha="center", fontsize=12.5, color="#555555")
    ax.set_title(title, fontsize=14, color="#1A1A1A", pad=4)
    fig.tight_layout()
    # Arrows run from the right edge of one box to the left edge of the next.
    fig.canvas.draw()
    inv = ax.transData.inverted()
    edge = {n: inv.transform(t.get_bbox_patch().get_window_extent()) for n, t in boxes.items()}
    for s, d, w in edges:
        (_, y_a), (_, y_b) = pos[s], pos[d]
        ax.annotate("", xy=(edge[d][0][0], y_b), xytext=(edge[s][1][0], y_a), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", lw=1.5 + 5 * abs(w) / wmax, mutation_scale=18,
                                    shrinkA=0, shrinkB=1, color="#2F5D8A" if w > 0 else "#B5542D",
                                    connectionstyle="arc3,rad=0.2" if abs(pos[d][0] - pos[s][0]) > 2 else "arc3"))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip the sparsity sweep")
    parser.add_argument("--lam", type=float, default=0.03, help="sparsity coefficient for headline graphs")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    gt = GroundTruth()

    sanity = gt.forward(gt.E)["logits"].argmax(1)
    assert (sanity == CITY_STATE).all(), "ground-truth model should map every city to its capital"

    results = {}
    print(f"Headline run (lambda={args.lam}, seed 0)\n")
    header = f"{'':5} {'recon FVE':>9} {'L0':>5} {'out agree':>9} {'logit via L2':>12} " \
             f"{'graph predicts swap':>19} {'feature steer works':>19}"
    print(header)
    for name, cross in (("PLT", False), ("CLT", True)):
        tc = train(gt, cross, args.lam, seed=0)
        r = evaluate(gt, tc)
        r["feature_steer_success"] = feature_steer_success(gt, tc)
        results[name] = r
        print(f"{name:5} {r['fve']:9.3f} {r['l0']:5.2f} {r['output_agreement']:9.0%} "
              f"{r['share_via_layer2']:12.0%} {r['graph_predicts_swap']:19.0%} "
              f"{r['feature_steer_success']:19.0%}")
        draw_graph(gt, tc, "Dallas",
                   f"{'Per-layer' if name == 'PLT' else 'Cross-layer'} transcoder ({name})",
                   os.path.join(OUT, f"graph_dallas_{name.lower()}.png"))
    print(f"\nReal model: swapping Texas→California at x1 flips the answer in "
          f"{results['PLT']['real_model_flips']:.0%} of cities.")

    if not args.quick:
        lams = [0.0, 0.003, 0.01, 0.03, 0.1]
        seeds = [0, 1, 2]
        sweep = {name: {"share": [], "swap": []} for name in ("PLT", "CLT")}
        print("\nSparsity sweep (mean over 3 seeds)")
        print(f"{'lambda':>7} {'PLT via L2':>10} {'CLT via L2':>10} {'PLT swap':>9} {'CLT swap':>9}")
        for lam in lams:
            row = {}
            for name, cross in (("PLT", False), ("CLT", True)):
                runs = [evaluate(gt, train(gt, cross, lam, s)) for s in seeds]
                share = [r["share_via_layer2"] for r in runs]
                swap = [r["graph_predicts_swap"] for r in runs]
                sweep[name]["share"].append(share)
                sweep[name]["swap"].append(swap)
                row[name] = (np.mean(share), np.mean(swap))
            print(f"{lam:7.3f} {row['PLT'][0]:10.0%} {row['CLT'][0]:10.0%} "
                  f"{row['PLT'][1]:9.0%} {row['CLT'][1]:9.0%}")
        results["sweep"] = {"lambdas": lams, **sweep}

        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
        xs = np.arange(len(lams))
        for name, color in (("PLT", "#2F5D8A"), ("CLT", "#B5542D")):
            for ax, key in zip(axes, ("share", "swap")):
                vals = np.array(sweep[name][key])
                ax.plot(xs, vals.mean(1), "o-", color=color, label=name, lw=2.2, ms=6)
                ax.fill_between(xs, vals.min(1), vals.max(1), color=color, alpha=0.15)
        axes[0].set_title("Answer routed through\nthe state step", fontsize=13)
        axes[1].set_title("Graph predicts the real\nmodel's state swap", fontsize=13)
        for ax in axes:
            ax.set_xticks(xs, [str(l) for l in lams])
            ax.tick_params(labelsize=11)
            ax.set_xlabel("sparsity penalty λ", fontsize=12)
            ax.set_ylim(-0.05, 1.05)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].legend(frameon=False, fontsize=12, loc="lower left")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "sparsity_sweep.png"), dpi=200)
        plt.close(fig)

    path = os.path.join(OUT, "results.json")
    if args.quick and os.path.exists(path):
        # keep the sweep from the last full run
        with open(path) as f:
            old = json.load(f)
        if "sweep" in old:
            results["sweep"] = old["sweep"]
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFigures and results.json written to {OUT}")


if __name__ == "__main__":
    main()
