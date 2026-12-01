"""Summarize Neuronpedia attribution-graph JSONs: outputs, scores, top inputs to the top logit."""
import json
import sys

import numpy as np


def load(path):
    d = json.load(open(path))
    nodes = d["nodes"]
    idx = {n["node_id"]: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))  # A[target, source]
    for l in d["links"]:
        if l["source"] in idx and l["target"] in idx:
            A[idx[l["target"]], idx[l["source"]]] += l["weight"]
    return d, nodes, idx, A


def scores(nodes, A):
    # circuit-tracer compute_graph_scores, applied to the pruned graph
    types = [n["feature_type"] for n in nodes]
    err = np.array([t == "mlp reconstruction error" for t in types])
    emb = np.array([t == "embedding" for t in types])
    w = np.array([n["token_prob"] if t == "logit" else 0.0 for n, t in zip(nodes, types)])
    N = np.abs(A)
    rs = N.sum(1, keepdims=True)
    rs[rs == 0] = 1
    N = N / rs
    infl = np.zeros(len(nodes))
    cur = w @ N
    for _ in range(200):
        infl += cur
        cur = cur @ N
        if np.abs(cur).sum() < 1e-12:
            break
    tok, er = infl[emb].sum(), infl[err].sum()
    replacement = tok / (tok + er)
    non_err = 1 - N[:, err].sum(1)
    out = infl + w
    completeness = (non_err * out).sum() / out.sum()
    return replacement, completeness


def label(n, toks):
    t = n["feature_type"]
    pos = toks[n["ctx_idx"]] if n["ctx_idx"] < len(toks) else "?"
    if t == "embedding":
        return f"Emb {pos!r}"
    if t == "mlp reconstruction error":
        return f"ERROR L{n['layer']} @{pos!r}"
    return f"feat L{n['layer']} #{n['feature']} @{pos!r}"


def main(path, expected=None):
    d, nodes, idx, A = load(path)
    toks = d["metadata"]["prompt_tokens"]
    print("=" * 70)
    print(path.split("/")[-1], "|", d["metadata"]["prompt"])
    logits = sorted([n for n in nodes if n["feature_type"] == "logit"], key=lambda n: -n["token_prob"])
    print("outputs:", ", ".join(n["clerp"].replace("Output ", "") for n in logits[:6]))
    r, c = scores(nodes, A)
    print(f"replacement {r:.4f}  completeness {c:.4f}")
    top = logits[0]
    col = A[idx[top["node_id"]]]
    order = np.argsort(-np.abs(col))
    print(f"top inputs to {top['clerp']}:")
    for j in order[:8]:
        if col[j] == 0:
            break
        print(f"   {col[j]:+6.2f}  {label(nodes[j], toks)}")
    total = np.abs(col).sum()
    errshare = sum(abs(col[j]) for j in range(len(nodes)) if nodes[j]["feature_type"] == "mlp reconstruction error") / total
    print(f"   direct-input share from error nodes: {errshare:.0%}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
