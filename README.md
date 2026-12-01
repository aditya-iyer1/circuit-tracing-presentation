# Circuit-tracing demos — "On the Biology of a Large Language Model"

DSC 291 paper-leading demos. Nothing here needs a GPU.

| Demo | What | Where it runs |
|---|---|---|
| 1. Live trace + steer | Dallas → Texas → Austin on Gemma-2-2B, then swap Texas for California | Neuronpedia in the browser — see `neuronpedia_runbook.md` |
| 2. Case audit | Graph quality across 10–12 prompts, per-layer transcoder (PLT) vs cross-layer transcoder (CLT) | Neuronpedia; fill in `case_audit.csv` |
| 3. Toy break-test | Does a CLT hide an intermediate step that we *know* exists? | `toy_clt_shortcut.py`, CPU, ~2 min |

## Reading the case-audit graphs (Demo 2)

Each Neuronpedia graph is a public JSON file. Its URL comes from `https://www.neuronpedia.org/api/graph/gemma-2-2b/<slug>`.

```bash
.venv/bin/python audit/graph_scores.py graph.json            # outputs, replacement/completeness, top inputs
.venv/bin/python audit/graph_trace.py gemmascope-transcoder-16k graph.json   # labeled two-hop trace (or clt-hp)
```

`graph_scores.py` reimplements circuit-tracer's `compute_graph_scores` on the pruned graph. It matches the
scores Neuronpedia displays on all five graphs I checked.

## Running the toy (Demo 3)

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python toy_clt_shortcut.py           # headline graphs + sparsity sweep (~2 min)
.venv/bin/python toy_clt_shortcut.py --quick   # headline graphs only (~10 s)
```

Outputs go to `outputs/`: `graph_dallas_plt.png`, `graph_dallas_clt.png`, `sparsity_sweep.png`, `results.json`.

### Setup

The ground-truth model is a hand-built two-layer residual MLP with a known mechanism:
MLP1 maps a city's embedding to a **state** direction, and MLP2 maps the state direction to a
**capital** direction. There are 24 cities in 6 states. We train two transcoders on its activations,
using the paper's `tanh(c · a · ‖W_dec‖)` sparsity penalty:

- **PLT**: per-layer transcoder. Layer-1 features can only write to MLP1's output.
- **CLT**: cross-layer transcoder, as in the paper. Layer-1 features can also write to MLP2's output.

### Result (seed 0, λ = 0.03)

|  | Reconstruction | Output agreement | Capital logit via layer 2 | Graph predicts a state swap at layer 1 | Paper-style feature steering works |
|---|---|---|---|---|---|
| PLT | 100% | 100% | 100% | 100% | 100% |
| CLT | 100% | 100% | **0%** | **0%** | 100% |

The real model flips to the swapped state's capital in 100% of cases.

### What it shows

- Two replacement models that are equally good on every output metric give **different
  mechanistic stories**. The PLT graph shows city → state → capital. The CLT graph shows city → capital
  directly, with no step that reads the state.
- The CLT story is wrong about the real model. Swap the state at layer 1, and the real model's answer
  changes every time, while the CLT graph predicts no change.
- The steering test used in the paper (turn one feature off, inject another through its decoder)
  **passes for both**. A validation built from the explainer's own features can't tell the right story
  from the wrong one. An intervention defined on the real model's internals can.
- It is a dose-response: as λ rises, the CLT routes more and more of the answer around the
  intermediate step (`sparsity_sweep.png`). At λ = 0 it mostly keeps the true chain. The cause is the
  sparsity incentive: a CLT can explain the output with one active feature instead of two.

### What it does not show

- It does **not** show that Anthropic's Haiku graphs are wrong. In Claude 3.5 Haiku the paper *does*
  find a Texas intermediate, plus a direct Dallas → Austin edge. This toy shows that a CLT *can* produce
  the shortcut motif without the model having it. It does not show that it *did*.
- The toy is idealized: orthogonal directions, ReLU instead of JumpReLU, 24 inputs, no attention.
  Real models put many features into the same dimensions (superposition) and have error nodes.
- The argument that CLTs are incentivized to skip steps comes from
  [this LessWrong post](https://www.lesswrong.com/posts/6CS2NDmoLCFcEJMor/cross-layer-transcoders-are-incentivized-to-learn-unfaithful).
  This demo is a small, inspectable reproduction of that argument with a known ground truth.

## AI tool use

I used Claude Code (Anthropic's Claude Opus 5.5) to:

- summarize the paper, the methods paper and related follow-up work, which I then checked against the sources;
- write and debug `toy_clt_shortcut.py` and `slides/make_figures.py`, and produce the figures;
- draft the slide outline, slide text and speaker notes, and build the Google Slides deck;
- write the Neuronpedia runbook.

I ran the experiments myself, checked the numbers on the slides against the papers, and am responsible for all
claims in the talk.
