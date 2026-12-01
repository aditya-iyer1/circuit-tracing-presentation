# Neuronpedia runbook (Demos 1 and 2)

Everything runs on Neuronpedia's servers (neuronpedia.org → Circuit Tracer / "+ New Graph").
Model: **Gemma-2-2B**. Neuronpedia lets you choose between Gemma Scope per-layer transcoders and
cross-layer transcoders. Use both; Demo 2 compares them.

## Tonight: build and save these graphs

Save each graph's URL in a bookmark folder. Note how long generation takes. If it takes more than ~30 s,
don't generate anything live; use **Remix** on a graph you saved.

| # | Prompt | Expected top token | Transcoder |
|---|---|---|---|
| A | `Fact: the capital of the state containing Dallas is` | ` Austin` | PLT |
| B | same as A | ` Austin` | CLT |
| C | `Fact: the capital of the state containing Pocatello is` | ` Boise` | PLT and CLT |
| D | `Fact: the capital of the state containing Oakland is` | ` Sacramento` | PLT (source of California features) |

## Live demo (~3 min)

1. **Trace** (graph A). Click the ` Austin` output node and follow the strongest incoming edges back.
   Point out the Dallas features → Texas features → "say Austin". Also point out the direct Dallas → Austin edge.
   Group the Texas features into a supernode, and do the same for "say Austin".
2. **Ask the class first:** "If I turn Texas off and California on, what will it say?"
3. **Steer.** Pin the Texas supernode and click **Steer**. Set Texas to a negative multiple (start at −2×), and add
   the California features from graph D. Show the output: it should move to ` Sacramento`.
   Practice tonight and write down the exact strength that works.
4. **Break it.** Open graph C (Pocatello), or remix live with a city the class picks. Show the replacement and
   completeness scores, the error nodes, and whether an intermediate Idaho feature is still visible.
5. **Compare A and B (PLT vs CLT).** Does the Texas intermediate show up in both? Which has more direct
   Dallas → Austin weight? This connects back to the toy demo.

**Backup:** record your screen during a full rehearsal, and take screenshots of each graph and steering result.

## Demo 2 — case audit

Fill in `case_audit.csv`. Use the same 10–12 prompts, ideally with both transcoders. Prompt ideas by category:

- **Factual two-hop (famous):** Dallas→Austin, Oakland→Sacramento, Savannah→Atlanta
- **Factual two-hop (obscure):** Pocatello→Boise, Bismarck-area towns, Burlington (VT)→Montpelier
- **Arithmetic:** `calc: 36+59=`, `calc: 17+25=`
- **Antonym / multilingual:** `The opposite of "small" is "`, `Le contraire de "petit" est "`
- **Long prompt:** any of the above, preceded by ~80 tokens of unrelated text
- **Odd:** a nonsense-entity prompt (`Michael Batkin plays the sport of`)

For each graph, record the replacement score and completeness score shown in the graph UI. Then record
whether you found a clear story within 10 minutes, and whether a steering experiment confirmed it.

Treat "clear story in 10 min" as a judgment call and say so on the slide. The paper's "satisfying for
about a quarter of prompts" is the same kind of judgment.
