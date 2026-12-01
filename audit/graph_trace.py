"""Two-hop labeled trace back from each graph's top logit, using Neuronpedia feature labels."""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SRC = {"gemmascope-transcoder-16k": "gemmascope-transcoder-16k", "clt-hp": "clt-hp"}


def fetch_label(key):
    layer, index, src = key
    url = f"https://www.neuronpedia.org/api/feature/gemma-2-2b/{layer}-{src}/{index}"
    try:
        d = json.load(urllib.request.urlopen(url, timeout=30))
        ex = [e["description"].strip() for e in d.get("explanations", [])]
        return key, " | ".join(ex[:2]) or "(no label)"
    except Exception as e:
        return key, f"(label error {e})"


def main(path, src):
    d = json.load(open(path))
    toks = d["metadata"]["prompt_tokens"]
    nodes = {n["node_id"]: n for n in d["nodes"]}
    incoming = {}
    for l in d["links"]:
        incoming.setdefault(l["target"], []).append((l["weight"], l["source"]))
    top = max((n for n in d["nodes"] if n["feature_type"] == "logit"), key=lambda n: n["token_prob"])

    def tops(nid, k):
        return sorted(incoming.get(nid, []), key=lambda x: -abs(x[0]))[:k]

    hop1 = tops(top["node_id"], 8)
    hop2 = {s: tops(s, 4) for w, s in hop1[:4] if nodes[s]["feature_type"] == "cross layer transcoder"}
    keys = set()
    for w, s in hop1 + [x for v in hop2.values() for x in v]:
        n = nodes[s]
        if n["feature_type"] == "cross layer transcoder":
            keys.add((n["layer"], s.split("_")[1], src))
    with ThreadPoolExecutor(16) as ex:
        labels = dict(ex.map(fetch_label, keys))

    def name(s):
        n = nodes[s]
        pos = toks[n["ctx_idx"]]
        t = n["feature_type"]
        if t == "embedding":
            return f"[Emb {pos!r}]"
        if t == "mlp reconstruction error":
            return f"[ERROR L{n['layer']} @{pos!r}]"
        return f"L{n['layer']}#{s.split('_')[1]} @{pos!r}: {labels[(n['layer'], s.split('_')[1], src)]}"

    print("=" * 80)
    print(d["metadata"]["prompt"], "->", top["clerp"])
    for w, s in hop1:
        print(f"  {w:+6.2f}  {name(s)}")
        for w2, s2 in hop2.get(s, []):
            print(f"            {w2:+6.2f}  {name(s2)}")


if __name__ == "__main__":
    src = sys.argv[1]
    for p in sys.argv[2:]:
        main(p, src)
