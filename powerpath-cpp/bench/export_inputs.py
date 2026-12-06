"""Export binary graphs and text pair lists for the C++ port.

Graph binary format (little-endian):
  u32 n | n x u32 degree | per node: degree x i32 neighbors
Neighbors are written in networkx adjacency insertion order, matching
iteration order of the Python reference generator.

Pairs text format, one per line:
  src dst algo_seed m_paths
"""
import csv
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "code"))

import config
from dcn_networks import aspen_trees_network

config.KEEP_SILENCE = True

SEED = 20261027
NEXT_CASES = Path("/home/zby/dcqcn-net-control/powerpath-2/cc/inputs-next")
PAIRS_DIR = ROOT.parent / "results" / "ref-runtime"
OUT = ROOT.parent / "inputs"
OUT.mkdir(exist_ok=True)


def write_graph(graph, path):
    n = graph.number_of_nodes()
    with path.open("wb") as fh:
        fh.write(struct.pack("<I", n))
        adj = [list(graph._adj[v]) for v in range(n)]
        fh.write(struct.pack(f"<{n}I", *[len(a) for a in adj]))
        for a in adj:
            if a:
                fh.write(struct.pack(f"<{len(a)}i", *a))


def write_pairs(pairs, path):
    with path.open("w") as fh:
        for src, dst, algo_seed, m_paths in pairs:
            fh.write(f"{src} {dst} {algo_seed} {m_paths}\n")


def regular(layers, k):
    net = aspen_trees_network(layers, k, [1] * layers)
    net.build_topo()
    return net


def part_a():
    import itertools
    full = len(sys.argv) > 1 and sys.argv[1] == "all"
    settings = list(itertools.product([2, 3, 4, 5], [2, 4, 6, 8, 10, 12, 14, 16])) \
        if full else [(4, 16), (5, 8), (5, 16)]
    for layers, k in settings:
        net = regular(layers, k)
        write_graph(net.G, OUT / f"graph-A-L{layers}-k{k}.bin")
        raw = json.loads((PAIRS_DIR / f"pairs-L{layers}-k{k}.json").read_text())
        pairs = [(src, dst, SEED + layers * 100000 + k * 1000 + i, 1000)
                 for i, (src, dst) in enumerate(raw)]
        write_pairs(pairs, OUT / f"pairs-A-L{layers}-k{k}.txt")
        print(f"A: L{layers}-k{k} graph {net.G.number_of_nodes()} nodes, {len(pairs)} pairs")


def part_b():
    for layers, k in [(2, 2), (2, 4), (3, 4)]:
        net = regular(layers, k)
        write_graph(net.G, OUT / f"graph-B-L{layers}-k{k}.bin")
        eps = sorted(net.get_ep_ids())
        pairs = [(s, d, SEED + s * 131 + d, -1) for s in eps for d in eps if d != s]
        write_pairs(pairs, OUT / f"pairs-B-L{layers}-k{k}.txt")
        print(f"B: L{layers}-k{k} graph {net.G.number_of_nodes()} nodes, {len(pairs)} pairs")


def part_c():
    cases = sorted(p for p in NEXT_CASES.iterdir() if p.is_dir())
    assert len(cases) == 64, len(cases)
    total = 0
    for folder in cases:
        meta = json.loads((folder / "meta.json").read_text())
        net = aspen_trees_network(4, meta.get("k", 16), [1] * 4)
        net.build_topo()
        net.G.remove_edges_from([tuple(e) for e in meta["failed_edges"]])
        write_graph(net.G, OUT / f"graph-C-{folder.name}.bin")
        seen = set()
        with (folder / "flows-to-schedule.csv").open() as fh:
            for row in csv.DictReader(fh):
                seen.add((int(row["sn"]), int(row["dn"])))
        pairs = [(s, d, SEED + s * 131 + d, -1) for s, d in sorted(seen)]
        write_pairs(pairs, OUT / f"pairs-C-{folder.name}.txt")
        total += len(pairs)
    print(f"C: 64 necessity graphs, {total} pairs")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        part_a()
    else:
        part_a()
        part_b()
        part_c()
