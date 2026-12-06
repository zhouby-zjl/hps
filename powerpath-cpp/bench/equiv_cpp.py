"""Equivalence: C++ port vs Python reference, byte-exact per-pair comparison.

Runs `powerpath verify` on each exported (graph, pairs) dataset, parses the
binary output, and compares every field against the Python reference
generator plus finalize_batch:

  generated path list (exact order), steerable paths, fallback groups,
  fallback destinations, unreachable directions, and all 12 report counters.

Oracle: the reference engine for parts A/B (the paper's benchmark protocol
and small exhaustives); the Numba engine for part C (necessity cases), which
was itself proven byte-identical to the reference on these cases.
"""
import json
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "code"))
sys.path.insert(0, str(ROOT.parent / "opt"))

import config
from dcn_networks import aspen_trees_network
from final_pipeline import finalize_batch
from path_generator_with_ecmp_hash_linearity import (
    path_generator_with_ecmp_hash_linearity as RefGen,
)
from path_generator_fast import CSRIndex, path_generator_fast as FastGen

config.KEEP_SILENCE = True

SEED = 20261027
NEXT_CASES = Path("/home/zby/dcqcn-net-control/powerpath-2/cc/inputs-next")
PAIRS_DIR = ROOT.parent / "results" / "ref-runtime"
INPUTS = ROOT.parent / "inputs"
CPP = ROOT.parent / "cpp" / "powerpath"

REPORT_FIELDS = [
    "initial_paths", "retained_paths", "dropped_paths", "deletion_passes",
    "initial_member_slots", "final_member_slots", "final_groups",
    "final_non_power_of_two_groups", "empty_forward_pairs", "empty_directions",
    "hps_disabled_forward_pairs", "hps_non_power_of_two_groups",
]


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def i32(self):
        v = struct.unpack_from("<i", self.data, self.pos)[0]
        self.pos += 4
        return v

    def i64(self):
        v = struct.unpack_from("<q", self.data, self.pos)[0]
        self.pos += 8
        return v

    def paths(self):
        out = []
        for _ in range(self.i32()):
            out.append([self.i32() for _ in range(self.i32())])
        return out


def parse_verify(blob):
    r = Reader(blob)
    records = []
    while r.pos < len(blob):
        rec = {"src": r.i32(), "dst": r.i32()}
        rec["paths"] = r.paths()
        rec["steerable"] = r.paths()
        rec["fallback_groups"] = [
            (r.i32(), r.i32(), [r.i32() for _ in range(r.i32())])
            for _ in range(r.i32())
        ]
        rec["fallback_destinations"] = [r.i32() for _ in range(r.i32())]
        rec["unreachable"] = [(r.i32(), r.i32()) for _ in range(r.i32())]
        rec["report"] = {name: r.i64() for name in REPORT_FIELDS}
        records.append(rec)
    return records


def run_cpp(graph_path, pairs_path):
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
        out_path = tmp.name
    subprocess.run([str(CPP), "verify", str(graph_path), str(pairs_path), out_path],
                   check=True, capture_output=True)
    blob = Path(out_path).read_bytes()
    Path(out_path).unlink()
    return parse_verify(blob)


def python_record(gen, graph, src, dst, m_paths, algo_seed):
    random.seed(algo_seed)
    np.random.seed(algo_seed % (2**32))
    res = gen.bfs_paths_with_ecmp_hash_linearity(graph, src, m_paths, {dst}, trace=False)
    paths = [list(p) for p in res[dst]]
    steerable, fallback_groups, report = finalize_batch(res[dst], [(src, dst)], graph)
    return {
        "src": src,
        "dst": dst,
        "paths": paths,
        "steerable": [list(p) for p in steerable],
        "fallback_groups": sorted(
            (node, d, sorted(members)) for (node, d), members in fallback_groups.items()
        ),
        "fallback_destinations": report["fallback_destinations"],
        "unreachable": [tuple(p) for p in report["baseline_unreachable_directions"]],
        "report": {name: report[name] for name in REPORT_FIELDS},
    }


def compare(tag, expected, got):
    for key in ("paths", "steerable", "fallback_groups", "fallback_destinations",
                "unreachable", "report"):
        assert expected[key] == got[key], (
            tag, key, f"expected {str(expected[key])[:300]}",
            f"got {str(got[key])[:300]}")


def check_dataset(tag, graph, pairs, gen, pair_file=None):
    cpp_records = {(r["src"], r["dst"]): r for r in run_cpp(
        INPUTS / f"graph-{tag}.bin", pair_file or INPUTS / f"pairs-{tag}.txt")}
    assert len(cpp_records) == len(pairs), (tag, "record count differs")
    for src, dst, algo_seed, m_paths in pairs:
        expected = python_record(gen, graph, src, dst, m_paths, algo_seed)
        compare(f"{tag} ({src},{dst})", expected, cpp_records[(src, dst)])


def regular(layers, k):
    net = aspen_trees_network(layers, k, [1] * layers)
    net.build_topo()
    return net


def part_a():
    print("Part A: benchmark protocol (m_paths=1000) vs reference engine")
    for layers, k in [(4, 16), (5, 8), (5, 16)]:
        net = regular(layers, k)
        raw = json.loads((PAIRS_DIR / f"pairs-L{layers}-k{k}.json").read_text())
        pairs = [(s, d, SEED + layers * 100000 + k * 1000 + i, 1000)
                 for i, (s, d) in enumerate(raw)]
        check_dataset(f"A-L{layers}-k{k}", net.G, pairs, RefGen(),
                      pair_file=INPUTS / f"pairs-proto-L{layers}-k{k}.txt")
        print(f"  L{layers}-k{k}: {len(pairs)} pairs identical (paths + finalize + report)")


def part_b():
    print("Part B: unlimited budget, all ordered host pairs, small Aspen")
    for layers, k in [(2, 2), (2, 4), (3, 4)]:
        net = regular(layers, k)
        eps = sorted(net.get_ep_ids())
        pairs = [(s, d, SEED + s * 131 + d, -1) for s in eps for d in eps if d != s]
        check_dataset(f"B-L{layers}-k{k}", net.G, pairs, RefGen())
        print(f"  L{layers}-k{k}: {len(pairs)} pairs identical")


def part_c():
    print("Part C: unlimited budget, 64 necessity-control cases (failed links)")
    cases = sorted(p for p in NEXT_CASES.iterdir() if p.is_dir())
    assert len(cases) == 64, len(cases)
    total_pairs, total_paths = 0, 0
    for folder in cases:
        meta = json.loads((folder / "meta.json").read_text())
        net = aspen_trees_network(4, meta.get("k", 16), [1] * 4)
        net.build_topo()
        net.G.remove_edges_from([tuple(e) for e in meta["failed_edges"]])
        seen = set()
        import csv
        with (folder / "flows-to-schedule.csv").open() as fh:
            for row in csv.DictReader(fh):
                seen.add((int(row["sn"]), int(row["dn"])))
        pairs = [(s, d, SEED + s * 131 + d, -1) for s, d in sorted(seen)]
        check_dataset(f"C-{folder.name}", net.G, pairs, FastGen(CSRIndex(net.G)))
        total_pairs += len(pairs)
        total_paths += sum(len(r["paths"]) for r in run_cpp(
            INPUTS / f"graph-C-{folder.name}.bin",
            INPUTS / f"pairs-C-{folder.name}.txt"))
        print(f"  {folder.name}: {len(pairs)} pairs identical")
    print(f"  necessity total: {total_pairs} pairs, {total_paths} paths")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("a", "all"):
        part_a()
    if which in ("b", "all"):
        part_b()
    if which in ("c", "all"):
        part_c()
    print("PASS: C++ port byte-identical to Python oracle")
