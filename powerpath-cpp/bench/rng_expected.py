"""Emit expected CPython RNG outputs for the C++ clone test."""
import json
import random

out = {"int_streams": [], "str_streams": [], "shuffles": [], "randranges": []}

for seed in [0, 1, 20261027, 20261027 + 5 * 100000 + 16 * 1000 + 99, 2**40 + 7]:
    r = random.Random(seed)
    out["int_streams"].append({"seed": seed, "words": [r.getrandbits(32) for _ in range(100)]})

for node, dst in [(0, 3584), (1023, 11775), (36863, 65535), (5, 5), (99991, 12347)]:
    s = f"20240501-{node}-{dst}"
    r = random.Random(s)
    out["str_streams"].append({"seed": s, "words": [r.getrandbits(32) for _ in range(50)]})

for node in [0, 7, 100, 36863]:
    for dst in [3584, 65535]:
        for k in range(1, 10):
            r = random.Random(f"20240501-{node}-{dst}")
            idx = list(range(k))
            r.shuffle(idx)
            out["shuffles"].append({"node": node, "dst": dst, "k": k, "result": idx})

for node in [0, 7, 36863]:
    for dst in [3584, 65535]:
        for n_sizes in range(1, 18):
            r = random.Random(f"20240501-size-{node}-{dst}")
            out["randranges"].append({"node": node, "dst": dst, "n": n_sizes,
                                      "result": r.randrange(n_sizes)})

with open("rng-expected.json", "w") as fh:
    json.dump(out, fh)
print("wrote rng-expected.json:",
      len(out["int_streams"]), "int streams,",
      len(out["str_streams"]), "str streams,",
      len(out["shuffles"]), "shuffles,",
      len(out["randranges"]), "randranges")
