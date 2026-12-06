# PowerPath C++ Engine

A C++ implementation of the PowerPath path generator and finalizer that
reproduces the Python prototype **bit-exactly**: identical path bytes,
installed groups, and finalization counters on every verified case.

## Build

```sh
make            # requires g++ (C++20) and OpenSSL (libcrypto) headers
```

## Input formats

**Graph (binary, little-endian):** `u32 n`, then `n` x `u32` out-degree, then
for each node its neighbor list as `i32` values. Neighbor order must match
the Python prototype's adjacency iteration order; `bench/export_inputs.py`
writes this format from the prototype's topology builder.

**Pairs (text):** one `src dst algo_seed m_paths` record per line.
`m_paths = -1` requests an unlimited budget.

## Subcommands

```sh
./powerpath verify GRAPH PAIRS OUT.bin   # full outputs per pair (paths,
                                         # steerable set, fallback groups,
                                         # 12 report counters)
./powerpath hash GRAPH PAIRS OUT.txt     # one FNV-1a-64 hash of the path
                                         # set per pair
./powerpath bench GRAPH PAIRS CPU REPS [PER_PAIR.txt]
                                         # timed generation/finalization,
                                         # CPU-pinned, 200 ms warmup
./powerpath parallel GRAPH PAIRS REPS P COUNTS.txt
                                         # P pinned worker threads, disjoint
                                         # pair shards, synchronized start
./powerpath prof GRAPH PAIRS N           # per-phase timing breakdown
```

## Correctness evidence

- `cpython_rng.hpp` clones CPython's MT19937 exactly, including
  `random.seed(str)` (`int.from_bytes(utf8 + sha512(utf8).digest(), 'big')`,
  little-endian 32-bit limbs, `init_by_array`), `getrandbits`, `randbelow`,
  `shuffle`, `randrange`, and `choice`. `make check` runs 924 conformance
  checks against values emitted by CPython (`bench/rng_expected.py`).
- `bench/equiv_cpp.py` compares `verify` output against the Python
  prototype pair by pair: the benchmark protocol (100 ordered pairs each on
  4-layer 16-port, 5-layer 8-port, and 5-layer 16-port Aspen, budget 1000),
  all ordered host pairs of small Aspen with unlimited budget, and 64
  failed-topology cases (32,678 pairs, 3,782,914 paths). All comparisons are
  byte-identical, and path counts match on all 2,764 sweep pairs across the
  32 (layers, ports) settings.

## Timing protocol

Serial numbers pin the process to one logical CPU (`bench CPU REPS`), run a
200 ms warmup per setting, and average 3 timed repetitions per pair;
generation (RPT/CT/PAT construction and path enumeration) and finalization
are timed separately. Pairs are measured in destination groups: the
destination-shared next-hop order is per-destination state shared across
sources by design, so it is built once per destination per repetition pass
and reused by that destination's pairs, while all per-pair state is cold.
Parallel throughput (`parallel`) shards the same pairs and seeds over
worker threads pinned to distinct cores, shares one read-only topology
copy, and measures wall time from a synchronized start.

Reference results (Intel Core Ultra X7 358H, 5-layer 16-port Aspen,
102,400 nodes, 65,536 hosts, `N_max = 1000`, one destination): 10.8 ms per
ordered pair serially (7.6 ms generation, 3.2 ms finalization); 688.4
pairs/s at 16 workers with 390 MB total peak memory.
