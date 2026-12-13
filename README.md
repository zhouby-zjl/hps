# Source Code for Host-Based Path Selection and Scalable Power-of-Two Routing in Data Center Networks: HPS and PowerPath

## 🚀 What is HPS?
In data center networks (DCNs), path selection via equal-cost multi-path (ECMP) hashing often leads to path overlap and port overuse, degrading performance. While recent techniques let hosts influence egress port selection through single-bit header changes, they offer limited coverage and are restricted to one-hop control. We propose a host-based path selector (HPS) that enables source hosts to steer packets across multiple hops by applying targeted multi-bit header modifications. HPS relies on two key principles: (a) leveraging predictable relationships in relative hash changes to control egress ports, and (b) applying criteria that ensure header changes guide packets along the intended path. HPS adjusts headers only at selected hops with diverging next-hop options, using test packets to compute valid modifications. This yields efficient, accurate path selection with polynomial-time complexity, constant space, and optional parallel acceleration for large-scale scalability. We evaluated HPS on two- to five-layer DCN topologies with up to 1000 random paths and varied ECMP hash functions. HPS consistently achieved high selection accuracy and low runtime, reducing path overlap by up to 36.6\% over ECMP and outperforming RePaC. NS-3 simulations further validated its ability to mitigate DCTCP incast congestion and enhance transport performance.

### Environment Setup for HPS Controller with NS-3 Data Plane
The HPS controller is implemented in Python and is capable of generating valid, randomized source port values for flow headers to steer packets along specific paths. To evaluate the effectiveness of HPS, it is integrated with the NS-3 network simulator, which emulates a data center network (DCN) environment using DCTCP-based traffic flows. To set up this environment, follow these steps:

(a) Run pip install -r requirements.txt to install the required Python dependencies.
(b) Download NS-3 from https://www.nsnam.org/ (version 3.34 is verified for compatibility). Then copy dcn-sim.cc into the ns3-3.XX/scratch/ directory.
(c) Edit data_plane_ns3_sim.py to update the ns3_dir variable to the correct NS-3 directory path. Modify exe-batch-aspen-ns3-sim.sh to set base_path to the HPS controller path. Also, update batch-run-aspen-ns3.sh to set the dir variable to the output log directory of the HPS controller.

### How to Run HPS?
**Single Case Test:**
1. Run the following command to perform a single-case test: python ./dcn_sim.py -t aspen -k ${k_ports} -b ${batch_size} -p ${n_cpus} -n ${n_pairs}  -c unicast -l "${dir}"
Here, k_ports specifies the number of ports per switch in the network; batch_size defines the number of XORed criteria combinations evaluated in each parallel execution to identify a valid source port modification; n_cpus indicates the number of CPU cores allocated for the computation; n_pairs determines the number of randomly selected communication pairs used in the test; and ${dir} denotes the directory where the output logs will be stored. Additionally, -t aspen sets the network topology to Aspen, though other options such as spine-leaf or fattree are also supported. For a full list of parameters and usage details, you can run:
python ./dcn_sim.py --help
2. Check the logs under ${dir}, which contain detailed information on network topology, flow characteristics, and path planning statistics.

**Batch Tests with NS-3**
1. To conduct comprehensive testing of the HPS controller, execute exe-batch-aspen-ns3-sim.sh. You may customize the test parameters directly within the script. This process will iterate over various network configurations and generate a series of corresponding logs.
2. Once the logs are generated, run the NS-3 data plane using the batch-run-aspen-ns3.sh script. Make sure that the specified log directory (dir) matches exactly with the one used during HPS controller execution.
3. The resulting NS-3 logs will be placed in the same directories as the HPS controller logs, providing detailed insights into transport-layer performance under the tested scenarios.

### Papers
[1] Boyang Zhou, Chunming Wu and Qiang Yang, "Enabling Source Hosts to Precisely Select Paths via ECMP Hash Linearity in Data Center Networks," 2024 IEEE International Conference on High Performance Computing and Communications (HPCC), Wuhan, China, 2024, pp. 1633-1642, doi: 10.1109/HPCC64274.2024.00216. Available at: https://ieeexplore.ieee.org/document/11083286 

[2] Boyang Zhou, Chunming Wu, and Qiang Yang., "Precise and Scalable Host-Based Path Selection via ECMP Hash Linearity in Data Center Networks," IEEE/ACM Transactions on Networking, 2025 (an extended version of HPCC paper, currently under submission)


## 🔁 What is PowerPath?

PowerPath constructs destination-shared, power-of-two steering groups for ECMP selectors that use an affine hash and index an ordered list with the low hash bits. In the paper's equal-cost model, full-capacity selection maximizes the number of compliant forward shortest paths for each single-homed source before bidirectional finalization. In the matched static-failure tests, randomized PowerPath and destination-hashed truncation produced identical routes and schedules under a common planner.

### Prototype and timing engine

The Python research prototype provides the [path generator](path_generator_with_ecmp_hash_linearity.py) and an HPS/NS-3 controller demo. The demo calls the generator from `dcn_networks.py` and installs the generated paths and their reverses directly. The paper's multi-pair evaluation uses a separate pipeline for joint group finalization and destination-wide fallback.

The [C++ engine](powerpath-cpp/README.md) supports per-pair generation and finalization benchmarks. The timing study used [commit `f4c4768`](https://github.com/zhouby-zjl/hps/commit/f4c4768561b0bfd7ea82eee36dc4050a227c2825).

### Run the controller demo

Set up HPS and NS-3 as described above, enable `use_routing_linearity=True` in `dcn_sim.py`, and follow the batch procedure to exercise the prototype.

### Paper
[1] Boyang Zhou, Chunming Wu, and Qiang Yang, "Scalable Power-of-Two Routing for Host-Driven ECMP Path Selection in Data Center Networks," IEEE/ACM Transactions on Networking, 2025 (currently under submission)


 *********************************************************************************
This work is licensed under CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/).

Copyright (c) 2025 Boyang Zhou

This file is a part of "Host-Based Path Selector via ECMP Hash Linearity in Data Center Networks"
(https://github.com/zhouby-zjl/hps/).

 **********************************************************************************
