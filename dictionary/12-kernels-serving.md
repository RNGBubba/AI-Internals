# GPU Kernels, Compilers, Serving, and Parallelism

This file covers how trained models actually run. It starts with the hardware facts that set the limits, then covers kernels and compilers, serving engines and schedulers, distributed parallelism, and the metrics used to judge real deployments. Many entries here are hardware-dependent: a speed claim only makes sense with the model, shape, batch size, numeric format, hardware generation, and software version attached.

<a id="gpu-execution-model"></a>
### GPU Execution Model

**Family:** Systems › Accelerator execution  
**Maturity:** Established  
**Covers:** GPU, graphics processing unit, SIMT, single-instruction multiple-thread, streaming multiprocessor, SM, GPU warp, warp divergence, thread block, grid, CUDA kernel

**What it does:** Runs many threads in parallel groups. Threads are packed into warps, warps are scheduled on streaming multiprocessors (SMs), and SMs contain the arithmetic units, registers, and shared memory that execute a kernel.

**Improves:** Throughput for regular, data-parallel work such as matrix multiplication, convolution, and attention. Thousands of threads can hide memory latency by switching to ready warps while other warps wait for data.

**Makes worse:** Control flow and irregular memory access. Threads in one warp that take different branches serialize, and small or unbalanced kernels leave SMs idle. Programmers must reason about warps, banks, and memory spaces instead of a single sequential machine.

**Pros:**
- Gives large regular workloads far more arithmetic throughput than a CPU.
- Hides memory latency through many resident warps and hardware scheduling.

**Cons:**
- Performance depends heavily on memory layout, occupancy, and divergence.
- Requires explicit handling of host-to-device memory and synchronization.

**Full description:** A GPU launch defines a grid of thread blocks. Each block contains threads, and hardware groups those threads into warps, typically 32 threads on NVIDIA GPUs. A streaming multiprocessor, or SM, owns one or more warp schedulers, register files, shared memory, and execution units. The execution style is called SIMT: threads in a warp execute the same instruction on different data when their paths agree. If they diverge, the hardware runs each needed path in turn, so a branch that splits a warp reduces useful work. Latency hiding is the main design idea. Global memory access takes many cycles, but the SM can switch to another ready warp. That only works when enough warps are resident and when requests are coalesced. Use this model to reason about kernel launch shapes, register pressure, and memory traffic. Avoid assuming that more threads always mean more speed; the bottleneck may be bandwidth, occupancy, or a serial section.

**Use it when:** You write or tune GPU kernels, choose batch and tile shapes, or diagnose why a model runs far below peak hardware throughput.

**Avoid it when:** A problem is mostly sequential or has tiny tensors that cannot fill warps; in those cases a CPU implementation or a fused higher-level path is often faster.

**See also:** [Streaming-Style Execution and Occupancy](#occupancy); [Memory Coalescing](#memory-coalescing); [GPU Warp Scheduling](#warp-specialization); HBM and TPU concepts

**Sources:** NVIDIA, *CUDA C++ Programming Guide*; Hennessy & Patterson, *Computer Architecture: A Quantitative Approach* (6th ed., 2017).

<a id="tpu-and-systolic-array"></a>
### TPU and Systolic Array

**Family:** Systems › Accelerator architecture  
**Maturity:** Hardware-dependent  
**Covers:** Tensor Processing Unit, TPU, systolic array, matrix multiply unit, MXU, TPU Pod, Google TPU

**What it does:** Runs dense matrix operations on a grid of multiply-accumulate units. Inputs and partial sums flow through the grid in a fixed rhythm, so each value is reused across many multiply steps without returning to a register file or memory.

**Improves:** Energy efficiency and throughput for the dense matrix multiplications that dominate Transformer training and inference. A systolic array can sustain high utilization with a simple control path and large on-chip data reuse.

**Makes worse:** Flexibility for irregular operations. Shapes that do not tile well into the array waste lanes, and sparse or control-heavy work may run poorly. Programs must target the TPU compiler and its memory model rather than a general GPU kernel model.

**Pros:**
- Very high efficiency on large, regular matrix multiplies.
- Deterministic dataflow can simplify timing and reduce control overhead.

**Cons:**
- Requires batching and shapes that fit the array's tile sizes.
- Less portable than GPU code and tied to TPU software toolchains.

**Full description:** A TPU uses a matrix multiply unit built as a systolic array. Instead of loading two operands for every multiply and writing every partial result back to registers, data moves between neighboring processing elements step by step. Weights or activations are loaded once and reused across the array. This makes the hardware very efficient for dense linear algebra, which is exactly what most neural network layers use. The cost is specialization: small matrices, unusual shapes, sorting, hashing, and branch-heavy operations are not natural fits. TPU systems also connect chips into pods with dedicated interconnect, so parallelism and compiler placement matter. The TPU compiler maps model graphs onto the array, inserts layout conversions, and schedules communication. When comparing a TPU with a GPU, measure the full workload, including batch size, precision, compilation time, and host overhead. A peak number for dense matrix multiplication does not tell you how a model with dynamic shapes or MoE routing will perform.

**Use it when:** You train or serve large dense models at scale and can use static shapes, large batches, and the TPU software stack.

**Avoid it when:** Your workload is small-batch, latency-sensitive with irregular control flow, or tied to CUDA-only kernels and libraries.

**See also:** [Tensor Cores](#tensor-cores); [Roofline Model](#roofline-model); [Collective Communication](#collective-communication); GPU execution model

**Sources:** Jouppi et al., *In-Datacenter Performance Analysis of a Tensor Processing Unit* (2017); Jouppi et al., *TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings* (2023).

<a id="tensor-cores"></a>
### Tensor Cores

**Family:** Systems › Accelerator architecture  
**Maturity:** Hardware-dependent  
**Covers:** Tensor Core, matrix multiply-accumulate unit, MMA, mixed-precision matrix unit, warp-level matrix instruction

**What it does:** Performs small matrix multiply-accumulate operations inside an accelerator. Supported number formats and tile shapes are handled by a dedicated instruction while accumulation usually happens at higher precision.

**Improves:** Matrix-multiplication throughput compared with ordinary scalar or vector arithmetic units. It makes reduced-precision formats such as FP16, BF16, TF32, FP8, and some FP4 modes practical for dense layers.

**Makes worse:** Portability and shape flexibility. Supported data types, tile sizes, and layouts differ by hardware generation, so a kernel tuned for one chip may not use Tensor Cores efficiently on another. Accumulation error and precision loss must be checked.

**Pros:**
- Large speed and energy gains for the matrix multiplies at the center of deep learning.
- Makes low-precision training and inference available at high throughput.

**Cons:**
- Tied to specific hardware generations, instruction shapes, and memory layouts.
- Reduced precision can change numerical behavior or model quality.

**Full description:** A Tensor Core is a specialized matrix engine, not a separate processor. A warp or cooperative thread group issues a matrix multiply-accumulate instruction that consumes small tiles of inputs and accumulates results in registers or shared memory. The engine may multiply low-precision values while accumulating into FP32. Precisely which formats and shapes are supported depends on the architecture; older chips support only FP16 inputs, while newer ones add BF16, TF32, FP8, and block-scaled FP4 formats. Libraries such as cuBLAS, CUTLASS, Triton, and framework compilers select and tile instructions for the hardware. A kernel that uses the right math can still fail to reach Tensor Cores if tensor dimensions are too small, layouts are wrong, or the operation is dominated by memory movement. Always check achieved utilization and verify numerical accuracy after changing precision. Peak Tensor Core throughput is a ceiling for regular matrix work, not a prediction for end-to-end token latency.

**Use it when:** You need high throughput for dense linear algebra and the selected hardware, shape, and numeric format are supported by tuned kernels.

**Avoid it when:** The operation is elementwise, irregular, or very small, or when strict accuracy requirements rule out fast reduced-precision accumulation.

**See also:** [GEMM](#gemm); [Batched, Grouped, and Persistent GEMM](#batched-grouped-and-persistent-gemm); [TPU and Systolic Array](#tpu-and-systolic-array); cuBLAS and CUTLASS

**Sources:** NVIDIA, *NVIDIA A100 Tensor Core GPU Architecture* whitepaper (2020); Micikevicius et al., *Mixed Precision Training* (2017).

<a id="high-bandwidth-memory"></a>
### High Bandwidth Memory (HBM)

**Family:** Systems › Memory technology  
**Maturity:** Established  
**Covers:** High Bandwidth Memory, HBM, HBM2, HBM2E, HBM3, HBM3E, stacked DRAM, off-chip accelerator memory

**What it does:** Stacks DRAM dies and connects them through a very wide interface to the accelerator package, giving model weights, activations, and caches much higher bandwidth than conventional graphics memory.

**Improves:** The movement of large tensors between memory and compute units. High bandwidth is essential for Transformer decode, where each generated token may require reading billions of weight values.

**Makes worse:** Capacity per cost and system complexity. HBM stacks are expensive, power-hungry, and package-limited; capacity grows more slowly than model sizes, and memory traffic still consumes much of the energy budget.

**Pros:**
- Much higher bandwidth than standard off-chip memory at lower energy per transferred bit.
- Fits directly beside the accelerator, reducing board-level routing and latency.

**Cons:**
- Limited capacity and high packaging cost.
- Bandwidth is still shared, so concurrency and cache behavior determine achieved performance.

**Full description:** HBM is DRAM built as vertically stacked dies with through-silicon vias and a wide interface. An HBM stack sits next to the GPU or TPU die on the same package. Compared with older memory, it delivers many independent channels and a very wide bus, which raises total bytes per second. That matters because neural network kernels often wait on memory rather than arithmetic. During LLM decode, batch size is small and arithmetic intensity is low: the accelerator streams weights and KV-cache data for each token, so memory bandwidth can set token rate directly. During prefill or large-batch matmuls, compute may become the limit instead. HBM capacity constrains which models fit: weights, KV cache, activations, and communication buffers all compete for it. Quantization and sharding reduce pressure but add accuracy or communication costs. When profiling, compare achieved bandwidth with the roofline limit and distinguish HBM traffic from on-chip shared-memory traffic.

**Use it when:** You size GPUs for training or serving, choose batch sizes and precision, or diagnose memory-bound token generation.

**Avoid it when:** You assume HBM bandwidth alone guarantees fast inference; small batches, poor coalescing, or kernel overhead can leave the memory system idle.

**See also:** [Memory Bandwidth](#memory-bandwidth); [SRAM and On-Chip Memory](#sram-and-on-chip-memory); [Model FLOPs Utilization (MFU)](#model-flops-utilization); KV cache

**Sources:** JEDEC, *High Bandwidth Memory (HBM) DRAM Standards*; NVIDIA, *H100 Tensor Core GPU Architecture* whitepaper (2022).

<a id="sram-and-on-chip-memory"></a>
### SRAM and On-Chip Memory

**Family:** Systems › Memory hierarchy  
**Maturity:** Established  
**Covers:** SRAM, static random-access memory, on-chip cache, shared memory, register file, L1/L2 cache, scratchpad memory

**What it does:** Stores working values close to arithmetic units. Registers, shared memory or scratchpads, and caches trade capacity for much lower latency and higher bandwidth than off-chip DRAM.

**Improves:** Reuse of operands inside a kernel. Tiling a matrix multiply into on-chip memory can reduce HBM reads by large factors, and fast scratchpads make attention and normalization kernels practical.

**Makes worse:** Capacity and programming complexity. On-chip memory is small and partitioned among thread blocks, so tiles must be sized carefully; spilling registers or exceeding shared-memory limits sharply reduces occupancy and speed.

**Pros:**
- Orders-of-magnitude lower latency and higher bandwidth than off-chip memory.
- Explicit shared memory gives kernels control over data reuse and scheduling.

**Cons:**
- Very limited capacity per SM or core.
- Bank conflicts, register spills, and cache misses can erase the expected gain.

**Full description:** Every accelerator has a memory hierarchy. Registers are the fastest storage and live inside execution units, but each thread only gets a small number. Shared memory or scratchpad memory is software-managed storage shared by threads in a block; CUDA calls it shared memory, while other architectures use different names. Caches are hardware-managed and hold recently used lines automatically. SRAM is the circuit technology behind these small, fast structures; DRAM such as HBM provides capacity but at much higher latency and lower bandwidth per byte. High-performance matrix kernels tile matrices so that a tile is loaded from HBM once into shared memory or registers and then reused for many multiply-accumulate operations. FlashAttention applies the same principle to attention blocks. The trade-off is that larger tiles improve reuse but consume more registers or shared memory, which can lower occupancy or cause spills. Language compilers and kernel libraries tune these choices per shape and hardware. Measure achieved occupancy, local-memory traffic, and L2 hit rate before changing tile sizes.

**Use it when:** You write fused kernels, tune attention or GEMM tiles, or investigate stalls that are not explained by HBM bandwidth.

**Avoid it when:** A high-level library kernel already meets the roofline limit, or the team cannot validate hardware-specific kernel changes across target devices.

**See also:** [Shared-Memory and Register Tiling](#shared-memory-and-register-tiling); [HBM](#high-bandwidth-memory); [Arithmetic Intensity](#arithmetic-intensity); FlashAttention

**Sources:** NVIDIA, *CUDA C++ Programming Guide*; Hennessy & Patterson, *Computer Architecture: A Quantitative Approach* (6th ed., 2017).

<a id="memory-bandwidth"></a>
### Memory Bandwidth

**Family:** Systems › Performance fundamentals  
**Maturity:** Established  
**Covers:** memory bandwidth, HBM bandwidth, DRAM bandwidth, bytes per second, achieved bandwidth, effective bandwidth

**What it does:** Measures how many bytes a memory system can deliver per second. In a model, it limits how fast weights, activations, KV-cache data, and gradients can feed the compute units.

**Improves:** Higher bandwidth lets memory-bound workloads such as autoregressive decoding and large embedding lookups finish faster. It also supports bigger batches and more concurrent requests.

**Makes worse:** The gap between peak and achieved bandwidth grows when accesses are scattered, kernels have low occupancy, or data is moved redundantly. High bandwidth also costs power and money and does not help compute-bound operations by itself.

**Pros:**
- Directly predicts the speed ceiling for streaming workloads.
- Easy to compare with measured bytes moved to find wasted traffic.

**Cons:**
- Peak specification numbers are rarely reached by real kernels.
- Optimizing only bandwidth can shift the bottleneck to compute, latency, or communication.

**Full description:** Memory bandwidth is the product of the number of transfers per second and the bytes per transfer. A model kernel that reads weights once, reads and writes activations, and updates a KV cache has a minimum byte count; dividing that count by peak bandwidth gives a lower bound on time. The actual kernel may move more bytes because of cache misses, padding, repeated reads, or inefficient writes. That gap is why memory coalescing, tiling, fusion, and quantization matter. For example, serving a large model with a batch of one is usually memory-bound: the arithmetic per byte is low, so token rate tracks weight bandwidth. Raising batch size reuses each loaded weight across more tokens and increases arithmetic intensity. Quantizing weights to four bits reduces bytes per parameter, but dequantization and kernel layout can add overhead. Always report the measured bytes and the assumed peak for the specific device, because bandwidth differs by HBM generation, clock, and partitioning.

**Use it when:** You estimate decode speed, compare hardware, or decide whether quantization, batching, or fusion can help.

**Avoid it when:** The workload is compute-bound at the chosen batch size; then adding bandwidth alone may produce little gain.

**See also:** [Arithmetic Intensity](#arithmetic-intensity); [HBM](#high-bandwidth-memory); [Roofline Model](#roofline-model); [Model FLOPs Utilization (MFU)](#model-flops-utilization)

**Sources:** Williams, Waterman & Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures* (2009); Hennessy & Patterson, *Computer Architecture: A Quantitative Approach* (6th ed., 2017).

<a id="flops"></a>
### FLOPs

**Family:** Systems › Performance fundamentals  
**Maturity:** Established  
**Covers:** FLOPs, floating-point operations, floating-point operations per second, FLOPS, PFLOPs, operation count, model FLOPs

**What it does:** Counts floating-point arithmetic operations. A model's total FLOPs estimate training or inference work, while FLOPS with a capital S describes how many operations a device can execute per second.

**Improves:** Capacity planning and roofline analysis. Knowing the FLOPs of a forward pass, a backward pass, and an optimizer step lets engineers estimate time, cost, and hardware utilization before running at scale.

**Makes worse:** Comparability. Counts differ depending on whether attention score computation, activation functions, embedding lookups, and recomputation are included. FLOPs also ignore memory traffic, communication, and integer operations, so they can mislead when a workload is not compute-bound.

**Pros:**
- Gives a simple first estimate for compute requirements and accelerator time.
- Makes comparisons between model variants explicit when the counting convention is stated.

**Cons:**
- Easy to quote with inconsistent inclusion rules.
- Says nothing about latency when memory bandwidth or communication dominates.

**Full description:** A multiply and an add usually count as two floating-point operations, so a matrix multiply of shape `m × k` by `k × n` costs about `2mkn` FLOPs. Transformer training is often estimated as roughly six times the forward FLOPs per parameter per token, covering the forward pass and backward pass, with extra terms for attention and other operations. Those rules of thumb exclude optimizer work, recomputation, padding, and communication. Inference has separate prefill and decode costs: prefill processes many prompt tokens with large matrix operations, while decode processes one token per sequence against a growing KV cache. Hardware peak FLOPS is quoted for a specific numeric format and sparsity assumption. Dense FP16 peak, FP8 peak, and sparse peak are not interchangeable. Use FLOPs to identify the compute-bound parts of a workload, then measure tokens per second, step time, and money per token on the real system.

**Use it when:** You estimate training budgets, compare compute needs of model variants, or compute arithmetic intensity.

**Avoid it when:** You treat FLOPs as a complete cost model for decoding, small batches, or distributed jobs where memory and network traffic dominate.

**See also:** [Arithmetic Intensity](#arithmetic-intensity); [Model FLOPs Utilization (MFU)](#model-flops-utilization); [Roofline Model](#roofline-model); scaling laws

**Sources:** Kaplan et al., *Scaling Laws for Neural Language Models* (2020); Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways* (2022).

<a id="arithmetic-intensity"></a>
### Arithmetic Intensity

**Family:** Systems › Performance fundamentals  
**Maturity:** Established  
**Covers:** arithmetic intensity, operational intensity, ops per byte, FLOPs per byte, memory-bound vs compute-bound

**What it does:** Divides the arithmetic operations performed by a kernel by the bytes moved from memory. It shows whether the work is limited by memory bandwidth or by compute throughput.

**Improves:** Choosing the right optimization. Low-intensity kernels benefit from fusion, better reuse, caching, or quantization; high-intensity kernels benefit from faster arithmetic units and better instruction scheduling.

**Makes worse:** It is an aggregate measure. A single average can hide phases with very different behavior, and byte counts depend on what counts as memory traffic and which cache level is included.

**Pros:**
- Quickly explains why decode and prefill behave so differently.
- Connects kernel-level changes to a concrete roofline comparison.

**Cons:**
- Requires consistent assumptions about operations and bytes.
- Cannot capture latency stalls, wave quantization, or communication limits by itself.

**Full description:** Arithmetic intensity is `FLOPs / bytes transferred`. For a dense matrix-vector product, each weight is read once and used for one multiply-add, giving very low intensity. For a large matrix-matrix product, each loaded weight is reused across many rows of the other matrix, so intensity rises with the tile or batch dimension. That is why LLM decode at batch size one is typically memory-bound, while prefill and large-batch training are more compute-bound. The roofline model compares intensity with a machine's peak FLOPs divided by peak memory bandwidth. Points below the ridge point sit on the memory slope; points above it sit on the compute ceiling. To raise intensity, increase reuse through batching, tiling, fusion, or weight sharing. Quantization reduces bytes but may not raise intensity if dequantization adds many integer or conversion operations. Report which bytes are counted, because HBM, L2, and shared memory produce very different ratios.

**Use it when:** You diagnose whether a kernel or serving configuration is memory-bound or compute-bound.

**Avoid it when:** You use a single whole-model ratio to explain mixed workloads with separate prefill, decode, and communication phases.

**See also:** [Roofline Model](#roofline-model); [Memory Bandwidth](#memory-bandwidth); [FLOPs](#flops); [Prefill and Decode](#prefill-and-decode)

**Sources:** Williams, Waterman & Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures* (2009); Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways* (2022).

<a id="roofline-model"></a>
### Roofline Model

**Family:** Systems › Performance analysis  
**Maturity:** Established  
**Covers:** roofline model, roofline analysis, ridge point, bandwidth ceiling, compute ceiling, performance bounds

**What it does:** Bounds achievable performance using two ceilings: peak memory bandwidth and peak arithmetic throughput. A kernel is plotted at its arithmetic intensity and compared with the lower of the two limits.

**Improves:** Identifying the true bottleneck before optimizing. It shows whether a kernel should chase more FLOPs per second, fewer bytes, or better overlap between the two.

**Makes worse:** Real kernels often fall short of both ceilings because of launch overhead, occupancy, synchronization, tail effects, or communication. The basic model ignores caches, multiple memory levels, and latency, so it is a guide rather than a simulator.

**Pros:**
- Simple visual model that turns vague optimization debates into a bottleneck question.
- Applies to GEMM, attention, decoding, and elementwise kernels.

**Cons:**
- Peak numbers must match the actual precision, sparsity mode, and clock.
- Does not model network, scheduling, or host overheads in distributed serving.

**Full description:** The roofline plot has arithmetic intensity on the horizontal axis and attainable performance on the vertical axis. The memory roof is a sloped line equal to bandwidth times intensity. The compute roof is a horizontal line at peak arithmetic throughput. They meet at the ridge point. A kernel left of the ridge is memory-bound; a kernel right of it is compute-bound. For example, large GEMMs usually sit near the compute roof, while a single-token decode projection with small batch sits far left. FlashAttention improves attention by reducing HBM traffic, which moves an otherwise memory-bound kernel toward the compute roof without changing its arithmetic count. Applying the model well requires measuring bytes at the relevant memory level and using the peak for the actual instruction mix. On GPUs, also account for Tensor Core versus vector throughput and for different FP8 or FP4 rates. The roofline sets an upper bound; it does not promise that a kernel reaches it.

**Use it when:** You compare kernel designs, decide whether fusion or quantization can help, or explain measured performance to a team.

**Avoid it when:** The workload is dominated by network collectives, CPU preprocessing, or queueing delays that the two-roof model does not include.

**See also:** [Arithmetic Intensity](#arithmetic-intensity); [Memory Bandwidth](#memory-bandwidth); [Model FLOPs Utilization (MFU)](#model-flops-utilization); [Kernel Fusion](#kernel-fusion)

**Sources:** Williams, Waterman & Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures* (2009); NVIDIA, *Nsight Compute Profiling Guide*.

<a id="model-flops-utilization"></a>
### Model FLOPs Utilization (MFU)

**Family:** Systems › Performance metrics  
**Maturity:** Established  
**Covers:** Model FLOPs Utilization, MFU, hardware FLOPs utilization, HFU, achieved model throughput, utilization metric

**What it does:** Divides the model FLOPs achieved per second by the accelerator's peak FLOPs for the relevant precision. It estimates how much of the hardware's arithmetic capacity a training or serving workload uses.

**Improves:** Comparability across runs, model sizes, and cluster scales. It helps teams see whether a change in step time came from better efficiency or simply from doing fewer operations.

**Makes worse:** Interpretation when the accounting is loose. MFU can exceed plausible values if activation recomputation or attention terms are omitted, and it can look poor when the process is legitimately memory-bound. Hardware FLOPs utilization also counts operations that are not part of the model, so it can look higher than MFU.

**Pros:**
- One number that connects model work to hardware capacity.
- Useful for tracking training efficiency after kernel or parallelism changes.

**Cons:**
- Depends on a convention for counting model FLOPs.
- Low values may be expected for decode or communication-heavy stages and do not automatically mean a bug.

**Full description:** A common training estimate is `6 × parameters × tokens` FLOPs, plus attention and other terms. If a job processes a batch of tokens in a measured step time and the GPU's dense peak is known, MFU is achieved model FLOPs per second divided by that peak. The PaLM paper popularized MFU as a way to compare large-model training efficiency across hardware and parallelism strategies. Higher MFU generally means better use of arithmetic units, but the metric is only meaningful when the counting convention and peak precision are stated. Activation recomputation increases executed FLOPs without increasing model FLOPs, which lowers reported MFU unless handled explicitly. Decode workloads and MoE models have low arithmetic intensity or sparse active parameters, so their MFU is often low by design. Pair MFU with memory bandwidth utilization, communication time, and end-to-end cost per token.

**Use it when:** You benchmark training throughput or compare kernel and parallelism changes under identical model and precision assumptions.

**Avoid it when:** You use it as the sole target for autoregressive decode, MoE serving, or workloads whose bottleneck is memory or network.

**See also:** [FLOPs](#flops); [Roofline Model](#roofline-model); [Tensor Cores](#tensor-cores); [Data Parallelism](#data-parallelism)

**Sources:** Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways* (2022); Kaplan et al., *Scaling Laws for Neural Language Models* (2020).

<a id="nvlink-nvswitch-pcie"></a>
### NVLink, NVSwitch, and PCIe

**Family:** Systems › Interconnect  
**Maturity:** Hardware-dependent  
**Covers:** NVLink, NVSwitch, PCIe, PCI Express, GPU interconnect, GPU-to-GPU link, host-to-device interconnect, NVLink Switch

**What it does:** Connects accelerators to each other and to the host. NVLink provides high-bandwidth direct GPU links, NVSwitch provides a switched fabric for larger groups, and PCIe connects devices, CPUs, and peripherals.

**Improves:** Collective operations, tensor parallelism, and multi-GPU inference. Faster links reduce the time spent exchanging activations, gradients, and KV-cache data between GPUs.

**Makes worse:** Scaling and topology constraints. PCIe is slower than NVLink and traverses the host, NVLink domains have limited size, and traffic that crosses sockets or switches may need different algorithms. Interconnect cost can dominate small messages or poor partition choices.

**Pros:**
- NVLink and NVSwitch give much higher GPU-to-GPU bandwidth than PCIe.
- A switched fabric supports more complex all-to-all and all-reduce patterns.

**Cons:**
- Topology-aware placement is required to avoid slow paths.
- Multi-node scaling moves from NVLink to network fabrics such as InfiniBand or Ethernet.

**Full description:** Inside a server, GPUs can communicate through PCIe or through dedicated NVLink links. NVLink offers much higher bandwidth and lower latency than PCIe and often lets GPUs access peer memory directly. NVSwitch extends this idea into a switch fabric: several GPUs connect to switch chips, so groups can exchange data without the fixed pairwise wiring of earlier systems. That helps tensor parallelism, which needs frequent all-reduce or all-gather of partial activations at every layer, and helps expert parallelism, which needs all-to-all token exchange. PCIe remains essential for host communication, NICs, and storage. The practical rule is to keep the most frequent collective inside the fastest domain and to match parallelism strategy to topology. A tensor-parallel group split across nodes will usually be much slower than one kept within an NVLink domain. Measure communication time separately from kernel time, and remember that link bandwidth is shared across all concurrent collectives.

**Use it when:** You place workers for tensor, expert, or pipeline parallelism and need to choose GPU groups or network domains.

**Avoid it when:** You assume advertised link bandwidth equals collective throughput; protocol overhead, message size, and topology often lower the achieved value.

**See also:** [Collective Communication](#collective-communication); [Tensor Parallelism](#tensor-parallelism); [InfiniBand and RDMA](#infiniband-rdma); [Expert Parallelism](#expert-parallelism)

**Sources:** NVIDIA, *NVLink and NVSwitch Architecture Guides*; PCI-SIG, *PCI Express Base Specification*; NVIDIA, *CUDA C++ Programming Guide*.

<a id="infiniband-rdma"></a>
### InfiniBand and RDMA

**Family:** Systems › Interconnect  
**Maturity:** Established  
**Covers:** InfiniBand, RDMA, Remote Direct Memory Access, RoCE, RDMA over Converged Ethernet, IB fabric, channel adapter, network fabric

**What it does:** Moves data between machines with low CPU involvement. InfiniBand is a switched network fabric, and RDMA lets one node read or write another node's memory through the network adapter.

**Improves:** Multi-node distributed training and serving. Large all-reduce, all-gather, and all-to-all operations can overlap with computation and avoid copying data through the host CPU.

**Makes worse:** Operational complexity and cost. Fabrics need switches, adapters, subnet management, congestion control, and careful topology placement. Small messages can be latency-bound, and packet loss or congestion can stall the entire job.

**Pros:**
- High bandwidth with low latency for cluster-scale collectives.
- RDMA reduces CPU copies and allows communication to overlap with GPU kernels.

**Cons:**
- Expensive adapters and switches.
- Network tuning and fault diagnosis are specialized skills.

**Full description:** Distributed training splits a model or a batch across many servers. The accelerators must exchange gradients, sharded parameters, or expert activations over the network. InfiniBand provides a dedicated switched fabric with channel adapters on each host. RDMA allows the adapter to place data directly into remote memory, so the operating system and CPU do not copy every byte. The result is lower latency and less CPU overhead, which matters for latency-sensitive collectives and for overlapping communication with backpropagation. Ethernet alternatives such as RoCE offer RDMA over converged Ethernet but require a lossless or well-controlled network configuration. The main system parameters are per-link bandwidth, port count, oversubscription between layers of the switch tree, and job placement. A job spread across an oversubscribed fabric can become communication-bound even if each link is fast. Monitor all-reduce time, stragglers, packet retransmissions, and per-rank step time. Compare against what the model's parallel strategy requires; pipeline parallelism needs less frequent transfers than tensor parallelism.

**Use it when:** You train or serve across multiple machines and need predictable collective performance or low-latency CPU-bypassing transfers.

**Avoid it when:** A single-node NVLink domain can hold the working set, or the budget cannot support the adapters and network engineering.

**See also:** [Collective Communication](#collective-communication); [NVLink, NVSwitch, and PCIe](#nvlink-nvswitch-pcie); [Pipeline Parallelism](#pipeline-parallelism); [Data Parallelism](#data-parallelism)

**Sources:** InfiniBand Trade Association, *InfiniBand Architecture Specification*; NVIDIA, *NCCL Documentation* and *RDMA Networking Guides*.

<a id="collective-communication"></a>
### Collective Communication

**Family:** Systems › Distributed execution  
**Maturity:** Established  
**Covers:** collective communication, all-reduce, all-gather, reduce-scatter, all-to-all, broadcast, reduce, gather, scatter, barrier, NCCL, RCCL

**What it does:** Coordinates data exchange across a group of workers. All-reduce combines values and gives the result to every rank; all-gather gives every rank all pieces; reduce-scatter gives each rank one reduced slice; all-to-all exchanges a different chunk between every pair.

**Improves:** Parallel training and serving by letting workers share gradients, parameters, sequence chunks, or expert tokens. Libraries implement ring, tree, and pipelined algorithms that approach link bandwidth limits.

**Makes worse:** Scalability when messages are small or workers are imbalanced. Collective barriers wait for the slowest rank, topology mismatches add hops, and concurrent collectives contend for the same links. Every additional rank adds coordination and failure risk.

**Pros:**
- Standard building blocks for data, tensor, pipeline, sequence, and expert parallelism.
- Tuned implementations such as NCCL exploit ring and tree topologies and overlap with compute.

**Cons:**
- Latency grows with rank count for small tensors.
- A single straggler or network fault can stall the whole group.

**Full description:** A collective is a group operation over ranks. In data-parallel training, each GPU computes gradients for its local batch and an all-reduce sums them so every replica applies the same update. In tensor parallelism, an all-reduce combines partial matrix results inside or after layers, while an all-gather can gather sharded weight slices. In ZeRO and FSDP, reduce-scatter produces sharded gradient slices and all-gather rebuilds parameters. In Mixture of Experts, all-to-all sends tokens to the devices that hold their selected experts and returns the results. Collective algorithms trade latency against bandwidth: ring all-reduce is efficient for large tensors across many GPUs, while trees can be better for small messages or large rank counts. NCCL is the common NVIDIA library and RCCL serves AMD GPUs. Good systems try to overlap collectives with compute, bucket small tensors into larger transfers, and keep groups within fast topology domains. Bubbles, synchronization waits, and network congestion often show up as unexplained step-time variance.

**Use it when:** You design any multi-device training or serving strategy and must choose which state to replicate, shard, or exchange.

**Avoid it when:** You launch a collective over hundreds of ranks for a tiny tensor, or put a latency-critical collective across an oversubscribed network path.

**See also:** [NVLink, NVSwitch, and PCIe](#nvlink-nvswitch-pcie); [InfiniBand and RDMA](#infiniband-rdma); [ZeRO and FSDP](#zero-fsdp); [Expert Parallelism](#expert-parallelism)

**Sources:** Thakur, Rabenseifner & Gropp, *Optimization of Collective Communication Operations in MPICH* (2005); NVIDIA, *NCCL Documentation*; Patarasuk & Yuan, *Bandwidth Optimal All-reduce Algorithms* (2009).

<a id="power-usage-effectiveness"></a>
### Power Usage Effectiveness (PUE) and Energy Efficiency

**Family:** Systems › Data-center operations  
**Maturity:** Established  
**Covers:** Power Usage Effectiveness, PUE, data-center cooling, energy per token, energy efficiency, carbon intensity, liquid cooling, thermal design power, TDP

**What it does:** PUE divides total data-center power by the power delivered to computing equipment. Energy-efficiency metrics go further and relate power or carbon to useful work, such as energy per training run or per generated token.

**Improves:** Cost and environmental planning. PUE shows how much overhead goes to cooling, power distribution, and losses; energy per token shows how model, hardware, batch size, and utilization affect real work.

**Makes worse:** PUE alone can look good while oversized or idle equipment wastes energy, and energy per token is sensitive to utilization, location, and counting boundaries. Faster hardware may consume more power while completing work sooner, so neither metric captures every trade-off.

**Pros:**
- Makes cooling and facility overhead visible.
- Energy per unit of work connects efficiency to model and serving decisions.

**Cons:**
- PUE is a facility metric, not a model-efficiency metric.
- Carbon accounting depends on grid mix, time, and embodied emissions.

**Full description:** PUE is total facility energy divided by IT equipment energy. A PUE of 1.2 means 0.2 units of overhead for every unit used by servers. Cooling design, climate, airflow, and power distribution determine it. It says little about whether the GPUs are busy or whether the model is efficient. For AI work, pair PUE with accelerator power, utilization, and useful output. Energy per token is total energy for a serving window divided by tokens produced; training is often reported as energy per run or per parameter-token. Utilization matters because an idle or low-batch accelerator consumes substantial static power, while high batch sizes can improve energy per token even if power draw rises. Location matters because the same electricity has different carbon intensity by grid and hour. Report the boundary, hardware, precision, and workload. Use techniques such as efficient cooling, power capping, scheduling in cooler hours or regions, and avoiding overprovisioning, but check that latency targets still hold.

**Use it when:** You compare deployment locations, cooling designs, hardware generations, or batch-size policies for cost and environmental impact.

**Avoid it when:** You use PUE or a single energy-per-token number to claim a model is efficient without stating hardware, utilization, and energy accounting boundaries.

**See also:** [Model FLOPs Utilization (MFU)](#model-flops-utilization); [HBM](#high-bandwidth-memory); [Goodput and Service-Level Objectives](#goodput-slo); [Continuous Batching](#continuous-batching)

**Sources:** The Green Grid, *The Green Grid Data Center Power Efficiency Metrics: PUE and DCiE* (2008); Uptime Institute, *PUE Research*; IEA, *Energy and AI* (2025).

<a id="gemm"></a>
### GEMM

**Family:** Systems › Kernels  
**Maturity:** Established  
**Covers:** GEMM, general matrix multiplication, matrix multiply, SGEMM, HGEMM, BF16 GEMM, FP8 GEMM, dense matrix multiplication

**What it does:** Multiplies two matrices and adds a result matrix, usually computing `C = alpha × A × B + beta × C`. Linear layers, attention projections, and most of a Transformer's arithmetic reduce to GEMM calls.

**Improves:** Hardware utilization. GEMM exposes large regular tiles of reuse, so compilers and libraries can map it to Tensor Cores, shared memory, and high-bandwidth vector loads.

**Makes worse:** Small or awkward shapes. When dimensions are tiny, padded, or dominated by one narrow axis, overhead and wasted lanes reduce efficiency. GEMM also requires intermediate matrices to be stored or fused carefully, which can add memory traffic.

**Pros:**
- Highly optimized libraries exist for almost every accelerator.
- Regular data reuse lets kernels approach the hardware roofline.

**Cons:**
- Performance varies sharply with shape, layout, and precision.
- Large intermediate outputs consume memory unless operations are fused.

**Full description:** A GEMM kernel partitions output tiles across thread blocks. Each block loads tiles of `A` and `B` into shared memory or registers, multiplies them with vector or matrix instructions, and writes a tile of `C`. Tiling raises arithmetic intensity: the same loaded values are reused across many multiply-accumulate instructions. Libraries such as cuBLAS and CUTLASS choose tile sizes, register blocking, and instruction shapes for the GPU generation and data type. Transformer blocks issue GEMMs for query, key, value, and output projections, for the two feed-forward matrices, and for attention score and value products. Some operations can be fused into one GEMM, such as concatenating query, key, and value projections, but others need layout changes. GEMM is usually compute-bound at large shapes and memory-bound at small batch sizes during decode. Measure time against the roofline for the actual shape and precision. Do not compare a custom kernel with a library GEMM using different layouts or precision without normalizing those conditions.

**Use it when:** You implement dense layers, benchmark accelerators, or identify where most compute time goes in prefill and training.

**Avoid it when:** Matrices are tiny or sparse enough that launch overhead or padded work dominates; consider batched small kernels, sparse formats, or fused elementwise paths instead.

**See also:** [Batched, Grouped, and Persistent GEMM](#batched-grouped-and-persistent-gemm); [cuBLAS and cuBLASLt](#cublas-cublaslt); [Tensor Cores](#tensor-cores); [Roofline Model](#roofline-model)

**Sources:** Goto & van de Geijn, *Anatomy of High-Performance Matrix Multiplication* (2008); NVIDIA, *cuBLAS Documentation*.

<a id="batched-grouped-and-persistent-gemm"></a>
### Batched, Grouped, and Persistent GEMM

**Family:** Systems › Kernels  
**Maturity:** Established  
**Covers:** batched GEMM, grouped GEMM, persistent GEMM, stream-K, grouped matrix multiplication, multi-stream GEMM

**What it does:** Runs many matrix multiplications in one kernel launch. Batched GEMM applies the same shapes to many independent matrices; grouped GEMM handles matrices with different sizes or expert groups; persistent GEMM keeps work resident across tiles to reduce launch and scheduling overhead.

**Improves:** MoE layers, multi-head attention, batched inference, and small-matrix workloads. Grouping avoids launching thousands of tiny kernels, while persistent scheduling can reduce tail effects and improve load balance for irregular shapes.

**Makes worse:** Kernel complexity and memory layout constraints. Grouped GEMM must balance variable group sizes and may pad; persistent kernels occupy SMs for a long time and need careful work distribution so they do not block other streams. Debugging and portability are harder than a single library GEMM.

**Pros:**
- Reduces launch overhead and improves hardware use when many small matmuls exist.
- Handles variable-size expert groups without padding every group to one maximum size.

**Cons:**
- Requires specialized kernels and careful tuning for each hardware generation.
- Load imbalance across groups can leave part of the machine idle.

**Full description:** In standard batched GEMM, a single kernel loops over a batch dimension where every matrix has the same shape. That fits multi-head projections and attention batches. Mixture-of-Experts layers are harder: each expert receives a different number of tokens, so the matrices have different `m` dimensions. Grouped GEMM solves this by passing an array of group sizes and offsets to one kernel, which schedules tiles across all groups and writes results back to the right locations. Persistent GEMM takes a different approach: it launches a number of blocks matched to the GPU and lets each block pull multiple output tiles from a work queue, rather than launching one block per tile. This can improve utilization for small or irregular matrices and reduce wave quantization, where the last partial wave of blocks leaves SMs idle. Both techniques add implementation complexity and need checks for group imbalance, memory ordering, and occupancy. Compare end-to-end time against separate cuBLAS calls, not just kernel time.

**Use it when:** You serve MoE models, batch many independent projections, or profile a workload where tiny GEMM launches and tail waves waste time.

**Avoid it when:** A single large GEMM already fills the device, or your framework and hardware lack stable grouped or persistent kernel support.

**See also:** [GEMM](#gemm); [Expert Parallelism](#expert-parallelism); [Launch Overhead](#launch-overhead); [Kernel Autotuning](#kernel-autotuning)

**Sources:** NVIDIA, *cuBLAS and CUTLASS Documentation*; Gale et al., *MegaBlocks: Efficient Sparse Training with Mixture-of-Experts* (2022); Osama et al., *Stream-K: Work-Centric Parallel Decomposition for Dense Matrix-Matrix Multiplication* (2023).

<a id="cublas-cublaslt"></a>
### cuBLAS and cuBLASLt

**Family:** Systems › Libraries  
**Maturity:** Established  
**Covers:** cuBLAS, cuBLASLt, NVIDIA Basic Linear Algebra Subprograms, GEMM library, fused epilogue, algorithm selection, heuristics

**What it does:** Provides tuned GPU linear-algebra routines. cuBLAS offers the standard BLAS interface, while cuBLASLt exposes a more flexible lightweight interface for GEMM with epilogue fusion, layout control, and algorithm selection.

**Improves:** Fast matrix multiplication without hand-writing kernels. cuBLASLt can fuse bias, activation, or scaling into a GEMM epilogue and choose a kernel suited to the exact shape and hardware.

**Makes worse:** Portability and tuning cost. Kernels are tied to NVIDIA GPUs and CUDA versions, and algorithm heuristics can choose different kernels as shapes, batch sizes, or workspace limits change. The many layout and epilogue combinations are easy to misuse.

**Pros:**
- Mature, heavily tuned implementations for many precision modes.
- cuBLASLt supports fused epilogues and workspace controls useful for serving.

**Cons:**
- NVIDIA-only and sensitive to library and driver versions.
- Default heuristics may be suboptimal for unusual shapes or stream priorities.

**Full description:** cuBLAS implements matrix operations including GEMM, triangular solves, and batched variants. It is the default backend for many deep-learning frameworks. cuBLASLt is aimed at deep-learning GEMMs: it lets callers describe matrices, compute type, scaling, and an epilogue such as bias addition or GELU, then either request a heuristic or query multiple algorithms. Fusing the epilogue reduces one pass over the output matrix and saves kernel launches. Before benchmarking, pin the CUDA and library versions, layout, data types, workspace size, and algorithm choice. Some algorithms use extra workspace or are nondeterministic. If a shape is performance-critical, log the selected algorithm and test whether an alternative is faster over the actual batch distribution. Do not assume that a speedup measured on one GPU generation carries over to another; kernel heuristics and hardware ratios change. For non-NVIDIA hardware, comparable libraries exist under different names, so the code should isolate backend selection.

**Use it when:** You need reliable GEMM backends on NVIDIA hardware or want fused bias and activation epilogues in a mature library.

**Avoid it when:** You need a framework that must run unchanged across several accelerator vendors, or you already use a compiler that generates equally good fused kernels.

**See also:** [GEMM](#gemm); [Kernel Fusion](#kernel-fusion); [CUTLASS and CuTeDSL](#cutlass-and-cute-dsl); [Kernel Autotuning](#kernel-autotuning)

**Sources:** NVIDIA, *cuBLAS Library User's Guide*; NVIDIA, *cuBLASLt Documentation*.

<a id="cutlass-and-cute-dsl"></a>
### CUTLASS and CuTeDSL

**Family:** Systems › Kernel authoring  
**Maturity:** Specialized  
**Covers:** CUTLASS, CuTe, CuTeDSL, CUDA Templates for Linear Algebra Subroutines, tensor layout algebra, collective builder, custom GEMM templates

**What it does:** Provides reusable C++ templates and layout abstractions for building high-performance matrix and attention kernels on NVIDIA GPUs. CuTe describes tiled tensor layouts and copy atoms; CuTeDSL exposes related layout and kernel building blocks in a Python-focused DSL.

**Improves:** Custom kernel development. Engineers can compose warp-level matrix instructions, shared-memory layouts, pipelining, and epilogues without starting from raw CUDA assembly or rewriting the same tiling logic for each shape.

**Makes worse:** Complexity and version coupling. Template error messages are difficult, the layout algebra has a steep learning curve, and kernels must be retuned for new architectures. Mis-specified layouts produce wrong results or silent performance cliffs.

**Pros:**
- Makes expert-level GEMM and attention optimizations reusable.
- Supports fused epilogues, warp specialization, and architecture-specific instruction paths.

**Cons:**
- High development and debugging cost.
- Generated kernels need revalidation across GPU generations and software versions.

**Full description:** CUTLASS is NVIDIA's open template library for GEMM, convolution, and related kernels. Its CuTe layer models layouts and tensors algebraically, so a kernel describes how threads, values, and memory tiles map to one another. A typical high-performance GEMM composes a global-memory copy atom, a shared-memory layout, a register tiling, and a warp-level matrix multiply instruction. CuTeDSL brings this style of tile and layout construction to a Python-embedded domain-specific language, lowering the barrier for expressing kernel families while still targeting native code. CUTLASS is useful when a library GEMM does not fit the shape, epilogue, or scheduling need, or when a team needs to understand and modify a kernel family. It is not a general replacement for cuBLAS. Most users should consume CUTLASS-built kernels through libraries or compilers. Teams that own custom kernels need a benchmark harness, correctness tests across shapes and dtypes, and a maintenance plan for each hardware generation.

**Use it when:** You need a custom GEMM or attention kernel with explicit control over tiling, epilogue fusion, or architecture-specific features, and have kernel engineers to maintain it.

**Avoid it when:** A mature library or compiler backend already meets the performance target; the maintenance cost of custom templates is rarely justified for standard layers.

**See also:** [cuBLAS and cuBLASLt](#cublas-cublaslt); [Kernel Fusion](#kernel-fusion); [Warp Specialization](#warp-specialization); [Triton](#triton)

**Sources:** NVIDIA, *CUTLASS Documentation*; NVIDIA, *CuTe Layout Algebra Documentation*.

<a id="triton"></a>
### Triton

**Family:** Systems › Kernel authoring  
**Maturity:** Established  
**Covers:** Triton, OpenAI Triton, Triton kernel language, block-based GPU programming, Gluon, Triton compiler

**What it does:** A Python-based language and compiler for writing GPU kernels in blocks. The programmer describes tiled loads, arithmetic, and stores, while the compiler maps the program to threads, warps, shared memory, and target-specific instructions.

**Improves:** Access to custom kernels for researchers and ML engineers. Common attention, normalization, dequantization, and fused elementwise kernels can be written in far fewer lines than hand-tuned CUDA and still reach high throughput.

**Makes worse:** Peak control. Triton hides thread-level and warp-level details, so some specialized schedules cannot be expressed as efficiently as in CUDA or CUTLASS. Performance varies across compiler versions and GPU architectures, and the compiler can use substantial shared memory or registers.

**Pros:**
- Much lower development cost than raw CUDA for tiled kernels.
- Supports autotuning over block sizes, warps per program, and pipeline stages.

**Cons:**
- Compiler behavior and generated code can change between versions.
- Limited access to some low-level hardware features compared with vendor template libraries.

**Full description:** A Triton program operates on blocks of values. For example, a matrix-multiply kernel loads tiles of `A` and `B`, computes an accumulator block, and stores a block of `C`; the compiler assigns the block's elements across warps and inserts memory and synchronization operations. Autotuning configurations change tile sizes and pipeline depth for a given shape and hardware. Triton became popular for writing fused operations that fall between library GEMM and simple elementwise kernels: RMSNorm, rotary embeddings, attention variants, quantized dequantization, and sampling. FlashAttention-style kernels and many inference engines include Triton implementations. The model is not a direct replacement for CUDA when a team needs exact control over warp specialization, asynchronous barriers, or unusual memory layouts, although newer lower-level extensions provide more control. Treat Triton kernels like any other performance-critical code: test numerical equivalence across shapes, benchmark with realistic batches, pin compiler versions, and keep a fallback path.

**Use it when:** You need a custom fused kernel quickly, want to prototype an architecture operation, or are tuning inference kernels across a limited set of GPU types.

**Avoid it when:** The operation already has a tuned library kernel, or you need deterministic, architecture-specific schedules that the Triton compiler cannot express well.

**See also:** [Custom CUDA Kernel](#custom-cuda-kernel); [Kernel Fusion](#kernel-fusion); [Kernel Autotuning](#kernel-autotuning); [torch.compile and TorchInductor](#torch-compile-torchinductor)

**Sources:** Tillet, Kung & Cox, *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations* (2019); Triton project documentation.

<a id="custom-cuda-kernel"></a>
### Custom CUDA Kernel

**Family:** Systems › Kernel authoring  
**Maturity:** Established  
**Covers:** custom CUDA kernel, handwritten GPU kernel, CUDA C++, device kernel, PTX, SASS, inline PTX, cooperative groups

**What it does:** A GPU function written directly against CUDA and the hardware execution model. The author controls block and grid dimensions, memory spaces, synchronization, and sometimes low-level instructions.

**Improves:** Maximum control over performance. A custom kernel can fuse operations, use warp-level intrinsics, manage shared memory precisely, and exploit hardware features that high-level compilers do not expose.

**Makes worse:** Maintainability and portability. CUDA code is tied to NVIDIA hardware and requires expertise in memory coalescing, occupancy, race-free synchronization, and architecture-specific tuning. Bugs can be intermittent and data-dependent.

**Pros:**
- Can reach the best performance for a fixed shape and hardware target.
- Enables features and schedules that generic compilers cannot express.

**Cons:**
- Expensive to write, debug, test, and maintain.
- Must be retuned or rewritten for new GPU architectures and other vendors.

**Full description:** A CUDA kernel is launched as a grid of blocks, each with threads that execute the same function. The programmer decides how threads map to output elements, how data is tiled into shared memory, when to synchronize, and how to handle boundary conditions. Good kernels coalesce global-memory loads, minimize bank conflicts, keep register usage within limits, and avoid divergent warps. Low-level tools include PTX assembly, SASS inspection, warp shuffle intrinsics, cooperative groups, and asynchronous copy instructions. Custom kernels are justified when a high-level compiler cannot fuse a critical pattern, when a library has no matching epilogue or layout, or when the last few percent of performance has high value at scale. They are not a good first optimization. Profile first, reproduce the bottleneck in a small benchmark, compare with specialized libraries, and keep a reference implementation for correctness. Multi-vendor teams often prefer portable compiler paths unless a hardware-specific gain is large enough to justify separate kernel stacks.

**Use it when:** A profiling result shows a specific bottleneck that existing libraries and compilers cannot fix, and the team can own architecture-specific code.

**Avoid it when:** The performance gap is small or unproven, the workload must support several hardware vendors, or there is no regression suite for numerical correctness.

**See also:** [Triton](#triton); [CUTLASS and CuTeDSL](#cutlass-and-cute-dsl); [Memory Coalescing](#memory-coalescing); [Occupancy](#occupancy)

**Sources:** NVIDIA, *CUDA C++ Programming Guide*; NVIDIA, *CUDA C++ Best Practices Guide*.

<a id="kernel-fusion"></a>
### Kernel Fusion

**Family:** Systems › Kernel optimization  
**Maturity:** Established  
**Covers:** kernel fusion, operator fusion, fused kernel, fused RMSNorm, fused QKV projection, fused SwiGLU, fused MLP, fused sampling, epilogue fusion

**What it does:** Combines several operations into one kernel launch so intermediate values stay in registers or shared memory instead of being written to and reread from off-chip memory.

**Improves:** Memory traffic and launch overhead. Fusing normalization with a residual add, or activation with a matrix multiply epilogue, removes intermediate tensors and can make memory-bound chains substantially faster.

**Makes worse:** Register pressure, shared-memory use, and code complexity. A larger fused kernel may spill registers or reduce occupancy. Some fusions create shape restrictions, and fused kernels are harder to debug and reuse across model variants.

**Pros:**
- Cuts memory reads and writes between elementwise operations.
- Removes kernel launch gaps and can expose more instruction-level parallelism.

**Cons:**
- Too much fusion can reduce occupancy and hurt overall throughput.
- Specialized fused kernels multiply the maintenance and testing surface.

**Full description:** Unfused execution writes each intermediate tensor to memory. For a chain such as residual add, RMSNorm, and a linear layer, that can mean several passes over large activation tensors. Fusion keeps intermediate tiles on chip and executes the chain in one kernel. Common examples include fused RMSNorm, a fused query-key-value projection, SwiGLU or GeGLU activation fused into a feed-forward block, an MLP block with bias and activation epilogues, and fused sampling that combines logits filtering with token selection. FlashAttention is a larger example: it tiles attention and keeps intermediate score blocks on chip. Fusion is not always beneficial. Combining too many operations can exceed register or shared-memory budgets, lower occupancy, or serialize work that separate kernels could overlap. It can also make dynamic shapes and fallback paths harder. Measure achieved occupancy, memory traffic, and end-to-end latency before and after. Prefer compiler-generated fusion for routine chains and hand-written fusion for proven hot spots.

**Use it when:** Profiling shows memory-bound elementwise chains, repeated launches, or intermediate tensors dominating time or bandwidth.

**Avoid it when:** The kernel is already compute-bound, the fused version spills registers, or the fusion only applies to a narrow shape and would fragment the codebase.

**See also:** [GEMM](#gemm); [Launch Overhead](#launch-overhead); [torch.compile and TorchInductor](#torch-compile-torchinductor); FlashAttention

**Sources:** NVIDIA, *CUDA C++ Programming Guide*; Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022).

<a id="memory-coalescing"></a>
### Memory Coalescing

**Family:** Systems › Kernel optimization  
**Maturity:** Established  
**Covers:** memory coalescing, coalesced access, vectorized memory access, aligned access, cache-line utilization, sector utilization

**What it does:** Arranges memory requests so that threads in a warp access contiguous, aligned addresses that hardware can combine into a few large transactions instead of many separate ones.

**Improves:** Effective memory bandwidth. Coalesced loads and stores use each fetched cache line efficiently, reducing wasted bytes and shortening memory-bound kernels.

**Makes worse:** Flexibility in data layout. Coalescing may require transposing tensors, padding dimensions, or changing which thread owns which element. Irregular indexing such as gather operations or sparse formats may not coalesce well at all.

**Pros:**
- Often one of the largest performance wins in a memory-bound kernel.
- Requires no extra hardware and can be checked with profiling tools.

**Cons:**
- Layout changes propagate through surrounding code and can conflict with compute tiling.
- Unstructured data access cannot always be made fully coalesced.

**Full description:** Memory hardware fetches data in fixed-size cache lines or sectors. If lane 0 reads address `A`, lane 1 reads `A+4`, and so on, the warp's request maps to a compact set of transactions. If lanes read scattered addresses, each may trigger a separate transaction, multiplying the bytes moved and the time spent. A matrix stored row-major but accessed column-wise is a classic bad case; changing the layout or loading a tile into shared memory with coalesced reads and transposing on chip can fix it. Alignment matters too: a vector load that crosses a cache-line boundary may need two transactions. Compilers and libraries try to choose layouts automatically, but custom kernels and tensor reshapes often break the pattern. Use profilers to inspect memory sectors per request, L2 hit rate, and uncoalesced loads. Coalescing interacts with tiling: a layout good for one matrix operand may be poor for another, so high-performance GEMM kernels carefully choose swizzled shared-memory layouts.

**Use it when:** A kernel is bandwidth-bound and profiling shows too many memory transactions for the useful bytes loaded.

**Avoid it when:** The kernel is compute-bound or the data is inherently scattered; changing layouts may add more conversion cost than it saves.

**See also:** [Memory Bandwidth](#memory-bandwidth); [Shared-Memory and Register Tiling](#shared-memory-and-register-tiling); [HBM](#high-bandwidth-memory); [Arithmetic Intensity](#arithmetic-intensity)

**Sources:** NVIDIA, *CUDA C++ Programming Guide*; NVIDIA, *Nsight Compute Profiling Guide*.

<a id="shared-memory-and-register-tiling"></a>
### Shared-Memory and Register Tiling

**Family:** Systems › Kernel optimization  
**Maturity:** Established  
**Covers:** shared-memory tiling, register tiling, thread coarsening, tile blocking, bank conflicts, register blocking, thread-block tiling

**What it does:** Loads a small block of data into shared memory or registers and reuses it across many arithmetic operations. Tiling raises data reuse per byte fetched from off-chip memory.

**Improves:** Arithmetic intensity and effective speed. A matrix-multiply tile can use each loaded element dozens of times, while an attention tile can keep score and value blocks on chip.

**Makes worse:** Occupancy and programmer effort. Larger tiles consume more registers and shared memory, reducing the number of resident warps. Poor tile layouts cause bank conflicts or register spills, which can make the kernel slower than a simple implementation.

**Pros:**
- Directly attacks the memory bottleneck in GEMM and attention kernels.
- Gives explicit control over data reuse in custom kernels.

**Cons:**
- Requires search over tile sizes, often per shape and per GPU.
- Shared-memory bank conflicts and register spills are easy to introduce.

**Full description:** Tiling divides a computation into blocks small enough to fit on chip. In a GEMM, each thread block loads a tile of `A` and a tile of `B` into shared memory, then each thread computes a small tile of `C` in registers. The loaded data is reused for many multiply-accumulate instructions, so HBM traffic falls far below the naive implementation. Register tiling, also called thread coarsening, makes each thread compute several output elements so it can reuse its own registers. The hardware gives only a fixed register budget and a fixed amount of shared memory per SM, so aggressive tiling lowers occupancy: fewer warps are available to hide latency. Bank conflicts occur when threads in a warp access different words in the same shared-memory bank, serializing the accesses. High-performance kernels use padding, swizzling, and asynchronous copies to avoid this. FlashAttention applies tiling to attention without materializing the full score matrix. Use profilers and autotuning rather than choosing one tile size for every shape.

**Use it when:** You tune GEMM, attention, convolution, or reduction kernels, or want to understand why a kernel with high arithmetic count is still memory-bound.

**Avoid it when:** A tuned library already achieves near-roofline performance, or when the chosen tile size would cut occupancy so far that latency hiding collapses.

**See also:** [SRAM and On-Chip Memory](#sram-and-on-chip-memory); [Memory Coalescing](#memory-coalescing); [Occupancy](#occupancy); [Kernel Autotuning](#kernel-autotuning)

**Sources:** Goto & van de Geijn, *Anatomy of High-Performance Matrix Multiplication* (2008); NVIDIA, *CUDA C++ Programming Guide*; Dao et al., *FlashAttention* (2022).

<a id="warp-specialization"></a>
### Warp Specialization

**Family:** Systems › Kernel optimization  
**Maturity:** Hardware-dependent  
**Covers:** warp specialization, producer-consumer warps, specialized warps, warp specialization in attention, async pipeline warps

**What it does:** Assigns different roles to different warps inside one kernel. For example, producer warps load data and consumer warps compute, while another group stores results.

**Improves:** Overlap between memory movement and arithmetic. Specialized warps can keep Tensor Cores busy while other warps fetch tiles or perform epilogue work, reducing idle time and register pressure per role.

**Makes worse:** Complexity and portability. The kernel must use fine-grained barriers and carefully sized buffers so producers and consumers stay synchronized without deadlock. Benefits depend on hardware support for asynchronous barriers and memory operations.

**Pros:**
- Lets one kernel overlap loads, compute, and stores across different warps.
- Reduces register pressure because each warp only needs state for its role.

**Cons:**
- Hard to design, verify, and debug correctly.
- Performance is strongly tied to the GPU architecture and kernel shape.

**Full description:** In a simple kernel, every warp runs the same sequence: load, compute, store. With warp specialization, the block is divided into roles. A load warp issues asynchronous copies into a shared-memory buffer; a math warp waits on a barrier, consumes the buffer with matrix instructions, and signals that the buffer is free; a store warp writes outputs and handles the epilogue. This producer-consumer pipeline hides memory latency and keeps math units busy. It resembles a small hardware pipeline inside a thread block. Hopper-era attention and GEMM kernels use warp specialization with asynchronous copy and barrier instructions, and FlashAttention-3 is a well-known example. The cost is significant complexity: barriers must be initialized, phases must match, and buffer depths must cover latency without exceeding shared-memory limits. Warp specialization is usually implemented in custom CUTLASS, CUDA, or low-level Triton code. Check for races with sanitizers and stress tests, and benchmark against simpler pipelined kernels before adopting it.

**Use it when:** You need maximum overlap on a demanding matmul or attention kernel and can target a specific architecture with asynchronous hardware support.

**Avoid it when:** A simpler tiled kernel meets the target, or the team cannot test synchronization and portability across multiple GPU generations.

**See also:** [Asynchronous Execution and Prefetching](#asynchronous-execution); [Shared-Memory and Register Tiling](#shared-memory-and-register-tiling); [CUTLASS and CuTeDSL](#cutlass-and-cute-dsl); [Occupancy](#occupancy)

**Sources:** NVIDIA, *Hopper Architecture Whitepaper* (2022); Shah et al., *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision* (2024).

<a id="asynchronous-execution"></a>
### Asynchronous Execution and Prefetching

**Family:** Systems › Kernel optimization  
**Maturity:** Established  
**Covers:** asynchronous copy, CUDA streams, double buffering, prefetching, prefetch queue, async memcpy, pipeline stages, software pipelining

**What it does:** Starts a memory transfer or operation and lets other work continue before it finishes. CUDA streams order operations in separate queues; asynchronous copies move data while compute runs; double buffering and prefetching load the next tile or batch in advance.

**Improves:** Overlap between data movement and computation. A kernel can compute on tile `i` while loading tile `i+1`, and an input pipeline can prepare the next batch while the GPU trains on the current one.

**Makes worse:** Synchronization and memory use. More buffers or streams consume memory, bugs become timing-dependent, and excessive concurrent streams can thrash caches or compete for bandwidth. Prefetching too far ahead can delay the data actually needed now.

**Pros:**
- Hides part or most of memory latency when there is independent work to overlap.
- Streams allow host-device transfers and kernels to run concurrently.

**Cons:**
- Incorrect stream or barrier use creates races and nondeterministic bugs.
- Extra buffers and prefetch depth increase memory pressure.

**Full description:** By default, operations on one stream execute in order, but operations in different streams can overlap if dependencies allow. A host-to-device copy can run on a copy stream while a kernel computes on another, provided the buffers do not conflict. Inside a kernel, asynchronous copy instructions let a thread block start loading a tile into shared memory and continue computing; a barrier waits only when the data is needed. Double buffering uses two shared-memory or host buffers so the producer fills one while the consumer reads the other. Software pipelining generalizes this to multiple stages. Prefetching applies the same idea to data loaders: stage future batches in a pinned host buffer or memory pool before the GPU requests them. These techniques improve throughput only when memory transfers and compute are genuinely independent. If the kernel is already compute-bound, extra prefetching adds pressure without gain. Use CUDA events, stream capture, and profiler timelines to verify overlap, and check that synchronization does not serialize the pipeline.

**Use it when:** Profiling shows the compute units idle while waiting for memory or data loading, and independent work can be overlapped safely.

**Avoid it when:** Memory is already saturated, buffers cannot be duplicated, or the pipeline's dependencies force every stage to run in order.

**See also:** [Warp Specialization](#warp-specialization); [CUDA Graphs](#cuda-graphs); [GPU Memory Pool and Pinned Host Memory](#gpu-memory-pool-and-pinned-host-memory); [Occupancy](#occupancy)

**Sources:** NVIDIA, *CUDA C++ Programming Guide* (asynchronous execution, streams, and memory copies); PyTorch, *CUDA Semantics and Data Loading Documentation*.

<a id="occupancy"></a>
### Occupancy

**Family:** Systems › Kernel optimization  
**Maturity:** Established  
**Covers:** occupancy, achieved occupancy, theoretical occupancy, active warps, resident warps, register pressure, shared-memory limit, warp occupancy

**What it does:** Measures how many warps or thread blocks are active on a streaming multiprocessor at once, relative to the hardware maximum. It is limited by registers, shared memory, block size, and other resources.

**Improves:** Latency hiding. More resident warps give the scheduler more independent work to run while some warps wait on memory or dependencies.

**Makes worse:** Chasing high occupancy can force small tiles, lower register reuse, or extra memory traffic. Max occupancy is not always fastest; some compute-heavy kernels run better with fewer, larger-tile warps.

**Pros:**
- Simple diagnostic for whether a kernel has enough parallelism to hide latency.
- Exposes resource bottlenecks such as register spills or oversized blocks.

**Cons:**
- Not a performance target by itself.
- High theoretical occupancy may not translate into high achieved occupancy or speed.

**Full description:** Each SM has a fixed number of warp slots, registers, and bytes of shared memory. If a kernel uses many registers per thread, fewer warps fit. If a block requests a lot of shared memory, fewer blocks fit. Occupancy is the ratio of active warps to the maximum supported warps. Theoretical occupancy comes from resource usage; achieved occupancy is measured while the kernel runs and may be lower because of tail effects, synchronization, or uneven block durations. Occupancy matters most for latency-bound kernels that need many warps to hide long-latency memory accesses. A GEMM kernel that keeps Tensor Cores busy may deliberately use high register tiling and run at modest occupancy while still reaching high throughput. The key is to check whether low occupancy is causing stalls. Use profilers to inspect register usage, spills, block limits, and warp stall reasons. If low occupancy hurts, reduce register pressure, adjust block size, or restructure tiles; do not blindly maximize occupancy.

**Use it when:** A kernel shows long stalls or poor SM utilization and you need to know whether too few warps are resident to hide latency.

**Avoid it when:** Profiling shows high memory or compute throughput with acceptable stalls; forcing higher occupancy may lower tile reuse and slow the kernel.

**See also:** [GPU Execution Model](#gpu-execution-model); [Shared-Memory and Register Tiling](#shared-memory-and-register-tiling); [SRAM and On-Chip Memory](#sram-and-on-chip-memory); [Warp Specialization](#warp-specialization)

**Sources:** NVIDIA, *CUDA C++ Programming Guide* (occupancy and performance guidelines); NVIDIA, *Nsight Compute Profiling Guide*.

<a id="launch-overhead"></a>
### Launch Overhead

**Family:** Systems › Kernel optimization  
**Maturity:** Established  
**Covers:** launch overhead, kernel launch latency, dispatch overhead, CPU launch cost, CUDA launch, graph launch, submission overhead

**What it does:** The CPU and driver work needed to submit a kernel to an accelerator. Each launch has fixed cost, and many tiny kernels can spend more time being dispatched than executing.

**Improves:** Recognizing when batching, fusion, or graphs will help. When many short kernels run in sequence, less time is spent on driver submission and more on actual arithmetic.

**Makes worse:** Model architectures with many small, sequential operations. Elementwise chains, dynamic control flow, and small batch sizes can be launch-bound, leaving the GPU mostly idle between kernels.

**Pros:**
- A straightforward bottleneck to detect with host and device timelines.
- Can be reduced through fusion, batching, or CUDA Graphs without changing model math.

**Cons:**
- Fusion and graphs add complexity and reduce flexibility.
- Launch overhead is hardware, driver, and runtime dependent and may vary across systems.

**Full description:** When Python or C++ calls a kernel, the runtime validates arguments, places a command in a queue, and the GPU scheduler eventually dispatches it. That cost can be several microseconds per launch, and a model may contain hundreds of kernels per forward pass. At a batch size large enough to saturate the GPU, launch overhead is small relative to each kernel's run time. For small models, short sequences, or decoding with tiny batches, each kernel may run for only a few microseconds, so dispatch dominates. Fusion reduces the number of kernels; batching many independent operations raises their work per launch; CUDA Graphs capture an entire sequence once and replay it with one submission. Persistent kernels go further by keeping a kernel resident and feeding it work. Measure with a timeline that shows CPU submission and GPU execution separately. Reducing Python overhead, using a lower-level runtime, and enabling graph capture can all help. Do not assume a GPU is compute-bound when most of the gap is host-side dispatch.

**Use it when:** Timelines show gaps between short kernels or the CPU cannot enqueue work as fast as the GPU finishes it.

**Avoid it when:** Kernels are long and the accelerator is saturated, or dynamic inputs prevent graph capture and fusion without adding excessive complexity.

**See also:** [CUDA Graphs](#cuda-graphs); [Kernel Fusion](#kernel-fusion); [Asynchronous Execution and Prefetching](#asynchronous-execution); [Inference Engine and Runtime](#inference-engine-runtime)

**Sources:** NVIDIA, *CUDA C++ Programming Guide*; NVIDIA, *CUDA Graphs Documentation*; PyTorch, *torch.compile Documentation*.

<a id="cuda-graphs"></a>
### CUDA Graphs

**Family:** Systems › Execution runtime  
**Maturity:** Established  
**Covers:** CUDA Graphs, graph capture, graph capture and replay, graph replay, graph execution, stream capture, conditional graph nodes, graph update

**What it does:** Records a sequence of GPU operations and their dependencies once, then replays the whole graph with a single launch. The runtime submits the recorded work with much less CPU overhead per kernel.

**Improves:** Latency for workloads with many small kernels and stable shapes, such as decoding steps, small-batch inference, and repeated training micro-steps. It also reduces launch jitter.

**Makes worse:** Flexibility. Captured graphs assume stable shapes, addresses, and control flow. Dynamic sequence lengths, changing batch sizes, data-dependent branches, or memory allocations may force recapture, graph updates, or separate graphs for different shapes, which can cost memory and engineering time.

**Pros:**
- Large reduction in launch overhead for repeated kernel sequences.
- Can expose cross-kernel scheduling opportunities to the driver.

**Cons:**
- Captured buffers are pinned to fixed addresses, complicating memory management.
- Dynamic control flow and shapes require careful handling or multiple graph variants.

**Full description:** To capture a graph, a program begins capture on a CUDA stream, launches or enqueues kernels and copies, and ends capture. The result is a graph of nodes and dependencies that can be instantiated and launched repeatedly. On replay, the CPU submits one graph launch instead of dozens or hundreds of individual kernel launches. That saves host time and can reduce gaps on the GPU, especially for small models or batches. Graph capture works best when tensor addresses and shapes are static. Inference engines therefore keep preallocated buffers and select a graph per batch bucket or sequence-length bucket. Changing tensor addresses after capture may require updating graph node parameters or using stable storage. Data-dependent control flow that requires host decisions cannot be captured as one static graph unless conditional nodes are supported. Memory occupied by graph state and captured buffers must be counted. Test graph replay against eager execution for numerical equality, and ensure stream ordering and events are correct around graph launches.

**Use it when:** A model's kernel sequence repeats with stable shapes and launches are a measurable share of latency.

**Avoid it when:** Every request has a different shape or control-flow path, or when the memory cost of keeping a separate graph per shape is too high.

**See also:** [Launch Overhead](#launch-overhead); [Static and Dynamic Shape Specialization](#static-and-dynamic-shape-specialization); [Inference Engine and Runtime](#inference-engine-runtime); [Asynchronous Execution and Prefetching](#asynchronous-execution)

**Sources:** NVIDIA, *CUDA Graphs Documentation*; NVIDIA, *CUDA C++ Programming Guide*.

<a id="torch-compile-torchinductor"></a>
### torch.compile and TorchInductor

**Family:** Systems › Compilers  
**Maturity:** Established  
**Covers:** torch.compile, TorchInductor, TorchDynamo, PyTorch compiler stack, graph capture, compiler backend, FX graph, AOTAutograd

**What it does:** Captures PyTorch model code into an intermediate graph, applies optimizations such as fusion and layout changes, and generates or calls optimized kernels. TorchDynamo handles graph capture from Python, AOTAutograd handles autograd graphs, and TorchInductor is the default compiler backend.

**Improves:** Performance without hand-writing kernels. It can fuse elementwise chains, reduce Python overhead, choose better memory layouts, and generate Triton or C++/OpenMP kernels for many model operations.

**Makes worse:** Compile time and graph breaks. Python control flow, unsupported operations, dynamic shapes, or third-party code can cause graph breaks that split optimization and add guard overhead. Generated kernels may need recompilation for new shapes, and debugging spans both Python and generated code.

**Pros:**
- Makes fusion and kernel generation accessible with a one-line API.
- Can reuse the same model code across eager and compiled execution.

**Cons:**
- First-call compilation latency and ongoing recompilation for dynamic shapes can hurt serving.
- Not every operation or backend supports efficient lowering, so graph breaks remain common.

**Full description:** `torch.compile` wraps a callable and asks TorchDynamo to trace Python bytecode into a graph of PyTorch operations. Guards record the assumptions used during tracing, such as shapes, dtypes, and Python values. The captured graph passes to a backend, usually TorchInductor, which lowers it to a loop-level intermediate representation and then emits Triton or C++ kernels. AOTAutograd traces forward and backward together so compiler optimizations can cross the autograd boundary. The gains come from kernel fusion, reduced interpreter overhead, and memory planning. The costs include compile latency, memory used by generated code, guard evaluation, and difficulty when unsupported Python code forces graph breaks. Dynamic shapes can trigger recompiles or fall back to slower kernels; `torch._dynamo` and compilation logs help diagnose these cases. In serving, warm up important shapes before accepting traffic and monitor compile events. Compare compiled latency with eager execution across the full batch and sequence-length distribution, not just a single favorable shape.

**Use it when:** You want fusion and compiler speedups for PyTorch models with a contained set of shapes and can handle warmup and fallback behavior.

**Avoid it when:** The model has heavy dynamic Python control flow, many changing shapes, or a narrow latency budget that cannot absorb compilation and guard overhead.

**See also:** [Triton](#triton); [Kernel Fusion](#kernel-fusion); [JIT and AOT Compilation](#jit-aot-compilation); [Static and Dynamic Shape Specialization](#static-and-dynamic-shape-specialization)

**Sources:** Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation* (2024); PyTorch, *torch.compile and TorchInductor Documentation*.

<a id="jit-aot-compilation"></a>
### JIT and AOT Compilation

**Family:** Systems › Compilers  
**Maturity:** Established  
**Covers:** JIT compilation, AOT compilation, just-in-time compiler, ahead-of-time compiler, runtime specialization, online compilation, offline compilation

**What it does:** JIT compilation generates specialized code when the program runs, using observed shapes, types, or values. AOT compilation builds code before deployment, trading runtime flexibility for predictable startup and execution.

**Improves:** JIT can specialize kernels for exact tensor shapes and hardware, while AOT removes compile latency and toolchain dependencies from production start-up. Both can reduce interpreter or dispatch overhead compared with eager execution.

**Makes worse:** JIT adds warmup latency, cache management, and possible recompilation when inputs change. AOT produces binaries tied to a target architecture, runtime version, or fixed shape set, and it cannot adapt to workloads that were not anticipated.

**Pros:**
- JIT enables aggressive shape and hardware specialization.
- AOT gives predictable cold-start time and can ship stripped, optimized binaries.

**Cons:**
- JIT cold starts and recompiles are hard to bound under variable traffic.
- AOT reduces portability and flexibility.

**Full description:** A compiler can run at build time or at execution time. Ahead-of-time compilation turns a model or kernel into code for a known target before the service starts. That is useful for edge devices, mobile runtimes, and services with strict start-up limits because there is no compilation when the first request arrives. The cost is that the compiled plan must cover expected shapes, target hardware, and operator set; an unseen input may fall back or fail. Just-in-time compilation waits until runtime and uses the actual shapes, dtypes, and sometimes values to emit specialized code. That allows better fusion and tiling, but the first call can be slow, and each new shape can trigger another compile. Production systems usually combine both: compile common operations or graph segments ahead of time, keep a small JIT path for uncommon cases, warm up known batch and sequence buckets, and limit how many variants can be cached. Track compile time, cache hit rate, and fallback rate as service metrics.

**Use it when:** You must choose between predictable deployment start-up and adaptive specialization, or you are designing a serving runtime's warmup and caching policy.

**Avoid it when:** A JIT path recompiles on uncontrolled user input, or an AOT build silently excludes shapes that production actually receives.

**See also:** [torch.compile and TorchInductor](#torch-compile-torchinductor); [Static and Dynamic Shape Specialization](#static-and-dynamic-shape-specialization); [CUDA Graphs](#cuda-graphs); [Inference Engine and Runtime](#inference-engine-runtime)

**Sources:** Aho, Lam, Sethi & Ullman, *Compilers: Principles, Techniques, and Tools* (2nd ed., 2006); PyTorch, *torch.compile Documentation*; NVIDIA, *TensorRT Developer Guide*.

<a id="kernel-autotuning"></a>
### Kernel Autotuning

**Family:** Systems › Kernel optimization  
**Maturity:** Established  
**Covers:** kernel autotuning, autotuner, tile-size search, launch configuration search, benchmark-driven tuning, heuristics, Triton autotune, CUTLASS profiler

**What it does:** Benchmarks several candidate kernel configurations, such as tile sizes, block sizes, warp counts, pipeline stages, or algorithm choices, and selects the fastest for a given shape and hardware.

**Improves:** Performance portability across shapes and GPU generations. A configuration that is excellent on one matrix size or chip may be poor on another; autotuning measures rather than guesses.

**Makes worse:** First-use latency and search cost. Tuning can take seconds or minutes, especially across many shapes, and results may not transfer after driver, compiler, or hardware changes. Shared caches and noisy benchmarks can select unstable winners.

**Pros:**
- Finds configurations that hand-written heuristics miss.
- Libraries can ship tuned tables for common shapes while falling back to live tuning for rare ones.

**Cons:**
- Tuning time and cache management add operational complexity.
- Results overfit to the benchmark shape, batch, or machine if the search space is narrow.

**Full description:** A kernel's performance depends on how its work partitions across SMs, warps, registers, and shared memory. Autotuning enumerates or samples configurations and measures each. For a GEMM, the search may vary output tile sizes, warp tiling, and pipeline stages. For attention, it may vary block sizes along query and key dimensions, warps per block, and whether to split the key sequence across blocks. Triton provides an autotune decorator; CUTLASS includes a profiler; cuBLAS selects algorithms from heuristics or a queried list. Best practice is to tune on the target hardware with realistic shapes, then cache the selected configuration keyed by hardware, software version, dtype, layout, and shape bucket. Be careful with cold caches and concurrent workloads: a candidate that wins in isolation may lose under contention. Keep a fallback configuration and periodically re-tune after upgrades. Autotuning is an offline or warmup step, not something to run on the critical path of every request.

**Use it when:** A kernel is performance-critical across a small set of shapes, and you can tune and cache results for the target deployment hardware.

**Avoid it when:** Traffic has an unbounded mix of shapes, tuning would exceed the cold-start budget, or measurements are too noisy to distinguish candidates reliably.

**See also:** [Shared-Memory and Register Tiling](#shared-memory-and-register-tiling); [cuBLAS and cuBLASLt](#cublas-cublaslt); [Static and Dynamic Shape Specialization](#static-and-dynamic-shape-specialization); [Triton](#triton)

**Sources:** NVIDIA, *CUTLASS Profiler Documentation*; Triton, *Autotuning Documentation*; NVIDIA, *cuBLAS Documentation*.

<a id="static-and-dynamic-shape-specialization"></a>
### Static and Dynamic Shape Specialization

**Family:** Systems › Compilers and runtimes  
**Maturity:** Established  
**Covers:** static shape specialization, static shape, dynamic shape kernel, dynamic shapes, shape bucketing, padding, symbolic shapes, compile-time shapes

**What it does:** Static specialization compiles for fixed tensor dimensions and layouts, while dynamic kernels accept dimensions at runtime. Shape bucketing groups inputs of similar size and pads or compiles a small set of variants.

**Improves:** Static shapes let compilers and libraries pick the best tiling, unroll loops, and capture graphs. Bucketing preserves most of that benefit while covering a range of sequence lengths and batch sizes.

**Makes worse:** Padding wastes computation on unused tokens. Dynamic kernels avoid padding but often run slower because tile sizes, memory access patterns, and loop bounds cannot be optimized as aggressively; extreme shape variety can also cause recompilation.

**Pros:**
- Static and bucketed shapes give the best kernel efficiency and graph compatibility.
- Bucketing sharply reduces the number of compiled variants compared with per-shape compilation.

**Cons:**
- Padding to bucket boundaries lowers useful throughput at small sizes.
- Bucket design is workload-specific and needs monitoring as traffic changes.

**Full description:** A compiler sees a tensor as having either a known size or a symbolic, runtime-determined size. With static shapes, it can select tiles that exactly divide the work, unroll loops, preallocate buffers, and use CUDA Graphs. With dynamic shapes, it must generate more general code, often with slower boundary handling. Kernels can still be dynamic and efficient if they are designed for it, but many highly tuned kernels perform best at fixed sizes. Serving systems commonly bucket by batch size or sequence length, pad each request to the bucket's upper bound, and keep a small number of compiled variants. For example, a decode batch might be rounded up to 1, 2, 4, 8, 16, 32, and so on. Padding raises the work per request, so buckets must balance efficiency against waste. Prompt processing has different shape needs from decode. The same idea applies to training with sequence packing. Monitor the distribution of shapes, bucket hit rates, recompilation counts, and wasted-token ratios when tuning buckets.

**Use it when:** You run compiled kernels or graphs in production and need to balance efficiency against the diversity of batch sizes and sequence lengths.

**Avoid it when:** Bucket padding wastes more work than specialization saves, or traffic shapes are so unpredictable that maintaining many compiled variants is impractical.

**See also:** [CUDA Graphs](#cuda-graphs); [torch.compile and TorchInductor](#torch-compile-torchinductor); [Ragged and Length-Bucketed Batching](#ragged-length-bucketed-batching); [Kernel Autotuning](#kernel-autotuning)

**Sources:** PyTorch, *torch.compile Dynamic Shapes Documentation*; NVIDIA, *TensorRT Developer Guide*; Ansel et al., *PyTorch 2* (2024).

<a id="gpu-memory-pool-and-pinned-host-memory"></a>
### GPU Memory Pool and Pinned Host Memory

**Family:** Systems › Memory management  
**Maturity:** Established  
**Covers:** memory pool, CUDA memory pool, caching allocator, pinned host memory, page-locked memory, unified memory, device memory allocator, host memory pool

**What it does:** Reuses previously allocated device buffers instead of asking the driver for new memory on every operation. Pinned host memory locks pages in RAM so the GPU can copy to or from them asynchronously at higher bandwidth.

**Improves:** Allocation latency and transfer efficiency. A caching allocator keeps warm buffers for activations, KV cache, and temporary tensors, while pinned buffers make asynchronous input pipelines and host-device copies practical.

**Makes worse:** Memory footprint and fragmentation. Pools hold onto memory after peak use, so reserved memory can stay far above live tensor size. Pinned memory is limited, page-locked, and can slow or destabilize the host if overused. Complex pool sharing across streams can cause synchronization bugs.

**Pros:**
- Avoids expensive driver allocation on hot paths.
- Pinned memory enables faster, asynchronous host-to-device transfers.

**Cons:**
- Cached blocks inflate reported GPU memory and can cause out-of-memory surprises.
- Pinned pages reduce memory available to the operating system and must be bounded.

**Full description:** GPU memory allocation through the driver is relatively slow and may synchronize the device. Deep-learning frameworks therefore use caching allocators: they reserve large blocks from the driver, split them for tensors, and return freed blocks to a pool for reuse. This makes repeated allocations cheap, but it also means process memory usage reflects a high-water mark rather than current live tensors. Fragmentation can leave free memory in blocks too small for the next request, so serving systems often preallocate KV-cache pools and schedule around fixed budgets. Pinned host memory is allocated with page-locked pages, which lets the driver transfer data directly with DMA and lets copies overlap with kernels. Data loaders use pinned buffers for prefetching next batches. Too much pinned memory starves the host, and incorrect reuse while a copy is still in flight causes data races. Expose live memory, reserved memory, fragmentation, and pool limits as metrics, and separate model weight pools from dynamic KV-cache and activation pools when possible.

**Use it when:** You build a training data loader, an inference engine with dynamic tensors, or a service that must control allocation latency and host-device transfer overlap.

**Avoid it when:** Memory is tight and fragmentation risk is high, or pinned buffers would consume too much host RAM without a clear transfer bottleneck.

**See also:** [Asynchronous Execution and Prefetching](#asynchronous-execution); [PagedAttention](#paged-attention); [Model Offloading and Weight Streaming](#model-offloading-and-weight-streaming); [Inference Engine and Runtime](#inference-engine-runtime)

**Sources:** NVIDIA, *CUDA C++ Programming Guide* (memory management and pinned memory); PyTorch, *CUDA Memory Management Documentation*.

<a id="cpu-simd-numa"></a>
### CPU SIMD and NUMA Awareness

**Family:** Systems › CPU execution  
**Maturity:** Established  
**Covers:** CPU SIMD, SIMD, AVX, AVX-512, Neon, SVE, NUMA, non-uniform memory access, memory locality, first-touch policy, thread affinity

**What it does:** CPU SIMD applies one instruction to several data elements at once. NUMA awareness places threads and memory near each other on multi-socket machines so remote-memory access is avoided where possible.

**Improves:** Host-side preprocessing, quantized inference on CPUs, small models, and data loading. Vector instructions speed up dot products, activation functions, and dequantization; NUMA placement keeps bandwidth and latency predictable on larger servers.

**Makes worse:** Portability and tuning effort. SIMD instruction sets differ across CPU vendors and generations, requiring runtime dispatch or multiple compiled code paths. NUMA-oblivious allocation can halve effective bandwidth or add latency, and thread pinning conflicts with shared or containerized environments.

**Pros:**
- Makes CPU inference and preprocessing competitive for small or quantized models.
- NUMA placement improves scalability on multi-socket servers.

**Cons:**
- Requires vendor-specific code paths and careful alignment.
- CPU performance is sensitive to memory topology, thread placement, and background load.

**Full description:** Modern CPUs include vector units that process several 32-bit or 16-bit values in one instruction. Libraries and compilers use these units for matrix operations, elementwise math, and quantized kernels. On x86 this usually means AVX2, AVX-512, or related extensions; Arm CPUs use Neon or scalable vector extensions. Different CPUs support different widths and features, so portable software compiles several variants and selects one at runtime. NUMA matters when a server has multiple CPU sockets and memory controllers. Each socket accesses its local RAM quickly but pays an interconnect penalty for remote RAM. If a process allocates memory on one node and runs threads on another, performance drops. Setting thread affinity and first-touching memory on the intended node helps. In containers and shared clusters, pinning threads can conflict with other workloads, so operators must understand the scheduler's CPU quota. CPU paths are often used for preprocessing, tokenization, data loading, and small quantized inference; profile them because they can become the bottleneck around a fast GPU.

**Use it when:** You deploy small or quantized models on CPUs, optimize data pipelines, or run performance-sensitive services on multi-socket hosts.

**Avoid it when:** The CPU is only launching GPU work and is not on the critical path, or when container scheduling makes thread and memory pinning unreliable.

**See also:** [Inference Engine and Runtime](#inference-engine-runtime); [llama.cpp](#llama-cpp); [Portable and Edge Runtimes](#portable-edge-runtimes); [Memory Bandwidth](#memory-bandwidth)

**Sources:** Hennessy & Patterson, *Computer Architecture: A Quantitative Approach* (6th ed., 2017); Intel, *Intel 64 and IA-32 Architectures Optimization Reference Manual*; Arm, *Neon and SVE Documentation*.

<a id="inference-engine-runtime"></a>
### Inference Engine and Runtime

**Family:** Systems › Inference systems  
**Maturity:** Established  
**Covers:** inference engine, inference runtime, execution engine, model runtime, graph runtime, execution provider, operator runtime, serving runtime

**What it does:** Loads a trained model, plans its memory and operator execution, selects kernels, and runs requests on one or more devices. A runtime also manages streams, caches, request queues, and sometimes batching and distributed execution.

**Improves:** Portability and performance. A good runtime hides device-specific kernel choices, fuses or compiles operators, reuses buffers, and coordinates concurrency across requests.

**Makes worse:** Another layer of versioning and behavior to debug. Runtime optimizations can change numerics, memory use, or latency in ways not obvious from the model code. Vendor-specific runtimes may lag new model architectures or support only a subset of operators.

**Pros:**
- Centralizes kernel selection, memory planning, and scheduling for many models.
- Makes the same trained weights deployable across different hardware backends.

**Cons:**
- Operator coverage and performance differ by backend and release.
- Runtime-specific graphs and compilation caches complicate upgrades and debugging.

**Full description:** An inference engine converts a model description into executable operations. It may load weights in a quantized format, partition the graph, choose kernels for each operator, allocate reusable buffers, and create execution plans for different input shapes. In LLM serving, the runtime also handles tokenization, scheduling, KV-cache allocation, batching, sampling, and streaming output. Some runtimes are general graph engines with execution providers for CPUs, GPUs, and NPUs; others are specialized for Transformers or a single vendor's accelerators. When evaluating a runtime, look beyond peak tokens per second. Check cold-start time, supported operators and quantization formats, dynamic-shape behavior, multi-GPU support, observability, and compatibility with your model license and deployment target. Also check numeric equivalence against a reference implementation, since graph rewrites and precision changes can alter outputs. Keep the runtime version pinned and include it in performance regression tests; an upgrade can change kernel selection, memory layout, or scheduling in ways that shift tail latency.

**Use it when:** You move a model from experimentation to a repeatable service, or need to run the same model across several hardware targets.

**Avoid it when:** A small research script only needs eager execution, or when a runtime lacks critical operators and forces expensive fallbacks for your architecture.

**See also:** [vLLM](#vllm); [Portable and Edge Runtimes](#portable-edge-runtimes); [Continuous Batching](#continuous-batching); [PagedAttention](#paged-attention)

**Sources:** Chen et al., *TVM: An Automated End-to-End Optimizing Compiler for Deep Learning* (2018); ONNX Runtime, *Documentation*; NVIDIA, *TensorRT Developer Guide*.

<a id="vllm"></a>
### vLLM

**Family:** Systems › LLM serving engine  
**Maturity:** Established  
**Covers:** vLLM, PagedAttention engine, vLLM OpenAI-compatible server, vLLM scheduler, vLLM KV cache manager

**What it does:** Serves large language models with paged KV-cache storage, continuous batching, prefix caching, and tensor or pipeline parallelism. It schedules token generation across requests and exposes an OpenAI-compatible API.

**Improves:** Throughput and memory efficiency for online LLM serving. Paged KV blocks reduce fragmentation, and iteration-level batching keeps the GPU busy as requests arrive and finish.

**Makes worse:** Operational complexity and resource tuning. KV-cache memory must be sized against concurrency and sequence length, and aggressive settings can cause preemption or out-of-memory errors. Features and performance vary by model, hardware, quantization format, and release.

**Pros:**
- Strong open-source default for high-throughput Transformer serving.
- Supports continuous batching, prefix caching, speculative decoding, and multi-GPU inference in one stack.

**Cons:**
- Throughput tuning requires monitoring KV-cache use, preemption, and queue delay.
- Some features and kernels are optimized first for NVIDIA GPUs.

**Full description:** vLLM began as a research system for memory-efficient LLM serving. Its central idea is PagedAttention: KV-cache entries are stored in fixed-size blocks that need not be contiguous, much like virtual-memory pages. A block manager allocates pages per sequence, shares blocks for common prefixes, and can swap or recompute blocks when memory runs short. The scheduler uses continuous batching, adding new requests after each decoding step instead of waiting for a whole batch to finish. It also supports chunked prefill and prefix caching in many configurations. Production deployments usually run vLLM behind a load balancer with a fixed GPU-memory target, a bounded maximum sequence length, and admission control. Tune the trade-off between concurrency, KV-cache capacity, and preemption; more concurrency can raise throughput while increasing tail latency. Compare versions with realistic prompt and output length distributions, because synthetic single-turn benchmarks can hide scheduling and memory effects.

**Use it when:** You need an open, high-throughput serving stack for Transformer models and can manage GPU memory, batching, and deployment tuning.

**Avoid it when:** Your model uses unsupported operators or hardware, or you need a tiny single-user local runtime where llama.cpp or a lightweight engine is simpler.

**See also:** [PagedAttention](#paged-attention); [Continuous Batching](#continuous-batching); [Prefix Caching](#prefix-caching); [Chunked Prefill](#chunked-prefill)

**Sources:** Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023); vLLM project documentation.

<a id="sglang"></a>
### SGLang

**Family:** Systems › LLM serving engine  
**Maturity:** Established  
**Covers:** SGLang, Structured Generation Language, RadixAttention, radix-tree prefix cache, compressed finite-state machine, cache-aware scheduler, SGLang runtime

**What it does:** Runs language-model programs and serves models with a radix-tree KV cache for prefix reuse, structured-output decoding, and a scheduler that exploits prefix sharing across requests.

**Improves:** Prefix-heavy workloads, multi-turn chat, agents, and structured JSON generation. RadixAttention keeps shared prefixes in a tree so many requests can reuse the same KV blocks; compressed finite-state machines speed up grammar-constrained decoding.

**Makes worse:** Cache management and model-program complexity. A radix cache consumes memory and needs eviction and locking policies; highly diverse prompts get less reuse. The frontend DSL and backend features add another layer to learn and debug.

**Pros:**
- Strong prefix-cache reuse for chat, agents, and few-shot workloads.
- Fast structured generation and a flexible frontend for multi-step model programs.

**Cons:**
- Best gains depend on prefix overlap; unique prompts see much less benefit.
- Complex scheduling and cache behavior need careful monitoring and version pinning.

**Full description:** SGLang started as a system for executing structured language-model programs, where a program can interleave generation, retrieval, and control flow. Its runtime introduced RadixAttention, which stores KV-cache prefixes in a radix tree. When a new request shares a system prompt, conversation history, or tool prefix with earlier requests, the runtime can reuse matching KV blocks instead of recomputing them. A cache-aware scheduler prioritizes requests likely to share prefixes and manages eviction. For structured output, SGLang compiles a grammar or JSON schema into a compressed finite-state machine and masks invalid tokens during decoding. These ideas fit agents and chat services where prompts share long stable prefixes and outputs must follow schemas. The main costs are memory for cached prefixes, locking policies that prevent eviction while a request is using a block, and the engineering complexity of tuning cache size and scheduling. Measure cache hit rate, prefill saved, time to first token, and memory pressure under realistic prefix overlap.

**Use it when:** Your service has long shared prefixes, many multi-turn or agent calls, or strict structured-output requirements.

**Avoid it when:** Most requests are unique and independent, or when you need a minimal runtime that is easy to audit and maintain.

**See also:** [Prefix Caching](#prefix-caching); [vLLM](#vllm); [Continuous Batching](#continuous-batching); [PagedAttention](#paged-attention)

**Sources:** Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (2024); SGLang project documentation.

<a id="llama-cpp"></a>
### llama.cpp

**Family:** Systems › Local inference engine  
**Maturity:** Established  
**Covers:** llama.cpp, GGML, GGUF, local LLM runtime, CPU inference, GPU offload, quantized local serving, llama-server

**What it does:** Runs quantized Transformer models locally with a C/C++ core built on the GGML tensor library. It supports CPU execution, optional accelerator offload for supported GPUs, and GGUF model files that package weights and tokenizer metadata.

**Improves:** Local and edge deployment. It runs on laptops, desktops, and small servers without a heavy serving stack, supports many quantization levels, and can offload selected layers or tensors to compatible accelerators.

**Makes worse:** High-concurrency throughput and feature coverage. It is optimized for local and moderate-concurrency use, so it generally lacks the complex multi-tenant scheduling and distributed serving features of datacenter engines. Quantization can reduce quality, and hardware support varies by build.

**Pros:**
- Wide hardware reach and low setup overhead for local inference.
- Rich quantized formats and memory controls for fitting models into limited RAM or VRAM.

**Cons:**
- Throughput under many concurrent users is usually below dedicated serving engines.
- Build options, backends, and quantization formats create many combinations to test.

**Full description:** llama.cpp implements Transformer inference in C/C++ and uses the GGML library for tensor operations and memory management. Model files in the GGUF format contain quantized weights, tokenizer data, and metadata. At runtime, the engine can keep all layers on a CPU, move some or all to a supported GPU, or split work across devices depending on build and configuration. KV-cache quantization and memory-mapped weights help fit larger models into limited memory. The engine exposes command-line tools and a local HTTP server. It is a strong choice for personal assistants, offline applications, embedded systems, and prototypes where simplicity and portability matter. For an online service with hundreds of concurrent users, a PagedAttention-style engine with continuous batching and distributed serving is usually a better fit. Compare quantized variants on your task rather than assuming that lower-bit files are interchangeable. Also check prompt-processing speed, not only token-generation speed, because long prompts can dominate interactive latency.

**Use it when:** You need local, offline, or edge inference with broad hardware support and limited memory, or you want a simple self-contained server.

**Avoid it when:** You must serve many concurrent users with strict throughput targets, use very large multi-GPU models, or depend on operators not supported by the GGML backend.

**See also:** [Portable and Edge Runtimes](#portable-edge-runtimes); [Inference Engine and Runtime](#inference-engine-runtime); [CPU SIMD and NUMA Awareness](#cpu-simd-numa); GGUF quantization

**Sources:** Gerganov and contributors, *llama.cpp Documentation*; llama.cpp project repository and GGUF format documentation.

<a id="tensorrt-llm"></a>
### TensorRT-LLM

**Family:** Systems › LLM serving engine  
**Maturity:** Established  
**Covers:** TensorRT-LLM, TensorRT engine, NVIDIA LLM serving, in-flight batching, paged KV cache, TensorRT-LLM backend, engine build, quantization toolkit

**What it does:** Compiles and runs optimized TensorRT engines for large language models on NVIDIA GPUs. It provides fused kernels, in-flight batching, paged KV cache, quantization support, and multi-GPU inference.

**Improves:** Low-latency and high-throughput serving on supported NVIDIA hardware. Prebuilt engines and fused kernels can reduce launch overhead and maximize Tensor Core use, while smooth quantization and kernel support target newer GPUs.

**Makes worse:** Portability and deployment complexity. Engines are compiled for specific model, GPU architecture, precision, and shape profiles. A new GPU generation, driver, or model change may require rebuilding, and engine build time and memory can be substantial.

**Pros:**
- Highly optimized for NVIDIA GPU generations and Tensor Core formats.
- Includes production serving features such as in-flight batching, paged KV cache, and multi-GPU backends.

**Cons:**
- NVIDIA-only and sensitive to driver, CUDA, and engine version compatibility.
- Shape profiles and engine builds constrain dynamic workloads.

**Full description:** TensorRT-LLM converts a model into TensorRT engines with optimized kernels for each targeted GPU and precision. During the build step, it fuses operations, selects kernel implementations, and configures profiles for input shapes and batch sizes. At runtime, a C++ or Python backend executes the engine with in-flight batching, paged KV caching, and support for features such as speculative decoding and guided generation. The stack can be used directly or behind serving frameworks such as Triton Inference Server. Performance is excellent when the engine matches the deployed hardware and workload, but the build latency and profile limits matter in multi-tenant systems with variable sequence lengths and batches. Quantized formats, including FP8 and FP4 on supported GPUs, must be checked for accuracy and availability. Pin the entire software stack, benchmark the built engine with realistic shapes, and plan how to rebuild when models or hardware change. Also confirm that fallback paths outside the engine do not erase the expected gain.

**Use it when:** You deploy on NVIDIA GPUs, can compile engines ahead of time, and need maximum performance for a known set of model shapes and precisions.

**Avoid it when:** You need vendor portability, very rapid model iteration without rebuilds, or support for older GPUs or operators that the current engine does not cover.

**See also:** [Inference Engine and Runtime](#inference-engine-runtime); [Tensor Cores](#tensor-cores); [CUDA Graphs](#cuda-graphs); [Continuous Batching](#continuous-batching)

**Sources:** NVIDIA, *TensorRT-LLM Documentation*; NVIDIA, *TensorRT Developer Guide*.

<a id="portable-edge-runtimes"></a>
### Portable and Edge Runtimes

**Family:** Systems › Inference systems  
**Maturity:** Established  
**Covers:** ONNX Runtime, OpenVINO, ExecuTorch, edge runtime, mobile inference runtime, execution provider, NPU runtime, portable inference

**What it does:** Runs models outside a full data-center GPU stack. ONNX Runtime executes ONNX graphs across execution providers, OpenVINO optimizes for Intel hardware, and ExecuTorch targets mobile and embedded deployment from PyTorch models.

**Improves:** Portability and footprint. These runtimes support CPU, integrated GPU, and specialized NPU backends, with quantization and graph optimizations for devices with limited memory, power, and connectivity.

**Makes worse:** Operator coverage and fragmentation. Each runtime and execution provider supports a different subset of operators, data types, and quantization modes. Converting a model can introduce unsupported nodes, layout mismatches, or accuracy loss, and debugging across device delegates is harder than on a single GPU stack.

**Pros:**
- Enables on-device inference without sending data to a server.
- Provides optimized paths for CPUs, integrated GPUs, and NPUs from different vendors.

**Cons:**
- Model conversion and operator coverage can block deployment.
- Performance and numerical behavior vary across devices and runtime versions.

**Full description:** Portable runtimes sit between a trained model and heterogeneous hardware. ONNX Runtime consumes an ONNX graph and dispatches subgraphs to execution providers for CPUs, GPUs, or NPUs. OpenVINO converts models and applies optimizations for Intel CPUs, integrated GPUs, and neural accelerators. ExecuTorch packages PyTorch models for mobile and embedded environments, using ahead-of-time compilation and lightweight runtimes. Edge deployment often uses quantized weights and activations, static shapes, and aggressive operator fusion to fit memory and power budgets. A model that runs on a laptop may need conversion, shape specialization, and fallback handling before it runs on a phone. Check supported operators, precision, memory peak, cold-start time, and thermal behavior on the actual target. Validate outputs against the original model because quantization and graph rewrites can alter them. For large LLMs, edge runtimes may run smaller models well while server engines remain necessary for large models and high concurrency.

**Use it when:** You deploy to laptops, phones, embedded devices, browsers, or mixed CPU/GPU/NPU fleets where a vendor-neutral or device-specific runtime is required.

**Avoid it when:** A supported data-center GPU runtime already meets the need, or the target device cannot provide enough memory and compute for the model even after quantization.

**See also:** [llama.cpp](#llama-cpp); [Inference Engine and Runtime](#inference-engine-runtime); [CPU SIMD and NUMA Awareness](#cpu-simd-numa); [Static and Dynamic Shape Specialization](#static-and-dynamic-shape-specialization)

**Sources:** ONNX Runtime, *Documentation*; Intel, *OpenVINO Documentation*; PyTorch, *ExecuTorch Documentation*.

<a id="continuous-batching"></a>
### Continuous Batching

**Family:** Systems › Serving scheduler  
**Maturity:** Established  
**Covers:** continuous batching, iteration-level scheduling, in-flight batching, dynamic batching, request-level batching, batch formation

**What it does:** Forms a new batch at each decoding iteration. Finished sequences leave and waiting requests join without waiting for the slowest member of an earlier batch.

**Improves:** GPU utilization and throughput, especially when requests have different output lengths. Short requests no longer hold a slot until a long request finishes, and new work can enter as soon as memory is available.

**Makes worse:** Scheduling fairness and tail latency. A batch may mix long and short requests, and adding work can slow all active decodes. Without paged KV memory, frequent join and leave events fragment cache space and cause preemption.

**Pros:**
- Large throughput gains over static batching for variable-length traffic.
- Keeps accelerators busy as request arrival and completion rates fluctuate.

**Cons:**
- Requires dynamic KV-cache management and careful memory admission.
- Can increase per-token latency for some requests when the batch grows.

**Full description:** Static batching waits for a fixed group of requests, runs them together, and waits for the longest sequence to finish before starting new work. If one request stops after ten tokens and another runs for a thousand, the short request's slot sits idle for most of the batch. Continuous batching, also called iteration-level scheduling or in-flight batching, makes scheduling decisions every decoding step. A finished request releases its slot and KV cache; a new request can enter when capacity allows. This keeps the arithmetic units fed and is one of the main reasons modern LLM servers achieve far higher throughput than naive batching. It works best with a paged KV cache because sequences can grow and end without large contiguous allocations. The scheduler must balance throughput against latency: larger batches improve hardware efficiency but increase inter-token latency for everyone. It may use token budgets, chunked prefill, priority classes, and admission control to protect service targets. Track queue time, batch size distribution, preemption rate, and tail latency, not just total tokens per second.

**Use it when:** You serve multiple concurrent LLM requests with variable prompt and output lengths and want high accelerator utilization.

**Avoid it when:** Requests are few and latency is already saturated at a tiny batch, or when the serving stack cannot dynamically manage KV-cache memory and preemption.

**See also:** [PagedAttention](#paged-attention); [Chunked Prefill](#chunked-prefill); [Priority and Decode-Aware Scheduling](#priority-decode-aware-scheduling); [Goodput and Service-Level Objectives](#goodput-slo)

**Sources:** Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022); Kwon et al., *PagedAttention* (2023).

<a id="chunked-prefill"></a>
### Chunked Prefill

**Family:** Systems › Serving scheduler  
**Maturity:** Established  
**Covers:** chunked prefill, split prefill, prefill chunking, mixed prefill and decode, prefill-decode piggybacking, token budget scheduling, Sarathi scheduling

**What it does:** Breaks a long prompt's prefill computation into chunks and schedules those chunks alongside ongoing decoding steps instead of processing the entire prompt in one burst.

**Improves:** Inter-token latency and tail latency. A long prompt no longer blocks all active decodes for a long prefill; its work is spread across steps, and the batch can combine compute-heavy prefill chunks with memory-bound decode tokens.

**Makes worse:** Time to first token for the long prompt can increase because its prefill is delayed or interleaved. The scheduler becomes more complex, and chunk boundaries add overhead and can change kernel efficiency.

**Pros:**
- Protects decode latency when long prompts arrive during active generation.
- Can improve hardware utilization by mixing prefill and decode work in one batch.

**Cons:**
- Adds scheduling complexity and can slow the first token of a large prompt.
- Chunk size is a trade-off between interference, overhead, and throughput.

**Full description:** Prefill processes all prompt tokens in parallel and is usually compute-bound; decode generates one token per request and is often memory-bound. If a long prompt enters the scheduler while many requests are decoding, a full prefill can monopolize the GPU and cause a latency spike for every active user. Chunked prefill divides the prompt into token chunks. In each iteration, the scheduler selects some prefill chunks and some decode tokens under a token or compute budget, runs them together, and repeats until prefill finishes. Work by the Sarathi authors described this as piggybacking decodes with chunked prefills. The approach makes latency more predictable and can increase utilization by balancing the two workloads. However, a very large chunk still causes interference, a very small chunk adds overhead and delays the new request's first token, and mixing prefill and decode can complicate attention kernels. Tune chunk size against arrival patterns and service-level targets. Monitor TTFT for long prompts, TPOT for active decodes, queue delay, and batch composition.

**Use it when:** Long prompts and active generations share a server, and a single prefill burst would violate inter-token latency targets.

**Avoid it when:** Prompts are short, traffic is low, or TTFT for long prompts matters more than protecting active decode latency.

**See also:** [Prefill and Decode](#prefill-and-decode); [Continuous Batching](#continuous-batching); [Priority and Decode-Aware Scheduling](#priority-decode-aware-scheduling); [Latency Metrics: TTFT and TPOT](#latency-metrics-ttft-tpot)

**Sources:** Agrawal et al., *SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills* (2023); Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* (2024).

<a id="prefill-and-decode"></a>
### Prefill and Decode

**Family:** Systems › Inference phases  
**Maturity:** Established  
**Covers:** prefill, prompt processing, decode, autoregressive generation, token generation, context encoding, KV-cache construction

**What it does:** Prefill processes all input prompt tokens in parallel and builds the KV cache. Decode then generates output tokens one at a time, attending to cached keys and values from the prompt and prior outputs.

**Improves:** Understanding the cost split in LLM inference. Prefill is often compute-bound and determines time to first token; decode is often memory-bound and determines inter-token latency.

**Makes worse:** Decode has low arithmetic intensity, so hardware utilization can be poor at small batch sizes. Prefill creates a burst of work and memory allocation that can interfere with active decodes, while decode grows the KV cache and can eventually exhaust memory.

**Pros:**
- Prefill is highly parallel and can use large matrix operations efficiently.
- Decode is simple to stream and supports iterative batching across requests.

**Cons:**
- The two phases have different bottlenecks and must be scheduled differently.
- Long prompts are costly in prefill, while long outputs and many sequences strain KV-cache memory.

**Full description:** Given a prompt of `n` tokens, prefill runs the model over all `n` positions together. Each layer computes attention scores over the prompt and stores keys and values in the KV cache. Because tokens are processed in parallel, matrix shapes are large and arithmetic intensity is relatively high, so prefill often approaches the compute roofline but can require heavy memory for activations and attention intermediates. Decode then produces token `n+1` from the last hidden state using cached keys and values, appends the new key and value, and repeats. Each decode step performs much less arithmetic per loaded byte, so at small batch size it is memory-bound. Serving systems exploit this difference: prefill can be chunked, separated onto different workers, or batched with decode. Output length determines how many decode steps run, which is why output tokens usually cost more latency than input tokens. Time to first token is dominated by queueing plus prefill; inter-token latency is dominated by decode scheduling and memory bandwidth. Benchmark both phases with realistic prompt and output lengths.

**Use it when:** You analyze LLM latency, size KV caches, or design a scheduler that mixes prompt processing and token generation.

**Avoid it when:** You treat an LLM as a single uniform matrix workload; the two phases need different measurements, batching rules, and capacity plans.

**See also:** [Chunked Prefill](#chunked-prefill); [Disaggregated Prefill and Decode](#disaggregated-prefill-decode); [Latency Metrics: TTFT and TPOT](#latency-metrics-ttft-tpot); KV cache

**Sources:** Pope et al., *Efficiently Scaling Transformer Inference* (2022); Zhong et al., *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving* (2024); vLLM documentation.

<a id="disaggregated-prefill-decode"></a>
### Disaggregated Prefill and Decode

**Family:** Systems › Serving architecture  
**Maturity:** Specialized  
**Covers:** disaggregated prefill/decode, prefill-decode disaggregation, split prefill and decode workers, DistServe, Splitwise, prefill pool, decode pool, phase separation

**What it does:** Runs prefill on one pool of workers and decode on another. The prefill workers build the KV cache for a prompt and transfer it to a decode worker that handles token generation.

**Improves:** Independent scaling and goodput. Prefill is compute-bound while decode is memory-bound; separate pools can use different hardware, batch sizes, parallelism, and replica counts tuned for each phase, and prefill bursts no longer interfere with active decodes.

**Makes worse:** KV-cache transfer and operational complexity. Moving cache state between workers costs network bandwidth and latency, and the scheduler must place requests where cache capacity exists. Two pools mean more failure modes, more complex autoscaling, and potentially lower utilization when one phase is idle.

**Pros:**
- Lets each phase run on hardware and parallelism suited to its bottleneck.
- Protects inter-token latency from long prefill bursts without chunking every prompt.

**Cons:**
- Adds KV-cache transfer overhead and capacity placement constraints.
- Two pools can be less efficient than a shared pool under skewed or low load.

**Full description:** In a shared worker, a long prompt can occupy the GPU for prefill while other requests wait to decode. Disaggregation avoids this by assigning prompt processing to dedicated prefill instances and token generation to dedicated decode instances. After prefill, the generated KV cache is sent over a fast fabric to a decode worker, which may own the cache for the rest of the sequence. The schedule must account for transfer time, decode capacity, and the risk of storing large caches at the destination. This design is useful for services with long prompts, strict inter-token latency targets, or heterogeneous hardware, because prefill can favor compute-dense GPUs while decode favors high memory capacity and bandwidth. Splitwise and DistServe are representative research systems. The trade-off is that phase separation only pays when traffic is large enough to keep both pools busy and the network is fast enough for cache transfer. Measure goodput under service-level objectives, cache transfer latency, pool utilization, and failure recovery. For small deployments, chunked prefill on shared workers is often simpler.

**Use it when:** You operate at a scale where prefill and decode demand different resources, or prefill interference breaks inter-token latency targets.

**Avoid it when:** Traffic is small or bursty, KV-cache transfers would dominate, or a simpler chunked-prefill scheduler already meets the service goals.

**See also:** [Prefill and Decode](#prefill-and-decode); [Chunked Prefill](#chunked-prefill); [Goodput and Service-Level Objectives](#goodput-slo); [Collective Communication](#collective-communication)

**Sources:** Zhong et al., *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving* (2024); Patel et al., *Splitwise: Efficient Generative LLM Inference Using Phase Splitting* (2024).

<a id="ragged-length-bucketed-batching"></a>
### Ragged and Length-Bucketed Batching

**Family:** Systems › Serving scheduler  
**Maturity:** Established  
**Covers:** ragged batching, ragged tensors, length bucketing, sequence bucketing, padding elimination, packed sequences, var-length batching, bucket batching

**What it does:** Handles sequences of different lengths without padding every request to one global maximum. Ragged batching represents variable lengths directly, while length bucketing groups similar lengths and pads only within a bucket.

**Improves:** Wasted compute and memory. Padding a short request to a very long sequence wastes tokens and KV-cache space; bucketing keeps most requests close to their true length and limits the number of compiled shapes.

**Makes worse:** Kernel efficiency and scheduling complexity. Ragged layouts can produce irregular memory access and slower kernels, while bucketing adds padding within each bucket and requires choosing bucket boundaries that match traffic.

**Pros:**
- Greatly reduces padding waste when sequence lengths vary widely.
- Bucketing keeps a manageable set of shapes for compiled kernels and CUDA Graphs.

**Cons:**
- Ragged kernels may not reach the efficiency of dense rectangle kernels.
- Poor bucket boundaries cause either excess padding or too many compiled variants.

**Full description:** A batch of sequences with lengths 20 and 2,000 does not need a tensor of shape `2 × 2,000`; most of the first row would be padding. Ragged batching stores variable lengths through offsets or a packed representation and lets kernels iterate only over real tokens. Packed sequences are common in training, where multiple examples are concatenated into one context length with attention masks preventing cross-example leakage. In serving, batching variable lengths is complicated by the KV cache and decode steps: each sequence has its own current length and output progress. Length bucketing is a practical middle ground. The server rounds each sequence length up to a nearby bucket, such as powers of two or a learned histogram, then runs a kernel compiled or tuned for that bucket. This preserves dense kernels and graph capture while limiting padding. Combine bucketing with request scheduling that groups similar lengths. Measure padding ratio, bucket hit rate, kernel time, and queue delay; a bucket policy that wastes little compute but makes requests wait too long is a poor trade.

**Use it when:** Traffic has a wide mix of prompt or output lengths, and padding or recompilation is visibly hurting throughput or latency.

**Avoid it when:** Requests are already similar in length, or ragged kernels on the target hardware are much slower than padded dense kernels.

**See also:** [Continuous Batching](#continuous-batching); [Static and Dynamic Shape Specialization](#static-and-dynamic-shape-specialization); [Chunked Prefill](#chunked-prefill); [Request Admission Control](#request-admission-control)

**Sources:** NVIDIA, *TensorRT-LLM Documentation* (ragged batching and KV-cache handling); vLLM project documentation; Yu et al., *Orca* (2022).

<a id="priority-decode-aware-scheduling"></a>
### Priority and Decode-Aware Scheduling

**Family:** Systems › Serving scheduler  
**Maturity:** Established  
**Covers:** priority scheduling, request priority, decode-aware scheduling, decode-first scheduling, weighted fair scheduling, quality-of-service scheduling, prefill-decode scheduling

**What it does:** Chooses which requests or phases run next based on priority, age, latency target, or phase. Decode-aware scheduling favors active generation steps so long prefill or batch jobs do not stall tokens already in progress.

**Improves:** Tail latency and service differentiation. High-priority or interactive requests can receive bounded latency, while background jobs use spare capacity; decode-aware policies protect inter-token latency when prefill work arrives.

**Makes worse:** Starvation and fairness. Strict priority can indefinitely delay low-priority requests, and favoring decodes can increase time to first token for queued prompts. Complex schedulers are harder to reason about and tune than first-come, first-served queues.

**Pros:**
- Aligns compute allocation with business and latency priorities.
- Protects interactive token streams from large prompt bursts.

**Cons:**
- Needs aging, quotas, or admission limits to prevent starvation.
- Can reduce overall throughput if too much capacity is reserved for latency-sensitive work.

**Full description:** A serving scheduler decides which waiting prompts to admit and which active sequences to run in each decoding iteration. Priority scheduling assigns classes or weights: a paid tier may preempt or bypass a batch tier, while a batch job yields when interactive load rises. Decode-aware scheduling recognizes that active sequences have a latency commitment per token. If a new long prefill is allowed to run in one huge step, every active sequence waits and inter-token latency spikes. The scheduler can limit prefill work per step, run prefill chunks alongside decodes, or reserve execution slots for decodes. Good policies combine priority with aging and admission control so low-priority work eventually runs and memory is not overcommitted. Fair-share scheduling can split capacity across tenants. Measure latency by class, starvation wait time, queue occupancy, and total goodput. Avoid static priority schemes that let one tenant monopolize the GPU or that silently turn an interactive service into a batch system under load.

**Use it when:** One deployment serves mixed traffic with different latency targets, tenants, or interactive and batch workloads.

**Avoid it when:** All requests share one priority and the service is lightly loaded; the added scheduling complexity may not improve anything measurable.

**See also:** [Chunked Prefill](#chunked-prefill); [Continuous Batching](#continuous-batching); [Request Admission Control](#request-admission-control); [Goodput and Service-Level Objectives](#goodput-slo)

**Sources:** Agrawal et al., *SARATHI* (2023); Agrawal et al., *Sarathi-Serve* (2024); NVIDIA, *Triton Inference Server Scheduling Documentation*.

<a id="serving-load-balancing"></a>
### Serving Load Balancing

**Family:** Systems › Serving infrastructure  
**Maturity:** Established  
**Covers:** load balancing, request routing, GPU load balancing, replica routing, cache-aware routing, prefix-aware routing, least-loaded routing, round robin, queue-aware routing

**What it does:** Distributes requests across replicas or workers. A router chooses a backend based on load, queue length, model placement, cache locality, or tenant policy.

**Improves:** Utilization and latency. A good router keeps workers evenly busy, avoids overloaded queues, and can send requests with shared prefixes to the replica that already has the cache.

**Makes worse:** Cache locality and fairness. Prefix-aware routing can overload a replica that holds a popular system prompt's cache, and simple round-robin ignores large differences in request cost. Rebalancing too aggressively destroys useful KV caches.

**Pros:**
- Smooths bursts and keeps all replicas productive.
- Cache-aware routing can reduce prefill cost for shared-prefix workloads.

**Cons:**
- Load signals such as CPU usage are poor proxies for GPU queue delay or KV-cache pressure.
- Affinity routing creates hot spots and failure-recovery complexity.

**Full description:** Serving a model on multiple replicas requires a router in front of them. The simplest policy is round-robin, which spreads requests evenly but ignores prompt length, output length, and queue state. Least-loaded or shortest-queue policies use live backpressure signals, which must reflect GPU work rather than just CPU load. For LLM services, the router may know which replica holds a prefix cache for a system prompt or conversation, sending matching requests there to avoid recomputation. That improves time to first token but creates a trade-off: locality reduces prefill work, while spreading requests balances load and keeps tail latency low. The router also needs health checks, timeout handling, retry budgets, and circuit breakers so a slow replica does not receive retries that amplify overload. Track per-replica queue delay, KV-cache utilization, prefill and decode load, cache hit rate, and errors. In multi-model deployments, route by model, adapter, quantization, and hardware compatibility. Load balancing cannot fix an overloaded service on its own; admission control and capacity planning are still required.

**Use it when:** You run several serving replicas or a pool of workers and need to route requests under changing load.

**Avoid it when:** One worker serves all traffic, or routing affinity would create a severe hot spot with no fallback path.

**See also:** [Request Admission Control](#request-admission-control); [Prefix Caching](#prefix-caching); [PagedAttention](#paged-attention); [Goodput and Service-Level Objectives](#goodput-slo)

**Sources:** NVIDIA, *Triton Inference Server Documentation*; vLLM project documentation; Google, *Site Reliability Engineering* (2016).

<a id="prefix-caching"></a>
### Prefix Caching

**Family:** Systems › Serving cache  
**Maturity:** Established  
**Covers:** prefix caching, automatic prefix caching, KV prefix reuse, prompt caching, context caching, radix cache, cache hit, cache-aware scheduling

**What it does:** Reuses the KV cache computed for a shared prompt prefix. If a new request begins with tokens already processed, the engine attaches the stored keys and values instead of running prefill again for those tokens.

**Improves:** Time to first token and prefill compute. System prompts, instructions, few-shot examples, long documents, and multi-turn histories are often shared, so caching can remove a large fraction of repeated work.

**Makes worse:** Memory pressure and cache-management complexity. Cached blocks occupy GPU memory and may compete with active sequences; cache hits require exact token-prefix matches, and eviction or tenant isolation must prevent stale or private data from being reused incorrectly.

**Pros:**
- Can cut prefill cost dramatically for chat, agents, and shared instructions.
- Complements PagedAttention because blocks can be shared across sequences.

**Cons:**
- Only helps when prefixes actually match exactly.
- Cached KV data consumes memory and needs eviction, versioning, and isolation.

**Full description:** During prefill, the model computes keys and values for every prompt token and stores them in the KV cache. If many requests share a prefix, computing those tensors repeatedly is wasted work. Prefix caching hashes or indexes token blocks, stores their KV tensors, and looks them up when a new request arrives. A radix-tree cache, as used in SGLang, can share arbitrary branching prefixes; simpler hash-based caches store fixed blocks. The runtime then prefills only the suffix after the longest cached prefix. This is especially valuable when a long system prompt or retrieved document is reused across many calls. The cache must be invalidated when the model, adapter, tokenizer, or relevant context changes. It must also be isolated across users when prefixes contain private data, and bounded so it does not evict active sequences. Measure prefix hit rate, tokens skipped, TTFT reduction, memory consumed, and any fairness effect. Prefix caching changes cost, not model quality; validate that cached state is identical to recomputed state after upgrades.

**Use it when:** Requests share long exact prefixes, such as system prompts, tool definitions, documents, or multi-turn conversations, and memory is available for cache blocks.

**Avoid it when:** Prefixes are rarely shared, KV-cache memory is already tight, or privacy rules prevent storing prompt-derived state across requests.

**See also:** [PagedAttention](#paged-attention); [vLLM](#vllm); [SGLang](#sglang); [Serving Load Balancing](#serving-load-balancing)

**Sources:** Zheng et al., *SGLang* (2024); Kwon et al., *PagedAttention* (2023); vLLM, *Automatic Prefix Caching Documentation*.

<a id="request-admission-control"></a>
### Request Admission Control

**Family:** Systems › Serving control  
**Maturity:** Established  
**Covers:** request admission control, admission control, queue limits, concurrency limit, backpressure, load shedding, token budget, max batch tokens, overload protection

**What it does:** Decides whether a new request may enter the serving system, queue, or active batch based on available memory, compute budget, latency targets, and priority. Requests that cannot be served safely are queued, rejected, or redirected.

**Improves:** Stability under overload. Admission control prevents KV-cache exhaustion, unbounded queues, and latency collapse, and protects service-level objectives for accepted requests.

**Makes worse:** Rejected or delayed requests. A strict limit can turn away traffic that would have completed quickly, and static limits may be poorly matched to changing prompt lengths and output sizes. Under-provisioned capacity becomes visible as errors instead of slow responses.

**Pros:**
- Prevents memory exhaustion and cascading failures during traffic spikes.
- Makes latency and error trade-offs explicit rather than letting queues grow without bound.
- Enables useful backpressure signals to upstream clients and routers.

**Cons:**
- Needs good estimates of token cost and remaining capacity.
- Can reject work that a more sophisticated scheduler could have admitted.

**Full description:** A serving system has finite KV-cache capacity, compute, and network bandwidth. Without admission control, new requests keep entering until memory runs out or queue delay becomes unacceptable. Admission control checks whether a request fits: it may reserve worst-case output tokens, estimate prompt and output cost, check current KV-cache blocks, and compare against per-class concurrency or token budgets. If capacity is insufficient, the system can queue with a deadline, return a rate-limit response, shed low-priority load, or route to another replica. LLM admission is harder than fixed-size request admission because output length is unknown. A server might reserve a maximum or estimate from history, then correct as generation proceeds. Running out of KV cache can force preemption, recomputation, or request failure, so headroom is important. Expose queue depth, rejection rate, preemption count, KV-cache utilization, and accepted-request latency. Pair admission control with client-side backoff and retry budgets so rejected requests do not create a retry storm.

**Use it when:** A service has finite GPU memory and must stay stable under bursty or adversarial traffic while meeting latency targets for accepted requests.

**Avoid it when:** Load is low and predictable, or when rejecting requests would violate a product requirement without a suitable queue or fallback path.

**See also:** [Priority and Decode-Aware Scheduling](#priority-decode-aware-scheduling); [Serving Load Balancing](#serving-load-balancing); [Goodput and Service-Level Objectives](#goodput-slo); [PagedAttention](#paged-attention)

**Sources:** Kleinrock, *Queueing Systems, Volume 1: Theory* (1975); Google, *Site Reliability Engineering* (2016); vLLM and NVIDIA TensorRT-LLM documentation.

<a id="paged-attention"></a>
### PagedAttention

**Family:** Systems › Serving memory  
**Maturity:** Established  
**Covers:** PagedAttention, paged KV cache, paged attention kernel, virtual memory paging, KV-cache block manager, copy-on-write KV cache, block table, page table

**What it does:** Stores KV cache in fixed-size blocks that can be placed anywhere in GPU memory, and gives each sequence a block table mapping logical positions to physical pages. The attention kernel gathers keys and values through that table.

**Improves:** Memory efficiency and sharing. Blocks are allocated on demand, so sequences do not reserve a huge contiguous buffer for their maximum possible length; shared prefixes can point to the same blocks, and copy-on-write handles diverging continuations.

**Makes worse:** Kernel and allocator complexity. Attention must gather non-contiguous pages, which adds indirection and can reduce efficiency if blocks are small. Fragmentation moves from external memory holes to partially filled last blocks, and the engine must manage eviction, swapping, and preemption.

**Pros:**
- Greatly reduces KV-cache fragmentation and raises serving throughput.
- Enables prefix sharing and copy-on-write across sequences.

**Cons:**
- Block-table overhead and small blocks can hurt attention kernel performance.
- Requires careful memory accounting and preemption logic.

**Full description:** Without paging, serving engines often reserve a contiguous KV-cache region for each sequence sized to the maximum context length. Most sequences finish far shorter, wasting memory, and variable-length allocation fragments the cache. PagedAttention borrows virtual-memory ideas. KV cache is split into blocks, for example sixteen tokens per block. Each sequence has a block table whose entries point to physical blocks; the attention kernel reads keys and values by following these mappings. Blocks are allocated when needed and freed when a sequence ends. Two sequences sharing a prefix can share physical blocks until one writes a new token, at which point copy-on-write duplicates the affected block. This design increases the number of concurrent sequences that fit in memory and makes continuous batching practical. The cost is extra bookkeeping and non-contiguous access. Choosing block size trades internal fragmentation against kernel efficiency, and memory pressure can still require swapping or recomputation. Measure KV-cache utilization, fragmentation, preemption rate, and attention kernel throughput.

**Use it when:** You serve variable-length LLM requests and need higher concurrency or prefix sharing than contiguous KV allocation allows.

**Avoid it when:** A single request uses a simple static cache, or a workload's tiny context and low concurrency would not justify the allocator complexity.

**See also:** [vLLM](#vllm); [Continuous Batching](#continuous-batching); [Prefix Caching](#prefix-caching); [KV cache memory](#prefill-and-decode)

**Sources:** Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023); vLLM project documentation.

<a id="speculative-runtime"></a>
### Speculative Runtime

**Family:** Systems › Serving runtime  
**Maturity:** Established  
**Covers:** speculative runtime, speculative decoding runtime, draft model runtime, draft-target verification, speculative engine, rejection sampler runtime, multi-draft scheduling

**What it does:** Coordinates a fast draft process and a larger target model. The draft proposes several tokens, and the target model verifies them in one forward pass; accepted tokens advance generation while rejected positions are resampled.

**Improves:** Decode latency when the draft is cheap and accurate. Memory-bound small-batch decode can use otherwise idle compute to verify multiple tokens at once, increasing tokens per target forward pass.

**Makes worse:** Memory and scheduling complexity. A draft model or extra heads consume memory, verification changes batched scheduling, and acceptance rates vary by prompt and sampling temperature. Under high load or poor draft quality, speculation adds cost without speedup.

**Pros:**
- Can significantly lower inter-token latency for latency-sensitive low-batch serving.
- Verification preserves the target model's output distribution when implemented correctly for the sampling scheme.

**Cons:**
- Requires extra model state, draft management, and careful rejection sampling.
- Acceptance rate and speedup depend strongly on workload and decoding settings.

**Full description:** Speculative decoding uses a small draft model, n-gram lookup, or extra prediction head to propose a short sequence of future tokens. The target model scores the whole proposed sequence in parallel and accepts a prefix according to a rejection-sampling rule that preserves the target distribution. If the first token is rejected, the draft work is discarded; accepted tokens are emitted and the process repeats. A speculative runtime must manage draft and target KV caches, verify tokens efficiently, handle variable acceptance lengths, and fit speculation into continuous batching. Proof and Medusa-style methods use extra heads instead of a separate draft model; EAGLE-style methods predict in feature space. The method mainly helps when decode is memory-bound and there is spare compute, which often means low-to-moderate batch sizes. At large batch sizes, the target model is already compute-saturated and speculation can reduce throughput. Measure acceptance length, target forward passes per output token, and end-to-end latency under realistic sampling settings. Check exactness with greedy and sampled decoding separately.

**Use it when:** Single-stream or low-batch decode is memory-bound, output quality must match the target model, and a good draft source is available.

**Avoid it when:** Batch sizes are high, the draft model is expensive or has low acceptance, or decoding settings and model updates make maintaining draft state too costly.

**See also:** [vLLM](#vllm); [Continuous Batching](#continuous-batching); [Decode latency](#latency-metrics-ttft-tpot); [Inference Engine and Runtime](#inference-engine-runtime)

**Sources:** Leviathan, Kalman & Matias, *Fast Inference from Transformers via Speculative Decoding* (2023); Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling* (2023).

<a id="model-sharding-and-multi-gpu-serving"></a>
### Model Sharding and Multi-GPU Serving

**Family:** Systems › Distributed inference  
**Maturity:** Established  
**Covers:** model sharding, model parallel serving, multi-GPU serving, multi-node inference, replica, shard, rank, world size, tensor parallel group, pipeline stage

**What it does:** Splits a model's weights, computation, or state across several devices, or runs several full replicas behind a router. Each device holds only part of the model or serves part of the traffic, and collectives coordinate the pieces.

**Improves:** Ability to serve models that do not fit on one device and to increase aggregate throughput with replicas. Sharding also brings more memory bandwidth and compute to a single request when latency matters.

**Makes worse:** Communication and failure surface. Every sharded forward pass may need all-reduce, all-gather, or point-to-point transfers, and one slow or failed rank stalls the group. More devices mean more memory per replica, more complex placement, and lower scalability for small workloads.

**Pros:**
- Enables models far larger than a single accelerator's memory.
- Replicas and sharding let operators trade single-request latency against total capacity.

**Cons:**
- Communication overhead can erase the benefit of extra devices.
- Fault handling and deployment orchestration become substantially harder.

**Full description:** Multi-GPU serving combines two ideas. Replication runs independent copies of the model on separate devices or nodes and sends different requests to each; this scales throughput and provides redundancy without per-request communication. Sharding splits one model instance across devices so that a single request can use all of them. Tensor parallelism splits matrix operations inside layers and needs frequent communication. Pipeline parallelism assigns layer stages to devices and streams micro-batches through them. Sequence or context parallelism splits long sequences, and expert parallelism distributes MoE experts. A deployment can combine several strategies, such as tensor parallelism within a node and data-parallel replicas across nodes. Choosing well requires knowing model size, KV-cache size, sequence length, batch targets, and interconnect topology. Keeping a tensor-parallel group inside a fast NVLink domain and a replica across nodes is a common pattern. Measure per-request latency, aggregate tokens per second, collective time, and replica health. Include sharding changes in the model version and evaluation record because numerical results can differ slightly with reduction order.

**Use it when:** The model exceeds one device's memory, or one device cannot meet the latency or throughput target and the workload can use more hardware.

**Avoid it when:** A single accelerator or small replicated deployment already meets demand, or communication overhead is large relative to per-token work.

**See also:** [Tensor Parallelism](#tensor-parallelism); [Pipeline Parallelism](#pipeline-parallelism); [Data Parallelism](#data-parallelism); [Expert Parallelism](#expert-parallelism)

**Sources:** Shazeer et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* (2019); Pope et al., *Efficiently Scaling Transformer Inference* (2022).

<a id="model-offloading-and-weight-streaming"></a>
### Model Offloading and Weight Streaming

**Family:** Systems › Memory management  
**Maturity:** Specialized  
**Covers:** model offloading, weight streaming, CPU offload, NVMe offload, layer offloading, activation offload, ZeRO-Inference, parameter streaming, memory swap

**What it does:** Keeps some weights, KV-cache state, or activations in host RAM or storage and moves them to the accelerator when needed. Weight streaming loads parameter slices or layers just in time for computation.

**Improves:** Model capacity on limited GPU memory. A model too large for VRAM can still run, especially for low-throughput local use, by paging weights from CPU memory or fast storage.

**Makes worse:** Speed and system complexity. PCIe or storage transfers are much slower than GPU memory, so offloading can make decode severely bandwidth-bound. Managing transfers without stalling compute requires double buffering, pinned memory, and careful scheduling; host RAM and disk capacity also become limits.

**Pros:**
- Lets large models run on smaller or cheaper accelerators.
- Useful when latency is less important than fitting a model locally or increasing batch capacity for a small active part.

**Cons:**
- Transfer bandwidth can reduce tokens per second by large factors.
- Pinning, prefetching, and failure recovery add significant engineering burden.

**Full description:** Offloading moves tensors out of device memory and brings them back on demand. Activation offloading frees GPU memory during training or serving by storing intermediate tensors in host RAM. Weight offloading keeps cold layers or parameters on the CPU and transfers them layer by layer. Weight streaming is a stricter form in which only a slice of weights is resident at a time, which is useful when model size exceeds total GPU plus host memory and storage must supply the rest. These methods trade memory for bandwidth: each token may require reading weights over PCIe or storage, which is orders of magnitude slower than HBM. Prefetching the next layer while computing the current one can hide part of the transfer only if the compute is long enough. Quantization, smaller models, or multi-GPU sharding often provide a better speed-capacity trade-off when performance matters. Measure end-to-end tokens per second, PCIe utilization, host memory pressure, and whether transfers overlap compute. Offloading is a capacity tool, not a throughput optimization.

**Use it when:** The model must run with more parameters than fit in accelerator memory and slow or batch latency is acceptable.

**Avoid it when:** Interactive latency matters, high throughput is required, or faster storage and enough host RAM do not exist to sustain the movement.

**See also:** [GPU Memory Pool and Pinned Host Memory](#gpu-memory-pool-and-pinned-host-memory); [Model Sharding and Multi-GPU Serving](#model-sharding-and-multi-gpu-serving); [HBM](#high-bandwidth-memory); [PagedAttention](#paged-attention)

**Sources:** Aminabadi et al., *DeepSpeed-Inference: Enabling Efficient Inference of Transformer Models at Unprecedented Scale* (2022); Hugging Face, *Accelerate Big Model Inference Documentation*.

<a id="tensor-parallelism"></a>
### Tensor Parallelism

**Family:** Systems › Distributed execution  
**Maturity:** Established  
**Covers:** tensor parallelism, intra-layer parallelism, Megatron tensor parallel, column parallel, row parallel, tensor parallel group, sharded matrix multiply

**What it does:** Splits individual matrix multiplications across devices. Column-parallel layers split output features, row-parallel layers split input features, and an all-reduce or all-gather combines partial results.

**Improves:** Single-request latency and model capacity within a fast interconnect domain. Each device stores and computes only a slice of each layer, so a large layer can use several GPUs' memory bandwidth and arithmetic units.

**Makes worse:** Communication overhead and topology sensitivity. Almost every layer needs a collective, so slow links or many small messages can dominate. Attention heads and hidden dimensions must divide evenly across ranks, and tensor-parallel groups are usually kept within a single node for good performance.

**Pros:**
- Efficiently serves large models that do not fit on one GPU.
- Uses high-bandwidth intra-node links to reduce per-request latency.

**Cons:**
- Frequent collectives make cross-node scaling expensive.
- Constrains model dimensions and adds numerical variation from partial reductions.

**Full description:** In Megatron-style tensor parallelism, a feed-forward layer's first matrix is split by columns across GPUs. Each GPU computes a slice of the intermediate activation. The second matrix is split by rows so each GPU multiplies its slice and produces a partial output; an all-reduce sums those partials. Attention heads can be partitioned similarly, with each rank computing a subset of heads and the output projection combining them. This keeps each GPU busy on a slice of the layer and reduces the weight and KV-cache memory per device. The cost is a collective in the forward pass and another in the backward pass during training. Latency depends on message size and link speed, so high-bandwidth NVLink or NVSwitch domains are the natural place to run tensor-parallel groups. Typical serving deployments use two, four, or eight GPUs per group and replicate the group across nodes. If a model dimension does not divide cleanly, padding or uneven shards add waste. Benchmark per-request latency and collective time, and remember that more tensor-parallel ranks do not always reduce latency because communication grows with rank count.

**Use it when:** A model or layer is too large for one device, or intra-node GPUs are available to cut single-request latency while collective cost stays low.

**Avoid it when:** Devices are connected only by slow links across nodes, or when high-throughput replicated serving would be simpler and just as effective.

**See also:** [Collective Communication](#collective-communication); [Pipeline Parallelism](#pipeline-parallelism); [NVLink, NVSwitch, and PCIe](#nvlink-nvswitch-pcie); [Model Sharding and Multi-GPU Serving](#model-sharding-and-multi-gpu-serving)

**Sources:** Shazeer et al., *Megatron-LM* (2019); Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* (2021).

<a id="pipeline-parallelism"></a>
### Pipeline Parallelism

**Family:** Systems › Distributed execution  
**Maturity:** Established  
**Covers:** pipeline parallelism, pipeline stages, micro-batching, pipeline bubble, GPipe, PipeDream, 1F1B schedule, interleaved pipeline, pipeline flush, activation checkpointing across stages

**What it does:** Splits the model's layers into stages on different devices and streams micro-batches through them. While stage one processes one micro-batch, stage two can process an earlier one.

**Improves:** Model capacity across devices with less communication than tensor parallelism. Stages exchange only activations at boundaries rather than a collective at every layer, which makes pipeline parallelism more suitable across slower links or nodes.

**Makes worse:** Pipeline bubbles and latency. Filling and draining the pipeline leaves idle time, especially when the number of micro-batches is small relative to stages. A slow stage stalls every other stage, and storing activations for in-flight micro-batches costs memory.

**Pros:**
- Scales model depth across GPUs with modest point-to-point communication.
- Can be combined with data and tensor parallelism.
- Micro-batching improves utilization for throughput-oriented workloads.

**Cons:**
- Pipeline bubbles waste compute, and the effect is worse for latency-sensitive single requests.
- Stage imbalance and memory limits require careful partition planning.

**Full description:** A model is divided into contiguous layer blocks, each placed on a separate device. A batch is split into micro-batches. In the simplest schedule, all micro-batches pass through stage 1, then stage 2, and so on, which is easy but leaves a large bubble while the first stage runs alone. Pipelined schedules interleave forward and backward work so stages stay busy. GPipe uses a fill-drain schedule with gradient accumulation; PipeDream and 1F1B schedules reduce activation memory by starting backward passes earlier. The pipeline bubble fraction depends on the number of stages and micro-batches: with one micro-batch, only one stage is active at a time, so latency is no better than running layers sequentially. Pipeline parallelism is therefore usually a throughput technique, not a way to speed up a single small request. Stage assignment must balance compute, parameter memory, and activation memory; embedding and output layers may be much larger or smaller than a Transformer block. Measure bubble fraction, stage utilization, activation memory, and pipeline stalls. Combine with tensor parallelism inside stages when a single stage is still too large for one device.

**Use it when:** The model is too deep for one device or node and you need more device memory with lower communication than tensor parallelism, especially for throughput workloads.

**Avoid it when:** You optimize single-request latency, have too few micro-batches to fill the pipeline, or stages would be badly unbalanced.

**See also:** [Tensor Parallelism](#tensor-parallelism); [Data Parallelism](#data-parallelism); [Collective Communication](#collective-communication); [Model Sharding and Multi-GPU Serving](#model-sharding-and-multi-gpu-serving)

**Sources:** Huang et al., *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism* (2019); Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* (2021); Narayanan et al., *PipeDream: Generalized Pipeline Parallelism for DNN Training* (2019).

<a id="data-parallelism"></a>
### Data Parallelism

**Family:** Systems › Distributed execution  
**Maturity:** Established  
**Covers:** data parallelism, distributed data parallel, replica training, gradient synchronization, all-reduce training, batch parallelism, synchronous data parallel

**What it does:** Replicates the model on several workers and gives each worker a different slice of the batch. Gradients are synchronized so replicas apply the same update, or serving replicas handle separate requests independently.

**Improves:** Training throughput and serving capacity. With large-enough per-worker batches, data parallelism scales almost linearly for many workloads and requires little model code change.

**Makes worse:** Memory redundancy and communication. Every worker holds a full model copy and optimizer state during training, and gradient all-reduce grows with model size and rank count. Very large global batches can hurt convergence, while tiny per-worker batches waste device capacity.

**Pros:**
- Simplest way to use many accelerators for independent data or requests.
- Works with most models and frameworks without partitioning the network.

**Cons:**
- Duplicates weights and optimizer state on every worker, which limits model size.
- Global batch size and gradient synchronization can become bottlenecks.

**Full description:** In synchronous data-parallel training, each of `N` workers computes gradients on its own mini-batch. An all-reduce sums the gradients, and every worker applies the same optimizer step, so replicas stay identical. Effective batch size grows with `N` times the per-worker batch, which may require learning-rate changes and warmup. Gradient bucketing and overlapping all-reduce with backward computation hide some communication, but the largest layers still exchange millions or billions of values per step. Pure data parallelism cannot train a model that does not fit on one device because each worker stores a full copy of parameters, gradients, and optimizer state. ZeRO and FSDP address this by sharding those states across the data-parallel group. In inference, data parallelism simply means running independent model replicas behind a router; each handles separate requests with no per-token synchronization. Choose data parallelism when throughput matters and the model fits per device with room for activations. Measure scaling efficiency, communication fraction, and per-step time; if scaling flattens, the bottleneck may be an all-reduce or a straggler rather than the model.

**Use it when:** The model fits on each device and you want to scale training throughput or serve independent requests across replicas with minimal code changes.

**Avoid it when:** The model or optimizer state does not fit per device, or the global batch would be too large for stable optimization without other parallelism.

**See also:** [Distributed Data Parallel (DDP)](#distributed-data-parallel); [ZeRO and FSDP](#zero-fsdp); [Serving Load Balancing](#serving-load-balancing); [Collective Communication](#collective-communication)

**Sources:** Li et al., *PyTorch Distributed: Experiences on Accelerating Data Parallel Training* (2020); Goyal et al., *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour* (2017).

<a id="sequence-context-parallelism"></a>
### Sequence and Context Parallelism

**Family:** Systems › Distributed execution  
**Maturity:** Specialized  
**Covers:** sequence parallelism, context parallelism, Sequence / Context Parallelism, ring attention, ring attention with blockwise transformers, DeepSpeed-Ulysses, sequence-parallel attention, long-context parallelism

**What it does:** Splits a long sequence across devices. Each device holds a chunk of tokens and computes its local query, key, and value blocks; attention exchanges keys and values in a ring or all-to-all pattern so every chunk can attend to the full context.

**Improves:** Long-context training and inference. Sequence parallelism reduces per-device activation memory for long documents, and ring attention can overlap blockwise attention computation with communication, scaling context length across devices.

**Makes worse:** Load balance and communication complexity. Causal attention is triangular, so naive chunking can give early positions much more work than late ones, and KV exchange grows with context length. Sequence splits must coordinate with tensor and data parallelism, and attention kernels need careful masking and ordering.

**Pros:**
- Makes very long contexts fit in aggregate device memory.
- Allows compute and communication to overlap in blockwise ring schedules.

**Cons:**
- Complex distributed attention kernels and load-balancing issues.
- Communication volume grows with sequence length and model dimension.

**Full description:** Standard attention computes interactions among all tokens, so activation and score memory grows with sequence length. Context parallelism splits the sequence dimension across ranks. In ring attention, each rank holds a query block and a key/value block. Ranks pass key/value blocks around a ring; each rank computes attention between its local queries and the received blocks, accumulating the softmax statistics online. After enough steps, every query has attended to every key. The computation of one block can overlap with sending the next block, which hides communication behind attention math. Ulysses-style sequence parallelism instead splits attention heads or uses all-to-all to reorganize data so each rank can process a subset of heads over the full sequence. Both approaches are combined with data and tensor parallelism in long-context training. The main challenges are balancing causal work, preserving exact masking, managing memory for KV blocks, and keeping communication within fast interconnect domains. Measure per-rank work imbalance, communication overlap, and long-context latency or throughput.

**Use it when:** Sequence length exceeds what one device can hold or efficiently process, and you have fast interconnects and distributed attention support.

**Avoid it when:** Context lengths fit on one device, or communication would make long-context steps slower than using smaller contexts or retrieval.

**See also:** [Collective Communication](#collective-communication); [Tensor Parallelism](#tensor-parallelism); [Model Sharding and Multi-GPU Serving](#model-sharding-and-multi-gpu-serving); [Roofline Model](#roofline-model)

**Sources:** Liu, Zaharia & Abbeel, *Ring Attention with Blockwise Transformers for Near-Infinite Context* (2023); Jacobs et al., *DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models* (2023).

<a id="expert-parallelism"></a>
### Expert Parallelism

**Family:** Systems › Distributed execution  
**Maturity:** Established  
**Covers:** expert parallelism, expert parallel, MoE parallelism, all-to-all token dispatch, expert placement, expert replication, wide expert parallelism, EPLB

**What it does:** Distributes Mixture-of-Experts layers across devices. A router sends each token to the devices that hold its selected experts; an all-to-all exchanges tokens, experts process their assigned tokens, and a second all-to-all returns results.

**Improves:** Model capacity without proportionally increasing per-token compute. Each device stores a subset of experts, and only selected experts run, so sparse MoE models can have many more total parameters than dense models at similar active compute.

**Makes worse:** Communication and load imbalance. All-to-all traffic grows with token count, hidden size, and number of selected experts; hot experts can overload one device while others sit idle. Uneven token routing, dropped tokens, and capacity limits can hurt quality and tail latency.

**Pros:**
- Scales MoE parameter count across many devices.
- Allows sparse models to use more total capacity while activating only a small subset per token.

**Cons:**
- All-to-all dispatch and combine overhead can dominate small batches or slow links.
- Dynamic routing makes load balancing and capacity planning difficult.

**Full description:** In a dense model, tensor parallelism splits every layer. In an MoE layer, experts are independent feed-forward networks, so expert parallelism assigns different experts to different devices. For each token, the router selects top-k experts. The runtime groups tokens by destination, sends them through an all-to-all collective, runs each expert on its local tokens, and sends outputs back to the original devices. DeepSeek-style systems combine this with shared experts and auxiliary or auxiliary-free load balancing. Several issues decide performance. First, the all-to-all must be efficient; small tokens and cross-node links add latency. Second, routing must balance tokens across experts; otherwise a few hot experts become stragglers, and capacity factors may drop tokens. Third, expert placement matters; replicating hot experts or moving them between devices can reduce imbalance. In serving, decode batches may have too few tokens to amortize all-to-all cost, so expert parallelism is often combined with tensor parallelism inside a node or used at large batch sizes. Measure per-expert token counts, dropped tokens, all-to-all time, and load-balancing loss during training.

**Use it when:** You train or serve a sparse MoE model whose total expert parameters exceed one device or whose experts must be spread across a cluster.

**Avoid it when:** Batches are small, interconnect is slow, or routing is so imbalanced that replicas or a dense model would be simpler and faster.

**See also:** [Batched, Grouped, and Persistent GEMM](#batched-grouped-and-persistent-gemm); [Tensor Parallelism](#tensor-parallelism); [Collective Communication](#collective-communication); [Model Sharding and Multi-GPU Serving](#model-sharding-and-multi-gpu-serving)

**Sources:** Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer* (2017); Fedus, Zoph & Shazeer, *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity* (2022).

<a id="zero-fsdp"></a>
### ZeRO and FSDP

**Family:** Systems › Distributed training  
**Maturity:** Established  
**Covers:** ZeRO, Zero Redundancy Optimizer, ZeRO stages, ZeRO-1, ZeRO-2, ZeRO-3, ZeRO-Offload, FSDP, Fully Sharded Data Parallel, parameter sharding, optimizer state sharding, gradient sharding

**What it does:** Removes redundant copies of training state across data-parallel workers. ZeRO partitions optimizer states, gradients, and parameters in stages; FSDP shards parameters, gradients, and optimizer state and all-gathers parameters layer by layer during forward and backward passes.

**Improves:** Memory capacity. A model whose full training state does not fit on one GPU can be trained across several GPUs by storing only a shard of each tensor on each rank and materializing full parameters temporarily when needed.

**Makes worse:** Communication and implementation complexity. All-gather and reduce-scatter add collective traffic, and offloading to CPU or storage adds transfer latency. Many small tensors fragment communication unless they are bucketed, and checkpoint formats must match the sharded layout.

**Pros:**
- Makes large-model training practical on clusters without requiring full model replicas per GPU.
- Can be combined with tensor and pipeline parallelism.

**Cons:**
- Adds collectives and memory spikes during parameter materialization.
- Tuning bucket sizes, sharding strategy, and offload is complex.

**Full description:** Data parallelism replicates parameters, gradients, and optimizer state on every GPU. For a model with billions of parameters, that duplication wastes memory. ZeRO, introduced with DeepSpeed, removes it in stages. Stage 1 shards optimizer states across data-parallel ranks; stage 2 also shards gradients; stage 3 shards parameters themselves. Each rank gathers the parameters needed for a layer, computes, and frees or re-shards them. PyTorch FSDP follows a similar idea: parameters are kept sharded, all-gathered before a module runs, and reduce-scattered after backward. This lowers per-GPU memory and lets engineers trade communication for capacity. Offload variants move optimizer or parameter state to CPU memory. The main performance factors are bucket size, overlap of communication with compute, and whether the model is also sharded by tensor or pipeline parallelism. Small layers can produce inefficient tiny collectives, so frameworks flatten and group parameters. Evaluate throughput and peak memory together, and test checkpoint saving and loading carefully, because a sharded checkpoint differs from a single-file checkpoint.

**Use it when:** The model plus optimizer state does not fit per GPU, but the cluster has enough aggregate memory and interconnect bandwidth for frequent parameter gathering.

**Avoid it when:** The model already fits comfortably per device, or when insufficient network bandwidth would make parameter gathering slower than simple data parallelism.

**See also:** [Distributed Data Parallel (DDP)](#distributed-data-parallel); [Data Parallelism](#data-parallelism); [Collective Communication](#collective-communication); sharded checkpointing

**Sources:** Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* (2020); Zhao et al., *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel* (2023).

<a id="distributed-data-parallel"></a>
### Distributed Data Parallel (DDP)

**Family:** Systems › Distributed training  
**Maturity:** Established  
**Covers:** Distributed Data Parallel, DDP, torch DDP, gradient bucketing, all-reduce backward, replica synchronization, local gradient accumulation

**What it does:** Runs a full model replica on each worker and synchronizes gradients across workers during backward propagation. Each replica starts with the same weights and applies the same averaged update.

**Improves:** Training throughput with minimal model code changes. DDP overlaps gradient all-reduce with backward computation by bucketing gradients and launching communication as buckets become ready.

**Makes worse:** Memory redundancy and sensitivity to communication. Each worker stores a full model, gradients, and optimizer state, so DDP alone cannot train models that do not fit per device. Slow ranks and network congestion reduce scaling efficiency, and very small per-rank batches may underutilize accelerators or hurt optimization.

**Pros:**
- Simple programming model: write single-device code and let DDP replicate it.
- Communication can overlap with backward computation.

**Cons:**
- Duplicates full training state on every GPU.
- Scaling depends on interconnect bandwidth and balanced per-rank work.

**Full description:** PyTorch DDP wraps a model and registers gradient hooks. During backward, gradients become ready in reverse layer order. DDP groups them into buckets, then launches all-reduce for a bucket as soon as all its gradients are available. While communication runs on one stream, backward computation continues on another. After the optimizer step, all replicas remain in sync because they received the same summed gradients and started from the same parameters. The effective batch is the per-rank batch times the number of ranks. If that global batch becomes large, learning rates and schedules may need adjustment. DDP assumes every rank runs the same graph and step; model code with rank-dependent control flow can hang. Uneven inputs or a straggler cause all-reduce to wait. Use gradient accumulation to increase effective batch size without increasing per-rank memory, and use ZeRO or FSDP when full replicas do not fit. Benchmark scaling efficiency against per-rank work and inspect communication overlap; a DDP job that stops scaling often has a network, bucket-size, or input-pipeline bottleneck.

**Use it when:** The model fits on each GPU, data is plentiful, and you want a simple, well-supported way to scale training throughput across replicas.

**Avoid it when:** A full model replica plus gradients and optimizer state does not fit per device, or rank workloads are too small to keep accelerators busy.

**See also:** [Data Parallelism](#data-parallelism); [ZeRO and FSDP](#zero-fsdp); [Collective Communication](#collective-communication); [InfiniBand and RDMA](#infiniband-rdma)

**Sources:** Li et al., *PyTorch Distributed: Experiences on Accelerating Data Parallel Training* (2020); PyTorch, *DistributedDataParallel Documentation*.

<a id="latency-metrics-ttft-tpot"></a>
### Latency Metrics: TTFT and TPOT

**Family:** Systems › Serving metrics  
**Maturity:** Established  
**Covers:** time to first token, TTFT, time per output token, TPOT, inter-token latency, ITL, end-to-end latency, throughput vs latency, percentile latency, p50, p95, p99

**What it does:** Splits LLM response latency into time to first token, which covers queueing and prefill, and time per output token or inter-token latency, which tracks streaming decode. End-to-end latency adds output tokens times decode time plus network overhead.

**Improves:** Diagnosis and user-experience measurement. TTFT captures responsiveness when a request starts; TPOT captures smoothness while text streams. Percentile reporting reveals tail behavior that averages hide.

**Makes worse:** Single-number comparisons. A service can have low average TPOT but poor p99 latency under bursts, or fast TTFT with slow generation because it admits few requests. Batch size and scheduling change these metrics together, so improving one often worsens another.

**Pros:**
- Separates prompt-processing performance from token-generation performance.
- Directly reflects what users experience in chat and streaming applications.
- Percentiles expose overload and scheduling problems.

**Cons:**
- Depends heavily on prompt length, output length, batch size, and arrival rate.
- Requires careful load-generation and percentile reporting to compare services fairly.

**Full description:** Time to first token measures from request arrival until the first output token reaches the client. It includes network delay, queue wait, tokenization, prefill, and sampling. Time per output token is the interval between successive streamed tokens during decode, often averaged over a response; inter-token latency measures the same concept in streaming systems. End-to-end latency is approximately TTFT plus `(output_tokens - 1) × TPOT`, plus finalization overhead. Mean values can hide severe tail latency. Services should report p50, p95, and p99 by request class and input or output length bucket. Throughput, such as total output tokens per second across the service, often rises with larger batches while TPOT gets worse, so an optimization that raises throughput may hurt interactive users. Benchmark with open-loop or realistic arrival patterns; a closed-loop generator that waits for each response can understate queueing. State the exact definitions in reports, because some tools exclude queue time or measure first-token arrival on the server rather than at the client.

**Use it when:** You define service-level objectives, tune batching and scheduling, or compare serving engines and hardware for interactive workloads.

**Avoid it when:** You report only mean latency or aggregate throughput; those summaries can hide the tail behavior users actually experience.

**See also:** [Prefill and Decode](#prefill-and-decode); [Goodput and Service-Level Objectives](#goodput-slo); [Continuous Batching](#continuous-batching); [Disaggregated Prefill and Decode](#disaggregated-prefill-decode)

**Sources:** MLCommons, *MLPerf Inference Benchmark Documentation*; NVIDIA, *TensorRT-LLM Benchmarking Documentation*; vLLM, *Benchmarking Documentation*.

<a id="goodput-slo"></a>
### Goodput and Service-Level Objectives

**Family:** Systems › Serving metrics  
**Maturity:** Established  
**Covers:** goodput, throughput, service-level objective, SLO, service-level agreement, SLA, latency target, error budget, accepted-request throughput, useful throughput, capacity planning

**What it does:** Throughput counts all work completed per unit time; goodput counts only work that meets the service-level objective, such as a TTFT or TPOT target for requests of a given class. An SLO states that target and its measurement window.

**Improves:** Capacity and tuning decisions. Goodput aligns optimization with user-visible success: a configuration that processes more tokens but violates latency targets on many requests is not actually better.

**Makes worse:** Comparison and forecasting. Goodput depends on the SLO definition, traffic mix, arrival pattern, and whether failed or rejected requests count. Raising load can increase raw throughput while lowering goodput once queues and timeouts grow; a strict SLO may make capacity look expensive even when hardware is well used.

**Pros:**
- Directly reflects useful service under explicit latency and reliability targets.
- Encourages reporting tail latency, errors, and rejected requests alongside token rate.
- Helps compare scheduling, batching, and hardware choices under realistic traffic.

**Cons:**
- Hard to compare across teams if SLO definitions and traffic mixes differ.
- Can hide efficiency problems if the SLO is loose enough that almost every request passes.

**Full description:** A service-level objective is a measurable target, for example: 95 percent of interactive requests receive a first token within 800 ms and every output token within 60 ms, measured over a rolling window. An error budget is the allowed amount of violation. Throughput counts completed tokens or requests regardless of whether they satisfy the target. Goodput counts only successful requests that meet the SLO, optionally weighted by token count. This distinction matters for LLM serving because increasing batch size or concurrency often raises raw token throughput while pushing p95 and p99 latency past the target. DistServe and similar systems use goodput under latency constraints as their optimization objective. To make goodput meaningful, define request classes, measurement points, timeout behavior, and how rejected requests are counted. Load-test with realistic input and output length distributions and arrival bursts. Report goodput over time together with TTFT, TPOT, error rate, and queue delay. Capacity planning should reserve headroom for tail events and failures; a system running at maximum raw throughput may have almost no goodput margin.

**Use it when:** You set production targets, evaluate serving configurations, or decide how much capacity to provision for an interactive LLM service.

**Avoid it when:** You use raw throughput alone to compare systems, or when the SLO is not defined precisely enough to measure consistently.

**See also:** [Latency Metrics: TTFT and TPOT](#latency-metrics-ttft-tpot); [Request Admission Control](#request-admission-control); [Disaggregated Prefill and Decode](#disaggregated-prefill-decode); [Serving Load Balancing](#serving-load-balancing)

**Sources:** Zhong et al., *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving* (2024); Google, *Site Reliability Engineering* (2016); MLCommons, *MLPerf Inference Benchmark Documentation*.

<a id="batch-inference"></a>
### Batch Inference

**Family:** Serving › Inference workloads  
**Maturity:** Established  
**Covers:** batch inference, offline inference, batch scoring, batch prediction, bulk inference, asynchronous inference jobs, throughput-oriented serving

**What it does:** Collects many requests into a job, runs them against a model on shared workers without requiring an immediate reply, and writes the outputs to storage for later use.

**Improves:** Accelerator utilization and cost per item improve through large batches, flexible scheduling, and retries. It also separates heavy workloads from interactive traffic and allows long jobs to use cheaper capacity.

**Makes worse:** Adds queue delay and stale predictions. Partial failures, retries, ordering, data retention, and very large inputs complicate job management, and the model may change between submission and completion unless versions are pinned.

**Pros:**
- Uses compute more efficiently than serving each request interactively.
- Lets failures retry without blocking users and scales to large datasets.

**Cons:**
- Results arrive late, so it is unsuitable for chat or live decisions.
- Inputs and outputs need storage, access control, and retention rules.

**Full description:** Batch inference is the offline mode of model serving. A producer submits a file or request list; a scheduler groups items into batches, runs prefill and decode on model workers, and writes predictions with identifiers. The objective is throughput and cost per item, not latency. Jobs often support checkpointing, retries, priority, and partial progress. Use it for evaluation, enrichment, document processing, backfills, and periodic reports. Avoid it for interactive agents or decisions that need fresh data. Pin model, prompt, tokenizer, and tool versions with the job so results are reproducible. Validate output counts and error records, and delete sensitive data on a defined schedule.

**Use it when:** You need many predictions and can wait for results, or want to use spare capacity for large jobs.

**Avoid it when:** A user is waiting for the answer or the decision depends on data that changes within seconds.

**See also:** [Continuous Batching](#continuous-batching), [Serving Load Balancing](#serving-load-balancing), [Latency Metrics: TTFT and TPOT](#latency-metrics-ttft-tpot)

**Sources:** Amazon Web Services, *Amazon Bedrock batch inference documentation*; Google Cloud, *Batch prediction documentation*.


