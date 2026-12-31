# Reading paths

Use the [Master index](../INDEX.md) to browse all 1,181 entries. The paths below are short routes through the material for different goals. Each path lists files in a useful order; follow individual entry links from the index or from each file.

## New to AI internals

Read these files in order:

1. [Foundations](../dictionary/01-foundations.md) — neurons, layers, activations, normalization, and positional information.
2. [Transformers, SSM, and MoE](../dictionary/03-transformers-ssm-moe.md) — the default architecture family and its main alternatives.
3. [Attention and Memory](../dictionary/04-attention-memory.md) — how context is mixed, cached, and extended.
4. [Training](../dictionary/09-training-optimization.md) — how parameters actually change.
5. [Decoding and Compression](../dictionary/11-decoding-quantization-compression.md) — how a trained model produces output and becomes cheaper to run.
6. [Evaluation and Interpretability](../dictionary/13-reasoning-agents-evaluation.md) — how to tell whether it works and why.

When a term is unfamiliar, check its **Family** and **Maturity** fields first. Then read **What it does** and **Makes worse** before the details.

## Building or fine-tuning an LLM application

1. [Transformers and MoE](../dictionary/03-transformers-ssm-moe.md) — architecture choices and their costs.
2. [Attention and Memory](../dictionary/04-attention-memory.md) — context limits, KV caches, and memory options.
3. [Training](../dictionary/09-training-optimization.md) and [Adaptation/RL](../dictionary/10-regularization-adaptation-rl.md) — scaling laws, compute-optimal training, SFT, LoRA, multi-task learning, model editing, preference tuning, and RLHF/RLVR trade-offs.
4. [Decoding and Quantization](../dictionary/11-decoding-quantization-compression.md) — sampling, structured outputs, speculative decoding, quantization, and pruning.
5. [Serving and Parallelism](../dictionary/12-kernels-serving.md) — latency, throughput, batch inference, batching, and hardware constraints.
6. [Reasoning, Agents, and RAG](../dictionary/13-reasoning-agents-evaluation.md) plus [Retrieval and Data](../dictionary/16-retrieval-data-robotics.md) — tool use, retrieval, and agent loops.
7. [Modern Extensions](../dictionary/18-modern-extensions.md) — reasoning-era training, context engineering, LLM-as-a-judge, and agent protocols.
8. [AI Externals: Knowledge and Graphs](../dictionary/19-ai-externals-knowledge-graphs.md) and [AI Externals: Runtime and Sidecars](../dictionary/20-ai-externals-runtime-sidecars.md) — GraphRAG, graph knowledge, memory layers, sidecars, gateways, and observability.

## AI externals: graph knowledge, memory, and sidecars

1. [AI Externals: Knowledge, Graphs, and GraphRAG](../dictionary/19-ai-externals-knowledge-graphs.md) — start with AI Externals, Graph Knowledge, GraphRAG, LazyGraphRAG, LightRAG, HippoRAG, Graphiti, RAPTOR, Think-on-Graph, StructRAG, KAG, G-Retriever, Text-to-SQL, JSON-LD, SKOS, RDF-star, Coreference Resolution, OpenIE, Ontology Learning, Enterprise Search, Data Connector, and GraphRAG evaluation.
2. [AI Externals: Runtime, Memory, Sidecars, and the Surrounding Stack](../dictionary/20-ai-externals-runtime-sidecars.md) — read Memory Layer, Memory Sidecar, J-Space (Ambiguous Term), Sidecar (AI Architecture), AI Gateway, MCP Gateway, Web Search Tool, Web Fetch and Crawl Tool, OAuth and OIDC for Agents, Workload Identity, Token Exchange and On-Behalf-Of Delegation, Agent Control Plane, Agent Skills, LLM Observability, and AGENTS.md.
3. [Attention and Memory](../dictionary/04-attention-memory.md) and [Retrieval, Data, and Robotics](../dictionary/16-retrieval-data-robotics.md) — the in-model and retrieval foundations that external systems wrap.
4. [Alignment, Safety, Security, and Privacy](../dictionary/17-alignment-safety-security.md) — prompt injection, memory poisoning, tool permissions, sandboxing, and trust boundaries for external components.
5. [Modern Extensions](../dictionary/18-modern-extensions.md) — MCP, A2A, context engineering, and agentic RAG.

## Safety, security, and governance

1. [Alignment, Safety, Security, and Privacy](../dictionary/17-alignment-safety-security.md) — start with outer/inner alignment, specification gaming, reward hacking, prompt injection, tool poisoning, excessive agency, least privilege, AI governance frameworks, system cards, AI impact assessment, datasheets for datasets, and AI bill of materials.
2. [Adaptation and RL](../dictionary/10-regularization-adaptation-rl.md) — how RLHF, RLAIF, Constitutional AI, and RL shape behavior.
3. [Reasoning, Agents, and Evaluation](../dictionary/13-reasoning-agents-evaluation.md) — benchmarks, calibration, fairness and bias evaluation, evaluation statistical uncertainty, emergent abilities, agent trajectory evaluation, interpretability, agent guardrails, and failure modes.
4. [Modern Extensions](../dictionary/18-modern-extensions.md) — evaluation awareness-adjacent methods, LLM judges, benchmark contamination, and capability elicitation.
5. [Systems and Serving](../dictionary/12-kernels-serving.md) — isolation, monitoring, resource limits, and denial-of-service costs that affect security controls.

## Performance, hardware, and deployment

1. [Serving and Parallelism](../dictionary/12-kernels-serving.md) — GPU/TPU execution, roofline, MFU, memory bandwidth, collectives, batching, and latency metrics.
2. [Attention and Memory](../dictionary/04-attention-memory.md) — FlashAttention, KV-cache methods, and context costs.
3. [Decoding and Compression](../dictionary/11-decoding-quantization-compression.md) — sampling, speculative decoding, quantization, pruning, and distillation.
4. [Transformers and MoE](../dictionary/03-transformers-ssm-moe.md) — sparse experts, routing, and alternative sequence models.
5. [Modern Extensions](../dictionary/18-modern-extensions.md) — sparse attention, hybrid architectures, and tool/agent serving considerations.

Always measure on your own model, hardware, batch size, input length, output length, and precision. A technique that is faster in a paper can be slower after kernel overhead, routing imbalance, or memory pressure.

## Agents, tools, and retrieval

1. [Retrieval, Data, and Robotics](../dictionary/16-retrieval-data-robotics.md) — retrieval indexes, reranking, parent-child retrieval, binary quantization, chunking, active learning, weak supervision, data labeling, data lineage, and control.
2. [Reasoning, Agents, and Evaluation](../dictionary/13-reasoning-agents-evaluation.md) — ReAct, planning, tool calling, RAG variants, agent memory, planners, critics, multi-agent patterns, self-improving agents (Gödel Machine, DGM, Hyperagents, ADAS), Voyager, DreamCoder, FunSearch, AlphaEvolve, model stitching, TransLatent, and agent trajectory evaluation.
3. [Attention and Memory](../dictionary/04-attention-memory.md) — KV cache, vector memory, context packing, and memory write/eviction policies.
4. [Modern Extensions](../dictionary/18-modern-extensions.md) — MCP, A2A, context engineering, compaction, subagents, structured outputs, and agent evaluation.
5. [Alignment, Safety, Security, and Privacy](../dictionary/17-alignment-safety-security.md) — prompt injection, tool poisoning, excessive agency, memory poisoning, tool permissions, sandboxing, and human approval gates.
6. [AI Externals: Runtime and Sidecars](../dictionary/20-ai-externals-runtime-sidecars.md) and [Knowledge and Graphs](../dictionary/19-ai-externals-knowledge-graphs.md) — Agent Skills, MCP gateways, enterprise search, and data connectors.

## Classical ML, symbolic AI, and robotics

1. [Classical, Convolutional, and Recurrent Architectures](../dictionary/02-classic-conv-rnn.md) — what came before and still works in constrained settings.
2. [Classical Machine Learning](../dictionary/14-classical-ml.md) — trees, ensembles, clustering, dimensionality reduction, Bayesian methods, double descent, and calibration.
3. [Symbolic AI and Search](../dictionary/15-symbolic-search.md) — logic, rules, solvers, planning, cognitive architectures (Soar, case-based reasoning, version spaces), active inference, and optimization.
4. [Retrieval, Data, and Robotics](../dictionary/16-retrieval-data-robotics.md) — data pipelines, indexes, control, SLAM, and motion planning.
5. [Video, Robotics, 3D, and Science](../dictionary/06-video-robotics-3d-domains.md) — world models, robot policies, sim-to-real transfer, domain randomization, learning to rank, protein language models, neural fields, forecasting, and scientific ML.

## Interpretability and evaluation

1. [Reasoning, Agents, and Evaluation](../dictionary/13-reasoning-agents-evaluation.md) — metrics, benchmarks, calibration, fairness and bias evaluation, evaluation statistical uncertainty, emergent abilities, agent trajectory evaluation, probing, attribution, and sparse autoencoders.
2. [Modern Extensions](../dictionary/18-modern-extensions.md) — superposition, polysemanticity, circuits, induction heads, activation patching, lenses, steering vectors, and LLM-as-a-judge.
3. [Alignment, Safety, Security, and Privacy](../dictionary/17-alignment-safety-security.md) — dangerous-capability evaluation, evaluation awareness, red teaming, system cards, and monitoring.
4. [Training](../dictionary/09-training-optimization.md) — scaling laws, compute-optimal training, objectives, and data effects that often explain model behavior.
