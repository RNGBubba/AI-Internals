# Source map and coverage

This edition began with a 51-section seed inventory of AI terms. The seed list was a broad bullet inventory. This edition turns that coverage into canonical entries with full trade-off fields, adds missing areas, and generates a master index and JSON catalog.

## How the seed sections map to files

| Seed sections | Seed theme | File in this edition |
|---|---|---|
| 1–4 | Basic units, activations, normalization, position/order/sequence representation | [01-foundations.md](../dictionary/01-foundations.md) |
| 5–7 | Classic/associative/self-organizing networks, convolutional and spatial networks, recurrent and sequence networks | [02-classic-conv-rnn.md](../dictionary/02-classic-conv-rnn.md) |
| 8–10 | Transformer families and language-model layouts, state-space/linear-time alternatives, Mixture of Experts and conditional computation | [03-transformers-ssm-moe.md](../dictionary/03-transformers-ssm-moe.md) |
| 11–12 | Attention mechanisms, memory mechanisms inside and around models | [04-attention-memory.md](../dictionary/04-attention-memory.md) |
| 13–16 | Vision Transformers and visual representation learning, graph networks, multimodal/vision-language internals, audio and speech | [05-vision-graphs-multimodal-audio.md](../dictionary/05-vision-graphs-multimodal-audio.md) |
| 17–21 | Video/action/robotics/embodied AI, 3D and neural fields, time series/recommendation, scientific ML, bio-inspired and alternative networks | [06-video-robotics-3d-domains.md](../dictionary/06-video-robotics-3d-domains.md) |
| 22–25 | Autoregressive and likelihood generators, variational/latent models, GANs, diffusion/score/flow/consistency models | [07-generative-models.md](../dictionary/07-generative-models.md) |
| 26–27 | Tokenization/input encoding, representation learning and self-supervised objectives | [08-tokenization-representation.md](../dictionary/08-tokenization-representation.md) |
| 28–31 | Learning rules and gradients, optimizers, schedules, losses and objectives | [09-training-optimization.md](../dictionary/09-training-optimization.md) |
| 32–34 | Regularization/augmentation, pretraining/fine-tuning/PEFT/alignment adaptation, reinforcement learning | [10-regularization-adaptation-rl.md](../dictionary/10-regularization-adaptation-rl.md) |
| 35–37 | Decoding, quantization and reduced precision, pruning/sparsity/compression | [11-decoding-quantization-compression.md](../dictionary/11-decoding-quantization-compression.md) |
| 38–39 | GPU kernels/compilers/execution primitives, inference runtimes/serving/scheduling | [12-kernels-serving.md](../dictionary/12-kernels-serving.md) |
| 40–41 | Reasoning/problem-solving patterns, evaluation/calibration/interpretability | [13-reasoning-agents-evaluation.md](../dictionary/13-reasoning-agents-evaluation.md) |
| 42–44 | Classical supervised learning, unsupervised learning/clustering/dimensionality reduction, probabilistic models and uncertainty | [14-classical-ml.md](../dictionary/14-classical-ml.md) |
| 45–46 | Symbolic AI/neuro-symbolic systems, search/planning/optimization algorithms | [15-symbolic-search.md](../dictionary/15-symbolic-search.md) |
| 47–49 | Retrieval/vector-index internals, data/feature-pipeline internals, robotics/control internals | [16-retrieval-data-robotics.md](../dictionary/16-retrieval-data-robotics.md) |
| 50–51 | Distinctions/category mistakes and criteria for adding an internal | Integrated into the [entry standard](entry-standard.md), [README](../README.md), and entry **Family/Covers** fields |
| Further reading and source map | Architecture surveys, papers, classical ML/retrieval/control references | Expanded into per-entry **Sources** fields; see the note below |

## What was added beyond the seed list

The seed list was strong in architectures, training, inference, and classical ML. It had gaps in modern safety/security, reasoning-era training, agent protocols, systems fundamentals, interpretability, causal inference, and the external knowledge/runtime layer. Four expansion files cover the largest gaps:

- **[17-alignment-safety-security.md](../dictionary/17-alignment-safety-security.md)** covers outer and inner alignment, specification gaming, reward hacking, Goodhart's law, mesa-optimization, deceptive alignment, instrumental convergence, corrigibility, scalable oversight, AI debate, weak-to-strong generalization, AI control, red teaming, adversarial examples, jailbreaks, direct and indirect prompt injection, data poisoning, backdoors, model extraction, membership inference, model inversion, gradient leakage, differential privacy, DP-SGD, federated learning, secure aggregation, homomorphic encryption, secure multiparty computation, confidential computing, PII redaction, unlearning, watermarking, content provenance, safety classifiers, over-refusal, evaluation awareness, dangerous-capability evaluation, misuse uplift, structured access, canary tokens, least privilege, human approval, capability-based tool security, sandboxing, guardrails, memory poisoning defense, sycophancy, honesty/deception, situational awareness, model-weight security, and supply-chain controls.
- **[18-modern-extensions.md](../dictionary/18-modern-extensions.md)** covers modern reasoning training (RLVR, long CoT, test-time compute scaling, thinking budgets, latent reasoning, DAPO, GSPO, Dr. GRPO, REINFORCE++, on-policy distillation, agentic RL), agent protocols and context engineering (MCP, A2A, computer-use and browser-use agents, context compaction, subagents, handoffs, context rot, lost-in-the-middle, structured outputs), recent architecture ideas (hybrid SSM-attention, native sparse attention, NoPE, Byte Latent Transformer, tokenizer-free modeling, mixture of depths, large concept models), interpretability and evaluation additions (LLM-as-a-judge, pairwise arenas, pass@k, benchmark contamination, capability elicitation, superposition, polysemanticity, circuits, induction heads, activation patching, logit/tuned lenses, steering vectors, representation engineering, crosscoders, transcoders, attribution graphs, influence functions, model diffing), causal inference and bandits, and foundational omissions (bias–variance trade-off, empirical risk minimization, cross-validation, maximum likelihood, curse of dimensionality, no-free-lunch, model collapse, data flywheel, label noise).

- **[19-ai-externals-knowledge-graphs.md](../dictionary/19-ai-externals-knowledge-graphs.md)** covers AI externals, graph knowledge, property graphs, RDF and triple stores, JSON-LD, SKOS, RDF-star, SPARQL, SHACL, OWL, graph databases, entity resolution and linking, relation extraction, knowledge graph construction and curation, graph schema and ontology alignment, community detection, personalized PageRank, multi-hop graph retrieval, temporal knowledge graphs, hybrid graph–vector retrieval, graph query generation, Text-to-SQL, data catalogs, semantic layers, taxonomies and glossaries, document parsing, graph evaluation, GraphRAG, LazyGraphRAG, LightRAG, HippoRAG, Graphiti, RAPTOR, Think-on-Graph, StructRAG, KAG, G-Retriever, GraphRAG global/local/DRIFT search, community summaries, ontology-guided retrieval, graph memory, Cypher/GQL, knowledge graph fusion, coreference resolution, open information extraction, ontology learning, enterprise search, and data connectors.
- **[20-ai-externals-runtime-sidecars.md](../dictionary/20-ai-externals-runtime-sidecars.md)** covers memory layers and sidecars, virtual context management (MemGPT), memory streams, A-MEM, Mem0, session/checkpoint/artifact stores, agent workspaces, context engines, the ambiguous term J-Space (explicitly flagged as unverified), the sidecar pattern, AI gateways, MCP servers and gateways, tool gateways, retrieval sidecars, guardrail proxies, agent sidecars and runtimes, web search tools, web fetch and crawl tools, OAuth and OIDC for agents, workload identity, token exchange and on-behalf-of delegation, agent control planes, AI data planes, policy engines, credential brokers, egress proxies, rate limiters, model and prompt registries, evaluation harnesses, LLM observability, OpenTelemetry GenAI semantic conventions, AI cost observability, AGENTS.md, agent traces, agent task queues, and Agent Skills.

File 12 also adds systems fundamentals that were missing from the seed list: GPU/TPU execution basics, HBM and SRAM, memory bandwidth, arithmetic intensity, roofline analysis, MFU, NVLink, InfiniBand/RDMA, collective operations, sequence/context parallelism, pipeline micro-batching, ZeRO stages, TTFT, TPOT, goodput, service-level objectives, and power/cooling efficiency.

A later quality pass added more high-impact internals that were absent from the seed list: native multimodal models and monocular depth estimation (file 05); video diffusion models (file 06); ControlNet, DreamBooth, Textual Inversion, and diffusion image editing/inpainting (file 07); Q-learning/SARSA and generalized advantage estimation (file 10); and contextual retrieval and late chunking (file 16).

A coverage deep dive and its closure pass added 36 more entries across 12 files:

- **Architectures, training, and classical ML (files 03, 09, 10, 14):** MLP-Mixer, Kolmogorov–Arnold Networks, scaling laws, compute-optimal (Chinchilla) training, grokking, model editing (ROME/MEMIT), multi-task learning, and double descent.
- **Data, retrieval, and serving (files 08, 12, 16):** Matryoshka representation learning, batch inference, active learning, weak supervision, data labeling and annotation, parent-child retrieval, and binary quantization.
- **Evaluation and agents (files 13, 20):** fairness and bias evaluation, evaluation statistical uncertainty, emergent abilities, agent trajectory evaluation, and Agent Skills.
- **Robotics, science, and ranking (file 06):** sim-to-real transfer, domain randomization, protein language models, and learning to rank.
- **Safety, governance, and transparency (file 17):** AI governance frameworks, system cards, AI impact assessment, datasheets for datasets, AI bill of materials, excessive agency, and tool poisoning.
- **External knowledge (file 19):** coreference resolution, open information extraction, ontology learning, enterprise search, and data connectors.

A further research pass added 15 entries across files 13, 15, and 18:

- **Self-improvement and program discovery (file 13):** Gödel Machine, Darwin Gödel Machine, Hyperagents, Automated Design of Agentic Systems (ADAS), Voyager, DreamCoder and library learning, FunSearch, and AlphaEvolve.
- **Cross-model representation analysis (file 13):** model stitching and TransLatent.
- **Cognitive architectures and causal structure (files 15 and 18):** Soar, case-based reasoning, version spaces, active inference, and causal discovery.

## How names and variants are handled

The seed list used many names for closely related things: model generations, optimizer variants, normalization flavors, quantization formats, and research families. This edition uses three practices:

1. **Canonical entries** for concepts with distinct mechanisms or trade-offs.
2. **Covers fields** for aliases, version names, and minor variants grouped under a canonical entry.
3. **One global title/slug per canonical entry**, checked automatically, so a name does not get two competing definitions.

Every alias or variant listed in **Covers** is searchable in the Markdown files and in `catalog.json`. The catalog also gives every entry a stable `url` anchor, a family, maturity, full text fields, pros, cons, and a word count.

## Validation and regeneration

```bash
python3 scripts/validate_dictionary.py
python3 scripts/build_index.py
```

- `validate_dictionary.py` checks every entry for the required anchor, heading, fields, minimum depth, two or more pros/cons, a full description, a same-file link, sources, and placeholder text. It also checks global slug/title uniqueness and link targets.
- `build_index.py` regenerates [INDEX.md](../INDEX.md) and [catalog.json](../catalog.json). Do not edit those files by hand.

## Terminology note for AI externals

"AI externals" is a descriptive umbrella used by this dictionary, not a formal standards category. Standards bodies use terms such as AI system, provider, deployer, and third-party risk. "Sidecar," "context engine," "memory layer," and "agent control plane" are architecture patterns or vendor labels unless a specific standard is cited. `J-Space` has no verified standard AI meaning in the sources reviewed for this edition; its entry is a transparent disambiguation, not an invented definition. If you have the source that uses J-Space with a specific meaning, use that source and update the entry. See the [AI externals landscape](ai-externals-landscape.md) for the full standards-versus-labels breakdown and research caveats.

## Source notes

The seed list ended with a short list of surveys and documentation links. This edition keeps citations inside each entry instead of one shared bibliography, because a shared list makes it hard to tell which source supports which trade-off. Each **Sources** field names books, papers, standards, or official documentation that are appropriate starting points. Citations are intentionally conservative and do not include invented URLs, arXiv identifiers, or benchmark numbers. They are not a guarantee that every detail is current; verify primary sources before using a number in a design review or a safety case.
