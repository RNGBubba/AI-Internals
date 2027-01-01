# AI-Internals

**A giant, structured dictionary of AI internals: what each part does, what it improves, what it makes worse, and when to use it.**

**1,181 entries · 20 subject files · about 433,000 words · 5,000+ aliases and variants**

AI-Internals is a reference for engineers, researchers, students, auditors, and technical leaders who need to understand how AI systems work below the product surface. It covers model architectures, layers, training methods, memory systems, inference algorithms, serving systems, agents, self-improving agents, program discovery, external knowledge graphs, GraphRAG, sidecars, gateways, structured data access, agent skills, identity, governance, evaluation, safety, security, and the classical and symbolic methods that still sit inside real AI products.

Every entry follows the same structure so you can compare ideas quickly and see the trade-offs instead of only the marketing case.

## Start here

- **[Master index](INDEX.md)** — browse every entry by category or A–Z, with a one-line description and link.
- **[Mental model](docs/mental-model.md)** — how the pieces fit together from data to model to product.
- **[Reading paths](docs/reading-paths.md)** — guided routes for newcomers, LLM builders, safety reviewers, performance engineers, and agent developers.
- **[Source map](docs/source-map.md)** — how the original 51-section seed list maps into this edition and what new areas were added.
- **[AI externals landscape](docs/ai-externals-landscape.md)** — how external knowledge, GraphRAG, memory, sidecars, gateways, and control planes fit together, and which terms are standards versus research or vendor labels.
- **[Entry standard](docs/entry-standard.md)** — the exact format and quality rules for an entry.
- **[Contributing](CONTRIBUTING.md)** — how to add or correct an entry and run the checks.
- **[Machine-readable catalog](catalog.json)** — all entries as structured JSON for search tools, analysis, and downstream apps.

## What every entry contains

| Field | Question it answers |
|---|---|
| **Family** | What kind of internal is this, and where does it sit? |
| **Maturity** | Is it established, specialized, research-stage, or hardware-dependent? |
| **Covers** | Which aliases, model versions, and variants are grouped under this entry? |
| **What it does** | What happens inside the model or system? |
| **Improves** | What capability, quality, speed, stability, or cost gets better? |
| **Makes worse** | What gets more expensive, fragile, risky, or difficult? |
| **Pros** | Concrete reasons to choose it. |
| **Cons** | Concrete costs, limits, and failure modes. |
| **Full description** | The mechanism, where it sits, when to use it, and what to measure. |
| **Use it when / Avoid it when** | The decision boundary in practice. |
| **See also** | Related entries in the same file; the master index handles cross-file discovery. |
| **Sources** | Books, papers, standards, or official documentation used as starting points. |

## What is inside

| # | File | Entries | What it covers |
|---:|---|---:|---|
| 01 | [Foundations: Units, Activations, Normalization, and Position](dictionary/01-foundations.md) | 52 | Neurons, layers, residual and gated blocks, activation functions, normalization, positional encodings, sequence/order tools |
| 02 | [Classic, Convolutional, and Recurrent Architectures](dictionary/02-classic-conv-rnn.md) | 52 | Associative/self-organizing networks, CNNs and vision backbones, detection/segmentation, RNNs, LSTMs, GRUs, seq2seq, TCNs |
| 03 | [Transformers, State-Space Models, Linear Attention, and Mixture of Experts](dictionary/03-transformers-ssm-moe.md) | 62 | Transformer layouts, BERT/T5/GPT families, sparse/efficient Transformers, Mamba/SSM, RWKV/RetNet, TTT layers, MoE routing, MLP-Mixer, Kolmogorov–Arnold Networks |
| 04 | [Attention and Memory](dictionary/04-attention-memory.md) | 56 | Self/cross/multi-head attention, MQA/GQA/MLA, sparse and linear approximations, FlashAttention, memory types, KV cache, vector and graph memory |
| 05 | [Vision, Graphs, Multimodal, and Audio Internals](dictionary/05-vision-graphs-multimodal-audio.md) | 61 | ViT and visual SSL, GNNs and graph embeddings, native multimodal models, vision-language connectors, CLIP/SigLIP, JEPA, monocular depth, speech encoders, neural codecs, vocoders |
| 06 | [Video, Robotics, 3D, Scientific, and Bio-Inspired Internals](dictionary/06-video-robotics-3d-domains.md) | 60 | Video models and video diffusion, VLA/robot policies, sim-to-real transfer, domain randomization, world models, NeRF/Gaussian splatting, forecasting, learning to rank, protein language models, scientific ML, spiking/reservoir systems |
| 07 | [Generative Model Families](dictionary/07-generative-models.md) | 50 | Autoregressive models, VAEs/VQ-VAE, GANs, diffusion/DDPM/DDIM, DiT, guidance, ControlNet, DreamBooth, textual inversion, editing/inpainting, flow matching, consistency models, flows |
| 08 | [Tokenization, Embeddings, and Representation Learning](dictionary/08-tokenization-representation.md) | 46 | BPE/WordPiece/Unigram/SentencePiece, special tokens, quantizers, embeddings, Matryoshka representation learning, tied/adaptive outputs, contrastive and self-supervised objectives |
| 09 | [Training: Learning Rules, Optimizers, Schedules, and Losses](dictionary/09-training-optimization.md) | 67 | Backpropagation and BPTT, gradient accumulation/checkpointing, local learning, optimizers from SGD to Muon/SOAP, schedules, loss functions, scaling laws, Chinchilla compute-optimal training, grokking, preference objectives |
| 10 | [Regularization, Adaptation, and Reinforcement Learning](dictionary/10-regularization-adaptation-rl.md) | 67 | Dropout, weight decay, augmentation, pretraining/SFT/PEFT, LoRA/QLoRA, adapters, multi-task learning, model editing (ROME/MEMIT), RLHF/RLAIF/Constitutional AI/DPO, Q-learning/SARSA, GAE, RL and decision-making algorithms |
| 11 | [Decoding, Quantization, and Compression Internals](dictionary/11-decoding-quantization-compression.md) | 59 | Sampling and search, constrained output, speculative decoding, FP/INT formats, PTQ/QAT, GPTQ/AWQ/SmoothQuant, pruning, sparsity, distillation |
| 12 | [GPU Kernels, Compilers, Serving, and Parallelism](dictionary/12-kernels-serving.md) | 63 | GPU/TPU execution, HBM/SRAM, FLOPs/roofline/MFU, interconnects and collectives, kernels, compilers, batching/scheduling, batch inference, parallelism, latency and power |
| 13 | [Reasoning, Agents, Evaluation, and Interpretability](dictionary/13-reasoning-agents-evaluation.md) | 68 | CoT, ReAct, Reflexion, PRM/ORM, tool calling, RAG variants, planners/routers/critics, multi-agent patterns, self-improvement (Gödel Machine, DGM, Hyperagents, ADAS), skill and program discovery (Voyager, DreamCoder, FunSearch, AlphaEvolve), model stitching, TransLatent, metrics, calibration, fairness and bias evaluation, evaluation statistical uncertainty, emergent abilities, agent trajectory evaluation, probing, SAEs, attribution |
| 14 | [Classical Machine Learning, Clustering, and Probabilistic Models](dictionary/14-classical-ml.md) | 66 | Linear/logistic models, SVM/kNN/Naive Bayes, trees, ensembles and boosting, anomaly detection, clustering, PCA/t-SNE/UMAP, Bayesian models, double descent, calibration |
| 15 | [Symbolic AI, Search, Planning, and Optimization](dictionary/15-symbolic-search.md) | 60 | Rules and expert systems, logic and knowledge representation, cognitive architectures (Soar, case-based reasoning, version spaces), active inference, SAT/SMT, theorem proving, A*/MCTS/minimax, planning, evolutionary and black-box optimization |
| 16 | [Retrieval, Data Pipelines, and Robotics Control](dictionary/16-retrieval-data-robotics.md) | 69 | BM25/TF-IDF, dense/late-interaction retrieval, HNSW/IVF/PQ, binary quantization, reranking, chunking, parent-child retrieval, contextual/late chunking, active learning, weak supervision, data labeling, cleaning/dedup/lineage, SLAM, PRM/RRT, MPC, control barriers |
| 17 | [Alignment, Safety, Security, and Privacy](dictionary/17-alignment-safety-security.md) | 63 | Outer/inner alignment, reward hacking, deceptive alignment, oversight, red teaming, jailbreaks, prompt injection, tool poisoning, excessive agency, poisoning, privacy, unlearning, sandboxing, provenance, AI governance frameworks, system cards, AI impact assessment, datasheets for datasets, AI bill of materials |
| 18 | [Modern Extensions: Reasoning, Agents, Interpretability, Causal Inference, and More](dictionary/18-modern-extensions.md) | 65 | RLVR, long CoT, test-time scaling, DAPO/GSPO, MCP/A2A, context engineering, agent protocols, superposition/circuits, LLM-as-a-judge, causal inference and discovery, bandits, model collapse |
| 19 | [AI Externals: Knowledge, Graphs, and GraphRAG](dictionary/19-ai-externals-knowledge-graphs.md) | 53 | AI externals, graph knowledge, property/RDF graphs, JSON-LD, SKOS, RDF-star, SPARQL/SHACL/OWL, graph databases, coreference resolution, entity resolution/linking, relation extraction, OpenIE, ontology learning, KG construction/curation, community detection, PageRank, multi-hop/hybrid retrieval, temporal graphs, Text-to-SQL, enterprise search, data connectors, GraphRAG, LazyGraphRAG, LightRAG, HippoRAG, Graphiti, RAPTOR, Think-on-Graph, StructRAG, KAG, G-Retriever, DRIFT, graph evaluation |
| 20 | [AI Externals: Runtime, Memory, Sidecars, and the Surrounding Stack](dictionary/20-ai-externals-runtime-sidecars.md) | 42 | Memory layers and sidecars, MemGPT, memory stream, A-MEM, Mem0, session/checkpoint/artifact stores, agent workspace, context engine, J-Space (ambiguous term), sidecars, AI gateway, MCP server/gateway, tool/retrieval/guardrail/agent sidecars, web search, web fetch/crawl, OAuth/OIDC, workload identity, token exchange, control/data planes, policy, credentials, egress, registries, tracing, FinOps, AGENTS.md, Agent Skills |
| | **Total** | **1,181** | |

## What this edition adds to the seed list

The project started from a 51-section seed inventory of AI terms. This edition keeps that coverage, groups aliases and near-duplicate variants under canonical entries, and adds the parts the seed list did not have:

- **Full decision content** for every entry: what it improves, what it makes worse, pros, cons, a full description, and use/avoid guidance.
- **Additional high-impact internals** beyond the seed list: native multimodal models and monocular depth (file 05), video diffusion (file 06), ControlNet, DreamBooth, Textual Inversion, and diffusion image editing/inpainting (file 07), Q-learning/SARSA and generalized advantage estimation (file 10), and contextual retrieval and late chunking (file 16).
- **AI externals** in files 19 and 20: external knowledge and graph systems (graph knowledge, property/RDF graphs, JSON-LD, SKOS, RDF-star, graph query and ontology standards, coreference resolution, entity resolution, OpenIE, ontology learning, knowledge graph construction, Text-to-SQL, enterprise search, data connectors, GraphRAG variants, Think-on-Graph, StructRAG, KAG, G-Retriever, graph memory) and runtime systems (memory layers and sidecars, MemGPT, Mem0, A-MEM, sidecars, AI gateways, MCP and tool gateways, web search and fetch/crawl tools, OAuth/OIDC, workload identity, token exchange, Agent Skills, control/data planes, policy, observability, cost controls, and AGENTS.md). The entry for `J-Space` is an explicit disambiguation because no standard AI definition was verified.
- **Self-improvement, program discovery, and cross-model analysis** in file 13: Gödel Machine, Darwin Gödel Machine, Hyperagents, ADAS (Meta Agent Search), Voyager, DreamCoder and library learning, FunSearch, AlphaEvolve, model stitching, and TransLatent.
- **Cognitive architectures and causal structure** in files 15 and 18: Soar, case-based reasoning, version spaces, active inference, and causal discovery.
- **Coverage deep dive** across files 03, 06, 08, 09, 10, 12, 13, 14, 16, 17, 19, and 20: scaling laws, compute-optimal (Chinchilla) training, grokking, double descent, emergent abilities, MLP-Mixer, Kolmogorov–Arnold Networks, model editing, multi-task learning, batch inference, Matryoshka embeddings, active learning, weak supervision, data labeling, parent-child retrieval, binary quantization, sim-to-real transfer, domain randomization, protein language models, learning to rank, coreference resolution, OpenIE, ontology learning, enterprise search, data connectors, AI governance frameworks, system cards, AI impact assessment, datasheets for datasets, AI bill of materials, excessive agency, tool poisoning, fairness and bias evaluation, evaluation statistical uncertainty, agent trajectory evaluation, and Agent Skills.
- **A safety and security foundation** in file 17: alignment targets, reward failures, oversight, prompt injection, poisoning, privacy-enhancing methods, unlearning, provenance, and agent permissions.
- **Modern reasoning-era methods** in file 18 and file 13: RLVR, long chain-of-thought training, test-time compute scaling, thinking budgets, latent reasoning, DAPO/GSPO/Dr. GRPO, and reasoning-specific verification.
- **Agent infrastructure** in files 13 and 18: MCP, A2A, computer-use and browser-use agents, context engineering, context compaction, subagents, deep-research agents, structured outputs, and evaluation of agent trajectories.
- **Missing systems fundamentals** in file 12: GPU/TPU execution basics, HBM and SRAM, arithmetic intensity, the roofline model, MFU, interconnects, collectives, ring/context parallelism, TTFT/TPOT, goodput, SLOs, and power/cooling.
- **Missing interpretability and evaluation depth** in files 13 and 18: superposition, polysemanticity, circuits, induction heads, activation patching, logit/tuned lenses, steering vectors, crosscoders, transcoders, LLM-as-a-judge, pass@k, benchmark contamination, and reward-model overoptimization.
- **Classical omissions** in file 18: causal inference, contextual bandits, bias–variance, empirical risk minimization, cross-validation, maximum likelihood, label noise, and model collapse.
- **A master index, structured JSON catalog, and automated validation** so the repository is usable as a source and maintainable as a project.

## What "every AI internal" means here

"Every single AI internal" is not a finite list. Papers add new variants every month, and many names describe one layer, one objective, one numerical format, or one runtime policy rather than a complete architecture.

This repository treats an **AI internal** as a named mechanism, component, algorithm, format, or design pattern inside a model or immediately around it that changes how the system behaves, learns, or runs. It also treats **AI externals** as a descriptive umbrella for components outside model weights that change what a system knows, remembers, retrieves, or is allowed to do: graph knowledge, GraphRAG, memory services, vector and hybrid retrieval, sidecars, gateways, tools, observability, policy engines, and control planes. "AI externals" is our working label, not a formal standards category.

The dictionary aims for broad, useful coverage:

- It covers every section of the seed list, with variants kept searchable in **Covers** fields.
- It separates concepts with different mechanisms or trade-offs instead of padding the count with near-identical entries.
- It labels research ideas as **Research** and hardware-bound ideas as **Hardware-dependent**.
- It does not cover product release notes, company model names, prompt tricks, or leaderboard rankings as standalone entries. Those change too quickly and are not internals.

## Quality and limits

Run the checks locally with Python 3.10 or newer:

```bash
python3 scripts/validate_dictionary.py
python3 scripts/build_index.py
```

The validator checks entry structure, required fields, minimum depth, global slug and title uniqueness, same-file link targets, and placeholder text. The index and catalog are generated from the Markdown, so `INDEX.md` and `catalog.json` always match the entries when the build script is run.

The checks verify form, not truth. **Sources** fields are deliberately short starting citations rather than a full peer-reviewed bibliography. No URLs, arXiv IDs, benchmark scores, or years are invented, but readers should still verify a paper or current documentation before relying on a specific performance claim. If a mechanism is research-stage, treat its numbers as provisional.

## Contributor leaderboard

The [contributor leaderboard](CONTRIBUTORS.md) lists contributors by their amount contributed and links to the dictionary entries credited to each person. Each new entry counts as one contribution.

## Contributing

Corrections and new entries are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/entry-standard.md](docs/entry-standard.md), then run both scripts above. Keep both **Improves** and **Makes worse** specific, cite real sources, and fold close variants into an existing canonical entry when they share the same trade-offs.
