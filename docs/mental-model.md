# Mental model: how AI internals fit together

An AI system has several layers. A technique can look simple in isolation and still be hard to place. This page gives you a map: what each layer does, which questions it answers, and where to look in the dictionary.

## One map

```mermaid
flowchart TD
    DATA["Data collection, cleaning, filtering, deduplication"] --> TOK["Tokenization, patches, features, and embeddings"]
    TOK --> ARCH["Architecture and layers: attention, FFN, conv, recurrence, SSM, MoE"]
    ARCH --> TRAIN["Pretraining objective, gradients, optimizer, schedule, regularization"]
    TRAIN --> ADAPT["Post-training and adaptation: SFT, PEFT, preference learning, RLHF, RL"]
    ADAPT --> INFER["Inference: prefill, decoding, cache, quantization, speculative execution"]
    INFER --> OUT["Text, images, audio, actions, structured outputs"]
    MEM["AI externals: graph knowledge, GraphRAG, vector and hybrid retrieval, memory services, tools, sidecars, gateways"] --> CTX["Context assembly and policy checks"] --> INFER
    OUT --> ACT["Tool calls and environment actions"] --> MEM
    OUT --> CHECK["Evaluation, interpretability, safety, security, observability, monitoring"] -.-> DATA
    CHECK -.-> TRAIN
    CHECK -.-> ADAPT
    SYS["Hardware, kernels, compilers, parallelism, serving, power"] -.-> INFER
```

The diagram is not a strict pipeline. Evaluation feeds back into data and training. The AI external layer sits beside inference and supplies knowledge, memory, tools, policy, and telemetry. Safety controls act before, during, and after model execution. Hardware choices change which algorithms are practical.

## The layers, one by one

| Layer | Core question | Examples | Dictionary files |
|---|---|---|---|
| **Data** | What does the system learn from, and what is missing or contaminated? | Cleaning, deduplication, data mixture, synthetic data, provenance, active learning, weak supervision, data labeling, label noise | [16](../dictionary/16-retrieval-data-robotics.md), [18](../dictionary/18-modern-extensions.md) |
| **Representation** | How do raw inputs become model-readable units? | BPE, WordPiece, patch embedding, mel-spectrogram, action tokenization, embeddings, quantizers | [01](../dictionary/01-foundations.md), [08](../dictionary/08-tokenization-representation.md) |
| **Architecture** | Where and how does information flow inside the model? | Transformer, CNN, RNN, SSM, attention, FFN, residual stream, normalization, MoE, MLP-Mixer, Kolmogorov–Arnold Networks | [01](../dictionary/01-foundations.md)–[05](../dictionary/05-vision-graphs-multimodal-audio.md), [03](../dictionary/03-transformers-ssm-moe.md) |
| **Objective and optimization** | What is the model rewarded for, and how are its parameters changed? | Cross-entropy, contrastive loss, backpropagation, AdamW, learning-rate schedule, scaling laws, compute-optimal training, grokking, DPO, PPO, GRPO | [09](../dictionary/09-training-optimization.md), [10](../dictionary/10-regularization-adaptation-rl.md) |
| **Adaptation** | How does a base model become useful, safe, and specialized? | Instruction tuning, LoRA, adapters, multi-task learning, model editing, RLHF, RLAIF, Constitutional AI, RLVR, distillation | [10](../dictionary/10-regularization-adaptation-rl.md), [18](../dictionary/18-modern-extensions.md) |
| **Inference** | How does a trained model turn a context into an output? | Prefill, decode, sampling, beam search, speculative decoding, constrained decoding, KV cache | [04](../dictionary/04-attention-memory.md), [11](../dictionary/11-decoding-quantization-compression.md) |
| **Efficiency** | How do we store and run the model with less memory, latency, or energy? | Quantization, pruning, distillation, low-rank factorization, kernel fusion, batching, tensor/pipeline parallelism | [11](../dictionary/11-decoding-quantization-compression.md), [12](../dictionary/12-kernels-serving.md) |
| **Systems** | What actually executes, and where does time go? | GPU/TPU, HBM, tensor cores, roofline, collectives, NVLink, scheduling, batch inference, TTFT, goodput | [12](../dictionary/12-kernels-serving.md) |
| **Memory and knowledge** | How does information persist beyond the current forward pass? | KV cache, working/long-term/episodic memory, vector indexes, reranking, RAG variants, knowledge graphs, coreference, OpenIE, ontology learning, enterprise search | [04](../dictionary/04-attention-memory.md), [13](../dictionary/13-reasoning-agents-evaluation.md), [16](../dictionary/16-retrieval-data-robotics.md), [19](../dictionary/19-ai-externals-knowledge-graphs.md) |
| **AI externals** | What knowledge, state, tools, and controls live outside model weights? | Graph knowledge, RDF/property graphs, GraphRAG variants, enterprise search, data connectors, memory layers, sidecars, AI gateways, MCP/tool gateways, Agent Skills, policy engines, observability, control planes | [19](../dictionary/19-ai-externals-knowledge-graphs.md), [20](../dictionary/20-ai-externals-runtime-sidecars.md) |
| **Action and reasoning** | How does the system solve multi-step problems and act on the world? | Chain-of-thought, ReAct, planning, verifiers, tool calling, sandboxes, MCP, multi-agent orchestration, self-improving agents (Gödel Machine, DGM, Hyperagents, ADAS), skill and program discovery (Voyager, DreamCoder, FunSearch, AlphaEvolve) | [13](../dictionary/13-reasoning-agents-evaluation.md), [18](../dictionary/18-modern-extensions.md) |
| **Evaluation and understanding** | How do we know whether it works, why, and where it fails? | Benchmarks, calibration, fairness and bias evaluation, statistical uncertainty, emergent abilities, agent trajectory evaluation, model stitching, TransLatent, probes, sparse autoencoders, attribution, causal intervention, causal discovery, red teaming, LLM-as-a-judge | [13](../dictionary/13-reasoning-agents-evaluation.md), [17](../dictionary/17-alignment-safety-security.md), [18](../dictionary/18-modern-extensions.md) |
| **Safety and security** | What could go wrong deliberately or accidentally, and what controls reduce the risk? | Alignment targets, reward hacking, jailbreaks, prompt injection, tool poisoning, excessive agency, poisoning, privacy, unlearning, guardrails, least privilege, AI governance frameworks, system cards, AI impact assessment, AI bill of materials | [17](../dictionary/17-alignment-safety-security.md) |
| **Classical and symbolic components** | What non-neural parts still do useful work? | Gradient-boosted trees, kNN, clustering, Bayesian filters, SAT solvers, planners, cognitive architectures (Soar, case-based reasoning, version spaces), active inference, PID, MPC, double descent, learning to rank | [14](../dictionary/14-classical-ml.md), [15](../dictionary/15-symbolic-search.md), [16](../dictionary/16-retrieval-data-robotics.md), [06](../dictionary/06-video-robotics-3d-domains.md) |

## A request walking through a model

A chat or agent request usually follows this path, even when several steps are hidden inside one API call:

1. **Assemble context.** The application combines the system instruction, user message, chat history, retrieved documents, graph or vector results, memory records, and tool definitions. A context engine, gateway, or sidecar may authenticate the request, apply policy, and decide what fits.
2. **Tokenize and embed.** Text becomes token IDs and vectors. Images or audio become patches or codec tokens. Positional information is added so the model can tell order and distance.
3. **Prefill.** The model processes all prompt positions in parallel. Attention mixes information across positions, feed-forward layers transform each position, and the server fills the key-value (KV) cache.
4. **Decode.** The model produces one token (or a verified block of tokens) at a time. Sampling or search chooses among candidate tokens. The KV cache grows with each generated position.
5. **Constrain and verify.** Structured-output rules, content filters, safety classifiers, verifiers, guardrail proxies, or policy engines may accept, reject, or rewrite candidates and tool calls.
6. **Use the output.** Text can become a tool call, code execution, a robot action, or a new memory write. Agent orchestration decides whether the loop repeats.
7. **Observe and evaluate.** Logs, traces, token-cost records, feedback, and evaluations update the data, prompts, tools, gateways, and future training.

Each step has its own dictionary entries and its own costs. A model can be strong and still fail because retrieval finds the wrong passage, a tokenizer splits a critical string badly, a safety filter is too broad, or the server times out during decode.

## Three kinds of "memory" people confuse

- **Parameters (weights):** slow-changing knowledge learned during training. Changing them requires optimization, fine-tuning, or editing methods.
- **Activations and cache (state):** temporary values created during one forward pass. The KV cache is a serving optimization for attention, not a long-term memory store.
- **External memory (context):** retrieved or stored records kept outside the model and written into the prompt when needed. It can persist across sessions, but the model sees it only when it is assembled into context.

File 04 covers attention and caches. Files 13, 16, and 18 cover retrieval, agent memory, and context engineering. Files 19 and 20 cover graph knowledge, GraphRAG, enterprise search, data connectors, memory layers, Agent Skills, and the external runtime stack. File 04's Knowledge Graph entry covers the concept inside the memory file; file 19's Graph Knowledge entry treats graph-structured knowledge as an external knowledge layer.

## Four questions that locate almost any internal

1. **Which stage does it change?** Data, architecture, training objective, adaptation, decoding, serving, or system orchestration?
2. **What does it trade?** Quality, latency, memory, compute, robustness, interpretability, or control?
3. **Where does it live?** Inside one layer, across a model, in the training loop, in the runtime, or in the surrounding application?
4. **How do you know it worked?** A loss or benchmark, a latency/memory profile, a robustness test, an interpretability check, or a safety review.

Use the **Family**, **Maturity**, and **Full description** fields in each entry to answer those questions quickly.
