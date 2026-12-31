# AI Externals: Runtime, Memory, Sidecars, and the Surrounding Stack

Models do not run alone. Real AI systems surround a model with state stores, memory services, gateways, proxies, registries, policy checks, observability, and agent runtimes. This file covers that external runtime layer: what sits beside or around the model rather than inside its weights. Entries separate established infrastructure patterns from research systems and vendor labels. "AI externals" is a descriptive umbrella used by this dictionary, not a formal standard category. For external knowledge and graph systems, see the companion external-knowledge file.

<a id="memory-layer"></a>
### Memory Layer

**Family:** AI externals › Memory and state  
**Maturity:** Specialized  
**Covers:** memory layer, agent memory service, external memory layer, long-term memory service, memory API, memory backend

**What it does:** Provides an external service and API that stores, retrieves, updates, and forgets facts, episodes, user preferences, and task state for one or more agents, separate from model weights and the active context window.

**Improves:** Gives agents persistence across sessions, shared memory between agents, and smaller prompts because only relevant memories are loaded. It also centralizes write, retrieval, expiration, and access policies.

**Makes worse:** Introduces stale or conflicting memories, privacy and consent obligations for stored personal data, extra latency and cost, and new paths for memory poisoning. Retrieval quality becomes another system to evaluate and debug.

**Pros:**
- Keeps useful facts and preferences available after the context window is gone.
- Centralizes memory policy for many agents and applications.
- Reduces prompt size compared with replaying full conversation history.

**Cons:**
- Conflicting or outdated memories can silently degrade answers.
- Stores sensitive data that needs consent, access control, and deletion.
- Adds a network hop and an extraction or retrieval failure mode.

**Full description:** A memory layer turns raw interactions into stored records, then retrieves a small relevant subset when a new task arrives. Its parts usually include an ingestion and extraction step, a storage backend such as a vector index, relational table, or graph, a retrieval and ranking step, write and consolidation policies, expiration, and provenance metadata. It is different from chat history and from the KV cache: those serve the current session or forward pass, while a memory layer can persist across sessions and users. It is also broader than a retrieval service because it has explicit write, update, and forget operations. Use a memory layer when an assistant must remember durable preferences, decisions, or prior work across sessions, or when several agents share context. Avoid it for one-shot tasks, for data that must not persist, or as a system of record without audit and deletion controls. Measure retrieval precision, stale-memory rate, update conflicts, latency, cost, and whether deletion requests really remove derived records.

**Use it when:** Agents need durable, selective recall across sessions or need to share learned facts with other agents.

**Avoid it when:** A single short session, a simple document index, or a strict no-retention policy already fits the task.

**See also:** [Memory Sidecar](#memory-sidecar), [Session Store](#session-store), [Virtual Context Management (MemGPT)](#virtual-context-management-memgpt)

**Sources:** Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023); Park et al., *Generative Agents: Interactive Simulacra of Human Behavior* (2023); Sumers et al., *Cognitive Architectures for Language Agents* (2023).

<a id="memory-sidecar"></a>
### Memory Sidecar

**Family:** AI externals › Sidecars  
**Maturity:** Specialized  
**Covers:** memory sidecar, sidecar memory, memory proxy, memory service sidecar, out-of-process memory

**What it does:** Runs memory extraction, storage, and retrieval as a separate process or service beside the agent process, observing conversation or tool events and injecting retrieved memories through an API or proxy instead of embedding memory code in the agent application.

**Improves:** Decouples memory from one framework or language, lets several agents share the same policy and store, and centralizes auditing, redaction, and retrieval experiments. The memory service can be upgraded or scaled without redeploying the agent.

**Makes worse:** Adds a network or process hop, a new failure domain, and a trust boundary that must authenticate the agent and enforce tenant isolation. Duplicate or conflicting writes become possible when multiple agents observe the same event.

**Pros:**
- Reuses one governed memory service across agents and frameworks.
- Keeps memory logic, secrets, and storage credentials out of the agent process.
- Allows independent scaling, logging, and evaluation of memory behavior.

**Cons:**
- Latency and availability of the sidecar affect every turn that uses memory.
- Event hooks can miss writes, duplicate them, or capture more data than intended.
- Adds deployment and observability complexity, especially on developer machines.

**Full description:** A memory sidecar is a deployment pattern, not a protocol standard. It runs near the agent, often as a local process, a container in the same pod, or a shared service on the internal network. Hooks on user messages, model outputs, and tool events send candidate memories to the sidecar. The sidecar extracts or deduplicates records, writes them to storage, and later answers retrieval queries with a ranked memory set. An optional proxy mode can intercept model calls and add retrieved memories automatically. The benefits are separation of concerns and centralized policy; the costs are another hop and a larger blast radius if the sidecar is compromised. Design idempotent write keys, per-tenant authentication, explicit failure behavior when memory is unavailable, and a way to trace which memories entered a prompt. Use it when multiple agents or teams need shared memory with central governance. Use a library instead for a single-process prototype. Measure retrieval quality, p99 latency, write duplication, and data exposure during outages.

**Use it when:** Several agents or languages need shared, governed memory without duplicating memory code.

**Avoid it when:** One small application owns its memory and a local library is simpler to operate.

**See also:** [Memory Layer](#memory-layer), [Sidecar (AI Architecture)](#sidecar-ai-architecture), [Agent Sidecar](#agent-sidecar)

**Sources:** Kubernetes, *Sidecar Containers* documentation (2025); Packer et al., *MemGPT* (2023); Sumers et al., *Cognitive Architectures for Language Agents* (2023).

<a id="virtual-context-management-memgpt"></a>
### Virtual Context Management (MemGPT)

**Family:** AI externals › Memory architectures  
**Maturity:** Research  
**Covers:** MemGPT, virtual context management, operating-system-inspired LLM memory, main context, external context, Letta memory

**What it does:** Treats the model's context window like fast main memory and external storage like disk. The agent uses function calls to page information between the active context and archival or recall storage, so it can manage a history larger than one prompt.

**Improves:** Supports long conversations and persistent memory across sessions in a way that lets the model decide what to load. It provides a structured memory hierarchy and a concrete design for memory-editing operations rather than a flat retrieval pipeline.

**Makes worse:** Its quality depends on whether the model reliably calls memory functions and selects the right records. Wrong pages, missing recalls, and extra tool calls add latency and cost. The hierarchy is complex, and the approach is still mostly a research pattern and product design rather than a proven default.

**Pros:**
- Gives long-running assistants a principled way to work with unbounded history.
- Separates working context from archival storage and memory-editing operations.
- Makes memory management inspectable as function calls and stored records.

**Cons:**
- Paging decisions can fail, causing forgotten facts or irrelevant context.
- Adds multiple model or function-call steps per memory operation.
- Benchmark claims are research-stage and need task-specific validation.

**Full description:** MemGPT, described in a 2023 paper by Packer and colleagues, draws an analogy to an operating system. A small main context holds system instructions, recent messages, and a working set. Larger archival and recall stores live outside it. The model receives tools for searching memory, editing working context, and moving records between tiers. The system prompt explains the memory hierarchy and warns the model when context pressure rises. This lets the agent retrieve a fact later or move old messages out of the prompt without losing access in principle. The main engineering risks are unreliable function calling, memory drift, and latency from extra model turns. It also does not replace the serving-level KV cache, which is a computation cache for the current sequence. Treat MemGPT as a design pattern and research result; the Letta project is a related implementation. Use it for long-lived assistants when simple retrieval and summarization are not enough. Avoid it when deterministic context assembly is required. Measure recall, wrong-page rate, turns and tokens per task, and stale-memory incidents.

**Use it when:** A long-lived assistant needs self-directed paging between a small active context and larger persistent stores.

**Avoid it when:** Simple retrieval or a fixed context policy is easier to test, or strict determinism is required.

**See also:** [Memory Layer](#memory-layer), [Context Engine](#context-engine), [Memory Sidecar](#memory-sidecar)

**Sources:** Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023); Sumers et al., *Cognitive Architectures for Language Agents* (2023).

<a id="memory-stream"></a>
### Memory Stream

**Family:** AI externals › Memory architectures  
**Maturity:** Research  
**Covers:** memory stream, Generative Agents memory, observation memory, memory retrieval scoring, reflection memory

**What it does:** Keeps an append-only stream of observations and events with metadata for an agent, retrieves entries by a mix of recency, importance, and relevance, and periodically summarizes groups of memories into higher-level reflections.

**Improves:** Gives simulated or long-running agents a coherent episodic history without retraining. The explicit log supports inspection and simple audit, and reflections let the agent generalize from many small events.

**Makes worse:** The stream grows quickly, retrieval weights need tuning, and generated reflections can drift from the underlying events. Storing every observation also creates privacy, poisoning, and retention problems.

**Pros:**
- Simple conceptual model: record events, score memories, retrieve a small subset.
- Recency, importance, and relevance capture more than pure semantic similarity.
- Supports reflection and planning over long simulations.

**Cons:**
- Unbounded growth needs compaction, retention, and eviction policies.
- Summaries and importance scores can introduce errors that compound over time.
- Not designed as a multi-tenant or compliance-grade store without extra controls.

**Full description:** The memory stream pattern was popularized by Generative Agents, where each agent records observations of its environment and interactions as timestamped memory objects. Retrieval scores each memory with a weighted combination of recency decay, an importance rating, and embedding relevance to the current query. Retrieved memories are inserted into the prompt for planning and dialogue. Reflections summarize recent memories into higher-level beliefs and are written back into the stream. This architecture is useful for game characters, simulations, and long-running assistants because it separates the raw record from derived summaries. It also shows why memory quality is not just vector search: time and judged importance matter. In production, add provenance links from each reflection to its source events, let users inspect and delete records, cap write rates, and protect against poisoned observations. Compare it with a [Memory Layer](#memory-layer) that uses explicit fact extraction. Measure retrieval usefulness, reflection faithfulness, storage growth, and how often stale memories override newer evidence.

**Use it when:** You need an inspectable episodic history with recency, importance, relevance, and reflection for a long-running agent.

**Avoid it when:** You only need a few user preferences, or you cannot govern an ever-growing log of raw observations.

**See also:** [Memory Layer](#memory-layer), [A-MEM](#a-mem), [Memory Sidecar](#memory-sidecar)

**Sources:** Park et al., *Generative Agents: Interactive Simulacra of Human Behavior* (2023); Sumers et al., *Cognitive Architectures for Language Agents* (2023).

<a id="a-mem"></a>
### A-MEM

**Family:** AI externals › Memory architectures  
**Maturity:** Research  
**Covers:** A-MEM, agentic memory, Zettelkasten memory, linked memory notes, dynamic memory organization

**What it does:** Turns memories into structured notes with context, keywords, tags, and links, then lets a language model create and update links as new memories arrive so the memory store becomes an evolving network instead of a flat list.

**Improves:** Supports associative and multi-hop recall by organizing related memories together. New information can update the context and links of older notes, which may help as a user's projects and preferences change.

**Makes worse:** The structure is generated by a model and can contain wrong links, bad tags, or self-reinforcing errors. Link maintenance adds token cost and complexity, and evidence about production reliability is limited.

**Pros:**
- Stores richer context than an isolated embedding vector.
- Links related notes and can revise them when new memories arrive.
- Exposes memory structure for inspection and research.

**Cons:**
- Research-stage system with limited independent validation.
- Automatic link creation can spread mistakes across connected notes.
- Deletion and provenance become harder when notes evolve and link to each other.

**Full description:** A-MEM, proposed by Xu and colleagues in 2025, borrows from Zettelkasten note-taking, where atomic notes are linked into a network. Each memory note contains its content plus contextual attributes such as keywords, tags, and a description. When a new note is added, the system retrieves related notes, asks a language model to establish links, and may update older notes or their context. Retrieval then uses both semantic similarity and the note graph. This is an agentic memory design because the model actively organizes the store rather than only writing vectors. It is promising for personal assistants and research prototypes that need associative recall. It is not yet an established default, and author-reported benchmark gains should be treated as provisional. Use it when associative connections are central and you can evaluate link quality. Avoid it for regulated records or simple preference memory. Track link precision, retrieval benefit, token cost, and whether edits corrupt earlier facts.

**Use it when:** You are prototyping an assistant that benefits from evolving, linked notes and can supervise memory quality.

**Avoid it when:** You need stable, auditable records or a deterministic memory schema.

**See also:** [Memory Stream](#memory-stream), [Memory Layer](#memory-layer), [Context Engine](#context-engine)

**Sources:** Xu et al., *A-MEM: Agentic Memory for LLM Agents* (2025); Park et al., *Generative Agents* (2023).

<a id="mem0"></a>
### Mem0

**Family:** AI externals › Memory systems  
**Maturity:** Research  
**Covers:** Mem0, Mem0 memory layer, Mem0 open-source memory, Mem0 graph memory, managed agent memory

**What it does:** Extracts salient facts and preferences from conversations, stores and consolidates them in vector or graph memory, and retrieves relevant memories for later calls through add, search, update, and delete operations.

**Improves:** Reduces the tokens needed to carry long histories and makes personalization available across sessions. It offers a ready-made API and both self-hosted and hosted options, including optional graph-based memory.

**Makes worse:** Extraction and consolidation can omit detail, merge different facts, or preserve outdated information. Published performance claims are largely author or vendor reported, and the service creates a new store of personal data with governance obligations.

**Pros:**
- Provides memory operations out of the box instead of requiring a custom pipeline.
- Can cut prompt size by retrieving a short memory set instead of full history.
- Supports a graph option for relationships between extracted memories.

**Cons:**
- Memory extraction quality varies by domain and model.
- Benchmark results are self-reported and may not transfer to your workload.
- Adds lock-in, privacy, deletion, and conflict-resolution work.

**Full description:** Mem0 is a memory layer and open-source project with a hosted offering. A typical flow sends conversation messages to an extraction step, which identifies candidate facts or preferences. The system compares them with existing memories and decides whether to add, update, or remove entries, then stores the result in a vector database and optionally a graph store. At query time, relevant memories are retrieved and passed to the model. This is similar in goal to a [Memory Layer](#memory-layer) but packaged as a product. The main design question is not whether the API is convenient; it is whether extracted memories remain accurate, current, and attributable to their source. Test additions, updates, contradictions, and deletions rather than only recall on happy paths. Do not make memory the source of truth for facts that the application can query directly. Use it for multi-session personalization and lightweight user context. Avoid it for regulated data or when memory must be fully deterministic. Compare cost and answer quality against full-history context and plain retrieval.

**Use it when:** You want a quick external memory layer for personalization and can validate its extraction and deletion behavior.

**Avoid it when:** You cannot accept vendor or research claims without independent testing, or the stored data is too sensitive.

**See also:** [Memory Layer](#memory-layer), [Memory Sidecar](#memory-sidecar), [Context Engine](#context-engine)

**Sources:** Chhikara et al., *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory* (2025); Mem0 project documentation.

<a id="session-store"></a>
### Session Store

**Family:** AI externals › State and persistence  
**Maturity:** Established  
**Covers:** session store, conversation store, conversation history store, session state, chat session database

**What it does:** Persists session-scoped state such as messages, user and session identifiers, pending tool calls, preferences, expiration time, and references to larger artifacts, so separate model calls can continue one conversation.

**Improves:** Lets stateless model servers support multi-turn conversations, horizontal scaling, resumable sessions, and audit. It also keeps large histories out of application memory when a service restarts.

**Makes worse:** Stores sensitive conversation text, grows quickly without retention rules, and creates consistency and access-control risks across replicas. A history record is not a curated memory, so loading it can waste context or preserve outdated instructions.

**Pros:**
- Simple and well-understood foundation for stateful chat.
- Supports recovery, auditing, and multiple server replicas.
- Can store references to files and checkpoints instead of duplicating large content.

**Cons:**
- Creates a store of personal or confidential data that must be protected and deleted.
- Unbounded sessions inflate cost and can confuse the model with stale content.
- Session identifiers can be stolen or replayed if authentication is weak.

**Full description:** A session store is usually a database or key-value store keyed by a session identifier. It records the ordered messages and metadata needed to reconstruct the next prompt, plus pointers to artifacts, checkpoints, or memory records. The runtime loads the session, selects what should enter the context window, and appends the new turn. Unlike a long-term memory service, a session store keeps the literal interaction record; unlike a KV cache, it survives process restarts and is not tied to GPU memory. Security matters: set expiration, encrypt data at rest, redact secrets, and enforce tenant boundaries on every read. OWASP session-management guidance and identity standards apply directly to session tokens. Use a session store for any multi-turn assistant that must survive a restart. Avoid simply replaying the entire history into the model; combine the store with compaction, retrieval, and context budgets. Measure session growth, p95 retrieval latency, stale-instruction incidents, and deletion completion.

**Use it when:** A multi-turn or multi-worker application needs durable conversation state and resumability.

**Avoid it when:** Each request is independent or a signed client token can carry all necessary state safely.

**See also:** [Memory Layer](#memory-layer), [Checkpoint Store](#checkpoint-store), [Agent Runtime](#agent-runtime)

**Sources:** OWASP, *Application Security Verification Standard* (session management controls); NIST, *Digital Identity Guidelines* (SP 800-63 series).

<a id="checkpoint-store"></a>
### Checkpoint Store

**Family:** AI externals › State and durability  
**Maturity:** Established  
**Covers:** checkpoint store, agent checkpoint, workflow checkpoint, durable execution store, resumable state store, snapshot store

**What it does:** Durably saves an agent or workflow's execution state at safe points so a long-running task can pause, recover from failure, wait for a human, or resume without repeating every completed step.

**Improves:** Enables fault tolerance and long workflows that span hours or approvals. It also supports replay, debugging, and safe retries when a model or tool call fails partway through.

**Makes worse:** Checkpoints can be large or contain secrets, and they add write latency. Exactly-once side effects are difficult because a crash can occur after an external action but before the checkpoint is saved.

**Pros:**
- Makes long tasks survive worker crashes, restarts, and deployments.
- Provides a natural pause point for human approval or scheduled resumption.
- Supports investigation by showing the state before and after a step.

**Cons:**
- Large or sensitive state needs encryption, retention, and access control.
- Non-idempotent tools can run twice during recovery.
- Schema and prompt changes can make old checkpoints incompatible with new code.

**Full description:** Durable execution systems save state after each meaningful step: the current task, completed steps, tool results, pending approvals, model and prompt versions, and references to the workspace. A worker can then resume from the last committed point. The hard part is side effects. Saving a checkpoint before a payment call risks skipping the payment on recovery; saving after risks repeating it if the process dies in between. Production designs use idempotency keys, transactional outboxes, or tools that can reconcile whether an action happened. This is different from a training checkpoint of model weights. It is also different from a session store, which holds conversation records rather than execution progress. Use a checkpoint store for long-running agents, multi-step provisioning, and workflows with human approval. Avoid it for short tasks where the overhead exceeds the recovery benefit. Measure recovery time, duplicate side-effect rate, checkpoint size, and how many runs resume successfully without manual repair.

**Use it when:** A workflow is long, expensive, or touches external systems and must resume after failures or pauses.

**Avoid it when:** Tasks finish in seconds and can simply be retried from the start with no side effects.

**See also:** [Session Store](#session-store), [Agent Runtime](#agent-runtime), [Artifact Store](#artifact-store)

**Sources:** Temporal documentation on durable execution and workflow state; Fowler, *Event Sourcing* (2005); Kleppmann, *Designing Data-Intensive Applications* (2017).

<a id="artifact-store"></a>
### Artifact Store

**Family:** AI externals › Data and files  
**Maturity:** Established  
**Covers:** artifact store, object store, agent file store, generated file storage, artifact repository, blob store

**What it does:** Stores files and large outputs produced or consumed by agents, such as documents, images, logs, datasets, and code bundles, and gives each a stable reference that prompts and tools can use instead of embedding the whole file in context.

**Improves:** Lets agents work with outputs larger than a prompt, shares files across steps and agents, and preserves versioned evidence. Content-addressed storage and immutable versions improve reproducibility.

**Makes worse:** Adds storage cost, retention, access-control, malware-scanning, and cleanup obligations. Stale links, mutable objects, and overly broad signed URLs can expose or corrupt data.

**Pros:**
- Keeps large content out of token budgets while preserving it for tools and users.
- Provides provenance and version history for generated files.
- Separates binary storage from databases and memory services.

**Cons:**
- Needs lifecycle policies to avoid orphaned or indefinitely retained files.
- Untrusted uploads require scanning, quotas, and safe previews.
- Access control must cover both the file and every derived preview or index.

**Full description:** An artifact store is usually an object store plus a metadata layer. The object store keeps bytes under unique keys, ideally with immutable versions or content hashes. Metadata records the owner, tenant, MIME type, size, source, creation task, retention, and access policy. Prompts and tool messages carry artifact identifiers or temporary signed links, not raw bytes. The store should scan uploads, isolate previews, and apply quotas. It differs from an agent workspace: an artifact store is the durable system of record for large outputs, while a workspace is the mutable working area for one task. Use it for generated documents, datasets, audio, video, and long logs. Avoid storing credentials or unredacted sensitive records there without encryption and strict policy. Measure orphan rate, retrieval latency, storage cost, failed scans, and deletion completeness.

**Use it when:** Agents generate or exchange large files that should persist beyond one prompt and be shared safely.

**Avoid it when:** Outputs are tiny text fragments that belong inline in the conversation, or data must never be retained.

**See also:** [Agent Workspace](#agent-workspace), [Checkpoint Store](#checkpoint-store), [Model Registry](#model-registry)

**Sources:** Amazon Web Services, *Amazon Simple Storage Service User Guide*; Google Cloud, *Cloud Storage documentation*; OWASP, *File Upload Security Cheat Sheet*.

<a id="agent-workspace"></a>
### Agent Workspace

**Family:** AI externals › Execution environment  
**Maturity:** Specialized  
**Covers:** agent workspace, agent scratchpad filesystem, project workspace, computer workspace, sandboxed file workspace

**What it does:** Gives an agent a scoped file system and working directory for a task, where it can read inputs, write intermediate files, run tools, inspect outputs, and keep artifacts that are too large or structured for a prompt.

**Improves:** Supports iterative file editing, data analysis, coding, and document work. A persistent task workspace also makes progress inspectable and resumable, and keeps large raw data out of the context window.

**Makes worse:** Introduces disk, permission, cleanup, and tenancy risks. Untrusted files, installed packages, or browser downloads can attack the host; concurrent agents can overwrite each other; and stale workspaces can leak data between tasks or tenants.

**Pros:**
- Handles files and multi-step edits that a text-only context cannot.
- Makes the agent's working state visible, debuggable, and resumable.
- Can be isolated in a container or virtual machine with explicit quotas.

**Cons:**
- Needs lifecycle policy, tenant isolation, scanning, and backup.
- Can drift from the source repository or from checkpoint metadata.
- Writable environments enlarge the attack surface if tools can execute code.

**Full description:** An agent workspace is the task's mutable work area. It often includes an input directory, output directory, scratch space, configuration files, and a snapshot or version-control history. Tools in the runtime read and write this directory instead of passing whole files through a prompt. The workspace may live in a container, a remote virtual machine, or a mounted volume, with CPU, memory, disk, network, and time limits. Production designs snapshot the workspace at checkpoints, scan untrusted files, block access to host credentials and metadata services, and destroy or archive the workspace when the task ends. This is different from long-term memory, which stores facts, and from an [Artifact Store](#artifact-store), which keeps durable outputs. Use a workspace for coding, data analysis, document conversion, and other file-heavy work. Avoid sharing a writable workspace between untrusted users or agents. Measure isolation, storage growth, snapshot restore success, and cleanup completion.

**Use it when:** A task needs files, code execution, iterative edits, or outputs that should survive between steps.

**Avoid it when:** The task is a single text answer with no files, or the environment cannot enforce strong isolation and cleanup.

**See also:** [Artifact Store](#artifact-store), [Agent Runtime](#agent-runtime), [Checkpoint Store](#checkpoint-store)

**Sources:** NIST, *Application Container Security Guide* (SP 800-190, 2017); Kubernetes documentation on pods and volumes.

<a id="context-engine"></a>
### Context Engine

**Family:** AI externals › Context assembly  
**Maturity:** Specialized  
**Covers:** context engine, context assembly service, context orchestration, context layer, dynamic context management, context pipeline

**What it does:** Builds the context window for each model call by gathering instructions, history, retrieved documents, memories, tool results, and task state, then filtering, ranking, compressing, ordering, and formatting them within a token budget.

**Improves:** Replaces ad hoc prompt assembly with one repeatable pipeline. It can reduce wasted tokens, keep important evidence near the model's attention, apply trust and permission filters, and make context quality measurable across many agent features.

**Makes worse:** Adds latency and a complex ranking and compression layer whose failures are hard to see. It can hide important sources, over-compress evidence, or repeatedly inject stale and poisoned content. The label is also used loosely by vendors, so capability claims are hard to compare.

**Pros:**
- Centralizes context selection, ordering, compression, and budget policy.
- Reduces duplicate retrieval and inconsistent prompt formats across teams.
- Creates a place to enforce provenance, trust, and tenant filters.

**Cons:**
- Hard to debug when a bad answer comes from selection, ordering, or compression.
- Adds a hop and its own evaluation and caching burden.
- "Context engine" is a vendor-style label, not a defined standard.

**Full description:** A context engine is an orchestration layer between an application's many information sources and the model request. A typical pipeline validates the caller and tenant, classifies the task, gathers candidates from session history, memory, vector or graph retrieval, and tools, filters them by permission and trust, deduplicates, ranks, compresses, orders, and formats the final prompt under a token budget. Good engines record exactly which sources and versions entered the prompt. They also define what happens when a source is unavailable. Ordering matters because models do not use long contexts uniformly; evidence buried in the middle can be missed. Compression is risky because a summary can drop the fact that matters. Treat a context engine as a product architecture, not a formal standard. Use one when several teams or agents share context sources and budgets. Avoid one when a simple template plus one retrieval call is enough. Measure evidence recall, answer faithfulness, token cost, ordering sensitivity, and how often a retrieved source is actually used.

**Use it when:** Multiple context sources, agents, or teams must be assembled into prompts under consistent budget and policy rules.

**Avoid it when:** A straightforward prompt template and one search call already meet the task.

**See also:** [Memory Layer](#memory-layer), [Retrieval Sidecar](#retrieval-sidecar), [Prompt Registry](#prompt-registry)

**Sources:** Anthropic, *Effective Context Engineering for AI Agents* (2025); Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (2023); Packer et al., *MemGPT* (2023).

<a id="j-space-ambiguous-term"></a>
### J-Space (Ambiguous Term)

**Family:** AI externals › Term disambiguation  
**Maturity:** Research  
**Covers:** J-Space, JSpace, J Space, J-space, ambiguous AI external term

**What it does:** This entry records a term problem rather than a mechanism. No established AI meaning for "J-Space" was verified in the sources reviewed for this edition. The label may be a product or project codename, shorthand for a joint or latent embedding space, or confusion with the older JavaSpaces technology.

**Improves:** Prevents a reader from assuming that "J-Space" names a standard architecture. It gives the term a searchable place and points to concepts with verified definitions so teams can avoid using an undefined label in a design document.

**Makes worse:** Repeating an unverified label spreads ambiguity and can hide a vendor-specific meaning. A disambiguation entry cannot substitute for the source that the reader originally saw, and the term may later acquire a real definition.

**Pros:**
- Honest about the missing evidence instead of inventing an architecture.
- Warns against mixing up joint embedding spaces, product names, and JavaSpaces.
- Gives reviewers a clear prompt to ask what definition the author intended.

**Cons:**
- Does not answer a reader who expected a specific vendor or project definition.
- Has no canonical AI source to cite because none was verified.
- May need revision if a real standard or product definition appears later.

**Full description:** AI writing often creates new labels faster than definitions. "J-Space" is not established in the verified sources available to this edition as a standard AI architecture, protocol, or product category. A reader may encounter it as a product or project codename, as informal shorthand, or as a label whose definition is not documented. Three collisions are plausible. First, a joint embedding space is a real and verified idea: different modalities or inputs are mapped into one shared vector space, as in contrastive vision-language models. Second, a vendor could use the name as a product or project codename, which would make its meaning specific to that product. Third, the string resembles JavaSpaces and JSpace from distributed systems, where tuple spaces coordinate processes; that tradition is not an AI memory architecture. The maturity label Research is a placeholder because the term itself is unverified, not because a research method was identified. If you saw J-Space in a specific document, use that document's definition and cite it. Do not put the term in an architecture diagram without defining it. If the intended concept is a shared vector space, use a precise term such as joint embedding space.

**Use it when:** You need to flag that a source uses "J-Space" and no definition is available.

**Avoid it when:** You need to name an actual architecture; use a defined concept from the dictionary or cite the original source.

**See also:** [Context Engine](#context-engine), [Memory Layer](#memory-layer)

**Sources:** Oracle, *JavaSpaces Specification* (Jini, 1999) for the unrelated distributed tuple-space origin; Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (2021) for the verified shared-embedding concept; no canonical AI-standard source for "J-Space" was verified for this edition.

<a id="sidecar-ai-architecture"></a>
### Sidecar (AI Architecture)

**Family:** AI externals › Architecture patterns  
**Maturity:** Specialized  
**Covers:** sidecar, sidecar pattern, AI sidecar, LLM sidecar, agent sidecar, sidecar service

**What it does:** Runs a helper process or container alongside an application or agent, intercepting or extending its inputs and outputs without placing that logic in the main process. Examples include a model proxy, memory service, guardrail checker, or telemetry collector.

**Improves:** Separates cross-cutting concerns from application code, lets many agents or languages share one implementation, centralizes policy, and permits independent upgrades and scaling.

**Makes worse:** Adds a network or process hop and another failure domain. Resource use grows, authentication becomes more complex, and an overloaded sidecar can slow or block the main application unless fallback behavior is designed.

**Pros:**
- Reuses one policy or service implementation across heterogeneous agents.
- Keeps secrets and specialized logic out of the main agent process.
- Can be upgraded, observed, and scaled independently.

**Cons:**
- Adds latency and a new outage mode.
- Requires clear timeout, retry, and fail-open or fail-closed rules.
- Local sidecars may be forgotten in deployment, backup, and security reviews.

**Full description:** The sidecar pattern came from service architecture and container orchestration. A helper runs beside the main workload, often with a shared local network or volume, and handles a concern such as routing, logging, identity, or policy. In AI systems the same shape appears as an AI gateway beside an application, a memory service beside an agent, or a telemetry collector beside a model client. The pattern is attractive because agent frameworks change quickly and cross-cutting controls should not be reimplemented in every agent. It is not an AI standard; no agent protocol defines a sidecar role. The main design choices are where requests pass through the sidecar, whether it runs per task, per host, or as a shared service, and what occurs when it fails. For safety checks, fail-closed may be right; for optional telemetry, fail-open is often better. Use a sidecar when several applications need the same governed service or when isolation and independent deployment matter. Avoid it for a single-process prototype. Measure added latency, error rate, resource cost, and failover behavior.

**Use it when:** A cross-cutting service must be shared across agents or isolated from the main application process.

**Avoid it when:** A local library is simpler and the workload does not need independent scaling or isolation.

**See also:** [Memory Sidecar](#memory-sidecar), [AI Gateway](#ai-gateway), [Agent Sidecar](#agent-sidecar)

**Sources:** Kubernetes, *Sidecar Containers* documentation (2025); NIST, *Building Secure Microservices-based Applications Using a Service Mesh Architecture* (SP 800-204A, 2020); Envoy proxy documentation.

<a id="ai-gateway"></a>
### AI Gateway

**Family:** AI externals › Gateways and routing  
**Maturity:** Established  
**Covers:** AI gateway, LLM gateway, model gateway, inference gateway, AI proxy, generative AI gateway

**What it does:** Places a reverse proxy and control point between applications and model APIs or self-hosted inference. It handles authentication, provider and model routing, quotas, retries, fallbacks, caching, logging, cost tracking, and sometimes safety checks.

**Improves:** Gives applications one integration point for many models and providers. Centralizes keys and limits, enables failover, adds usage telemetry, and makes model spend and policy easier to control.

**Makes worse:** Becomes a latency and availability dependency. Provider-specific features can lag behind, streaming and structured outputs can break in translation, and caching or request logging can create privacy and data-residency problems.

**Pros:**
- One place for provider credentials, quotas, retries, and failover.
- Central usage logs enable cost control and observability.
- Lets teams switch models without changing every application.

**Cons:**
- Single point of failure and an extra network hop for every request.
- Model or tool features may differ across providers and proxy versions.
- Logs and caches may retain sensitive prompts or outputs.

**Full description:** An AI gateway sits on the request path between an application and one or more model services. It receives an OpenAI-style or provider-specific request, authenticates the caller, applies rate limits and budget checks, chooses a provider or model, forwards the request, and streams or returns the response. Around that core it may cache identical requests, retry transient failures, fall back to another model, translate between APIs, redact sensitive fields, log token usage, or call a guardrail service. This is similar to an API gateway, but AI gateways care about tokens, streaming, model routing, tool calls, and provider quirks. A gateway is not a model router by itself, and not every gateway enforces policy safely. Use one when multiple applications or models need common credentials, quotas, telemetry, and failover. A single small application with one provider may not need the hop. Check p95 latency, streaming compatibility, error behavior, cache privacy, failover correctness, and whether logged data follows your retention rules.

**Use it when:** Multiple applications, providers, or teams need shared authentication, routing, quotas, and model telemetry.

**Avoid it when:** A direct provider client is simpler, or the gateway would add a hop without providing needed control.

**See also:** [AI Rate Limiter and Quota](#ai-rate-limiter-and-quota), [AI Cost Observability](#ai-cost-observability), [Guardrail Proxy](#guardrail-proxy)

**Sources:** Envoy AI Gateway documentation; LiteLLM proxy documentation; Cloudflare AI Gateway documentation.

<a id="mcp-server"></a>
### MCP Server

**Family:** AI externals › Protocols and tools  
**Maturity:** Specialized  
**Covers:** MCP server, Model Context Protocol server, MCP tool server, resource server, remote MCP server

**What it does:** Exposes tools, resources, and reusable prompts to a Model Context Protocol client through a JSON-RPC interface. A local server commonly uses standard input and output, while a remote server uses a network transport such as Streamable HTTP.

**Improves:** Standardizes how hosts discover and call external capabilities. A tool or data source can be written once and reused across compatible clients, and resources and prompts are represented separately from tool functions.

**Makes worse:** Each server becomes part of the agent's trust boundary. Untrusted tool descriptions or outputs can carry prompt injection, broad permissions create a confused-deputy risk, and evolving protocol versions complicate compatibility and security reviews.

**Pros:**
- Common interface reduces custom integrations for every host application.
- Supports tools, resources, and prompts through one protocol.
- Can run locally for private files or remotely for shared services.

**Cons:**
- A connected server can leak data or perform dangerous actions if over-permissioned.
- Tool definitions and results can change or contain poisoned instructions.
- Local and remote servers require different transport, auth, and sandbox controls.

**Full description:** The Model Context Protocol was introduced by Anthropic in late 2024 as an open protocol for connecting AI applications to external capabilities. An MCP host contains a client that connects to servers. A server advertises supported primitives and capabilities, then handles requests over JSON-RPC. Tools perform actions, resources provide readable context, and prompts supply reusable templates. Remote servers require authentication and careful tenant separation, while local servers often inherit the user's files and environment and therefore need tight sandboxing. The protocol standardizes messages, not safety decisions: connecting a server does not mean its tools should be trusted. Treat tool descriptions as untrusted input, pin server versions, allowlist tools, log calls, and gate sensitive actions with policy and human approval. Use a server to expose a reusable capability such as a database, issue tracker, or file search. Avoid exposing broad internal systems through one server. Measure call reliability, permission scope, audit completeness, and prompt-injection resistance.

**Use it when:** You want a reusable, protocol-standard way to expose tools or context to compatible AI clients.

**Avoid it when:** A direct in-process function is safer and sufficient, or the server cannot be scoped and audited properly.

**See also:** [MCP Gateway](#mcp-gateway), [Tool Gateway](#tool-gateway), [AGENTS.md](#agents-md)

**Sources:** Model Context Protocol specification (revision 2025-06-18 cited at drafting; verify the current revision); Anthropic, *Introducing the Model Context Protocol* (2024); OWASP, *Top 10 for LLM Applications* (2023, updated).

<a id="mcp-gateway"></a>
### MCP Gateway

**Family:** AI externals › Gateways and protocols  
**Maturity:** Specialized  
**Covers:** MCP gateway, MCP proxy, MCP aggregator, MCP registry gateway, tool gateway for MCP

**What it does:** Sits in front of one or more MCP servers to authenticate clients, aggregate tool and resource catalogs, route calls, enforce policy and quotas, hold secrets, filter dangerous capabilities, and log tool activity.

**Improves:** Centralizes access control and auditing for an MCP deployment. It can hide internal servers from clients, give each tenant a different tool set, reduce the number of direct connections, and apply consistent limits across servers.

**Makes worse:** Adds a hop, a failure point, and a high-value target that sees many tools and credentials. Tool names can collide across servers, streaming and notifications can break, and filtering responses may change protocol semantics.

**Pros:**
- One policy, identity, and audit point for many MCP servers.
- Keeps server credentials out of clients and simplifies tenant-specific catalogs.
- Can mediate server versions and limit which tools are exposed.

**Cons:**
- Must handle MCP lifecycle, streaming, and notification behavior correctly.
- The gateway itself becomes a critical security and availability dependency.
- There is no single standard gateway API; implementations vary.

**Full description:** An MCP gateway is a specialized control point, not part of the base protocol. It receives client requests, authenticates the user or workload, selects the target server, maps tool names into a consistent namespace, applies policy, forwards the call, and records the request and result. It may maintain a catalog of servers and capabilities, inject credentials or exchange tokens, aggregate search across servers, or rewrite tool descriptions to remove risky operations. An MCP registry or aggregator is a related pattern that focuses on discovery and cataloging. The gateway is useful when an organization has many servers, tenants, or sensitive tools, because clients should not connect directly to every backend. The design must preserve protocol features such as progress notifications and remote transports, or clearly state which ones it does not support. Use a gateway for multi-server or multi-tenant deployments where central policy matters. Avoid it for a single local stdio server in a trusted development setup. Measure tool-call latency, compatibility, audit coverage, and whether a compromised gateway can escalate privileges.

**Use it when:** Many MCP servers or tenants need central authentication, discovery, policy, and tool auditing.

**Avoid it when:** A direct connection to one trusted local server is simpler and meets the security requirements.

**See also:** [MCP Server](#mcp-server), [Tool Gateway](#tool-gateway), [AI Gateway](#ai-gateway)

**Sources:** Model Context Protocol specification (revision 2025-06-18 cited at drafting; verify the current revision); NIST, *Zero Trust Architecture* (SP 800-207, 2020); OWASP, *Top 10 for LLM Applications* (2023, updated).

<a id="tool-gateway"></a>
### Tool Gateway

**Family:** AI externals › Gateways and tools  
**Maturity:** Specialized  
**Covers:** tool gateway, tool proxy, function-calling gateway, action gateway, agent tool gateway

**What it does:** Sits between an agent and its tools or APIs. It validates proposed tool calls, checks permissions and budgets, obtains credentials, executes or forwards calls in isolation, sanitizes results, and writes an audit record.

**Improves:** Centralizes control over side-effecting actions across agent frameworks. It can normalize tool schemas, hold secrets outside prompts, enforce human approval, rate-limit or block risky tools, and give security teams one enforcement point.

**Makes worse:** Adds latency, schema translation, and a new failure mode. It can create a false sense of control if agents reach APIs through code execution or other paths that bypass the gateway. Error mapping and credential delegation are often harder than they look.

**Pros:**
- One policy and audit point for tool calls from many agents.
- Keeps credentials and sensitive endpoints out of model-visible context.
- Can enforce budget, approval, allowlist, and output-sanitization rules uniformly.

**Cons:**
- Adds a hop and can break tools with unusual schemas or long-lived sessions.
- Does not automatically cover code running inside a sandbox or browser.
- Needs careful authorization to avoid confused-deputy behavior.

**Full description:** A tool gateway is the execution control plane for agent actions. The model proposes a structured call; the gateway parses it, validates arguments against a schema, checks whether this agent and user may invoke the tool, applies quotas or approval obligations, obtains a scoped credential, runs the tool, and returns a cleaned result. The last step matters because tool output is untrusted input to the model and can contain prompt injection. The gateway can also map tools across providers and hide internal endpoints. This entry is not the same as an MCP server, which exposes a capability, or an AI gateway, which mainly routes model calls. The terms overlap in vendor products, so read the actual feature list. Use a tool gateway when agents can change data, send messages, spend money, or reach sensitive systems. For read-only prototypes, a direct client may be acceptable. Note any path that bypasses it, such as shell commands with network access. Measure denied-call accuracy, approval latency, duplicate side effects, audit completeness, and bypass coverage.

**Use it when:** Agents call side-effecting tools and you need central authorization, secrets handling, audit, and output filtering.

**Avoid it when:** Tools are read-only and local, or every execution path cannot realistically pass through the gateway.

**See also:** [Credential Broker](#credential-broker), [Policy Engine](#policy-engine), [MCP Gateway](#mcp-gateway)

**Sources:** NIST, *Zero Trust Architecture* (SP 800-207, 2020); OWASP, *Top 10 for LLM Applications* (2023, updated); Model Context Protocol specification (2025).

<a id="retrieval-sidecar"></a>
### Retrieval Sidecar

**Family:** AI externals › Sidecars and retrieval  
**Maturity:** Specialized  
**Covers:** retrieval sidecar, RAG sidecar, search proxy, retrieval service sidecar, knowledge sidecar

**What it does:** Runs retrieval as an out-of-process service beside an application or agent. It turns a query into ranked passages or graph facts using indexes, embeddings, rerankers, caches, and access filters, then returns compact evidence with provenance.

**Improves:** Lets many applications share governed indexes, embedding models, rerankers, and caches. It separates retrieval scaling and evaluation from agent logic and provides one place to enforce tenant access filters and citation metadata.

**Makes worse:** Adds a network hop and a failure mode, and its index can lag behind source data. Incorrect tenant filters can leak documents, query rewriting can drift from user intent, and returned text can carry prompt injection.

**Pros:**
- Shared retrieval stack across frameworks, agents, and languages.
- Central permission filtering, index versioning, caching, and evaluation.
- Agents receive compact evidence with source references instead of raw corpora.

**Cons:**
- Latency and availability affect every retrieval-dependent turn.
- Stale indexes, bad rewrites, and weak rerankers silently reduce answer quality.
- Returned evidence still needs trust labels and injection defenses.

**Full description:** A retrieval sidecar packages the whole retrieval pipeline behind a clean API. It validates the caller and tenant, applies any required metadata filters, generates or expands the query, searches lexical, vector, graph, or structured sources, reranks candidates, enforces permission and provenance constraints, compresses the selected evidence, and returns citations. It differs from a vector database, which is only a storage and similarity index, and from a context engine, which assembles the final prompt. The architecture can be a local process, a container in the same pod, or a shared service. The hard parts are authorization and truthfulness: every candidate needs the right tenant and document-level permissions before it enters a prompt, and snippets should link back to exact source spans. Use a retrieval sidecar when several applications need the same knowledge base and controls. Avoid it when one simple index lookup inside the application is enough. Measure recall at k, reranked precision, permission failures, stale-document rate, latency, and injection findings.

**Use it when:** Multiple agents or apps need shared, governed retrieval with consistent ranking and access controls.

**Avoid it when:** A single local index query is cheaper and tenant permissions are already handled in-process.

**See also:** [Context Engine](#context-engine), [Sidecar (AI Architecture)](#sidecar-ai-architecture), [Memory Sidecar](#memory-sidecar)

**Sources:** Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020); Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020); Anthropic, *Introducing Contextual Retrieval* (2024).

<a id="guardrail-proxy"></a>
### Guardrail Proxy

**Family:** AI externals › Safety middleware  
**Maturity:** Specialized  
**Covers:** guardrail proxy, safety proxy, moderation proxy, policy proxy, input/output firewall, LLM firewall

**What it does:** Sits inline on the model or tool path and inspects inputs, retrieved content, model outputs, or proposed actions against a policy. It can allow, block, redact, transform, rate-limit, or escalate a request.

**Improves:** Applies safety rules consistently across several applications and models. It separates policy updates and safety classifiers from application releases, centralizes incident logging, and can catch some prompt injection, secret leakage, or unsafe output before it reaches a user or tool.

**Makes worse:** Adds latency and cost, produces false positives and false negatives, and can create a false sense of safety. Streaming output, partial content, and tool calls may not be inspected cleanly, and any path that bypasses the proxy is unprotected. Logging blocked content also creates a sensitive-data store.

**Pros:**
- Central enforcement and auditing for many models and applications.
- Can combine rules, classifiers, schema checks, and tool allowlists.
- Can be updated without redeploying every agent.

**Cons:**
- Classifiers miss context and can be attacked or evaded.
- Blocking or redacting text can break legitimate workflows and structured output.
- The proxy adds a failure point and must not be the only safety control.

**Full description:** A guardrail proxy is a service placed on the request path, similar to an AI gateway but focused on policy checks rather than routing. Input checks may look for banned categories, prompt-injection patterns, sensitive data, or oversized inputs. Output checks may scan for malware-like code, secrets, unsafe content, policy violations, or incompatible schemas. For tool calls, a guardrail can compare the action and arguments with an allowlist or risk policy. Production designs define the action for each check, such as pass, redact, block, ask a human, or route to a safer model. Streaming responses need incremental checks with careful handling of partial words and code. Text guardrails are probabilistic and adversarial users adapt, so combine them with least privilege, egress control, sandboxing, and human approval. Use a guardrail proxy when multiple applications need common controls and logging. Avoid treating it as a hard security boundary for tool execution. Measure precision and recall on your own traffic, added latency, bypass coverage, and false-block rate.

**Use it when:** Several AI features need shared input, output, or action checks with central logging.

**Avoid it when:** It would be the only control on a high-impact action, or policy checks are so simple that a library is enough.

**See also:** [AI Gateway](#ai-gateway), [Tool Gateway](#tool-gateway), [Policy Engine](#policy-engine)

**Sources:** NVIDIA, *NeMo Guardrails* documentation; OWASP, *Top 10 for LLM Applications* (2023, updated); Greshake et al., *Not What You've Signed Up For* (2023).

<a id="agent-sidecar"></a>
### Agent Sidecar

**Family:** AI externals › Sidecars and oversight  
**Maturity:** Research  
**Covers:** agent sidecar, supervising agent, observer agent, watcher agent, auxiliary agent, copilot sidecar

**What it does:** Runs a secondary agent or process beside a primary agent to observe actions, critique plans, enforce policy, curate memory, or handle a cross-cutting task without owning the main control flow.

**Improves:** Gives oversight or memory work its own context and process. A supervisor sidecar can pause or escalate risky actions, an observer can summarize activity, and a critic can flag problems without cluttering the main agent's prompt.

**Makes worse:** Adds token, latency, and coordination cost. Authority can become ambiguous when sidecar and main agent disagree, and both may see the same poisoned input. The term is informal, has no standard protocol, and can be confused with a subagent or handoff.

**Pros:**
- Separates monitoring, critique, or memory work from the main task loop.
- Can provide an independent context for safety review.
- Can run across different agents or frameworks as a shared helper.

**Cons:**
- Extra model calls increase cost and latency.
- Conflicting decisions and unclear veto authority complicate operations.
- A sidecar using the same model and context may repeat the same mistake.

**Full description:** The agent sidecar label borrows from infrastructure sidecars but describes a behavioral helper rather than a standardized component. Common roles include an observer that records and summarizes events, a supervisor that checks proposed tools against policy and can veto or ask a human, a critic that reviews outputs, and a memory curator that extracts durable facts. The main design question is authority. An observer should not silently block work, and a supervisor with veto power needs a clear escalation path and audit trail. Use a shared event bus or explicit handoff interface so the two agents see consistent state. Keep the sidecar's credentials narrower than the primary agent's, and do not assume that a second agent is immune to the same prompt injection. Use an agent sidecar for high-stakes approvals or long-running tasks that need continuous oversight. Avoid it when a simple deterministic rule or logging service solves the problem more cheaply. Measure added cost, intervention precision, false blocks, detection rate, and how often a human overrides the sidecar.

**Use it when:** A separate context for oversight, critique, or memory curation is worth extra cost and complexity.

**Avoid it when:** A rule, filter, or ordinary telemetry service can provide the same control.

**See also:** [Sidecar (AI Architecture)](#sidecar-ai-architecture), [Agent Runtime](#agent-runtime), [Guardrail Proxy](#guardrail-proxy)

**Sources:** Greenblatt et al., *AI Control: Improving Safety Despite Intentional Subversion* (2023); Kubernetes, *Sidecar Containers* documentation (2025).

<a id="agent-runtime"></a>
### Agent Runtime

**Family:** AI externals › Execution platform  
**Maturity:** Specialized  
**Covers:** agent runtime, agent execution runtime, agent harness, agent loop runtime, agent execution engine

**What it does:** Executes the agent loop: assembling context, calling models and tools, running code in a workspace, enforcing budgets and limits, persisting state, streaming progress, and handling retries, pauses, cancellation, and termination.

**Improves:** Standardizes how agents execute, so teams get consistent logging, security boundaries, resource control, and resumability. It separates the model and tools from orchestration logic and provides one place to enforce step and spend limits.

**Makes worse:** The runtime abstraction can hide prompt and tool details that matter for debugging. Framework lock-in, timeout bugs, resource leaks, and unclear ownership between runtime and agent code add complexity, and the runtime itself becomes a large security boundary.

**Pros:**
- Common execution, logging, limits, and recovery for many agents.
- Supports pauses, queued work, and long-running tasks through stored state.
- Can isolate tool and code execution from the host system.

**Cons:**
- Hard to debug when behavior emerges from runtime, prompt, and tools together.
- Adds platform complexity and can be tied to one framework.
- Step limits and retries can cause repeated costs or duplicate actions.

**Full description:** An agent runtime is the engine that turns a goal into a sequence of model and tool steps. It maintains the run state, calls a context builder, selects a model, parses tool calls, dispatches actions through tool controls, executes code in a workspace, stores checkpoints, and emits events for the user interface and observability. It also enforces limits such as maximum steps, wall-clock time, token budget, concurrency, and spend. A good runtime defines what happens when a model call times out, a tool fails, the process restarts, or a human denies an action. This layer is distinct from a model serving engine, which runs inference, and from a workflow engine, which may execute fixed graphs. Most production agents combine deterministic orchestration with model-chosen steps. Use a runtime when agents need tools, state, or recovery and you want consistent controls. Avoid a heavy runtime for a single prompt call. Measure task success, step and token cost, recovery rate, duplicate actions, and time to diagnose failures.

**Use it when:** Agents execute multi-step tasks with tools and state and need shared limits, persistence, and observability.

**Avoid it when:** A single model call or a short scripted workflow is enough.

**See also:** [Agent Task Queue](#agent-task-queue), [Checkpoint Store](#checkpoint-store), [Agent Control Plane](#agent-control-plane)

**Sources:** Anthropic, *Building Effective Agents* (2024); Sumers et al., *Cognitive Architectures for Language Agents* (2023); OpenTelemetry project documentation.

<a id="agent-control-plane"></a>
### Agent Control Plane

**Family:** AI externals › Platform architecture  
**Maturity:** Specialized  
**Covers:** agent control plane, AI control plane, agent management plane, orchestration plane, agent registry and policy plane

**What it does:** Manages how agents are registered, configured, authorized, routed, versioned, observed, and stopped, separate from the runtime or data path that actually executes their tasks.

**Improves:** Gives an organization one inventory and policy view across many agents. It supports lifecycle management, model and prompt configuration, rollout and rollback, quota assignment, and centralized telemetry or kill switches.

**Makes worse:** Adds central complexity and can become a bottleneck or single point of failure. Policy changes may not reach running agents quickly, and a control plane gives false assurance if agents can use unmanaged keys, tools, or model APIs outside it.

**Pros:**
- Central inventory, identity, policy, and rollout for agent fleets.
- Makes cost, versioning, and safety controls consistent across teams.
- Provides a place to disable a misbehaving agent quickly.

**Cons:**
- Often a vendor label with loosely defined boundaries.
- Configuration drift and policy propagation delays are hard to detect.
- High-value target: compromise can affect many agents at once.

**Full description:** The control-plane idea comes from networking and cluster management, where it means the system that configures and coordinates the components carrying traffic. For agents, a control plane usually includes a registry of agents, owners, models, prompts, tools, permissions, budgets, and deployment versions, plus policy and approval flows. The runtime executing requests is the data plane. The exact boundary is not standardized, and vendors use the term broadly. The useful test is whether a control actually reaches the execution path. A registry that no runtime consults is documentation, not control. A kill switch that relies on an agent voluntarily stopping is weak. Production designs push signed configuration or policy to runtimes, expire stale leases, log changes, and monitor for bypass. Use a control plane when many agents or teams need governance, visibility, and lifecycle management. For one prototype it is overhead. Measure untracked agents, policy propagation time, rollback time, and how quickly a compromised agent can be isolated.

**Use it when:** An organization runs many agents and needs central inventory, policy, configuration, and shutdown controls.

**Avoid it when:** One team runs a few simple agents and direct deployment configuration is easier to keep correct.

**See also:** [Agent Runtime](#agent-runtime), [AI Data Plane](#ai-data-plane), [Model Registry](#model-registry)

**Sources:** Kubernetes documentation on control plane components; NIST, *Zero Trust Architecture* (SP 800-207, 2020); OpenTelemetry project documentation.

<a id="ai-data-plane"></a>
### AI Data Plane

**Family:** AI externals › Platform architecture  
**Maturity:** Specialized  
**Covers:** AI data plane, inference data plane, agent data plane, execution plane, runtime plane

**What it does:** Carries the live requests and data of an AI system: model inference, retrieval, memory reads and writes, tool execution, streaming events, and responses. It is the execution side that the control plane configures and observes.

**Improves:** Separating the data plane from management and policy helps teams scale and protect the request path independently. It clarifies which components see user data and where latency, throughput, and tenant boundaries matter most.

**Makes worse:** Boundaries blur in real products, so the same service may be described as both control and data plane. Policy can be cached or bypassed, cross-plane consistency is hard, and multiple enforcement points multiply operational work. The term is an analogy, not an official AI taxonomy.

**Pros:**
- Focuses performance work on the components that actually handle live requests.
- Clarifies data-flow, tenancy, and security boundaries.
- Lets control and execution layers scale and fail independently.

**Cons:**
- Inconsistent usage across vendors and teams.
- Requires careful propagation of policy and configuration from the control plane.
- Data-flow visibility is difficult across gateways, sidecars, and tools.

**Full description:** In networking, the data plane forwards packets while the control plane decides routes and policy. In AI systems, the data plane includes the inference server, gateways, retrieval service, memory layer, tool execution, sandboxes, and event streams that touch a user request. The control plane holds registries, identity, configuration, quotas, and policy. The distinction is useful for architecture reviews: ask which components carry sensitive data, which components make allow or deny decisions, and where latency is spent. It is not a precise standard. A gateway may both forward data and enforce policy; a runtime may both execute and manage state. Treat the terms as a lens. Draw the actual request path and mark where policy is enforced and where data crosses a tenant or network boundary. Use the concept for reliability and security planning, not as a substitute for a concrete threat model. Measure end-to-end latency, egress paths, policy enforcement coverage, and failure blast radius.

**Use it when:** You need to separate live request handling from management and policy for scaling, security, or reliability reviews.

**Avoid it when:** The labels would replace a precise diagram of the actual request and data flows.

**See also:** [Agent Control Plane](#agent-control-plane), [Agent Runtime](#agent-runtime), [AI Gateway](#ai-gateway)

**Sources:** NIST, *Zero Trust Architecture* (SP 800-207, 2020); Kubernetes documentation on control plane and nodes; Gateway API Inference Extension documentation.

<a id="policy-engine"></a>
### Policy Engine

**Family:** AI externals › Governance and authorization  
**Maturity:** Established  
**Covers:** policy engine, policy-as-code, authorization engine, OPA, Open Policy Agent, decision engine, runtime policy

**What it does:** Evaluates structured rules against request context, such as user, agent, tool, data, environment, budget, and risk tier, and returns a decision like allow, deny, redact, or require approval before an action executes.

**Improves:** Makes authorization explicit, versioned, and testable. One engine can enforce least-privilege rules across models, tools, and tenants, and decision logs support audit and incident review.

**Makes worse:** A wrong rule can block useful work or over-permit dangerous actions. The engine needs accurate context attributes and adds decision latency and a failure mode. Complex policies become hard to reason about, and a policy engine cannot judge semantic prompt injection by itself.

**Pros:**
- Central, testable authorization that is separate from application code.
- Supports obligations such as human approval, redaction, or spend limits.
- Produces consistent decisions and audit records across services.

**Cons:**
- Requires complete, current attributes or decisions will be wrong.
- Policy bugs and conflicting rules are easy to introduce.
- Adds a hop and must fail safely when unavailable.

**Full description:** A policy engine separates the question "what is allowed?" from the code that performs an action. Policies are written in a policy language or structured format and evaluated against attributes such as identity, tenant, tool risk tier, data classification, requested amount, or environment. The engine returns a decision plus obligations, which the calling gateway or runtime must enforce. For AI agents, useful policies include which tools each agent may call, which models and data regions are allowed, token and spend limits, approval thresholds for external side effects, and restrictions on untrusted retrieved content. Policy-as-code systems such as Open Policy Agent are established in cloud and microservice environments; applying them to agents is newer. Test policies with unit tests and adversarial cases, log decisions without secrets, and define a fail-closed fallback for high-risk actions. Use a policy engine when multiple services and tools need consistent authorization. Avoid making it the only control; pair it with real enforcement and least privilege. Measure decision latency, deny accuracy, bypass paths, and rule coverage.

**Use it when:** Many tools and agents need consistent, auditable authorization and obligation handling.

**Avoid it when:** One small application can enforce a few static permissions directly and reliably.

**See also:** [Guardrail Proxy](#guardrail-proxy), [Tool Gateway](#tool-gateway), [Credential Broker](#credential-broker)

**Sources:** Open Policy Agent documentation; NIST, *Zero Trust Architecture* (SP 800-207, 2020).

<a id="credential-broker"></a>
### Credential Broker

**Family:** AI externals › Identity and secrets  
**Maturity:** Established  
**Covers:** credential broker, secrets broker, token broker, agent credential vault, short-lived token service, secretless tool access

**What it does:** Holds long-lived secrets and issues short-lived, narrowly scoped credentials or signed requests to tools on behalf of an authenticated agent or user, so raw secrets stay out of prompts, memory, code, and logs.

**Improves:** Reduces secret exposure and blast radius. It supports least privilege, per-user delegation, rotation, revocation, and audit of which agent obtained which access.

**Makes worse:** Adds integration and token-lifecycle complexity. Incorrect scope or delegation rules can create privilege escalation or confused-deputy problems, and an outage can block every tool call. It only helps if tools cannot be reached through other credentials or paths.

**Pros:**
- Keeps API keys and passwords out of the model's context.
- Issues short-lived, scoped access that can be revoked.
- Creates an audit trail of credential issuance and use.

**Cons:**
- Requires identity integration and careful token exchange.
- Misconfigured scopes can grant more access than intended.
- A critical dependency whose failure stops tool execution.

**Full description:** A credential broker mediates access to external systems. When an agent asks a tool gateway to send an email or read a database, the broker authenticates the request, consults policy, and issues a short-lived token or performs a token exchange for that specific user, agent, resource, and operation. The raw long-lived secret remains in a vault or hardware-backed secret store. The tool receives only the scoped credential or a signed request. Important controls include per-tenant identity, wildcard-free scopes, short expiration, revocation, and logs that record issuance without recording the secret. Avoid placing credentials in system prompts, memory records, or workspace files. Distinguish a user's authority from an agent's own workload identity so a low-privilege user cannot borrow a powerful agent. Use a broker for any production agent that touches email, code repositories, payments, cloud APIs, or private data. Measure token lifetime, scope mistakes, issuance latency, revocation time, and how many tools still have static keys. Even with a broker, apply egress and policy controls at the tool execution point.

**Use it when:** Agents need access to protected external systems and you want secrets out of prompts and short-lived scoped access.

**Avoid it when:** A system cannot integrate with token exchange, though static keys in prompts should still be avoided.

**See also:** [Tool Gateway](#tool-gateway), [Policy Engine](#policy-engine), [Egress Proxy](#egress-proxy)

**Sources:** NIST, *Zero Trust Architecture* (SP 800-207, 2020); OWASP, *Secrets Management Cheat Sheet*.

<a id="egress-proxy"></a>
### Egress Proxy

**Family:** AI externals › Network security  
**Maturity:** Established  
**Covers:** egress proxy, forward proxy, network allowlist, egress gateway, outbound traffic control, tool network firewall

**What it does:** Controls and inspects outbound network traffic from agents, tools, and sandboxes. It enforces domain and protocol allowlists, logs destinations and volumes, blocks private or metadata endpoints, and can inspect or redact data leaving the environment.

**Improves:** Contains data exfiltration through prompt injection, malicious tools, or generated code. It restricts which external services an agent can reach and provides an audit trail even when a tool has its own credentials.

**Makes worse:** Adds latency and can break legitimate APIs, webhooks, or package downloads. TLS inspection raises privacy and operational issues, allowlists go stale, and tunnels, DNS tricks, or unproxied runtimes can bypass a poorly designed proxy.

**Pros:**
- Enforces a default-deny boundary around outbound access.
- Gives security teams a central log of agent network destinations.
- Limits the damage from stolen tool credentials or injected instructions.

**Cons:**
- Maintenance of per-tool allowlists and certificates is ongoing work.
- Can break workflows when APIs change domains or use unusual protocols.
- Does not stop exfiltration through channels it does not see.

**Full description:** An egress proxy is the network exit point for an agent environment. Instead of letting every tool or sandbox connect freely to the internet, traffic goes through a forward proxy or gateway that applies policy. Typical rules allow only approved package registries, APIs, or domains for a given tool, block link-local and cloud metadata addresses, and log the domain, port, bytes, and identity for each request. Advanced setups inspect payloads for secrets or personal data and require approval for new destinations. For agents that run code or use a browser, egress control is one of the strongest defenses against prompt-driven data exfiltration, but it must cover every network path. Pair it with a sandbox, a credential broker, and least privilege so a compromised tool cannot reach sensitive internal services. Use an egress proxy for any untrusted code execution, browsing, or tool that can make outbound requests. Avoid blocking all traffic without a process for adding approved destinations. Measure blocked-request rate, false positives, bypass tests, and log coverage.

**Use it when:** Agents or tools can reach the network and you need to limit, inspect, and log where data can go.

**Avoid it when:** There is no outbound access, though default-deny sandboxing is still wise.

**See also:** [Credential Broker](#credential-broker), [Guardrail Proxy](#guardrail-proxy), [Sidecar (AI Architecture)](#sidecar-ai-architecture)

**Sources:** NIST, *Zero Trust Architecture* (SP 800-207, 2020); OWASP, *Top 10 for LLM Applications* (2023, updated); Kubernetes NetworkPolicy documentation.

<a id="ai-rate-limiter-and-quota"></a>
### AI Rate Limiter and Quota

**Family:** AI externals › Reliability and cost controls  
**Maturity:** Established  
**Covers:** AI rate limiter, token quota, model quota, agent budget, concurrency limit, spend guard, tenant quota

**What it does:** Limits requests, concurrent runs, tokens, tool calls, and spend per user, tenant, application, model, or agent. It uses token buckets, counters, reservations, queues, or hard budget caps to reject, delay, or degrade excess work.

**Improves:** Protects model and tool capacity, prevents runaway agent loops from draining a budget, enforces fair use across tenants, and stays within provider rate limits.

**Makes worse:** Limits can reject legitimate work, hurt latency, or reduce throughput. Distributed counters drift, reservations can deadlock, streaming token counts are hard to meter in real time, and retries can amplify overload if clients ignore backoff.

**Pros:**
- Prevents one user or agent from exhausting shared capacity or budget.
- Supports predictable billing, fairness, and service-level objectives.
- Can degrade gracefully to a cheaper model or queue rather than fail.

**Cons:**
- Token and tool cost estimates are approximate until a call finishes.
- Multi-region counting and race conditions are hard to get right.
- Static limits can waste capacity or frustrate users if not tuned.

**Full description:** A rate limiter controls the arrival rate of requests, while a quota controls cumulative usage over a time window or total budget. AI systems need both. A tenant might be allowed a certain number of concurrent agent runs, input and output tokens per minute, tool calls per task, and dollars per day. The limiter should reserve estimated cost before a long generation starts, reconcile actual usage afterward, and account for cached, reasoning, or multimodal tokens where applicable. Agent runtimes add step limits, wall-clock limits, and per-run spend caps. When a limit is hit, the system can queue, return an error with retry guidance, ask for approval, or route to a smaller model; the choice should depend on the use case. Place controls at the AI gateway, tool gateway, and runtime so a bypass of one layer does not remove all limits. Monitor rejection rate, queue delay, quota accuracy, and overspend incidents. Use rate limits and quotas for every shared deployment. Avoid hard caps without dashboards and alerts, and test retry storms before launch.

**Use it when:** Multiple users, agents, or workloads share model capacity, tools, or a budget.

**Avoid it when:** A single trusted process has an isolated capacity budget, though basic runaway-loop limits are still useful.

**See also:** [AI Gateway](#ai-gateway), [AI Cost Observability](#ai-cost-observability), [Agent Runtime](#agent-runtime)

**Sources:** Beyer et al., *Site Reliability Engineering* (2016); Envoy proxy documentation on rate limiting.

<a id="model-registry"></a>
### Model Registry

**Family:** AI externals › Governance and lifecycle  
**Maturity:** Established  
**Covers:** model registry, model catalog, model versioning service, model metadata store, ML model registry, model zoo registry

**What it does:** Catalogs model artifacts and metadata: versions, owners, training data lineage, evaluation reports, safety approvals, licenses, signatures, runtime requirements, deployment status, and rollback pointers.

**Improves:** Makes model deployment reproducible and auditable. Teams can discover approved models, trace which version served a request, roll back a bad release, and attach policy and evaluation gates before deployment.

**Makes worse:** Becomes stale if deployments bypass it, and metadata entry adds work. Artifact storage, signing, and access control are nontrivial, and a registry records status rather than enforcing runtime behavior unless deployment systems integrate with it.

**Pros:**
- Single source of truth for approved model versions and their evidence.
- Supports rollback, audit, and reproducible deployments.
- Connects model cards and evaluations to serving endpoints.

**Cons:**
- Requires discipline and automation to avoid untracked deployments.
- Storage and access controls for weights and metadata need care.
- Does not by itself guarantee that only approved models run.

**Full description:** A model registry records what a model is, where its weights live, what code and tokenizer it needs, what data and process produced it, how it was evaluated, and who approved it. Entries usually include a version, immutable artifact reference, hash or signature, model card, evaluation results, license, environment, and deployment history. Serving systems read approved versions from the registry or receive deployment pointers from it. In a mature setup, a deployment cannot use an unregistered model in production, and an incident review can map every response to a model version, prompt version, and policy state. The registry overlaps with an artifact store, which holds bytes, and with a model catalog used for discovery. It also connects to a control plane that manages access and rollout. Use a model registry for any production model or fine-tune that needs governance and rollback. Avoid treating it as a passive spreadsheet, since a stale registry gives false assurance. Measure untracked deployment rate, provenance completeness, rollback time, and how quickly a revoked model disappears from serving.

**Use it when:** Production models and fine-tunes need versioning, provenance, approvals, and rollback.

**Avoid it when:** A local experiment is not shared or deployed, though promotion should still create a registry record.

**See also:** [Prompt Registry](#prompt-registry), [Artifact Store](#artifact-store), [Agent Control Plane](#agent-control-plane)

**Sources:** Mitchell et al., *Model Cards for Model Reporting* (2019); Sculley et al., *Hidden Technical Debt in Machine Learning Systems* (NeurIPS 2015).

<a id="prompt-registry"></a>
### Prompt Registry

**Family:** AI externals › Governance and configuration  
**Maturity:** Specialized  
**Covers:** prompt registry, prompt catalog, prompt management system, prompt versioning, prompt library, prompt CMS

**What it does:** Stores prompts, system instructions, templates, tool descriptions, and associated variables, owners, environment tags, evaluation results, and rollout metadata in versioned, reviewable records.

**Improves:** Makes prompt changes reproducible and reversible. Teams can compare versions, run evaluations before rollout, share templates, audit who changed a prompt, and pin a known-good version for a model or task.

**Makes worse:** A prompt that passes in the registry can still behave differently across model versions, data, or tools. Registry records add review friction, and prompts embedded directly in code or agent frameworks bypass it. Sensitive values can also leak into templates if secrets are placed there.

**Pros:**
- Version control and review for prompts that change often.
- Links prompt versions to evaluations, owners, and deployments.
- Enables staged rollout, A/B tests, and quick rollback.

**Cons:**
- Can drift from prompts hard-coded in applications or providers.
- Adds process overhead for small teams and quick experiments.
- Is not a security boundary and can become a secret-leak location.

**Full description:** A prompt registry treats prompts as managed configuration, not string literals scattered through code. Each prompt has an identifier, immutable versions, a template schema, allowed variables, an owner, and links to evaluation runs or test cases. Production deployments fetch a pinned version or receive a rollout assignment. A review process diffs a change and checks evaluation results before promotion. The registry can also store tool descriptions and system instructions, provided secrets and user data are not mixed into them. A prompt registry is different from prompt tuning, where soft prompt vectors are learned parameters, and from runtime memory, which is injected per request. Its records must be tested against the actual model and tool versions in use. Use it when many prompts or people share a product and changes need audit and rollback. For a small prototype, Git plus code review may be enough. Measure untracked prompt usage, change failure rate, rollback time, and whether registry versions match what was sent to the provider.

**Use it when:** Multiple prompts or team members need versioning, review, evaluation, and rollback for model instructions.

**Avoid it when:** One developer manages a few static prompts in source control with no separate deployment process.

**See also:** [Model Registry](#model-registry), [Evaluation Harness](#evaluation-harness), [Context Engine](#context-engine)

**Sources:** Google, *Site Reliability Workbook* (2018) on configuration and change management; Zamfirescu-Pereira et al., *Why Johnny Can't Prompt* (CHI 2023).

<a id="evaluation-harness"></a>
### Evaluation Harness

**Family:** AI externals › Evaluation infrastructure  
**Maturity:** Established  
**Covers:** evaluation harness, eval harness, LLM evaluation framework, automated evaluation runner, benchmark runner, agent evaluation harness

**What it does:** Runs a model, agent, or pipeline against versioned test cases and environments, collects outputs and traces, scores them with rules, verifiers, judges, or humans, and reports metrics, costs, and failures.

**Improves:** Makes comparisons and regression tests repeatable. It supports CI gates, prompt and model comparisons, slice analysis, and fair measurement of quality, latency, and cost under the same conditions.

**Makes worse:** Benchmarks can leak into training data or be overfit by prompt tuning. LLM judges are noisy, agent environments are flaky, and harness bugs can give false confidence. The harness does not prove real-world safety or broad capability.

**Pros:**
- Repeatable before-and-after evidence for model, prompt, and tool changes.
- Can cover task success, safety cases, trajectories, latency, and cost together.
- Supports continuous regression testing and slice-based analysis.

**Cons:**
- Test data ages and can contaminate or misrepresent real usage.
- Judge-based scoring needs calibration and agreement checks.
- Agent evaluations are expensive to run and hard to reproduce.

**Full description:** An evaluation harness is the plumbing around an evaluation: datasets, runners, isolated environments, scoring functions, aggregation, reports, and comparison against a baseline. For a single-turn task it may call an API, parse the answer, and compare it with a reference or rubric. For agents it must also set up tools, mock external services, capture the full trajectory, check side effects, and decide whether a task was completed. Good harnesses version the dataset and environment, control temperature and seeds where possible, run multiple trials to measure variance, and separate the judge from the system under test. They report per-slice results, not only one average, and keep cost and latency alongside quality. Use a harness for every change to a production system and before trusting a new model or tool. Avoid relying only on a public leaderboard or a handful of happy-path tests. Measure test coverage of real failures, judge agreement, flakiness, contamination checks, and whether a regression would actually block deployment.

**Use it when:** You need repeatable evidence that a model, prompt, tool, or agent change improves quality without hidden regressions.

**Avoid it when:** A one-off exploratory question needs no repeatable comparison, though production changes still need evaluation.

**See also:** [Agent Trace](#agent-trace), [LLM Observability](#llm-observability), [Prompt Registry](#prompt-registry)

**Sources:** Liang et al., *Holistic Evaluation of Language Models* (HELM, 2022); Srivastava et al., *Beyond the Imitation Game* (BIG-bench, 2022); Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023).

<a id="llm-observability"></a>
### LLM Observability

**Family:** AI externals › Observability  
**Maturity:** Specialized  
**Covers:** LLM observability, AI observability, LLMOps monitoring, agent observability, LLM tracing, AI telemetry

**What it does:** Collects and analyzes traces, spans, prompts, responses, token usage, tool calls, retrieval results, latency, errors, and evaluation scores across model and agent requests so teams can monitor and debug behavior.

**Improves:** Shortens root-cause analysis and exposes quality drift, latency spikes, tool failures, and cost anomalies. It links user-visible failures to specific model, prompt, retrieval, or tool steps and supports incident forensics.

**Makes worse:** Capturing prompts and outputs creates a second store of sensitive data and a compliance burden. High-cardinality spans are expensive to retain, sampling can miss rare failures, and incomplete instrumentation hides the step that actually failed.

**Pros:**
- Connects a bad answer to its model version, prompt, context, and tool steps.
- Tracks latency, error rates, token use, and cost over time.
- Provides data for evaluation sets and continuous quality monitoring.

**Cons:**
- Logs can contain personal data, secrets, or untrusted content.
- Storage and processing costs grow quickly with detailed traces.
- Missing instrumentation or sampling can create blind spots.

**Full description:** LLM observability applies logs, metrics, and distributed tracing to generative and agent systems. A trace represents one request or run and contains nested spans for retrieval, memory reads, model calls, tool calls, and policy decisions. Each span records timing, status, identifiers, and relevant metadata such as token counts, model version, prompt version, and cost. Content fields are often redacted or sampled because they are sensitive and large. Observability is not the same as evaluation: it shows what happened in production, while an evaluation harness compares behavior against cases. The two should connect, so a production failure can become a new test case. Use observability from the first production deployment and design a retention policy before storing raw prompts. Avoid letting traces become an ungoverned copy of all user data. Measure trace coverage, mean time to detect and resolve, bytes and cost per trace, PII findings, and whether alerts point to actionable causes.

**Use it when:** You run models or agents in production and need to debug failures, track cost and latency, and detect drift.

**Avoid it when:** You cannot protect or retain the captured data, though aggregated metrics may still be safe.

**See also:** [Agent Trace](#agent-trace), [AI Cost Observability](#ai-cost-observability), [OpenTelemetry GenAI Semantic Conventions](#opentelemetry-genai-semantic-conventions)

**Sources:** OpenTelemetry project documentation; Beyer et al., *Site Reliability Engineering* (2016); OpenTelemetry, *Semantic Conventions for Generative AI* (experimental, 2025).

<a id="opentelemetry-genai-semantic-conventions"></a>
### OpenTelemetry GenAI Semantic Conventions

**Family:** AI externals › Telemetry standards  
**Maturity:** Research  
**Covers:** OpenTelemetry GenAI semantic conventions, OTel GenAI, GenAI semantic conventions, LLM telemetry standard, OpenTelemetry spans for LLM calls

**What it does:** Defines an evolving set of OpenTelemetry names and attribute conventions for generative-AI operations, including model requests, token usage, agents, tools, and related events, so different libraries and services emit compatible telemetry.

**Improves:** Gives traces and metrics a common vocabulary across frameworks and vendors. Teams can compare spans, build shared dashboards, correlate agent and model operations, and avoid inventing a proprietary schema for every integration.

**Makes worse:** The conventions are still developing, so names and coverage can change. Agent, tool, and multimodal semantics are especially uneven across libraries, and conforming fields do not solve privacy or make a trace complete.

**Pros:**
- Vendor-neutral schema for model and agent telemetry.
- Works with OpenTelemetry tracing, metrics, collectors, and backends.
- Makes cross-service latency and token accounting easier.

**Cons:**
- Experimental status means churn and partial adoption.
- Some attributes may not fit your application's semantics.
- Standardized telemetry can still leak sensitive content if misconfigured.

**Full description:** OpenTelemetry is a widely used open standard for traces, metrics, logs, and context propagation. Its GenAI semantic conventions extend that framework with guidance for spans such as a chat model request, an agent invocation, or a tool execution, and for attributes such as provider, model name, token counts, and finish reason. The exact list is still experimental and grows as agent and multimodal patterns mature. The practical value is interoperability: an application instrumented once can export to a compatible backend and correlate LLM spans with the rest of its distributed trace. The practical risk is treating experimental fields as fixed API contracts. Pin versions, isolate schema mapping in one layer, and redact content before export. These conventions describe telemetry; they do not define evaluation criteria or safety policies. Use them when multiple frameworks and services need shared tracing. Avoid forcing every application-specific concept into a standard attribute. Measure span coverage, schema compatibility across upgrades, and export cost.

**Use it when:** Multiple services and AI frameworks need a common, vendor-neutral tracing and metrics schema.

**Avoid it when:** You only need internal logs for one small service, or you cannot keep up with an experimental schema.

**See also:** [LLM Observability](#llm-observability), [Agent Trace](#agent-trace), [AI Cost Observability](#ai-cost-observability)

**Sources:** OpenTelemetry, *Semantic Conventions for Generative AI* (experimental specification, 2025); OpenTelemetry project documentation.

<a id="ai-cost-observability"></a>
### AI Cost Observability

**Family:** AI externals › FinOps and telemetry  
**Maturity:** Specialized  
**Covers:** AI cost observability, LLM cost tracking, token accounting, AI FinOps, model spend monitoring, cost attribution

**What it does:** Meters model calls, cached and reasoning tokens, tool invocations, retrieval, storage, and infrastructure; attributes cost to a tenant, feature, session, agent, or experiment; and supplies budgets, forecasts, and alerts.

**Improves:** Shows where money goes and detects runaway loops or unexpected model usage. It supports chargeback, unit economics, routing decisions, caching investments, and alerting before a budget is exhausted.

**Makes worse:** Provider prices and tokenizers change, streaming usage arrives late, and cached, multimodal, or reasoning tokens make bills hard to predict. Optimizing only for token cost can reduce quality, and detailed usage records can expose customer behavior.

**Pros:**
- Makes spend visible by tenant, feature, and agent run.
- Enables budgets, alerts, and cost per successful task.
- Provides feedback for model routing, caching, and prompt efficiency.

**Cons:**
- Price tables and billing rules quickly become stale.
- Metering self-hosted models and tools requires extra estimates.
- Cheaper tokens do not automatically mean a cheaper or better outcome.

**Full description:** AI cost observability connects telemetry to money. For hosted models, it records input, output, cached, and sometimes reasoning tokens against the price in effect for the model and provider. For tools, it captures API fees or compute time. For self-hosted inference, it estimates cost from GPU hours, utilization, and power. Every charge should carry dimensions such as tenant, application, agent, prompt version, and task, so teams can answer who spent the money and whether the task succeeded. Budgets and alerts catch loops and abuse, while dashboards track unit economics such as cost per resolved ticket or cost per successful coding task. Treat price data as versioned configuration, not constants in code. Use this practice for shared platforms and any high-volume workload. Avoid judging efficiency by token price alone; a cheaper model that fails more often can cost more. Also avoid storing user content in cost records. Measure untracked spend, forecast error, alert latency, cost per successful outcome, and how much spend is covered by attribution.

**Use it when:** Models and agents create variable spend across teams or tenants and you need budgets, attribution, and optimization.

**Avoid it when:** A tiny fixed-cost prototype does not need chargeback, though basic usage logs are still useful.

**See also:** [LLM Observability](#llm-observability), [AI Rate Limiter and Quota](#ai-rate-limiter-and-quota), [AI Gateway](#ai-gateway)

**Sources:** FinOps Foundation, *FinOps Framework* and AI guidance (2024–2025); OpenTelemetry, *Semantic Conventions for Generative AI* (2025).

<a id="agents-md"></a>
### AGENTS.md

**Family:** AI externals › Protocols and conventions  
**Maturity:** Specialized  
**Covers:** AGENTS.md, AGENTS.md convention, agent instructions file, repository agent guide, coding-agent instructions

**What it does:** Places a plain Markdown instruction file in a repository, usually at the root and optionally in subdirectories, so coding agents know the project's build and test commands, conventions, boundaries, and pointer documents before they work.

**Improves:** Reduces repeated setup prompting and aligns different agents and contributors on how to work in a repository. It is human-readable, versioned with the code, and can scope guidance to subprojects in a monorepo.

**Makes worse:** Stale or conflicting instructions can mislead agents, and untrusted instruction files from forks or dependencies can carry prompt injection. There is no universal schema or enforcement, and a long file can crowd out more relevant context.

**Pros:**
- Human-readable and reviewable like code documentation.
- Portable across many coding agents and contributors.
- Supports nested guidance for large repositories.

**Cons:**
- Can drift from the real build and test process.
- Not a security boundary and can carry injected instructions.
- Different tools may read different files or precedence rules.

**Full description:** AGENTS.md is an open convention, not a formal protocol. A repository maintains one or more Markdown files that tell an agent how to operate: where important code lives, which commands build and test, style rules, forbidden actions, and where to find deeper documentation. The file should be concise and current, because every task that reads it pays a context cost. Treat it like executable configuration: review changes, test that its commands still work, and keep secrets out. In an untrusted repository, an AGENTS.md file is content from that repository and should not override the user's higher-priority instructions or safety rules. A malicious dependency or pull request could try to inject instructions through such files, just as it could through a README. Use AGENTS.md for repositories where coding agents repeatedly need project conventions. Avoid dumping entire manuals into it; link to detailed docs instead. Measure setup failures, time to first correct edit, stale-command rate, and agent violations of explicit boundaries.

**Use it when:** Coding agents repeatedly work in a repository and need concise, versioned project instructions.

**Avoid it when:** Instructions are already stable in tool-specific configuration, or the file would duplicate large docs and become stale.

**See also:** [Prompt Registry](#prompt-registry), [Agent Runtime](#agent-runtime), [MCP Server](#mcp-server)

**Sources:** AGENTS.md open convention documentation (2025); OpenAI, *Introducing AGENTS.md* (2025); OWASP, *Top 10 for LLM Applications* (2023, updated).

<a id="agent-trace"></a>
### Agent Trace

**Family:** AI externals › Observability data  
**Maturity:** Specialized  
**Covers:** agent trace, trajectory trace, execution trace, agent run trace, step trace, LLM trace

**What it does:** Records the ordered steps of an agent run, including model calls, prompts or summaries, tool invocations, observations, retrieval and memory operations, state changes, approvals, errors, latency, and cost, usually as nested spans linked by identifiers.

**Improves:** Makes complex agent behavior inspectable and debuggable. A trace supports evaluation, audit, replay, cost attribution, and post-incident review, and lets a production failure become a repeatable test case.

**Makes worse:** Traces can be huge and contain sensitive data, and stored reasoning text may not faithfully explain the actual computation. Incomplete instrumentation gives misleading reconstructions, while non-deterministic models and live tools make exact replay difficult.

**Pros:**
- Shows exactly where a run succeeded, failed, looped, or spent money.
- Connects model, tool, retrieval, and policy events in one timeline.
- Supplies data for evaluation datasets and debugging regressions.

**Cons:**
- Requires privacy controls, redaction, sampling, and retention limits.
- Full traces can be large and expensive to store.
- Replay is approximate when tools and models are non-deterministic.

**Full description:** An agent trace is the structured story of one run. At the top is a run identifier and goal; beneath it are spans for context assembly, model calls, tool calls, retrieval queries, memory writes, human approvals, and checkpoints. Useful attributes include timestamps, duration, model and prompt versions, token and tool costs, status, error type, and policy decisions. Sensitive content should be redacted, encrypted, or stored separately with strict access. A trace differs from a simple log because it preserves parent-child order and timing, and it differs from an evaluation case because it captures one live execution rather than a controlled test. Traces are most valuable when an evaluation harness can import a failing run and replay it against a mock environment. Use tracing for multi-step agents and production troubleshooting. Avoid collecting raw reasoning or personal content without a retention policy. Measure span completeness, trace size, redaction coverage, replay fidelity, and how often traces are used to resolve incidents.

**Use it when:** Complex agents need debugging, audit, evaluation, or cost attribution across multiple model and tool steps.

**Avoid it when:** A single stateless model call can be diagnosed from basic metrics without storing content.

**See also:** [LLM Observability](#llm-observability), [Evaluation Harness](#evaluation-harness), [Checkpoint Store](#checkpoint-store)

**Sources:** OpenTelemetry project documentation; OpenTelemetry, *Semantic Conventions for Generative AI* (experimental, 2025); Beyer et al., *Site Reliability Engineering* (2016).

<a id="agent-task-queue"></a>
### Agent Task Queue

**Family:** AI externals › Runtime infrastructure  
**Maturity:** Established  
**Covers:** agent task queue, job queue, workflow queue, message queue, agent scheduler, async agent jobs, task broker

**What it does:** Durably stores pending agent tasks and dispatches them to workers under concurrency and resource limits. It supports retries, delay, priority, cancellation, status tracking, and dead-letter handling.

**Improves:** Decouples user requests from long-running execution, absorbs bursts, and lets work survive restarts. It enables fair scheduling across tenants, backpressure, and clean separation between submitting a task and running it.

**Makes worse:** Most queues deliver at least once, so duplicate side effects appear without idempotency. Visibility timeouts, poison messages, ordering limits, delayed cancellation, and queue backlog make behavior harder to reason about.

**Pros:**
- Makes long-running agent work asynchronous and resilient to worker failure.
- Smooths load and enforces per-tenant fairness or concurrency limits.
- Provides retry, dead-letter, and status hooks that runtimes can use.

**Cons:**
- Retries and leases can duplicate tasks or lose them if misconfigured.
- End-to-end debugging spans the queue, worker, and external systems.
- Cancellation may not reach a task already in progress.

**Full description:** An agent task queue is an ordinary job queue used for agent work. A producer submits a task with an identifier, payload reference, tenant, priority, and idempotency key. A worker leases the task, runs the agent, sends progress notices, and acknowledges or rejects it. If the worker crashes, the lease expires and another worker can retry. A dead-letter queue holds repeatedly failing tasks for review. Long agent runs should write checkpoints so retries resume instead of repeating every step. The hard parts are side effects and cancellation: a lease expiry can start a second worker while the first still runs, and an external email or payment cannot be undone by a retry. Use idempotency keys for tools, short leases with heartbeats, and explicit run cancellation that workers honor. This layer is distinct from a model serving batch scheduler, which schedules GPU batches rather than user tasks. Use a task queue whenever agent work can outlast an HTTP request or needs retries and fairness. Avoid extra queueing when a synchronous call is fast and reliable. Measure queue wait time, duplicate execution rate, retry rate, dead-letter volume, and worker utilization.

**Use it when:** Agent tasks are long-running, bursty, or need retries, fairness, and asynchronous status.

**Avoid it when:** Work finishes within one request and does not need durable background execution.

**See also:** [Agent Runtime](#agent-runtime), [Checkpoint Store](#checkpoint-store), [Agent Control Plane](#agent-control-plane)

**Sources:** Kleppmann, *Designing Data-Intensive Applications* (2017); Amazon Web Services, *Amazon Simple Queue Service Developer Guide*; RabbitMQ documentation.

<a id="web-search-tool"></a>
### Web Search Tool

**Family:** AI externals › External tools  
**Maturity:** Specialized  
**Covers:** web search tool, agent web search, search API tool, live web retrieval, grounded web search

**What it does:** Lets an agent send queries to a search engine or search API, receive ranked results and snippets, and use them as evidence or as leads for page fetching.

**Improves:** Adds fresh information beyond training and static indexes. It supports current events, documentation lookup, fact checking, and open-ended research.

**Makes worse:** Results are untrusted input that can contain prompt injection, ads, SEO spam, or outdated pages. Search latency, query limits, cost, and regional differences complicate reliability.

**Pros:**
- Provides access to information newer than the model's training data.
- Search results can be cited as evidence when provenance is tracked.

**Cons:**
- Snippets may misrepresent page content or omit critical context.
- A search API outage or rate limit can block the task.

**Full description:** A web search tool wraps a search provider behind a stable interface. The agent writes queries, the tool returns URLs, titles, snippets, and sometimes answers or dates. Good implementations log the exact query and results, fetch pages for verification instead of trusting snippets, deduplicate sources, and enforce domain allowlists or blocklists. Treat every result as untrusted content: a hostile page can place instructions in a title or snippet. Use structured output schemas, time and result limits, and caching for repeat queries. For research agents, require citations tied to fetched pages and separate search discovery from claim verification. For enterprise agents, restrict to approved indexes when external browsing is not required. Measure citation support, result freshness, query cost, latency, and how often search changes an answer. Compare live search with static retrieval because deterministic internal sources are often more reliable for stable knowledge.

**Use it when:** The task needs current or open-web information that the model cannot know from training or internal retrieval.

**Avoid it when:** Stable internal documents answer the question, or untrusted web content cannot be safely handled.

**See also:** [Web Fetch and Crawl Tool](#web-fetch-and-crawl-tool), [Tool Gateway](#tool-gateway), [Retrieval Sidecar](#retrieval-sidecar)

**Sources:** Nakano et al., *WebGPT: Browser-assisted Question-answering with Human Feedback* (2021); OWASP, *Top 10 for LLM Applications* (2023, updated).

<a id="web-fetch-and-crawl-tool"></a>
### Web Fetch and Crawl Tool

**Family:** AI externals › External tools  
**Maturity:** Specialized  
**Covers:** web fetch tool, URL reader, web crawler, browsing tool, site crawler, headless browser tool, page reader

**What it does:** Retrieves a URL or crawls a site, converts HTML, PDFs, or rendered pages into text or structured content, and returns it to an agent or index with links and metadata.

**Improves:** Gives agents access to full page content instead of search snippets, and lets a crawler gather an internal or public corpus for retrieval. Rendering handles pages that need JavaScript.

**Makes worse:** Fetching arbitrary URLs creates server-side request forgery and data-egress risks. Pages can be huge, paywalled, booby-trapped with prompt injection, or change between calls, and crawling can overload sites or violate terms.

**Pros:**
- Reads complete pages and preserves links for source verification.
- Can render dynamic pages and normalize PDFs or HTML for indexing.

**Cons:**
- Arbitrary URL fetching can reach internal metadata services or private networks.
- Content is untrusted and can carry hidden instructions or malicious files.

**Full description:** A fetch or crawl tool turns a URL into usable content. Fetch retrieves one page; crawl discovers and visits many pages while respecting scope, robots rules, and rate limits. Implementations may use plain HTTP clients, readability extraction, or headless browsers. For agents, enforce an allowlist or egress proxy, resolve and block private address ranges, limit response size and content types, and sandbox browser sessions. Convert pages to text with source offsets so claims can be cited. Do not assume a page's text is safe because a fetch tool returned it; scan and label it as untrusted. Cache pages with timestamps for reproducibility. Use this tool for documentation lookup, research verification, and corpus building. Avoid broad crawling when a search API or an approved dataset is enough. Measure fetch success, content freshness, prompt-injection detections, and bandwidth or crawl-politeness compliance.

**Use it when:** An agent must read full pages, verify search results, or build a bounded corpus from known sites.

**Avoid it when:** Arbitrary URL access would expose the internal network, or the needed content is already in trusted storage.

**See also:** [Web Search Tool](#web-search-tool), [Egress Proxy](#egress-proxy), [Credential Broker](#credential-broker)

**Sources:** OWASP, *Top 10 for LLM Applications* (2023, updated); OWASP, *Server-Side Request Forgery Prevention Cheat Sheet*; Zhou et al., *WebArena: A Realistic Web Environment for Building Autonomous Agents* (2023).

<a id="oauth-and-oidc-for-agents"></a>
### OAuth and OIDC for Agents

**Family:** AI externals › Identity and authorization  
**Maturity:** Established  
**Covers:** OAuth 2.0 for agents, OpenID Connect, OIDC, delegated authorization, scopes, authorization code flow, token handling for AI agents

**What it does:** Uses OAuth 2.0 to grant an AI agent limited access to a user's or organization's resources, and OpenID Connect to verify identity. Scopes, audiences, and short-lived tokens constrain what the agent can call.

**Improves:** Replaces shared passwords and broad API keys with scoped, revocable authorization. It supports user consent, per-tool scopes, and separation between the agent's identity and the user's privileges.

**Makes worse:** Agent flows are easy to misconfigure. Storing tokens in prompts or logs, over-broad scopes, missing audience checks, and confused-deputy bugs can expose accounts. Interactive consent is awkward for autonomous agents.

**Pros:**
- Standards-based scoped access that can be revoked without changing agent code.
- Separates user identity from the agent workload and supports audit trails.

**Cons:**
- Token storage, refresh, and audience validation are common security failure points.
- Consent and browser redirects do not fit long-running headless agents cleanly.

**Full description:** OAuth 2.0 is a delegated authorization framework; OpenID Connect adds an identity layer on top. An agent should not receive a user's password or a blanket API key. Instead, a client obtains a token with specific scopes and audience, uses it for the target API, and stores it where the model and logs cannot read it. For agents acting for a user, authorization code flow with PKCE can capture consent; for background workloads, client credentials or workload identity fit better. The hardest parts are not the initial flow but token custody: keeping refresh tokens in a broker, validating issuer and audience, narrowing scopes per tool, and preventing token passthrough to untrusted servers. MCP and other tool protocols add their own authorization requirements, so verify the current specification. Use OAuth with a credential broker, never by pasting tokens into a prompt. Measure scope breadth, token lifetime, denied calls, and audit coverage.

**Use it when:** An agent needs scoped, revocable access to a user's or organization's APIs and the provider supports OAuth.

**Avoid it when:** A local single-user tool can use a tightly scoped token from the OS keychain without a full authorization server.

**See also:** [Credential Broker](#credential-broker), [Token Exchange and On-Behalf-Of Delegation](#token-exchange-and-on-behalf-of-delegation), [Policy Engine](#policy-engine)

**Sources:** IETF, *RFC 6749: The OAuth 2.0 Authorization Framework* (2012); IETF, *RFC 7636: Proof Key for Code Exchange by OAuth Public Clients* (2015); OpenID Foundation, *OpenID Connect Core 1.0* (2014).

<a id="workload-identity"></a>
### Workload Identity

**Family:** AI externals › Identity and authorization  
**Maturity:** Established  
**Covers:** workload identity, service identity, SPIFFE, SPIRE, mTLS, cloud workload identity federation, agent identity, short-lived credentials

**What it does:** Gives a service, sidecar, or agent a verifiable identity based on its runtime environment or attested workload, then issues short-lived credentials instead of long-lived static keys.

**Improves:** Reduces secret sprawl and key leakage. Each agent or service can get least-privilege access tied to its identity, with automatic rotation and clearer audit records.

**Makes worse:** Adds infrastructure such as an identity provider, attestation, and certificate rotation. Misconfigured trust policies can let one workload impersonate another, and local development is harder.

**Pros:**
- Removes static API keys from agent configuration and deployment secrets.
- Enables fine-grained service-to-service authorization and short credential lifetimes.

**Cons:**
- Requires identity infrastructure and careful trust-policy management.
- Debugging authentication failures spans workloads, sidecars, and cloud IAM.

**Full description:** Workload identity answers "which service is calling?" without relying on a shared secret. Cloud platforms offer workload identity federation for Kubernetes service accounts or machine identities; SPIFFE and SPIRE issue short-lived identity documents to workloads; mTLS authenticates both ends of a connection. For AI systems, this matters when memory sidecars, tool gateways, and agent runtimes call each other and external APIs. A gateway should authenticate the calling agent's workload identity, map it to tenant and role, and request scoped credentials for downstream tools. Static keys pasted into environment files or fetchable by prompt-injected code are a common risk. Use workload identity for service-to-service calls and keep user delegation separate. Audit trust policies, bind identities narrowly, rotate credentials automatically, and test that one tenant's agent cannot obtain another's tokens. Measure unrotated credentials, lateral movement paths, and authentication failures.

**Use it when:** Multiple services or agents call APIs and you want short-lived, auditable service credentials instead of static keys.

**Avoid it when:** A single local prototype can use a tightly scoped user token and does not run shared services.

**See also:** [Credential Broker](#credential-broker), [Agent Sidecar](#agent-sidecar), [AI Gateway](#ai-gateway)

**Sources:** SPIFFE/SPIRE project documentation; NIST, *Zero Trust Architecture* (SP 800-207, 2020); cloud provider workload identity federation documentation.

<a id="token-exchange-and-on-behalf-of-delegation"></a>
### Token Exchange and On-Behalf-Of Delegation

**Family:** AI externals › Identity and authorization  
**Maturity:** Established  
**Covers:** OAuth token exchange, RFC 8693, on-behalf-of delegation, OBO flow, actor token, downscoping, impersonation vs delegation

**What it does:** Exchanges a caller's token for a new token scoped to a downstream service, optionally recording the actor and limiting permissions for the action being performed.

**Improves:** Lets a multi-service agent act on a user's behalf without passing the original token to each tool. It supports downscoping, audience restriction, and an audit chain showing who acted for whom.

**Makes worse:** Exchange rules and trust relationships are easy to over-broaden. If a gateway can mint tokens for any audience, a compromise becomes broad impersonation. Preserving both user and actor identity across many hops adds complexity.

**Pros:**
- Stops raw user tokens from being forwarded to third-party tools.
- Supports narrow, audience-specific credentials with an auditable actor chain.

**Cons:**
- Requires coordination between authorization servers and every downstream service.
- Incorrect actor or subject claims can create confused-deputy and audit gaps.

**Full description:** Token exchange lets a service present a token to an authorization server and receive a different token for a specific downstream API. In delegation, the new token keeps the user as subject and records the agent as actor; in impersonation, the agent's identity replaces the user's. RFC 8693 defines a standard request and response for this, including actor tokens and downscoping. For agents, the pattern is useful when a gateway authenticates a user once, then obtains separate tokens for a calendar tool, a database tool, or an MCP server. The gateway should narrow scopes to what the specific tool call needs, verify the target audience, and log both subject and actor. Do not forward the original token to every backend. Avoid implementing custom exchange unless the authorization server supports clear trust policies. Test cross-tenant exchange, actor-chain logging, and token lifetime; measure how many downstream calls receive more scope than needed.

**Use it when:** A multi-service agent needs to call downstream APIs as a user without forwarding the original token.

**Avoid it when:** A single service can call the target API directly with its own scoped credentials.

**See also:** [OAuth and OIDC for Agents](#oauth-and-oidc-for-agents), [Credential Broker](#credential-broker), [Tool Gateway](#tool-gateway)

**Sources:** IETF, *RFC 8693: OAuth 2.0 Token Exchange* (2020); IETF, *RFC 8707: Resource Indicators for OAuth 2.0* (2020); NIST, *Zero Trust Architecture* (SP 800-207, 2020).

<a id="agent-skills"></a>
### Agent Skills

**Family:** AI externals › Agent capability packaging  
**Maturity:** Specialized  
**Covers:** Agent Skills, SKILL.md, skill packages, progressive disclosure, reusable agent instructions, skill library

**What it does:** Packages reusable instructions, scripts, and reference files in a folder that an agent can load when a task matches the skill's description, instead of placing every procedure in the base prompt.

**Improves:** Lets one agent carry many procedures without filling its context at startup. Skills are versionable, shareable across agents, and easier to update than one large system prompt.

**Makes worse:** Skills add a supply-chain risk because they can contain instructions, code, and references from third parties. Version drift, conflicting skills, unclear permissions, and weak discovery or evaluation can make behavior inconsistent.

**Pros:**
- Reuses expertise across projects and agents without duplicating long prompts.
- Progressive disclosure keeps baseline context small and loads detail on demand.
- Plain files are easy to review, version, and distribute.

**Cons:**
- Untrusted skills can carry prompt injection or unsafe scripts.
- Different agents may load or interpret skills differently.
- Conflicts, stale skills, and silent updates are hard to detect without testing.

**Full description:** Agent Skills are a packaging convention for procedural knowledge. A skill folder typically contains a manifest or instruction file such as `SKILL.md`, optional scripts, and reference assets. The agent sees each skill's name and short description at first, then loads the full instructions and supporting files only when relevant. This is progressive disclosure. The pattern is useful for repeatable tasks such as document review, data analysis, or project workflows because teams can test and version procedures separately from the model prompt. Treat a skill like executable software from a supply-chain perspective. Review its instructions and scripts, pin versions, record who approved it, and restrict which tools and secrets it may use. A skill should not be able to grant itself new permissions. Test whether agents select the right skill, ignore conflicting skills, and load files safely. Measure selection accuracy, context cost, stale skill rate, and incidents involving unapproved skills or scripts.

**Use it when:** Many reusable procedures must be shared across agents or projects without bloating every system prompt.

**Avoid it when:** Skills come from untrusted sources or cannot be reviewed, versioned, and scoped to safe permissions.

**See also:** [Agent Runtime](#agent-runtime), [Prompt Registry](#prompt-registry), [Agent Sidecar](#agent-sidecar), [Tool Gateway](#tool-gateway)

**Sources:** Anthropic, *Equipping Agents for the Real World with Agent Skills* (2025); Anthropic, *Agent Skills* documentation (2025).
