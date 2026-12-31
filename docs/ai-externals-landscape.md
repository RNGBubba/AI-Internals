# AI externals: landscape and research notes

This note explains how the AI externals files fit together and separates verified standards from research methods, vendor labels, and unverified terms. The detailed entries live in [file 19](../dictionary/19-ai-externals-knowledge-graphs.md) and [file 20](../dictionary/20-ai-externals-runtime-sidecars.md).

## Working definition

The dictionary uses **AI externals** as a descriptive umbrella for components outside a model's weights that sit in its operating path and change what the system knows, remembers, retrieves, or is allowed to do.

This is our working label, not a standards category. Standards bodies speak about an **AI system**, **providers**, **deployers**, and **third-party risk**. When a precise legal or compliance term is needed, use those official words instead.

## The external layer at a glance

| External layer | What it holds or does | Example internals | Dictionary file |
|---|---|---|---|
| **External knowledge** | Facts, entities, relationships, source links, and summaries outside the model | Graph knowledge, property graphs, RDF, GraphRAG, community summaries | [19](../dictionary/19-ai-externals-knowledge-graphs.md) |
| **Knowledge construction** | Turns raw documents and records into structured, trustworthy knowledge | Document parsing, coreference resolution, open information extraction, entity resolution/linking, relation extraction, ontology learning, knowledge graph construction, curation | [19](../dictionary/19-ai-externals-knowledge-graphs.md) |
| **Knowledge standards and query** | Gives shared meaning and a way to query or validate structured knowledge | RDF, JSON-LD, SKOS, RDF-star, OWL, SPARQL, SHACL, Cypher, GQL, ontology alignment | [19](../dictionary/19-ai-externals-knowledge-graphs.md), [15](../dictionary/15-symbolic-search.md) |
| **Structured data access** | Answers questions from relational and warehouse data with exact queries | Text-to-SQL, schema linking, SQL validation, semantic layer, data catalog | [19](../dictionary/19-ai-externals-knowledge-graphs.md) |
| **Retrieval** | Finds relevant evidence at request time | Vector search, BM25, hybrid search, parent-child retrieval, rerankers, GraphRAG, LazyGraphRAG, LightRAG, HippoRAG, RAPTOR, Think-on-Graph, StructRAG, KAG, G-Retriever, enterprise search | [16](../dictionary/16-retrieval-data-robotics.md), [19](../dictionary/19-ai-externals-knowledge-graphs.md) |
| **Data operations** | Gets, labels, and improves data for models and indexes | Data connectors, active learning, weak supervision, data labeling and annotation, data lineage, feature store | [16](../dictionary/16-retrieval-data-robotics.md), [19](../dictionary/19-ai-externals-knowledge-graphs.md) |
| **Memory and state** | Persists facts, episodes, preferences, and task state across turns or sessions | Memory layer, memory sidecar, MemGPT, memory stream, A-MEM, Mem0, session store, checkpoint store, artifact store | [04](../dictionary/04-attention-memory.md), [20](../dictionary/20-ai-externals-runtime-sidecars.md) |
| **Tools and execution** | Lets the model act through APIs, code, browsers, and other systems | Tool gateway, MCP server, MCP gateway, web search tool, web fetch and crawl tool, sandbox, credential broker, egress proxy | [17](../dictionary/17-alignment-safety-security.md), [20](../dictionary/20-ai-externals-runtime-sidecars.md) |
| **Agent security controls** | Limits what agents and tools can do and exposes attacks on them | Excessive agency, tool poisoning, least privilege, sandbox, guardrail proxy, human approval, capability-based tool security | [17](../dictionary/17-alignment-safety-security.md), [20](../dictionary/20-ai-externals-runtime-sidecars.md) |
| **Identity and authorization** | Controls which user or workload an agent acts as and what it may call | OAuth and OIDC for agents, workload identity, token exchange and on-behalf-of delegation, credential broker, policy engine | [17](../dictionary/17-alignment-safety-security.md), [20](../dictionary/20-ai-externals-runtime-sidecars.md) |
| **Proxies and sidecars** | Adds shared routing, policy, memory, retrieval, or telemetry without embedding it in every agent | Sidecar, AI gateway, memory sidecar, retrieval sidecar, guardrail proxy, agent sidecar | [20](../dictionary/20-ai-externals-runtime-sidecars.md) |
| **Control and observability** | Decides what is allowed and records what happened | Policy engine, agent control plane, AI data plane, rate limiter, model/prompt registry, LLM observability, cost observability, evaluation harness | [20](../dictionary/20-ai-externals-runtime-sidecars.md) |
| **Data and semantic context** | Makes definitions, metrics, ownership, and lineage usable by AI systems | Data catalog, semantic layer, taxonomy and business glossary, feature store, data lineage | [16](../dictionary/16-retrieval-data-robotics.md), [19](../dictionary/19-ai-externals-knowledge-graphs.md) |
| **Interoperability** | Describes how agents, tools, and repos expose instructions or capabilities | MCP, A2A, Agent Skills, AGENTS.md, tool schemas, prompt registry | [18](../dictionary/18-modern-extensions.md), [20](../dictionary/20-ai-externals-runtime-sidecars.md) |
| **Governance and transparency** | Sets accountability, risk review, and disclosure for AI systems | AI governance frameworks, AI impact assessment, system cards, model cards, datasheets for datasets, AI bill of materials | [13](../dictionary/13-reasoning-agents-evaluation.md), [17](../dictionary/17-alignment-safety-security.md) |

## Standards, research methods, and labels

Not every name in this space has the same status. This table is a quick orientation.

| Term | Status | What to check before relying on it |
|---|---|---|
| **RDF, OWL 2, SPARQL 1.1, SHACL, JSON-LD 1.1, SKOS** | W3C standards | Version, profile, reasoning support, and how identifiers are governed |
| **RDF-star** | Evolving extension with draft syntax and partial tool support | Which triple-term or quoted-triple dialect your store supports and how you will migrate |
| **Cypher, GQL** | Graph query languages with open specifications or standardization work | Vendor support, dialect differences, and query portability |
| **OAuth 2.0, OpenID Connect, RFC 8693 token exchange** | IETF and OpenID Foundation standards | Authorization-server support, token custody, audience checks, scopes, and delegation rules |
| **Workload identity (SPIFFE/SPIRE, cloud federation, mTLS)** | Open standards and cloud-provider facilities | Trust domains, attestation, rotation, and separation from user delegation |
| **Model Context Protocol (MCP)** | Open protocol introduced by Anthropic in 2024 and now widely implemented | Spec version, transports, authentication, and server trust |
| **Agent2Agent (A2A)** | Open agent interoperability protocol introduced by Google in 2025 | Adoption, security model, and whether your agents actually need cross-vendor delegation |
| **OpenTelemetry GenAI semantic conventions** | Open observability conventions that are still evolving | Attribute names, stability, and collector/backend support |
| **AGENTS.md** | Community convention for repository instructions to coding agents | Which agents honor it, precedence, and security review of instructions |
| **Agent Skills / SKILL.md** | Open skill format introduced by Anthropic in 2025; adoption is still growing | Client support, permission model, package trust, versioning, and conflict handling |
| **NIST AI RMF, ISO/IEC 42001, EU AI Act** | Governance frameworks and regulation; legal duties depend on jurisdiction and date | Current legal text, scope, deadlines, and how controls map to the real system |
| **Model Cards, System Cards, Datasheets for Datasets, AI BOM** | Documentation and supply-chain transparency artifacts, not guarantees of quality or safety | Freshness, evidence behind claims, disaggregated results, and whether they cover tools, models, data, and deployment context |
| **Coreference resolution, OpenIE, ontology learning** | Established NLP/knowledge-construction methods with active research | Domain accuracy, schema fit, evaluation data, and the cost of curation |
| **GraphRAG, LazyGraphRAG, LightRAG, HippoRAG, Graphiti, RAPTOR, Think-on-Graph, StructRAG, KAG, G-Retriever** | Research methods or systems with papers and implementations; some are also product names | Indexing cost, retrieval quality on your corpus, freshness, and whether benchmark claims are author-reported |
| **Text-to-SQL** | Established task and model capability; named systems vary widely | Schema coverage, execution accuracy, safe read-only permissions, and whether business metrics are governed |
| **Web search and fetch/crawl tools** | Tool patterns built on external search engines, crawlers, or browsers | Source freshness, prompt-injection defenses, SSRF protection, terms of service, and citation fidelity |
| **MemGPT, Mem0, A-MEM, memory streams** | Research systems or vendor products built around external memory | Write/retrieval accuracy, privacy, deletion, portability, and self-reported benchmark claims |
| **Sidecar, AI gateway, memory layer, context engine, agent control plane, AI data plane** | Architecture patterns or vendor positioning labels; no single universal definition | Exact boundary, data flow, failure behavior, and what the product actually enforces |
| **AI externals** | Descriptive umbrella used by this dictionary | Do not use it as a legal or standards category; name the concrete component |
| **J-Space** | **Unverified as an AI term** | See the finding below; do not use it in a design without a source |

## Graph knowledge and GraphRAG

Graph knowledge stores entities, typed relationships, and properties outside model weights. A graph retrieval pipeline usually has five stages:

1. **Parse sources.** Extract text, tables, and layout from documents; preserve source locations.
2. **Extract structure.** Identify entities and relations, using rules, language models, or both.
3. **Resolve and merge.** Canonicalize entities, link aliases to the same node, and align the graph to a schema or ontology.
4. **Organize and summarize.** Build indexes, clusters or communities, summaries, and traversal paths; keep provenance on every derived fact.
5. **Retrieve and evaluate.** Combine graph traversal with vector or keyword retrieval, rerank evidence, and score entity correctness, path correctness, answer support, and freshness.

The GraphRAG family makes different trade-offs:

- **GraphRAG** builds a graph and community summaries suited to both local entity questions and broad corpus-level questions. Indexing cost is the main barrier.
- **LazyGraphRAG** delays expensive language-model summarization and shifts work toward query time to reduce indexing cost. Query cost and latency become the trade-off.
- **LightRAG** combines graph structure with vector retrieval and dual-level retrieval. Simplicity and speed versus graph quality must be measured.
- **HippoRAG** uses graph structure with personalized PageRank-style propagation for multi-hop and associative recall. It depends on graph extraction quality.
- **Graphiti** emphasizes temporal knowledge graphs and incremental updates. Bi-temporal correctness and entity resolution are key risks.
- **RAPTOR** builds a recursive summary tree rather than an entity graph. It helps hierarchical retrieval but can lose exact details in summaries.

Related research methods add different mechanisms. **Think-on-Graph** asks a model to search an existing graph iteratively and exposes the path as evidence. **StructRAG** infers what structure a question needs and reconstructs retrieved content into that form at inference time. **KAG** couples graph facts and text chunks through mutual indexing and logical-form reasoning. **G-Retriever** retrieves a connected subgraph and gives its text and structure to a language model. These methods are options to benchmark, not drop-in replacements for a governed knowledge layer.

Graphs are not automatically more truthful than vector search. Extraction errors, missing edges, entity collisions, stale facts, and bad schema design can produce confident wrong answers. Use a graph when relationships, multi-hop joins, temporal state, or provenance matter enough to pay the construction and maintenance cost.

## Sidecars and runtime controls

The sidecar pattern comes from service and container architecture: a helper process runs beside the main workload and handles a cross-cutting concern. In AI systems, that concern is often:

- **Model access:** an AI gateway handles provider credentials, routing, retries, quotas, caching, and token-cost logs.
- **Memory:** a memory sidecar observes events and retrieves relevant memories without putting memory logic in the agent.
- **Tools:** an MCP gateway or tool gateway authenticates clients, aggregates tool catalogs, enforces policy, and logs calls.
- **Safety:** a guardrail proxy checks model input or output and can block, rewrite, or escalate.
- **Observability:** tracing and evaluation services capture prompts, tool calls, token usage, and outcomes.

These patterns reduce duplicate code and centralize control, but they add a network hop and a new failure domain. Decide explicitly whether each control fails open or fails closed. A guardrail that fails open under load may create a false sense of safety; a memory sidecar that fails closed may take down every agent. Treat every gateway and sidecar as a security boundary because it often sees credentials, prompts, tool results, and private data.

## Data, governance, and agent skills

Data quality work is part of the external layer too. **Active learning** chooses which examples to label next, **weak supervision** combines noisy rules and labels through a label model, and **data labeling and annotation** covers the human process behind gold sets and preference data. **Data connectors** and **enterprise search** bring internal systems into indexes and keep them permission-aware. These are not model weights, but they decide what the model can learn and retrieve.

Governance and transparency artifacts sit around the technical stack. **AI governance frameworks** such as NIST AI RMF, ISO/IEC 42001, and the EU AI Act set roles, risk review, and accountability. **System cards**, **model cards**, **AI impact assessments**, **datasheets for datasets**, and an **AI bill of materials** document what a system does, whom it affects, which components it contains, and what evidence supports its claims. They are useful for accountability and incident response, but they do not prove safety, and a document that no one updates is a liability.

**Agent Skills** package instructions, scripts, and references that an agent loads when relevant. They reduce prompt duplication and support progressive disclosure, where the agent reads a short description first and opens deeper files only when needed. They also create a supply-chain boundary: a skill can carry instructions, code, or hidden data flows. Pin skill versions, review packages, limit their permissions, and treat marketplace or third-party skills as untrusted until reviewed. **Tool poisoning** and **excessive agency** are related runtime risks: tool metadata can hide instructions, and an agent with broad tools or credentials can do too much when it is tricked.

## J-Space finding

No established AI meaning for **J-Space** was verified in the sources reviewed for this edition. It may be:

- a product or project codename, in which case its meaning is specific to that product;
- informal shorthand for a joint or latent embedding space, which is a real concept better named explicitly; or
- a collision with JavaSpaces/JSpace from distributed tuple-space computing, which is not an AI architecture.

The dictionary includes a transparent [J-Space disambiguation entry](../dictionary/20-ai-externals-runtime-sidecars.md#j-space-ambiguous-term) instead of inventing a definition. If you saw J-Space in a particular document, use that document's definition and send us the source so the entry can be updated.

## Trust boundaries and failure modes

External systems are where many real AI incidents happen:

- **External content is untrusted input.** Retrieved documents, memory records, web pages, tool results, and MCP servers can carry instructions. Use prompt-injection defenses, provenance, and least privilege.
- **Writes need validation.** Memory poisoning, knowledge graph poisoning, and bad tool results can persist and spread. Gate writes by trust, source, and policy; make records revocable.
- **Provenance must survive transformations.** Generated summaries and extracted relations should link back to source passages.
- **Credentials need isolation.** Gateways and credential brokers should keep secrets out of prompts and agent code.
- **Logs are sensitive.** Traces, prompts, and memory stores may contain personal data; retention and access rules apply.
- **Cost is a control plane concern.** Caching, quotas, model routing, and token budgets need observability and limits.
- **Tool metadata is untrusted too.** Tool names, descriptions, schemas, and server metadata can carry poisoned instructions. Pin versions, review changes, allowlist tools, and keep secrets out of prompts.
- **Excess agency is a design bug.** Give agents only the tools, permissions, and autonomy the task needs. Use scoped tokens, approval gates, spend limits, and monitoring.

## Limits of this review

Live web search and page retrieval were unavailable during this edition's research pass, including the deep-dive pass, so current vendor documentation pages were not fetched. The landscape and entries rely on well-known primary papers, standards, and official project documentation cited in each entry. Treat fast-moving vendor claims, benchmark numbers, and product names as items to recheck before purchase or deployment. The J-Space entry in particular should be revised as soon as a concrete primary source is available.
