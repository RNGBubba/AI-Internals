# AI Externals: Knowledge, Graphs, and GraphRAG

This file covers the external knowledge layer of AI systems: facts, entities, relationships, ontologies, graph databases, and graph-based retrieval that live outside model weights. It is the first half of the AI externals reference; file 20 covers memory services, sidecars, gateways, protocols, observability, and control planes.

“AI externals” is a descriptive umbrella used in this dictionary, not a formal standards category. Standards bodies speak about AI systems, providers, deployers, and third-party risk. Here, an external is any named component outside the model's parameters that changes what the system knows, retrieves, remembers, or is allowed to do.

<a id="ai-externals"></a>
### AI Externals

**Family:** AI systems › External architecture  
**Maturity:** Specialized  
**Covers:** AI externals, external AI systems, out-of-model stack, external AI layer, external context systems

**What it does:** Names the parts of an AI system that live outside the model's weights but inside its operating path: external knowledge bases, graphs, memory services, retrieval indexes, tools, gateways, sidecars, observability, and policy controls.

**Improves:** Separates fast-changing knowledge and state from slow model training. It makes systems more modular, inspectable, updateable, and governable, and lets teams swap models without rebuilding every external component.

**Makes worse:** Adds latency, operational dependencies, and more failure points. Errors in the external layer can look like model errors, heavy context can crowd out good reasoning, and every external store becomes a new security and privacy boundary.

**Pros:**
- Lets teams update facts, permissions, and tools without retraining the model.
- Makes provenance, access control, caching, and auditing possible at the system level.
- Supports modular replacement of models, stores, gateways, and tools.

**Cons:**
- More infrastructure means more latency, deployment work, and on-call surface.
- Cross-component state can drift, leaving stale or contradictory context.
- External content is an attack surface for prompt injection, poisoning, and data leaks.

**Full description:** A model by itself maps an input context to an output. An AI system adds data pipelines, retrieval, memory, tools, identity, safety controls, and runtime services around that model. Those surrounding components are what this section calls AI externals. They include graph knowledge and GraphRAG systems, vector and hybrid retrieval, agent memory layers, tool execution sidecars, AI gateways, policy engines, tracing, and evaluation harnesses. The term is useful for architecture discussions because many real failures happen at the seams: retrieval returns the wrong evidence, a memory write is never validated, a gateway exposes a private tool, or a trace omits the exact prompt that caused an incident. None of those are weights or architecture changes. Use the concept to draw clear boundaries and assign ownership for freshness, quality, permissions, and cost. Measure external components separately from model quality: retrieval recall, context precision, tool success rate, memory precision, latency by hop, and policy bypass rate. Avoid treating externals as a dumping ground for every surrounding product; the label is helpful only when it points to a concrete component with a mechanism and trade-off.

**Use it when:** You design, audit, or explain an AI system whose behavior depends on knowledge, state, tools, or controls outside model weights.

**Avoid it when:** You need a precise legal or standards category; use the official terms “AI system,” “provider,” “deployer,” and “third-party risk” instead.

**See also:** [Graph Knowledge](#graph-knowledge), [Graph Memory](#graph-memory), [Data Catalog](#data-catalog); External Memory and Vector Database in the memory file

**Sources:** NIST, *AI Risk Management Framework (AI RMF 1.0)* (2023); Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020); Sculley et al., *Hidden Technical Debt in Machine Learning Systems* (NeurIPS 2015).

<a id="graph-knowledge"></a>
### Graph Knowledge

**Family:** AI externals › Knowledge representation  
**Maturity:** Established  
**Covers:** graph knowledge, knowledge in graph form, entity-relation knowledge, graph-structured knowledge, graph-grounded knowledge

**What it does:** Represents facts outside the model as nodes for entities, edges for typed relationships, and properties for attributes, source, time, or confidence. A retrieval layer can then traverse, query, or summarize those facts.

**Improves:** Makes relationships explicit and auditable. Supports multi-hop questions, entity-centric lookup, provenance tracking, and updates without retraining. It also preserves structure that flat text chunks tend to lose.

**Makes worse:** Building and maintaining the graph is expensive and error-prone. Entity ambiguity, missing edges, relation errors, and schema drift can create convincing but false paths, and graphs are weak for vague, narrative, or disputed knowledge.

**Pros:**
- Represents ownership, dependency, time, and other relationships directly.
- Allows exact queries and multi-hop traversal that vector similarity cannot guarantee.
- Keeps source links so a generated claim can be checked against evidence.

**Cons:**
- Automatic extraction from documents produces errors that are costly to audit.
- Freshness and ontology maintenance become permanent operational work.
- Coverage is uneven: facts absent from the graph may look like facts that do not exist.

**Full description:** Graph knowledge is an external representation choice, not a property of the model's internal weights. The model may have learned general facts during pretraining, but graph knowledge is deliberately stored and maintained in a graph structure. Two common data models are the property graph, where nodes and edges carry key-value properties, and RDF, where facts are subject-predicate-object triples with global identifiers. A graph can connect entities extracted from documents, records in a warehouse, or manually curated domain knowledge. GraphRAG and agent memory systems use graph knowledge to retrieve relevant neighborhoods, follow relationships, summarize communities, or ground answers in paths. The central design issue is trust: every node and edge should have provenance, a confidence value where extraction is automatic, and a policy for correction and expiry. Define the questions the graph must answer before modeling it. Measure entity accuracy, relation precision and recall, path correctness, coverage, and freshness. Use graph knowledge when relationships or multi-hop questions are central. Prefer plain documents or vector search when the task is semantic similarity, open-ended synthesis, or fast prototyping without curation budget.

**Use it when:** Queries depend on relationships, joins across facts, entity resolution, or evidence paths that must be traced.

**Avoid it when:** You cannot fund extraction review and schema maintenance, or the task is mostly fuzzy search over unconnected passages.

**See also:** [Property Graph](#property-graph), [RDF and Triple Stores](#rdf-and-triple-stores), [Knowledge Graph Construction](#knowledge-graph-construction), [GraphRAG](#graphrag); Knowledge Graph in the memory file

**Sources:** Hogan et al., *Knowledge Graphs* (2021); Ji et al., *A Survey on Knowledge Graphs: Representation, Acquisition, and Applications* (2021); Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024).

<a id="property-graph"></a>
### Property Graph

**Family:** AI externals › Graph data models  
**Maturity:** Established  
**Covers:** property graph, labeled property graph, LPG, property graph model, nodes and edges with properties

**What it does:** Models data as nodes and directed edges where both can have labels and key-value properties. Edges carry the relationship type plus attributes such as weight, time, source, or confidence.

**Improves:** Fits human domain models naturally. It supports fast traversal, flexible schema evolution, and edge properties that store provenance or validity intervals without extra join tables.

**Makes worse:** Flexible schemas drift easily, constraints are weaker than formal ontology systems, and complex analytics can hit memory or traversal limits. It also offers fewer built-in semantic reasoning tools than RDF and OWL.

**Pros:**
- Intuitive for entities, relationships, and edge metadata.
- Works well with traversal query languages such as Cypher and GQL.
- Makes provenance, confidence, and time directly attachable to an edge.

**Cons:**
- Schema discipline must be enforced by application code or validation tools.
- Global identifiers and formal semantics are less standardized than in RDF.
- Supernodes and deep traversals can be slow without careful modeling.

**Full description:** In a labeled property graph, a node might represent a company, person, document, or product, with labels and properties such as name, identifier, and source. An edge might say that a person works for a company, with properties for role, start date, source document, and confidence. Unlike a pure triple model, an edge can hold a bag of attributes directly, which makes provenance and time ranges convenient. Cypher, GQL, and vendor graph query languages operate over this model. GraphRAG systems often start with a property graph because extracted entities and relations fit naturally and tools are widely available. The trade-off is semantic rigor. Nothing stops two edge types from meaning the same thing, or an identifier from referring to different real entities. Decide which properties are required, use unique keys and constraints, and run validation on ingestion. For temporal facts, keep valid-from and valid-to fields or use a temporal graph design. Measure query latency, fan-out, duplicate entities, and orphan nodes. Choose a property graph for application-facing knowledge, recommendations, fraud rings, and agent memory. Choose RDF when standards-based semantics and cross-organization data exchange dominate.

**Use it when:** You need a practical, queryable graph with rich edge metadata and fast local traversal.

**Avoid it when:** You need formal OWL reasoning, strict global identifiers, or standards-mandated RDF exchange.

**See also:** [RDF and Triple Stores](#rdf-and-triple-stores), [Graph Database](#graph-database), [Cypher and GQL](#cypher-and-gql), [Graph Knowledge](#graph-knowledge)

**Sources:** Robinson, Webber & Eifrem, *Graph Databases* (2nd ed., 2015); openCypher project documentation; Angles & Gutierrez, *Survey of Graph Database Models* (2008).

<a id="rdf-and-triple-stores"></a>
### RDF and Triple Stores

**Family:** AI externals › Graph data models and storage  
**Maturity:** Established  
**Covers:** RDF, Resource Description Framework, RDF triples, subject-predicate-object, triple store, triplestore, linked data, named graphs

**What it does:** Represents facts as subject-predicate-object triples using global identifiers, stores them in a triplestore, and queries them with SPARQL. Named graphs can group triples for provenance or access control.

**Improves:** Provides a standards-based, mergeable data model. It supports shared vocabularies, formal ontologies, SPARQL federation, and semantic inference through RDFS and OWL.

**Makes worse:** RDF is verbose and expensive to model well. Global identifier governance, blank nodes, reification, inference cost, and query complexity make operations harder than a simple document or property store.

**Pros:**
- Strong interoperability through W3C standards and global identifiers.
- Named graphs and reification make provenance and context expressible.
- Works with SPARQL, SHACL, and OWL for query, validation, and reasoning.

**Cons:**
- Modeling and operations require specialized skills.
- Large joins, inference, and updates can be costly at scale.
- Tools and talent are less common than relational or JSON systems.

**Full description:** RDF describes a fact as a triple: a subject, a predicate, and an object. The subject is an internationalized resource identifier (IRI) or a blank node, the predicate is an IRI, and the object is an IRI, a blank node, or a literal. Because identifiers are global, facts from different sources can be merged without inventing a new column for every source. RDFS and OWL add classes, properties, and axioms that let a reasoner infer new triples. Named graphs associate a set of triples with a source, version, or security label, and reification provides a way to attach metadata to a statement. These features matter in domains such as life sciences, government data, finance, and libraries, where data must be exchanged and audited across organizations. Triplestores optimize indexed triple patterns, but multi-pattern joins and reasoning can be far slower than a tuned property graph or relational query. In an AI system, RDF is most valuable when the knowledge already lives in a linked-data ecosystem, when formal constraints and provenance matter, or when an LLM must query governed facts through SPARQL. For a small application graph extracted from internal documents, a property graph is usually cheaper. Validate incoming triples with SHACL, measure query latency and inference load, and keep graph boundaries explicit.

**Use it when:** You need standards-based knowledge exchange, formal semantics, or provenance-rich linked data.

**Avoid it when:** Your team needs a quick application graph, or W3C tooling adds more cost than the interoperability is worth.

**See also:** [SPARQL](#sparql), [SHACL](#shacl), [OWL (Web Ontology Language)](#owl-web-ontology-language), [Property Graph](#property-graph)

**Sources:** W3C, *RDF 1.1 Concepts and Abstract Syntax* (2014); W3C, *SPARQL 1.1 Query Language* (2013); Hogan et al., *Knowledge Graphs* (2021).

<a id="sparql"></a>
### SPARQL

**Family:** AI externals › Graph query languages  
**Maturity:** Established  
**Covers:** SPARQL, SPARQL 1.1, RDF query language, SPARQL Update, federated query, property paths

**What it does:** Matches graph patterns against RDF data, filters and joins results, follows property paths, aggregates answers, and can update or federate across endpoints.

**Improves:** Gives a portable, declarative way to ask precise questions over RDF graphs. It supports joins, optional patterns, subqueries, and federation across independently hosted datasets.

**Makes worse:** Correct queries require knowledge of the schema and identifiers. Endpoints vary in performance and availability, untrusted queries can be expensive, and generated queries often fail silently or return misleading partial answers.

**Pros:**
- Standardized across triplestores and compatible with OWL/RDFS reasoning.
- Expresses multi-hop joins and graph patterns without custom traversal code.
- Federated queries can combine facts from multiple organizations.

**Cons:**
- Query writing is difficult for non-specialists and for language models without schema context.
- Performance depends heavily on endpoint indexing, query shape, and reasoning settings.
- Public endpoints raise availability, rate-limit, and data-exposure concerns.

**Full description:** A basic SPARQL query lists triple patterns with variables, for example finding every entity of a class and a property connecting it to another entity. Filters constrain values; OPTIONAL includes missing data; UNION combines alternatives; property paths express chains of relationships; aggregation and subqueries handle analytical questions. SPARQL Update inserts or deletes triples, while federated queries send parts of a query to remote endpoints. In an AI system, SPARQL can serve as the deterministic query layer behind an LLM: the model proposes a query from a known schema, the system validates and executes it with limits, and the result is returned with the query for audit. That pattern is safer than letting the model freely invent facts, but it needs guardrails. Validate query syntax and allowed classes or predicates, set timeouts and result caps, restrict endpoints, and reject update operations unless an approved workflow needs them. Track empty-result rates and schema mismatches, because a syntactically valid query can still miss the intended answer. Use SPARQL when data is already RDF or when cross-source semantic queries matter. Prefer simpler property-graph queries for local application data, and prefer plain retrieval when the question is conceptual rather than structural.

**Use it when:** You need portable, precise queries over RDF data or federated linked datasets.

**Avoid it when:** Users or models cannot understand the schema, or queries must run at low latency over loosely modeled application data.

**See also:** [RDF and Triple Stores](#rdf-and-triple-stores), [SHACL](#shacl), [Graph Query Generation](#graph-query-generation), [Knowledge Graph Evaluation](#knowledge-graph-evaluation)

**Sources:** W3C, *SPARQL 1.1 Query Language* (2013); W3C, *SPARQL 1.1 Update* (2013); Pérez, Arenas & Gutierrez, *Semantics and Complexity of SPARQL* (2009).

<a id="shacl"></a>
### SHACL

**Family:** AI externals › Graph validation  
**Maturity:** Established  
**Covers:** SHACL, Shapes Constraint Language, RDF validation, node shapes, property shapes, data shapes

**What it does:** Expresses constraints on RDF graphs as shapes and validates graphs against them. Constraints can require classes, data types, value ranges, cardinalities, patterns, and allowed properties.

**Improves:** Catches malformed, incomplete, or contradictory data before it reaches retrieval or generation. Shapes also document the expected contract for an entity or relationship.

**Makes worse:** SHACL validates form, not truth. Shapes need maintenance, complex rules become hard to debug, and strict closed-shape rules can reject valid data from new sources.

**Pros:**
- Standard, machine-checkable validation for linked data.
- Can enforce required provenance, confidence, and identifier fields.
- Separates data quality rules from application code.

**Cons:**
- Does not create missing facts or prove that a fact is true.
- Shape design and error handling add engineering overhead.
- Validation can be expensive on large graphs or complex property paths.

**Full description:** A SHACL shape targets a class of nodes and describes the properties they must or may have. A node shape might require every supplier to have exactly one legal identifier, a country property from a controlled list, and a source document. Property shapes add constraints on individual property values. During ingestion, a validator checks new or changed triples and reports violations. In an AI knowledge pipeline, this is a practical control against model-extracted garbage: the extractor proposes triples, and SHACL rejects records with missing provenance, invalid relation types, or impossible dates before they are stored. Shapes can also guard human edits and exports. The limitation is semantic: if the extractor links the wrong person with valid syntax, SHACL will not catch it. Combine SHACL with entity resolution checks, sampled human review, and graph queries for anomalies. Also consider the open-world assumption in RDF: absent data does not always mean false, so a required-field shape may flag legitimate incomplete records. Use severity levels and a quarantine path instead of rejecting the whole batch. Version the shapes with the ontology or schema they enforce. Validate on write, sample periodically, and monitor violation rates by source. Use SHACL when you need explicit, reusable data-quality contracts for RDF knowledge.

**Use it when:** You ingest RDF from multiple sources or model-generated triples and need enforceable data contracts.

**Avoid it when:** Data is simple, schema-free, or still being explored; lightweight checks may be enough.

**See also:** [RDF and Triple Stores](#rdf-and-triple-stores), [OWL (Web Ontology Language)](#owl-web-ontology-language), [Knowledge Graph Construction](#knowledge-graph-construction), [Knowledge Graph Curation](#knowledge-graph-curation)

**Sources:** W3C, *Shapes Constraint Language (SHACL)* (2017); Knublauch & Kontokostas, *Shapes Constraint Language (SHACL)* W3C Recommendation (2017); Hogan et al., *Knowledge Graphs* (2021).

<a id="owl-web-ontology-language"></a>
### OWL (Web Ontology Language)

**Family:** AI externals › Semantic standards  
**Maturity:** Established  
**Covers:** OWL, OWL 2, Web Ontology Language, ontology axioms, description logic semantics, DL reasoning, OWL profiles

**What it does:** Defines classes, properties, individuals, and logical axioms over RDF data, then lets a reasoner infer class membership, check consistency, or detect contradictions.

**Improves:** Gives a shared vocabulary formal meaning. It can catch inconsistent data, classify entities automatically, and support domain rules that must hold across systems.

**Makes worse:** Modeling requires expertise, reasoning can be computationally expensive, and the open-world assumption produces inferences that surprise people expecting database-style rules.

**Pros:**
- Formal semantics enable consistency checking and automated classification.
- Shared ontologies improve interoperability across teams and organizations.
- OWL profiles let designers trade expressivity for tractable reasoning.

**Cons:**
- Complex axioms are hard to write, explain, and debug.
- Reasoning cost and tool support vary widely across profiles and stores.
- LLM extraction rarely produces logically consistent ontology instances without cleanup.

**Full description:** OWL 2 adds expressive constructs such as class intersections, restrictions, cardinality constraints, property chains, and disjointness. A reasoner uses these axioms to derive implicit facts; for example, if a class is defined by a property restriction and an individual satisfies it, the individual can be inferred to belong to that class. The EL, QL, and RL profiles restrict expressivity so reasoning stays more tractable for large knowledge bases. In AI systems, OWL is useful when definitions matter and contradictions must be found: product taxonomies, regulated classifications, biomedical knowledge, and policy models. It is usually too heavy for a quick GraphRAG index built from extracted entities. The main trap is semantic mismatch. OWL assumes an open world: a fact that is not stated is unknown, not false. That clashes with cleanup scripts that treat missing properties as errors and with LLM prompts that assume closed-world common sense. Pair OWL with SHACL for closed-world validation and with human review for ontology changes. Measure reasoner runtime, inferred axiom counts, unexplained inferences, and consistency failures. Start with a small ontology and expand only when a query or rule needs the added expressivity. Choose OWL when formal meaning is a requirement, not just a label.

**Use it when:** You need shared, formally defined terminology and logical consistency across a large or regulated knowledge base.

**Avoid it when:** A simple typed graph and validation rules already answer the questions, or reasoning latency is unacceptable.

**See also:** [RDF and Triple Stores](#rdf-and-triple-stores), [SHACL](#shacl), [Graph Schema and Ontology Alignment](#graph-schema-and-ontology-alignment), [Ontology-Guided Retrieval](#ontology-guided-retrieval); Ontology and Description Logic in the symbolic AI file

**Sources:** W3C OWL Working Group, *OWL 2 Web Ontology Language Document Overview* (2nd ed., 2012); Baader et al., *The Description Logic Handbook* (2nd ed., 2007); Hogan et al., *Knowledge Graphs* (2021).

<a id="graph-database"></a>
### Graph Database

**Family:** AI externals › Graph storage and query  
**Maturity:** Established  
**Covers:** graph database, graph DBMS, native graph storage, non-native graph store, graph analytics engine, graph indexes

**What it does:** Stores nodes and edges with indexes, constraints, transactions, and query support so applications can traverse relationships and run graph algorithms without repeated relational joins.

**Improves:** Deep and variable-length traversals, path finding, neighborhood lookup, and pattern matching over connected data. It also supports flexible schemas and graph analytics.

**Makes worse:** Graph systems are specialized operational infrastructure. Supernodes, write-heavy workloads, distributed traversal, and cross-store consistency can be hard, and query languages and scaling models differ by vendor.

**Pros:**
- Fast local and multi-hop traversal compared with many relational joins.
- Supports graph query languages, constraints, and graph algorithms in one store.
- Handles evolving relationships better than rigid join tables.

**Cons:**
- Adds a specialized database to operate, back up, and secure.
- Some workloads are limited by memory, partition boundaries, or supernode fan-out.
- Portability is limited by differences between graph query languages and engines.

**Full description:** A graph database stores graph-structured data and exposes operations such as neighbor lookup, pattern match, shortest path, community detection, and centrality. Native graph engines organize storage around adjacency and pointers, while non-native systems layer graph APIs over relational or key-value stores. Many products support a property graph model and Cypher or GQL; RDF triplestores support SPARQL. The main reason to adopt one is traversal: questions such as which suppliers share a subsidiary with a sanctioned entity, or which documents connect two people through shared projects, are awkward and slow as repeated joins. The main risks are modeling and operations. A single hub node with millions of edges can dominate traversals, and multi-hop queries can explode combinatorially without depth limits and selectivity rules. Decide whether the graph is a system of record, a derived index, or an analytics copy. For AI retrieval, graphs are often rebuilt from source data and should keep provenance back to that source. Measure query latency by hop count, memory footprint, write throughput, and update lag. Use a graph database when relationships are first-class and traversal is frequent. Avoid it when a small in-memory graph or relational query is enough; adding a graph store does not by itself produce good graph knowledge.

**Use it when:** Relationship traversal, path queries, or graph analytics are core and no existing store handles them efficiently.

**Avoid it when:** A simple key-value lookup or document store is enough, or the team cannot operate another stateful system.

**See also:** [Property Graph](#property-graph), [RDF and Triple Stores](#rdf-and-triple-stores), [Graph Knowledge](#graph-knowledge), [Cypher and GQL](#cypher-and-gql)

**Sources:** Robinson, Webber & Eifrem, *Graph Databases* (2nd ed., 2015); Angles & Gutierrez, *Survey of Graph Database Models* (2008); Neo4j, *Graph Database Concepts* documentation.

<a id="entity-resolution"></a>
### Entity Resolution

**Family:** AI externals › Knowledge pipelines  
**Maturity:** Established  
**Covers:** entity resolution, record linkage, deduplication, entity matching, identity resolution, merge and split entities

**What it does:** Decides whether records from different sources refer to the same real-world entity, then merges or links them under a canonical identity while keeping source evidence.

**Improves:** Reduces duplicate nodes and fragmented facts, improves joins and retrieval, and lets facts from several systems accumulate on one entity. It is the foundation of a trustworthy graph.

**Makes worse:** A false merge combines two different people, companies, or products and contaminates every downstream answer. A false split hides relationships, and errors are expensive to undo once other edges depend on them.

**Pros:**
- Turns messy multi-source records into one clean entity with a single identity.
- Supports deduplication, customer matching, fraud analysis, and entity-centric retrieval.
- Can combine deterministic rules with learned similarity models.

**Cons:**
- Thresholds and matching rules need tuning by entity type and domain.
- Errors propagate through transitive closure and later graph joins.
- High-stakes identities need review and reversible merge records.

**Full description:** Entity resolution is a pipeline, not one classifier. First normalize records, then use blocking rules or approximate indexes to avoid comparing every pair. Candidate pairs are compared on names, identifiers, addresses, dates, and other features. A rule engine or learned matcher assigns a match score, and a clustering step groups records while avoiding impossible merges. Transitive closure is dangerous: if A matches B and B matches C, merging all three may be wrong when one link is weak. Maintain a canonical entity, source-specific records, confidence, and merge history so a bad merge can be reversed. Use conservative thresholds and human review for high-impact entity types such as sanctioned parties or patients. Evaluate precision and recall separately by entity type; accuracy on common names does not prove accuracy on rare or structurally similar ones. Do not confuse entity resolution with entity linking: resolution compares records that may describe the same entity, while linking maps a text mention to an entity in a knowledge base. Large graphs often need both, plus ontology alignment and periodic re-resolution when new sources arrive.

**Use it when:** Multiple sources contain overlapping entities and the graph or database must present one coherent identity.

**Avoid it when:** Source identifiers are already authoritative and stable, or false merges carry consequences that cannot be reviewed.

**See also:** [Entity Linking](#entity-linking), [Knowledge Graph Construction](#knowledge-graph-construction), [Knowledge Graph Fusion](#knowledge-graph-fusion), [Knowledge Graph Curation](#knowledge-graph-curation)

**Sources:** Fellegi & Sunter, *A Theory for Record Linkage* (1969); Elmagarmid, Ipeirotis & Verykios, *Duplicate Record Detection: A Survey* (2007); Christen, *Data Matching* (2012).

<a id="entity-linking"></a>
### Entity Linking

**Family:** AI externals › Knowledge pipelines  
**Maturity:** Established  
**Covers:** entity linking, named entity disambiguation, NED, mention linking, entity grounding, NIL prediction

**What it does:** Maps an ambiguous mention in text, such as “Jordan” or “Mercury,” to the correct entity in a reference knowledge base, or marks it as not present in the knowledge base.

**Improves:** Grounds unstructured text in canonical entities, enabling entity-centric retrieval, accurate graph construction, and traceable evidence from documents.

**Makes worse:** Ambiguous names, nicknames, translations, and newly created entities cause wrong links. Popularity bias favors famous entities, and a wrong link injects false relationships into the graph.

**Pros:**
- Connects mentions across documents to one canonical entity record.
- Makes entity-profile views and relationship queries possible.
- Can reuse aliases, context models, and cross-lingual signals.

**Cons:**
- New or long-tail entities often become false matches instead of NIL.
- Errors are hard to see unless links retain the source mention and context.
- Reference knowledge bases may be incomplete, stale, or biased.

**Full description:** An entity linker combines mention detection, candidate generation, and disambiguation. Candidate generation uses alias tables, redirects, search, or embedding similarity to propose entities from the knowledge base. A ranking model then compares the mention, surrounding context, entity type, prior popularity, and coherence with other links in the same document. If no candidate is good enough, the linker should return NIL and optionally create a provisional mention cluster instead of forcing a link. This NIL decision is where many production errors occur, especially for new companies, minor people, and domain-specific products. In GraphRAG pipelines, entity linking should preserve the exact evidence span and confidence. A link to the wrong entity is worse than no edge because it is harder to detect later. Evaluate precision at high confidence, recall at acceptable precision, NIL rate, and performance on ambiguous names. Use a domain-specific alias dictionary and human review for critical entities. Combine linking with entity resolution so multiple surface mentions eventually share one maintained identity without overwriting provenance.

**Use it when:** You extract entities from text and need them to connect to canonical records in a knowledge base or graph.

**Avoid it when:** The reference knowledge base does not cover the domain, or no one can review or correct false links.

**See also:** [Entity Resolution](#entity-resolution), [Relation Extraction](#relation-extraction), [Knowledge Graph Construction](#knowledge-graph-construction), [GraphRAG Local Search](#graphrag-local-search)

**Sources:** Shen, Wang & Han, *Entity Linking with a Knowledge Base: Issues, Techniques, and Solutions* (2015); Bunescu & Pasca, *Using Encyclopedic Knowledge for Named Entity Disambiguation* (2006); Milne & Witten, *Learning to Link with Wikipedia* (2008).

<a id="relation-extraction"></a>
### Relation Extraction

**Family:** AI externals › Knowledge pipelines  
**Maturity:** Established  
**Covers:** relation extraction, information extraction, triple extraction, relation classification, document-level relation extraction, schema-based relation extraction

**What it does:** Identifies typed relationships between entities in text or records and emits graph edges with a relation label, direction, source span, and often a confidence score.

**Improves:** Converts unstructured documents into queryable graph edges. It enables relationship search, multi-hop retrieval, and evidence-backed summaries that a document-only index cannot provide.

**Makes worse:** Extractors miss implicit relations, confuse direction or negation, mix entity pairs, and invent relations when a language model is used without grounding. Extraction errors compound through the rest of the graph.

**Pros:**
- Creates structured knowledge from documents at a scale manual curation cannot match.
- Can preserve the evidence sentence or passage for every extracted edge.
- Supports closed schemas for enterprise queries or open schemas for exploratory discovery.

**Cons:**
- Distant supervision and automatic labels introduce systematic noise.
- Negation, modality, conditionals, and event time are hard to encode correctly.
- LLM extraction cost and inconsistency grow with document length and schema size.

**Full description:** Relation extraction has several settings. Sentence-level extraction labels a relation between two marked entities. Document-level extraction must aggregate evidence across sentences. Distant supervision automatically labels training data by assuming that a pair of entities known to be related in a knowledge base is related in every sentence that mentions both; this is cheap but noisy. Open information extraction emits surface phrases instead of a fixed schema. Modern systems often prompt a language model to produce triples or JSON, but they should require the exact supporting quote, normalize the relation to a controlled vocabulary, and reject edges with no evidence. Direction matters: “acquired” is not symmetric. Temporal and modal relations need fields for valid time and certainty. Evaluate at several levels: relation classification, triple accuracy, and downstream answer quality. A graph can look plausible while its edges are mostly correct-but-unhelpful relations such as “mentions.” Start from the questions the graph must answer, define only the relation types that serve them, and measure precision before expanding coverage.

**Use it when:** Documents contain relationships that users will query or traverse, and you can retain evidence for review.

**Avoid it when:** The task is plain semantic search over readable passages, or no process exists to validate extracted edges.

**See also:** [Entity Linking](#entity-linking), [Knowledge Graph Construction](#knowledge-graph-construction), [Graph Schema and Ontology Alignment](#graph-schema-and-ontology-alignment), [Knowledge Graph Evaluation](#knowledge-graph-evaluation)

**Sources:** Mintz et al., *Distant Supervision for Relation Extraction without Labeled Data* (2009); Zeng et al., *Relation Classification via Convolutional Deep Neural Network* (2014); Ji et al., *A Survey on Knowledge Graphs* (2021).

<a id="knowledge-graph-construction"></a>
### Knowledge Graph Construction

**Family:** AI externals › Knowledge pipelines  
**Maturity:** Specialized  
**Covers:** knowledge graph construction, KG building, knowledge graph generation, graph extraction pipeline, KG ingestion

**What it does:** Turns source documents, databases, and APIs into a graph by parsing content, extracting entities and relations, resolving identities, validating schema, and loading nodes and edges with provenance.

**Improves:** Creates an explicit, queryable knowledge layer from unstructured and structured sources. It supports multi-hop retrieval, entity profiles, and evidence tracing that raw document search cannot provide.

**Makes worse:** Errors compound at every stage: parsing loses layout, linking picks the wrong entity, extraction invents relations, and resolution merges records. Continuous source changes make freshness and cost permanent concerns.

**Pros:**
- Can combine many sources into one connected view of entities and relationships.
- Produces a reusable asset for search, analytics, recommendations, and agents.
- Stores provenance so generated answers can point back to evidence.

**Cons:**
- Expensive to build, validate, and keep current.
- Pipeline quality is hard to evaluate end to end.
- Schema-first and open-extraction approaches each carry distinct failure modes.

**Full description:** A practical construction pipeline starts with source connectors and layout-aware parsing. Extraction then identifies entities, relations, events, and attributes. Entity linking and resolution map mentions to canonical identities, schema alignment maps extracted types to a controlled vocabulary, and validation checks required fields and constraints. Finally, the graph is loaded into a graph database or triplestore and indexes are built for retrieval. Choose between a schema-first approach, which gives consistent queries but misses unmodeled relations, and an open approach, which captures more but needs later consolidation. Incremental construction is hard: new documents may add facts, contradict old facts, or change an entity's attributes. Keep document version and valid-time metadata, make edge writes idempotent, and support re-extraction when the model or schema changes. Human review should focus on high-impact entities and relations, not every edge. Evaluate each stage separately—parsing accuracy, linking precision, extraction precision and recall, resolution quality, freshness—and also measure the final graph's ability to answer real questions. Start small with high-value sources, not the whole enterprise corpus.

**Use it when:** You can name the key entities and questions, and relationship queries justify a curated knowledge layer.

**Avoid it when:** You only need passage search, or you cannot maintain extraction quality and updates over time.

**See also:** [Document Parsing Pipeline](#document-parsing-pipeline), [Relation Extraction](#relation-extraction), [Entity Resolution](#entity-resolution), [Knowledge Graph Evaluation](#knowledge-graph-evaluation), [Knowledge Graph Curation](#knowledge-graph-curation)

**Sources:** Ji et al., *A Survey on Knowledge Graphs: Representation, Acquisition, and Applications* (2021); Fensel et al., *Knowledge Graphs* (2020); Noy et al., *Industry-Scale Knowledge Graphs: Lessons and Challenges* (2019).

<a id="graph-schema-and-ontology-alignment"></a>
### Graph Schema and Ontology Alignment

**Family:** AI externals › Knowledge integration  
**Maturity:** Specialized  
**Covers:** schema alignment, ontology matching, ontology alignment, graph schema mapping, type reconciliation, instance matching

**What it does:** Finds correspondences between classes, relations, properties, or identifiers in two graphs or ontologies, such as mapping one source's “customer” type to another's “client” type.

**Improves:** Allows graphs from different teams or vendors to be queried together and merged without losing meaning. It reduces duplicate concepts and makes cross-source joins possible.

**Makes worse:** Mappings are often uncertain, context-dependent, or one-to-many. Automatic matchers miss or invent correspondences, and ontology changes can silently break old mappings.

**Pros:**
- Makes heterogeneous knowledge sources interoperable.
- Reduces duplicate types and inconsistent relation names across systems.
- Creates explicit, reviewable mapping artifacts instead of hidden transformation code.

**Cons:**
- Requires domain review; string similarity alone is unreliable.
- One-to-many and context-specific mappings do not fit a simple equivalence table.
- Mappings need versioning and revalidation when either schema changes.

**Full description:** Schema matching compares structural elements such as tables, node labels, edge types, and properties. Ontology matching compares classes, properties, and axioms with formal semantics. Matchers use name similarity, structure, instance overlap, and background knowledge; language models can propose candidate mappings, but their suggestions should be checked against data and reviewed for high-impact concepts. Store each mapping with source, target, relation type (equivalent, subclass, broader, narrower, related), confidence, reviewer, and version. Distinguish schema-level mapping from instance-level entity resolution: aligning the meaning of “supplier” does not prove that two supplier records are the same company. A common failure is a false equivalence that merges concepts with related but different meanings, such as “revenue” in two accounting standards. Preserve source-specific types behind a mapped view instead of flattening them permanently. Measure mapping precision and recall on a labeled sample, query success across sources, and the number of unresolved conflicts. Use alignment before graph fusion, but do not wait for perfect alignment to start answering single-source questions.

**Use it when:** You must integrate multiple knowledge graphs, ontologies, or enterprise schemas.

**Avoid it when:** Sources already share a governed vocabulary, or no one can own and review the mappings.

**See also:** [OWL (Web Ontology Language)](#owl-web-ontology-language), [Knowledge Graph Fusion](#knowledge-graph-fusion), [Entity Resolution](#entity-resolution), [Knowledge Graph Curation](#knowledge-graph-curation)

**Sources:** Euzenat & Shvaiko, *Ontology Matching* (2nd ed., 2013); Rahm & Bernstein, *A Survey of Approaches to Automatic Schema Matching* (2001); Hogan et al., *Knowledge Graphs* (2021).

<a id="community-detection"></a>
### Community Detection

**Family:** AI externals › Graph analytics  
**Maturity:** Established  
**Covers:** community detection, graph clustering, modularity, Louvain, Leiden, label propagation, graph communities

**What it does:** Partitions graph nodes into groups that are more densely connected internally than externally, revealing clusters such as topics, teams, fraud rings, or related entities.

**Improves:** Summarizes large graphs into manageable groups, reveals hidden structure, and supports GraphRAG's global questions by summarizing communities instead of separate chunks.

**Makes worse:** Communities are model-defined, not ground truth. Resolution limits can hide small groups, algorithms can produce unstable clusters, and summaries can blur outliers or mix unrelated entities.

**Pros:**
- Finds structure without labeled data.
- Scales to large graphs with algorithms such as Louvain or Leiden.
- Gives GraphRAG a natural unit for hierarchical summaries.

**Cons:**
- Results depend on the algorithm, resolution setting, and graph construction.
- Clusters can be unstable under small edge changes.
- Community summaries can introduce errors or drop important details.

**Full description:** Modularity-based methods search for communities by comparing edge density inside groups with the density expected under a random graph. Louvain is fast and widely implemented but can create internally disconnected communities; Leiden was designed to guarantee well-connected communities and is now a common default. Resolution parameters change community size and number, so a single setting rarely fits every question. GraphRAG-style systems build entity communities at multiple levels, then generate summaries for each community. Those summaries help answer broad questions such as “What are the main themes in this corpus?” but they are generated artifacts with the same risks as any summary: errors, omissions, and stale text when the graph changes. Preserve links from every summary back to its member nodes and source passages. Measure community stability across runs, coverage of known groups, summary faithfulness, and whether communities help real queries. Do not treat a detected community as a proven team, market segment, or causal group. Use community detection for exploration, summarization, and retrieval grouping, not as a substitute for explicit business definitions.

**Use it when:** You need to understand large graph structure or create hierarchical summary units for graph retrieval.

**Avoid it when:** Groups have authoritative definitions, or the graph is too noisy for connectivity to mean anything.

**See also:** [Community Summaries](#community-summaries), [GraphRAG Global Search](#graphrag-global-search), [Personalized PageRank](#personalized-pagerank), [RAPTOR](#raptor)

**Sources:** Blondel et al., *Fast Unfolding of Communities in Large Networks* (2008); Traag, Waltman & van Eck, *From Louvain to Leiden: Guaranteeing Well-Connected Communities* (2019); Fortunato & Hric, *Community Detection in Networks: A User Guide* (2016).

<a id="personalized-pagerank"></a>
### Personalized PageRank

**Family:** AI externals › Graph retrieval  
**Maturity:** Established  
**Covers:** personalized PageRank, PPR, random walk with restart, seeded graph ranking, topic-sensitive PageRank, graph propagation

**What it does:** Ranks graph nodes relative to a small set of seed nodes by simulating random walks that restart at the seeds. Nodes close to many relevant seeds receive higher scores.

**Improves:** Produces a relevance score that respects multi-hop graph structure without calling a language model. It is useful for entity ranking, graph memory retrieval, and finding related facts around query entities.

**Makes worse:** Results are sensitive to seed choice and edge construction. High-degree hubs accumulate score, unrelated popular nodes can crowd out specific evidence, and repeated exact computation on large graphs can be costly.

**Pros:**
- Captures multi-hop relevance while staying proportional to a local neighborhood.
- Needs no training and uses only the graph structure.
- Can be approximated with capped local walks or push algorithms for low latency.

**Cons:**
- Ignores edge semantics, negations, and time unless the graph encodes them.
- Depends entirely on good entity linking and edge quality.
- Scores are relative and not directly calibrated as probabilities.

**Full description:** Standard PageRank distributes probability over all nodes, while personalized PageRank uses a restart distribution concentrated on one or more seeds. At each step, a random walker follows an outgoing edge with some probability and jumps back to a seed otherwise. The stationary score measures how often each node is visited. In an AI retrieval pipeline, the user query or linked mentions provide the seed entities. PPR spreads activation through the graph, and the top-ranked nodes or passages are added to context. HippoRAG is one example that uses a knowledge graph and personalized PageRank as part of its long-term memory retrieval; many recommender and search systems use related graph propagation. Exact PPR over a large graph can be slow, so production systems often approximate it over a limited number of hops or with an iterative push method. Set damping, depth, edge weights, and result caps deliberately. Directed and temporal edges matter: a walk backward along “acquired” is not the same as forward. Evaluate recall of gold evidence, answer quality, latency, hub domination, and sensitivity to missing edges. Use PPR when a relevant graph exists and the query anchors to identifiable entities. Fall back to text search when the graph is sparse or the question is not entity-centric.

**Use it when:** You have a reasonably connected graph and need seed-relative ranking for entities or evidence.

**Avoid it when:** The graph is noisy or sparse, or the task needs semantic matching rather than graph proximity.

**See also:** [HippoRAG](#hipporag), [Multi-Hop Graph Retrieval](#multi-hop-graph-retrieval), [Graph Memory](#graph-memory), [GraphRAG Local Search](#graphrag-local-search)

**Sources:** Page, Brin, Motwani & Winograd, *The PageRank Citation Ranking: Bringing Order to the Web* (1999); Haveliwala, *Topic-Sensitive PageRank* (2002); Jeh & Widom, *Scaling Personalized Web Search* (2003); Gutiérrez et al., *HippoRAG* (NeurIPS 2024).

<a id="multi-hop-graph-retrieval"></a>
### Multi-Hop Graph Retrieval

**Family:** AI externals › Graph retrieval  
**Maturity:** Specialized  
**Covers:** multi-hop graph retrieval, multi-hop reasoning, graph traversal retrieval, path retrieval, iterative graph search, knowledge graph QA

**What it does:** Answers a query by starting from relevant entities and following one or more relationships across the graph, collecting paths and evidence until an answer can be supported.

**Improves:** Handles questions that require joining facts no single passage states, such as finding a supplier shared by two subsidiaries. It also exposes the path used, which supports auditing.

**Makes worse:** Errors and omissions compound at each hop. Branching paths can explode combinatorially, traversal can chase irrelevant hubs, and answers may be overconfident when a required edge is missing.

**Pros:**
- Answers genuine multi-hop questions that flat retrieval often misses.
- Provides inspectable evidence paths rather than one opaque answer.
- Can combine symbolic traversal with language-model query planning.

**Cons:**
- Very sensitive to entity linking, relation extraction, and graph coverage.
- Can become slow or expensive as hop count and fan-out grow.
- Path presence does not prove causal or real-world relevance.

**Full description:** A typical multi-hop pipeline decomposes the question, links mentions to anchor entities, expands candidate paths, prunes and ranks them, and passes selected evidence to a reader or generator. Expansion can use a graph query language, beam search, random walks, or a language model that chooses which edge to follow next. Think-on-Graph is an example of iterative exploration where a model reasons over graph paths; GraphRAG local search is a related entity-centric pattern. The hard parts are stopping and pruning. Limit hop depth, branch factor, visited nodes, and total evidence. Prefer high-confidence, schema-valid edges, and keep relation direction and time constraints explicit. If a required edge is missing, a good system says it cannot support the answer rather than hopping through weak associations. Evaluate path accuracy against annotated questions, answer accuracy with citations, average hops and latency, and the rate of unsupported conclusions. Compare against strong hybrid text retrieval and against a graph query written by a human. Multi-hop graph retrieval is worth its cost when relationships are essential and the graph is curated. It is a poor default for broad topical questions, which need summaries or ordinary retrieval instead.

**Use it when:** The answer depends on connecting several entities through explicit, reasonably reliable relationships.

**Avoid it when:** The graph is sparse or noisy, queries are broad, or simple hybrid retrieval already returns the needed evidence.

**See also:** [GraphRAG Local Search](#graphrag-local-search), [Personalized PageRank](#personalized-pagerank), [Graph Query Generation](#graph-query-generation), [Knowledge Graph Evaluation](#knowledge-graph-evaluation)

**Sources:** Sun et al., *Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph* (ICLR 2024); Peng et al., *Graph Retrieval-Augmented Generation: A Survey* (2024); Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024).

<a id="temporal-knowledge-graph"></a>
### Temporal Knowledge Graph

**Family:** AI externals › Time-aware knowledge  
**Maturity:** Specialized  
**Covers:** temporal knowledge graph, time-aware knowledge graph, temporal KG, valid time, bi-temporal graph, event graph, timestamped facts

**What it does:** Attaches time information to nodes or edges so each fact is valid during a period or at a point in time. Bi-temporal designs track both when a fact was true and when the system learned it.

**Improves:** Answers as-of and change-over-time questions, preserves history, and avoids overwriting old facts. It supports auditing, incremental agent memory, and resolving contradictions between stale and current evidence.

**Makes worse:** Adds modeling and query complexity. Time zones, incomplete dates, retroactive corrections, and multiple clocks make ingestion hard, while temporal indexes and joins increase storage and latency.

**Pros:**
- Handles changing facts with valid-from and valid-to intervals.
- Supports point-in-time questions and factual audits.
- Lets new evidence supersede old edges without deleting history.

**Cons:**
- Requires time normalization and careful handling of unknown or vague dates.
- Temporal traversal and queries are more expensive than static graph lookups.
- Older facts can remain in the graph and confuse retrieval unless filtered correctly.

**Full description:** A static edge says that a person is the chief executive of a company. A temporal edge says the person held that role from one date until another, with source and confidence. Valid time describes when the fact was true in the world; transaction time describes when the system recorded it. Keeping both lets an auditor reconstruct what the system believed on a given date and distinguish a real-world change from a late correction. Updates usually close the old edge's valid interval and insert a new edge instead of deleting the old one. Retrieval must then filter by the question's time, including phrases such as “currently,” “in 2023,” or “before the merger.” Graphiti and similar agent-memory systems use temporal property graphs so that new conversations can extend, contradict, or end existing facts. Temporal extraction remains difficult: many documents omit dates, use relative phrases, or mention events long after they happened. Keep unknown dates explicit instead of inventing one, and measure time accuracy, interval consistency, as-of query correctness, and freshness lag.

**Use it when:** Facts change over time, historical queries matter, or an agent must update beliefs without losing provenance.

**Avoid it when:** The domain is static, timestamps are unreliable, or nobody will query past states.

**See also:** [Graphiti](#graphiti), [Graph Memory](#graph-memory), [Property Graph](#property-graph), [GraphRAG Local Search](#graphrag-local-search)

**Sources:** Ji et al., *A Survey on Knowledge Graphs* (2021); Rasmussen et al., *Zep: A Temporal Knowledge Graph Architecture for Agent Memory* (2025); Zep, *Graphiti* documentation.

<a id="hybrid-graph-vector-retrieval"></a>
### Hybrid Graph–Vector Retrieval

**Family:** AI externals › Hybrid retrieval  
**Maturity:** Specialized  
**Covers:** hybrid graph-vector retrieval, graph-vector search, vector-seeded graph retrieval, hybrid GraphRAG, graph plus semantic search

**What it does:** Combines vector or keyword retrieval over passages and entities with graph traversal or graph lookup, then merges the evidence into one context or ranked result set.

**Improves:** Pairs semantic recall with relational structure. Vector search finds passages or entities by meaning, and the graph expands or validates them through typed links. This helps questions that need both fuzzy matching and explicit joins.

**Makes worse:** Adds pipeline stages, latency, cost, and score-fusion complexity. Vector misses and graph errors compound, and it becomes harder to explain why a result appeared.

**Pros:**
- Uses structured relationships to improve on pure vector similarity.
- Keeps unstructured evidence available for grounding and citation.
- Can start with an existing vector index and add graph features incrementally.

**Cons:**
- Combining different relevance signals requires careful ranking and limits.
- Index freshness and entity identifiers must stay aligned across stores.
- More components mean more places for retrieval failures to hide.

**Full description:** There are two common orders. Vector-first retrieval finds relevant chunks, extracts or links entities, and expands their graph neighborhoods before answering. Graph-first retrieval identifies seed entities or a query pattern, traverses the graph, and then fetches passages that support the selected edges. A third pattern runs both paths in parallel and merges them with reciprocal rank fusion or a cross-encoder reranker. Each evidence item should carry its source: chunk text, document, graph path, entity identity, and confidence. The main risk is unbounded expansion: a few vector hits can link to hub entities and pull in hundreds of loosely related facts that crowd out the useful passage. Cap hops, neighbors, and total evidence, and prefer relation types that match the question. Keep stable entity IDs between the vector index and graph, or joins will silently fail. Evaluate the pipeline at each stage: vector recall, entity-link accuracy, graph expansion precision, final answer correctness, latency, and context size. Hybrid graph–vector retrieval is often the practical default for enterprise assistants because pure GraphRAG can be too expensive and pure vector RAG misses relationship questions.

**Use it when:** Questions mix semantic search with relationship constraints, or you need evidence from both documents and structured knowledge.

**Avoid it when:** One retrieval mode already meets quality needs, or the graph has low coverage and would mostly add noise.

**See also:** [GraphRAG](#graphrag), [Multi-Hop Graph Retrieval](#multi-hop-graph-retrieval), [GraphRAG Local Search](#graphrag-local-search), [Community Summaries](#community-summaries)

**Sources:** Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020); Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024); Peng et al., *Graph Retrieval-Augmented Generation: A Survey* (2024).

<a id="graph-query-generation"></a>
### Graph Query Generation

**Family:** AI externals › Query interfaces  
**Maturity:** Research  
**Covers:** text-to-Cypher, text-to-SPARQL, natural-language-to-graph-query, NL2GQL, LLM query generation, schema-grounded graph querying

**What it does:** Uses a language model to translate a natural-language question and graph schema into a formal graph query, executes it against the database, and uses the query result as evidence for the answer.

**Improves:** Gives precise, auditable answers to structural questions involving filters, joins, counts, and multi-hop patterns. The generated query can be inspected and reused, unlike an opaque similarity match.

**Makes worse:** Models invent labels, properties, directions, and join paths, or write expensive queries that scan or traverse too much. The answer can look exact while the query encodes the wrong interpretation.

**Pros:**
- Produces deterministic answers when the query is correct.
- Exposes the logic and evidence path for auditing.
- Can answer aggregations and constraints that text retrieval handles poorly.

**Cons:**
- Requires accurate schema context and examples.
- Syntax validity does not guarantee semantic correctness.
- Malicious or careless queries can leak data, overload the database, or modify state.

**Full description:** A robust pipeline provides the model with a focused schema subset, naming conventions, relationship directions, value examples, and a few verified question-query pairs. The model proposes a parameterized read-only query. A parser checks syntax and allowed entities; the database runs EXPLAIN or validates the plan; strict limits cover rows, time, depth, and cost. If execution fails, a repair loop can try again, but it must be capped. The system should return the query and result provenance with the final answer. Text-to-Cypher and text-to-SPARQL are specialized cases; property graphs usually use Cypher or GQL, and RDF stores use SPARQL. Treat update or delete statements as a separate privileged workflow with human approval, never as part of ordinary question answering. Evaluate execution accuracy, result correctness, query cost, unsafe-query rejection, and the rate of answers that silently ignore failed queries. Use graph query generation for operational analytics and well-modeled domains. Use ordinary retrieval or GraphRAG for ambiguous, open-ended questions where no single query captures intent.

**Use it when:** The graph schema is explicit, questions are structural or numerical, and read-only execution can be bounded.

**Avoid it when:** The schema is incomplete, users ask vague exploratory questions, or generated queries cannot be safely validated.

**See also:** [SPARQL](#sparql), [Cypher and GQL](#cypher-and-gql), [GraphRAG Local Search](#graphrag-local-search), [Knowledge Graph Evaluation](#knowledge-graph-evaluation)

**Sources:** Pan et al., *Unifying Large Language Models and Knowledge Graphs: A Roadmap* (2023); W3C, *SPARQL 1.1 Query Language* (2013); Neo4j, *Cypher* documentation.

<a id="data-catalog"></a>
### Data Catalog

**Family:** AI externals › Metadata and discovery  
**Maturity:** Established  
**Covers:** data catalog, metadata catalog, data discovery, dataset registry, asset catalog, data inventory

**What it does:** Maintains a searchable inventory of data assets with schema, ownership, location, lineage, freshness, quality, sensitivity, and access information.

**Improves:** Helps people and agents find trusted data, understand what a column means, and trace where a value came from. It supplies schema context for retrieval and text-to-query systems.

**Makes worse:** Metadata goes stale quickly, manual curation is expensive, and a catalog that is not wired into access controls can create false confidence in governance.

**Pros:**
- Central place to discover datasets, owners, schemas, and lineage.
- Feeds grounded schema and policy context to AI data agents.
- Supports classification, audit, and impact analysis.

**Cons:**
- Quality depends on automated harvesting and accountable owners.
- Business definitions and technical schemas drift apart.
- Coverage is often incomplete for spreadsheets, streams, and shadow data.

**Full description:** A data catalog records technical metadata such as tables, columns, data types, partitions, and lineage, plus business metadata such as descriptions, domain, owner, glossary terms, and sensitivity class. W3C DCAT provides a standard vocabulary for describing datasets and data services; enterprise catalogs usually add lineage graphs and usage statistics. For AI systems, the catalog is an external knowledge layer in its own right. A text-to-SQL agent can retrieve relevant tables and column descriptions from it; an enterprise RAG system can filter by owner, classification, or freshness; a governance team can see which datasets feed a model. The catalog should be updated automatically where possible and have clear ownership for business descriptions. Access policies must be enforced in the data plane, not merely described in the catalog. Measure coverage of important datasets, metadata freshness, search success, ownership completeness, and the rate at which AI agents query deprecated or unauthorized assets. Use a catalog when data is spread across many systems or users need governed discovery. A small team with a few well-known tables may get more value from a maintained data dictionary and schema tests than from a full catalog platform.

**Use it when:** Many data sources, owners, and consumers need governed discovery and lineage.

**Avoid it when:** The data estate is small and already well documented, or no one will maintain metadata quality.

**See also:** [Semantic Layer](#semantic-layer), [Taxonomy and Business Glossary](#taxonomy-and-business-glossary), [Knowledge Graph Construction](#knowledge-graph-construction), [Document Parsing Pipeline](#document-parsing-pipeline); Lineage Tracking in the data file

**Sources:** DAMA International, *DAMA-DMBOK: Data Management Body of Knowledge* (2nd ed., 2017); W3C, *DCAT Vocabulary* (DCAT 3, 2024); Kimball & Ross, *The Data Warehouse Toolkit* (3rd ed., 2013).

<a id="semantic-layer"></a>
### Semantic Layer

**Family:** AI externals › Governed metrics and models  
**Maturity:** Specialized  
**Covers:** semantic layer, metrics layer, business semantic model, governed metrics, headless BI, semantic model

**What it does:** Defines business entities, dimensions, measures, joins, and calculation rules in a governed model, then serves consistent queries to dashboards, APIs, and AI agents.

**Improves:** Gives one definition for metrics such as revenue or active users. It reduces ambiguous text-to-SQL generation and centralizes access rules and tested joins.

**Makes worse:** Requires modeling ownership and maintenance, can become a bottleneck, and covers only what has been modeled. Exploratory questions outside the model may be forced into the wrong metric.

**Pros:**
- Makes AI answers use consistent, tested metric definitions.
- Central place to encode joins, filters, and row-level permissions.
- Reduces duplicate SQL and metric drift across teams.

**Cons:**
- High modeling and governance effort.
- Does not cover every raw table or ad hoc question.
- Adds latency and a dependency between data teams and AI applications.

**Full description:** A semantic layer sits between physical tables and consumers. It declares entities and relationships, dimensions for grouping, measures with aggregation rules, and metric definitions that combine them. A query interface compiles requests into SQL for the warehouse or another engine, adding permissions and tested joins. In an AI system, the semantic layer can be exposed as a tool: the model chooses a metric and dimensions rather than writing free SQL, which narrows the space of possible errors. This is especially useful for numeric questions where a plausible SQL query can return a confident wrong number. The layer does not eliminate ambiguity; users still need to choose the right metric, time window, and filters. Keep metric definitions, tests, owners, and lineage in sync with the warehouse. Measure coverage of high-value questions, metric test pass rates, query latency, permission violations, and how often agents fall back to raw SQL. Start with a few high-impact domains such as finance or growth rather than modeling the entire company. A semantic layer is worth it when consistency and governance matter; for exploratory analysis, direct warehouse access with clear warnings may be more appropriate.

**Use it when:** The business needs consistent metrics and AI agents must answer numeric questions against governed definitions.

**Avoid it when:** Metrics are still being defined, or the workload is open-ended exploration without stable domain models.

**See also:** [Data Catalog](#data-catalog), [Taxonomy and Business Glossary](#taxonomy-and-business-glossary), [Graph Query Generation](#graph-query-generation), [Knowledge Graph Construction](#knowledge-graph-construction)

**Sources:** Kimball & Ross, *The Data Warehouse Toolkit* (3rd ed., 2013); dbt Labs, *dbt Semantic Layer* documentation; Cube, *Semantic Layer* documentation.

<a id="taxonomy-and-business-glossary"></a>
### Taxonomy and Business Glossary

**Family:** AI externals › Controlled vocabularies  
**Maturity:** Established  
**Covers:** taxonomy, business glossary, controlled vocabulary, thesaurus, term list, knowledge organization, nomenclature

**What it does:** Defines preferred terms, synonyms, definitions, hierarchy, and relationships so people and systems classify and describe things consistently.

**Improves:** Reduces vocabulary drift across metadata, search filters, policies, and prompts. It gives entity types and categories a shared meaning and helps users and language models interpret ambiguous labels.

**Makes worse:** Governance is slow, definitions can become stale or politically contested, and rigid terms fail when the domain changes. Multilingual and cross-team adoption add cost.

**Pros:**
- Makes labels and filters consistent across systems.
- Improves search, classification, and metadata quality.
- Provides definitions that can ground AI prompts and schema mappings.

**Cons:**
- Requires ongoing ownership and review.
- Synonyms and related terms are easy to model inconsistently.
- A glossary is not a formal ontology and cannot answer logical queries by itself.

**Full description:** A taxonomy organizes concepts into broader and narrower categories. A business glossary defines terms in plain language, often with an owner, synonyms, examples, and related terms. A thesaurus adds associative relationships and can follow standards such as ISO 25964. In an AI externals stack, these vocabularies help at several points: classifying documents and entities, expanding search queries, choosing retrieval filters, naming graph node and relation types, and telling a model which metric or policy term is authoritative. They are often more practical than a formal ontology because subject-matter experts can review them. The boundary matters: a taxonomy does not enforce logical consistency, and a glossary definition can still be ambiguous in a new context. Link terms to the ontology or schema where formal semantics are required. Give every term a stable identifier, a preferred label, synonyms, a definition, an owner, and a version. Measure term coverage on real content, unresolved-term rates, and search success when users browse by category. Use a controlled vocabulary when inconsistent labels cause errors; do not let a language model invent official definitions without review.

**Use it when:** Metadata, retrieval filters, categories, or policy terms need consistent definitions across teams and AI systems.

**Avoid it when:** The domain is small and stable enough for simple documentation, or formal logical constraints are required instead.

**See also:** [Data Catalog](#data-catalog), [Semantic Layer](#semantic-layer), [OWL (Web Ontology Language)](#owl-web-ontology-language), [Graph Schema and Ontology Alignment](#graph-schema-and-ontology-alignment)

**Sources:** Hedden, *The Accidental Taxonomist* (2nd ed., 2016); DAMA International, *DAMA-DMBOK* (2nd ed., 2017); ISO, *ISO 25964-1:2011 — Thesauri and Interoperability with Other Vocabularies* (2011).

<a id="document-parsing-pipeline"></a>
### Document Parsing Pipeline

**Family:** AI externals › Knowledge ingestion  
**Maturity:** Established  
**Covers:** document parsing, PDF parsing, OCR, layout-aware parsing, document AI, table extraction, reading order, chunk-ready text

**What it does:** Converts PDFs, scans, HTML, slides, emails, and forms into structured text and blocks with headings, tables, reading order, page anchors, and metadata.

**Improves:** Gives retrieval and graph extraction clean, ordered input. Preserves table structure and page locations so answers can cite evidence and chunk boundaries follow real sections.

**Makes worse:** Parsing errors flow into every later stage. Multi-column layouts, tables, equations, figures, and poor scans are common failure cases, and security or privacy risks rise when arbitrary files are accepted.

**Pros:**
- Preserves headings, tables, and page locations for better chunks and citations.
- OCR and layout models extend ingestion to scans and complex PDFs.
- Structured blocks make entity and relation extraction more reliable.

**Cons:**
- Layout and table accuracy vary widely across document types.
- OCR and vision models add cost, latency, and possible hallucination.
- Parser upgrades can change chunk IDs, embeddings, and graph provenance.

**Full description:** The pipeline begins with file type detection and a security check. Born-digital PDFs can yield text and coordinates directly; scans need OCR. A layout model identifies titles, paragraphs, lists, tables, headers, and reading order. Tables may be converted to Markdown, HTML, or structured cells with row and column labels. Figures may be captioned but should not be trusted as text. The output should retain page number and bounding boxes or another stable locator so generated answers can point back to the source. Clean repeated headers, footers, and navigation, but keep document structure. For knowledge graphs, parsed sections feed chunking, entity extraction, and relation extraction; for RAG, they determine chunk boundaries and metadata filters. Evaluate at two levels: parser accuracy on a labeled sample (reading order, table cells, heading detection) and downstream retrieval or graph quality. Version the parser and store the parsed representation so re-indexing is reproducible. Use a dedicated document AI pipeline when layout or tables matter; plain text extraction may be enough for simple, well-formed documents.

**Use it when:** Source documents are PDFs, scans, reports, or other layout-heavy files whose structure affects retrieval or extraction.

**Avoid it when:** Inputs are already clean structured text, or the simplest text extraction passes your quality checks.

**See also:** [Knowledge Graph Construction](#knowledge-graph-construction), [Knowledge Graph Evaluation](#knowledge-graph-evaluation), [Data Catalog](#data-catalog), [Relation Extraction](#relation-extraction)

**Sources:** Smith, *An Overview of the Tesseract OCR Engine* (2007); Xu et al., *LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking* (2022); Blecher et al., *Nougat: Neural Optical Understanding for Academic Documents* (2023).

<a id="knowledge-graph-evaluation"></a>
### Knowledge Graph Evaluation

**Family:** AI externals › Evaluation  
**Maturity:** Specialized  
**Covers:** knowledge graph evaluation, KG quality assessment, graph accuracy, entity and relation evaluation, graph completeness, KG quality metrics

**What it does:** Measures how accurate, complete, consistent, current, and useful a graph is, using both intrinsic checks on nodes and edges and extrinsic tests on downstream tasks.

**Improves:** Shows where extraction and curation fail, compares pipeline versions, and prioritizes repairs. It turns vague claims about graph quality into evidence.

**Makes worse:** Labels are expensive, quality dimensions conflict, and a graph can score well on coverage while containing misleading edges. Benchmarks may not reflect the questions users actually ask.

**Pros:**
- Separates node, edge, schema, freshness, and provenance quality.
- Connects graph defects to real answer or retrieval failures.
- Supports release gates and regression monitoring.

**Cons:**
- High-quality evaluation samples require domain experts.
- Aggregate metrics can hide failures in high-impact entity types.
- Extrinsic scores are confounded by the retriever and reader, not just the graph.

**Full description:** Intrinsic evaluation samples nodes and edges for correctness, checks schema and SHACL constraints, counts duplicates and orphans, measures provenance coverage, and monitors age and update lag. Relation precision and recall should be reported by relation type because a frequent easy relation can hide failures on rare ones. Intrinsic completeness is hard because missing edges are invisible; targeted questions or held-out source extraction can estimate recall. Extrinsic evaluation asks whether the graph improves retrieval, question answering, path support, or agent success compared with a text-only baseline. Include negative questions where the graph lacks the answer, so the system is rewarded for abstaining instead of confabulating a path. Sample human audits by entity type and source, version the evaluation set, and track metrics by pipeline release. Do not optimize triple count alone: more edges can mean more noise. Link metrics to business outcomes and error budgets. Evaluate the graph with the same rigor as the model, because a wrong edge is just as capable of producing a confident wrong answer.

**Use it when:** You operate a knowledge graph, compare extraction methods, or need evidence that graph quality is improving.

**Avoid it when:** The graph is a temporary prototype and a small manual inspection is enough to guide the next step.

**See also:** [Entity Resolution](#entity-resolution), [Relation Extraction](#relation-extraction), [Knowledge Graph Curation](#knowledge-graph-curation), [GraphRAG Evaluation](#graphrag-evaluation)

**Sources:** Zaveri et al., *Quality Assessment for Linked Data: A Survey* (2016); Paulheim, *Knowledge Graph Refinement: A Survey of Approaches and Evaluation Methods* (2017); Hogan et al., *Knowledge Graphs* (2021).

<a id="graphrag"></a>
### GraphRAG

**Family:** AI externals › Graph-based retrieval  
**Maturity:** Specialized  
**Covers:** GraphRAG, Graph RAG, graph retrieval-augmented generation, Microsoft GraphRAG, entity graph RAG, community-summary RAG

**What it does:** Builds a knowledge graph from a document corpus by extracting entities and relationships, clusters the graph into communities, writes summaries for those communities, and retrieves from the graph, summaries, and source text at query time.

**Improves:** Answers both entity-centric questions and broad “what are the main themes?” questions that passage-level retrieval handles poorly. It adds relationship structure and traceable evidence to retrieval-augmented generation.

**Makes worse:** Indexing is expensive because it calls language models for extraction and summaries. Entity errors, stale summaries, high token cost, and slower updates make it a poor default for small, fast-changing, or simple-query corpora.

**Pros:**
- Handles global sensemaking over a whole corpus, not only local passage lookup.
- Supports multi-hop and entity-focused questions through graph structure.
- Links summaries and claims back toward source documents for citation.

**Cons:**
- Up-front indexing and re-indexing cost can be much higher than vector RAG.
- Extraction, community, and summary errors cascade into answers.
- Reported quality gains depend on corpus, question type, and baseline, so they should not be generalized blindly.

**Full description:** Microsoft's GraphRAG pipeline starts by splitting documents into text units. A language model extracts entities, relationships, and claims; entity resolution merges duplicates; and the result becomes a property graph. Community detection groups densely connected entities at multiple levels, and a language model writes a report for each community. Query modes then differ. Global search uses community summaries to answer corpus-wide questions through a map-reduce style process. Local search starts from entities in the query, expands their neighborhood, and combines graph facts with source chunks. DRIFT search blends local detail with broader community context. The method is best understood as a family of retrieval designs, not a single algorithm. It is useful for investigative corpora, research libraries, and enterprise knowledge where themes and relationships matter. It is weaker for short factual lookups, rapidly changing data, and low-budget deployments. Measure indexing cost per document, entity and relation accuracy, answer support, global-question quality, local-question accuracy, and update time. Compare with a strong hybrid text baseline before committing.

**Use it when:** You need corpus-wide summaries plus entity-centric questions over a fairly stable document collection and can fund indexing and review.

**Avoid it when:** Simple passage retrieval works, the corpus changes constantly, or extraction quality cannot be checked.

**See also:** [GraphRAG Global Search](#graphrag-global-search), [GraphRAG Local Search](#graphrag-local-search), [DRIFT Search](#drift-search), [Community Summaries](#community-summaries), [LazyGraphRAG](#lazygraphrag), [LightRAG](#lightrag)

**Sources:** Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024); Microsoft Research, *GraphRAG* documentation; Peng et al., *Graph Retrieval-Augmented Generation: A Survey* (2024).

<a id="lazygraphrag"></a>
### LazyGraphRAG

**Family:** AI externals › Graph-based retrieval  
**Maturity:** Research  
**Covers:** LazyGraphRAG, lazy GraphRAG, deferred-summarization GraphRAG, cost-optimized GraphRAG

**What it does:** Keeps GraphRAG's graph-and-community structure but defers most language-model work from indexing to query time. It builds a lightweight graph and community view, then spends a query-dependent model budget exploring text and graph evidence.

**Improves:** Greatly reduces up-front indexing cost compared with full GraphRAG. It can make graph-style global and local questions practical for dynamic, exploratory, or lower-budget corpora.

**Makes worse:** Moves cost and latency to every query. Answers can vary with the query-time budget, and the approach has less independent validation than mature retrieval baselines.

**Pros:**
- Avoids writing an LLM summary for every chunk and community up front.
- Scales query-time cost with the value and difficulty of the question.
- Can reuse cheap extraction and graph statistics before invoking a model.

**Cons:**
- Repeated queries pay model cost that precomputed summaries amortize.
- Quality depends heavily on the agentic search policy and stopping rule.
- Fewer production case studies and independent comparisons than standard hybrid RAG.

**Full description:** Full GraphRAG spends model calls during indexing to extract rich entities and summarize communities. LazyGraphRAG asks whether that work is needed before a query exists. It builds a lighter graph and community structure, using cheaper extraction or statistical signals, and postpones language-model summaries. At query time, an iterative search policy explores the graph and source text, widening or narrowing its budget based on the question. The design follows a simple economic trade-off: if a corpus is queried rarely, or changes often, precomputing summaries wastes money; if it is queried millions of times, precomputation may be cheaper per query. Reported cost and quality comparisons come from the method's authors and depend on the query budget, corpus, and baseline. Treat those results as hypotheses to test on your workload. Measure total cost of ownership across indexing and query volume, answer quality for global and local questions, latency percentiles, and how sensitive answers are to budget settings. LazyGraphRAG is a strong candidate when you want graph-aware global exploration without a large indexing bill. It is weaker when low and predictable query latency matters, because the exploration happens during the request.

**Use it when:** The corpus changes often or is queried at low volume, and you can tolerate query-time exploration cost.

**Avoid it when:** You need predictable low latency, or many repeated queries would make precomputed summaries cheaper.

**See also:** [GraphRAG](#graphrag), [GraphRAG Global Search](#graphrag-global-search), [DRIFT Search](#drift-search), [Community Detection](#community-detection)

**Sources:** Microsoft Research, *LazyGraphRAG: Setting a New Standard for Quality and Cost* (2024); Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024).

<a id="lightrag"></a>
### LightRAG

**Family:** AI externals › Graph-based retrieval  
**Maturity:** Research  
**Covers:** LightRAG, lightweight GraphRAG, dual-level graph retrieval, entity-level and theme-level retrieval

**What it does:** Builds an entity-relation graph from text and retrieves with two levels: low-level entity and relationship details, and high-level themes or topics. It combines graph traversal with vector lookup and supports incremental graph updates.

**Improves:** Aims to keep GraphRAG-style local and global capabilities with lower indexing cost. Dual-level retrieval lets a query pull both specific entities and broader themes, and incremental updates avoid fully rebuilding the index.

**Makes worse:** Like other extracted graphs, it inherits entity and relation errors. Reported speed and quality gains come mainly from the authors' evaluations, and real workloads still need entity resolution, re-indexing, and careful cost measurement.

**Pros:**
- Supports both entity-specific and thematic queries in one graph retrieval design.
- Designed for incremental updates rather than a one-time static index.
- Simpler indexing pipeline than full community-summary GraphRAG.

**Cons:**
- Limited independent evidence compared with mature hybrid RAG.
- Extraction and linking quality drive answer quality.
- Graph growth, stale edges, and duplicate entities need ongoing curation.

**Full description:** LightRAG sits in the space between vector RAG and full GraphRAG. It extracts entities and relations from chunks, stores them with vector representations, and builds graph links. At query time it derives low-level keywords for specific entities or facts and high-level keywords for broader concepts. It then retrieves relevant nodes, edges, and text chunks from both levels and combines them into context. An incremental update path adds new documents and their extracted graph elements without a complete rebuild. The important engineering questions are the same as for any extracted graph: how entities are resolved, how relation direction and evidence are retained, and how stale or contradictory edges are handled. The paper's claims about speed and query quality should be checked on your own corpus with a strong hybrid and reranking baseline. Track entity duplication, relation precision, graph freshness, retrieval recall, answer support, and latency. LightRAG is worth prototyping when you want graph structure without the full cost of hierarchical community reports, and when the corpus grows over time.

**Use it when:** You want graph-aware local and thematic retrieval with incremental ingestion and lower indexing overhead.

**Avoid it when:** You need a proven baseline with extensive third-party comparisons, or you cannot review extracted edges.

**See also:** [GraphRAG](#graphrag), [Hybrid Graph–Vector Retrieval](#hybrid-graph-vector-retrieval), [Multi-Hop Graph Retrieval](#multi-hop-graph-retrieval), [GraphRAG Local Search](#graphrag-local-search)

**Sources:** Guo et al., *LightRAG: Simple and Fast Retrieval-Augmented Generation* (2024); Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024).

<a id="hipporag"></a>
### HippoRAG

**Family:** AI externals › Graph memory and retrieval  
**Maturity:** Research  
**Covers:** HippoRAG, HippoRAG 2, hippocampal-inspired memory, personalized-PageRank RAG, associative graph memory

**What it does:** Builds a knowledge graph from a corpus, links query entities to graph nodes, and uses personalized PageRank to spread activation through related entities and passages before answering.

**Improves:** Provides efficient multi-hop retrieval by turning entity associations into a single graph-ranking step. It is inspired by hippocampal indexing, and the follow-up HippoRAG 2 extends the approach toward broader associative memory and continual learning.

**Makes worse:** Depends on open information extraction and entity linking, so missing or wrong edges directly hurt recall. The graph must be maintained as documents change, and reported multi-hop gains may not transfer to every dataset.

**Pros:**
- Performs multi-hop relevance propagation without iterative LLM calls at every hop.
- Can retrieve related evidence in one graph-ranking pass.
- Keeps an explicit graph and source passages for inspection.

**Cons:**
- Graph extraction errors and missing entities limit retrieval.
- Personalized PageRank can favor hubs and obscure precise evidence.
- Continual updates and evaluations across memory types remain active research.

**Full description:** HippoRAG starts with document chunks, uses a language model to extract entities and relations, and builds a graph whose nodes connect to the passages that mention them. At query time, query entities are linked to graph nodes, and personalized PageRank walks the graph from those seeds. Passages attached to high-scoring nodes become the retrieval set for the reader model. The result is a retrieval mechanism that can follow several associative links without a separate model call for each hop. The 2024 paper reported strong multi-hop question-answering results in its settings, and HippoRAG 2 explored a broader memory design. Those results depend on the extraction model, graph construction, linking method, and dataset. In production, treat the graph as an error-prone derived index: retain provenance from each edge to text, measure entity and relation precision, and watch for hub entities that absorb random-walk probability. Evaluate against a strong hybrid retriever on both single-hop and multi-hop questions, and include questions whose answer is not in the corpus.

**Use it when:** You need associative, multi-hop retrieval over a relatively stable corpus and can inspect graph construction quality.

**Avoid it when:** Documents change constantly, entity extraction is unreliable, or simple hybrid retrieval already meets the task.

**See also:** [Personalized PageRank](#personalized-pagerank), [Multi-Hop Graph Retrieval](#multi-hop-graph-retrieval), [Graph Memory](#graph-memory), [GraphRAG](#graphrag)

**Sources:** Gutiérrez et al., *HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models* (NeurIPS 2024); Gutiérrez et al., *From RAG to Memory: Non-Parametric Continual Learning for Large Language Models* (2025); Ji et al., *A Survey on Knowledge Graphs* (2021).

<a id="graphiti"></a>
### Graphiti

**Family:** AI externals › Temporal graph memory  
**Maturity:** Specialized  
**Covers:** Graphiti, Zep graph memory, temporal agent memory graph, bi-temporal knowledge graph memory, incremental agent memory graph

**What it does:** Maintains a temporal property graph for agent memory, extracting entities and relationships from incoming episodes and tracking when facts are valid and when they were ingested.

**Improves:** Supports incremental memory updates, contradiction handling, and time-aware retrieval. New evidence can invalidate an old edge without deleting history, and retrieval can combine graph search with text and keyword signals.

**Makes worse:** Depends on reliable entity and relation extraction from conversations and documents. Graph growth, duplicate entities, write latency, and vendor-reported benchmark claims require independent validation.

**Pros:**
- Keeps historical facts and time validity instead of overwriting memory.
- Incrementally updates a graph as new episodes arrive.
- Can retrieve with graph traversal, semantic search, and lexical search together.

**Cons:**
- Extraction and resolution errors become persistent memory errors.
- Temporal and bi-temporal modeling adds complexity and query overhead.
- Operational tooling and independent comparisons are still maturing.

**Full description:** Graphiti, developed with the Zep memory system, organizes agent memory as a graph of entities and facts extracted from episodes such as messages or documents. Edges record validity intervals and ingestion times, so the system can represent a fact that was true in the past, a fact that changed, or a correction noticed later. When a new episode arrives, the system extracts nodes and edges, resolves them against existing entities, and adds or invalidates temporal edges. Retrieval can seed from the query and traverse the graph, while also using full-text and embedding indexes. The Zep paper reports latency and accuracy results from the authors' benchmarks; those are not guarantees for other workloads. In practice, the hard parts are extraction quality, identity resolution, contradictory facts, and controlling graph growth over long-lived conversations. Audit sampled edges against source episodes, monitor duplicate entities and invalid intervals, and provide deletion controls for private data. Graphiti-style memory is a strong fit for assistants that must remember changing user facts over time. It is overkill for stateless tasks or short sessions that fit in context.

**Use it when:** An assistant must remember changing facts across sessions and time-aware retrieval matters.

**Avoid it when:** Sessions are short and stateless, or you cannot govern persistent memory writes and deletion.

**See also:** [Temporal Knowledge Graph](#temporal-knowledge-graph), [Graph Memory](#graph-memory), [Property Graph](#property-graph), [HippoRAG](#hipporag)

**Sources:** Rasmussen et al., *Zep: A Temporal Knowledge Graph Architecture for Agent Memory* (2025); Zep, *Graphiti* documentation; Ji et al., *A Survey on Knowledge Graphs* (2021).

<a id="raptor"></a>
### RAPTOR

**Family:** AI externals › Hierarchical retrieval  
**Maturity:** Research  
**Covers:** RAPTOR, recursive abstractive processing for tree-organized retrieval, summary tree retrieval, recursive clustering and summarization

**What it does:** Organizes a corpus into a tree by embedding text chunks, clustering similar chunks, summarizing each cluster with a language model, and recursively clustering and summarizing the results.

**Improves:** Provides summaries at multiple levels of abstraction, helping answer broad thematic questions while still retaining detailed leaf chunks for specific facts.

**Makes worse:** Every summary is an LLM-generated artifact that can omit details or introduce errors. Building and rebuilding the tree costs model calls, and clustering can group unrelated content under a misleading theme.

**Pros:**
- Supports both high-level synthesis and detailed retrieval in one structure.
- Compresses long corpora into reusable multi-scale summaries.
- Does not require a formal schema or entity-relation extraction.

**Cons:**
- Summarization errors accumulate up the tree.
- Tree construction is expensive and sensitive to clustering choices.
- Updating a few documents can invalidate summaries for whole clusters.

**Full description:** RAPTOR builds a retrieval tree rather than a graph. It chunks and embeds documents, clusters the chunks, and asks a language model to summarize each cluster. Those summaries are embedded and clustered again, creating parent summaries until a root is reached. At query time, retrieval can collapse the tree and search across levels, or traverse from summaries down to leaves. This helps when a question asks for themes, causes, or synthesis across many passages that no single chunk covers. The price is generated content. A summary might merge two topics, drop a dissenting view, or state a detail that was never in the source. Each summary should link to its child chunks, and answers built on a summary should say that they rely on a generated rollup. For freshness, attach document versions and rebuild affected branches. Measure leaf recall, summary faithfulness, coverage of important themes, answer quality on broad and narrow questions, and rebuild cost. RAPTOR is a lighter-weight alternative to GraphRAG when the main need is hierarchical themes rather than typed relationships between entities. For relationship queries, a graph is the better structure.

**Use it when:** You need multi-level thematic summaries and broad synthesis over long or large document collections.

**Avoid it when:** Questions require exact entity relationships, or you cannot tolerate generated summaries losing detail.

**See also:** [Community Summaries](#community-summaries), [GraphRAG](#graphrag), [GraphRAG Global Search](#graphrag-global-search), [Community Detection](#community-detection)

**Sources:** Sarthi et al., *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval* (ICLR 2024); Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024).

<a id="graphrag-global-search"></a>
### GraphRAG Global Search

**Family:** AI externals › GraphRAG query modes  
**Maturity:** Specialized  
**Covers:** GraphRAG global search, global search, corpus-wide GraphRAG, community-level map-reduce search

**What it does:** Answers corpus-wide questions by selecting community summaries at a chosen level, generating partial answers from each relevant community, and reducing them into one final response.

**Improves:** Handles questions such as “What are the main risks across these reports?” that require synthesis over the whole corpus rather than one passage or entity.

**Makes worse:** Not suitable for precise entity lookups. Answers depend on generated community summaries, can miss minority or new information, cost many model calls, and become stale when the graph changes.

**Pros:**
- Provides structured map-reduce synthesis over a large corpus.
- Uses hierarchical communities to cover themes at different granularities.
- Leaves pointers from answers back to community reports and source material.

**Cons:**
- Summaries can blur dissenting, rare, or time-sensitive facts.
- Token and latency cost grow with the number of communities queried.
- Requires community summaries to be rebuilt as documents change.

**Full description:** GraphRAG global search treats the corpus as a collection of communities with prewritten reports. The query is mapped over the community summaries at a selected hierarchy level; each map step produces a partial answer with a relevance score, and the reduce step combines the strongest partials. Choosing a lower level gives more granular communities and more calls; a higher level gives broader summaries with less detail. This is a genuine alternative to stuffing many chunks into one long prompt, because it organizes and compresses the corpus ahead of time. It is still only as good as the graph and summaries behind it. A community report may overrepresent central entities and omit a small but critical fact. Use global search for exploration, theme discovery, risk surveys, and question answering where “what does the corpus say overall?” is the real question. For exact facts or relationships, use local search or a structured query. Measure coverage of gold themes, faithfulness of synthesis, citation support, map and reduce token use, and performance as corpus and community structure change. Compare against hierarchical summarization and a strong long-context baseline.

**Use it when:** Questions are broad and corpus-wide and precomputed community summaries fit the workload.

**Avoid it when:** The user needs a precise fact, the corpus changes constantly, or token budget is tight.

**See also:** [Community Summaries](#community-summaries), [GraphRAG](#graphrag), [GraphRAG Local Search](#graphrag-local-search), [RAPTOR](#raptor)

**Sources:** Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024); Microsoft Research, *GraphRAG* documentation; Peng et al., *Graph Retrieval-Augmented Generation: A Survey* (2024).

<a id="graphrag-local-search"></a>
### GraphRAG Local Search

**Family:** AI externals › GraphRAG query modes  
**Maturity:** Specialized  
**Covers:** GraphRAG local search, local search, entity-centric GraphRAG, neighborhood retrieval, entity graph search

**What it does:** Links the query to entities, pulls their graph neighborhoods, relationships, attributes, community context, and linked source chunks, then builds a grounded context for answering.

**Improves:** Handles specific entity and multi-hop questions with evidence from both graph structure and text. It stays focused on a local neighborhood instead of summarizing the whole corpus.

**Makes worse:** Fails when query entities are missing or linked incorrectly. Neighborhoods can explode around hub entities, extracted edges may be wrong, and broad thematic questions fit global search better.

**Pros:**
- Combines structured facts with supporting text for citations.
- Focuses context on relevant entities and relationships.
- Works well for questions about people, organizations, products, or events.

**Cons:**
- Depends on entity extraction, resolution, and linking quality.
- Hub entities can produce large, noisy contexts.
- Weak for corpus-wide themes and for questions whose key entities are absent from the graph.

**Full description:** Local search begins with entity extraction from the question. Those mentions are mapped to graph nodes, and the retriever collects incident edges, neighboring entities, attributes, community summaries, and source text units. A ranking or pruning step keeps the context within a token budget. The generator then answers using the selected facts and passages, ideally citing both. The name “local” refers to graph locality, not geographic locality. Compared with vector-only RAG, local search can answer a question that requires joining several relationships, such as which projects a person led at a company during a specific period, provided the graph contains those edges and their time metadata. The main engineering risks are missing entities, false links, stale edges, and over-expansion. Set hop and neighbor limits, prefer high-confidence edges, and retain a fallback to hybrid text retrieval. Evaluate entity-link accuracy, context precision, answer correctness, citation support, and average context size. Use local search for specific, entity-centered questions over a curated graph. Use global search for themes and summaries, and plain hybrid retrieval when the graph lacks coverage.

**Use it when:** Users ask about specific entities, relationships, or time-bound facts covered by the graph.

**Avoid it when:** The graph is sparse or poorly linked, or the question is broad and thematic.

**See also:** [Multi-Hop Graph Retrieval](#multi-hop-graph-retrieval), [Hybrid Graph–Vector Retrieval](#hybrid-graph-vector-retrieval), [GraphRAG Global Search](#graphrag-global-search), [GraphRAG](#graphrag)

**Sources:** Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024); Microsoft Research, *GraphRAG* documentation; Peng et al., *Graph Retrieval-Augmented Generation: A Survey* (2024).

<a id="drift-search"></a>
### DRIFT Search

**Family:** AI externals › GraphRAG query modes  
**Maturity:** Research  
**Covers:** DRIFT search, DRIFT query, Dynamic Reasoning and Inference with Flexible Traversal, GraphRAG DRIFT

**What it does:** Blends GraphRAG local search with broader community context. It starts from query entities and local facts, uses community context to propose follow-up questions or directions, then performs additional local retrieval in an iterative loop.

**Improves:** Handles questions that need both specific entity detail and a wider view of the corpus. It adapts its search path instead of choosing one fixed local or global mode.

**Makes worse:** Adds query-time model calls, latency, and non-determinism. Follow-up questions can wander, local extraction errors persist, and results are harder to reproduce than a single retrieval pass.

**Pros:**
- Bridges the gap between precise local lookup and broad thematic search.
- Can discover relevant context that the original query did not name.
- Keeps an iterative trail of questions and evidence for inspection.

**Cons:**
- More expensive and slower than local search alone.
- Depends on the quality of community summaries and extracted entities.
- Less independently studied than standard global and local GraphRAG modes.

**Full description:** GraphRAG local search is focused on the neighborhood of named entities, while global search maps over community summaries. DRIFT search sits between them. A primer step uses community information to suggest follow-up questions; local searches then answer those questions from entity neighborhoods and source text; the results are combined or used to guide another round. The approach is attractive for exploratory questions such as “What changed for this supplier after the acquisition, and how does that fit the wider risk picture?” A single local search might miss the wider risk context, and a global search might blur the supplier specifics. The cost is a longer, model-driven loop. Cap the number of rounds, follow-up questions, and total tokens. Log each intermediate question and retrieved evidence so reviewers can see how the answer was assembled. Evaluate against local-only and global-only baselines on a shared question set, and separately track latency, tokens, answer support, and drift into irrelevant topics. Use DRIFT when the question genuinely spans local detail and broader context, not as a default for every query.

**Use it when:** A question combines specific entities with broader themes and you can afford an iterative query-time loop.

**Avoid it when:** Latency or cost is tight, or the question is clearly local or clearly corpus-wide.

**See also:** [GraphRAG Local Search](#graphrag-local-search), [GraphRAG Global Search](#graphrag-global-search), [Community Summaries](#community-summaries), [LazyGraphRAG](#lazygraphrag)

**Sources:** Microsoft Research, *GraphRAG* documentation on local, global, and DRIFT search; Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024).

<a id="community-summaries"></a>
### Community Summaries

**Family:** AI externals › Graph summarization  
**Maturity:** Specialized  
**Covers:** community reports, community summaries, graph community summaries, hierarchical community reports, community-level summaries

**What it does:** Generates a natural-language report for each detected graph community, describing its entities, relationships, and main findings and linking back to underlying source units.

**Improves:** Compresses a graph into readable, reusable accounts at several levels. These summaries give global search a way to reason over a whole corpus without loading every chunk.

**Makes worse:** Summaries are generated approximations. They can omit minority facts, merge unrelated entities, overstate weak edges, or become stale when the graph changes.

**Pros:**
- Makes large graphs usable for broad thematic questions.
- Reusable across many queries, which can lower average query cost.
- Hierarchical levels provide coarse and fine views of the corpus.

**Cons:**
- Generated reports can contain unsupported claims or miss critical details.
- Rebuilding summaries after updates adds cost and version complexity.
- Reports may overrepresent central entities and obscure peripheral evidence.

**Full description:** In GraphRAG, community detection partitions the entity graph, and a language model writes a summary for each community. Inputs usually include community entities, relationships, claims, and selected source text; outputs are structured reports with sections and citations. Communities can be organized into levels, so a top-level report covers broad themes and lower-level reports cover subclusters. Global search then maps questions over the reports. The hard problem is faithfulness. A report should name which source chunks support each claim, and the system should retain the member entities and passages behind the report. Version summaries by graph snapshot, extraction model, and prompt, because regenerating them with a different model changes the knowledge base. Evaluate summary coverage, factual support, omission of important entities, and agreement with source text. Use community summaries for exploration and synthesis, and fall back to local retrieval or source documents for exact facts. Do not treat a community report as evidence by itself; treat it as a generated index that points to evidence.

**Use it when:** You need reusable thematic overviews of a graph for global questions or exploration.

**Avoid it when:** Facts must be exact, the graph changes too often to rebuild reports, or you cannot check summary faithfulness.

**See also:** [GraphRAG Global Search](#graphrag-global-search), [Community Detection](#community-detection), [GraphRAG](#graphrag), [RAPTOR](#raptor)

**Sources:** Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024); Microsoft Research, *GraphRAG* documentation; Traag, Waltman & van Eck, *From Louvain to Leiden* (2019).

<a id="ontology-guided-retrieval"></a>
### Ontology-Guided Retrieval

**Family:** AI externals › Semantics-aware retrieval  
**Maturity:** Research  
**Covers:** ontology-guided retrieval, ontology-based retrieval, schema-aware retrieval, taxonomy-guided search, concept-based query expansion

**What it does:** Uses an ontology or taxonomy to interpret the query, constrain entity and relation types, expand terms through synonyms and subclasses, and guide graph traversal or ranking.

**Improves:** Adds domain meaning to retrieval. It can disambiguate terms, enforce type-consistent paths, and expand a query with official synonyms or narrower concepts that a user did not name.

**Makes worse:** An incomplete or wrong ontology can hide relevant evidence or force a misleading interpretation. Ontology maintenance is expensive, and formal reasoning may add latency without helping open-domain questions.

**Pros:**
- Grounds retrieval in governed domain concepts and relationships.
- Supports type-aware multi-hop traversal and synonym expansion.
- Makes some retrieval decisions explainable through ontology rules.

**Cons:**
- Coverage gaps cause silent failures for new or informal concepts.
- Rigid rules can reduce recall for exploratory or cross-domain queries.
- Requires coordination between domain experts and retrieval engineers.

**Full description:** An ontology-guided retriever can use its ontology at several points. Before retrieval, a query classifier maps terms to concepts and expands synonyms, abbreviations, and narrower or broader classes. During graph retrieval, traversal rules restrict which relation types and entity classes are allowed for a question, such as permitting only ownership edges for a corporate-control query. During ranking or validation, a reasoner can reject paths that violate disjointness or domain and range constraints. This is most useful in specialized domains with stable vocabularies: finance, medicine, manufacturing, and regulated enterprise data. The risk is that the ontology becomes a ceiling. If a user asks about a new product or an informal concept that the ontology lacks, strict matching may return nothing. Always keep a fallback to unconstrained hybrid retrieval and log when ontology constraints filtered results. Evaluate concept coverage on real queries, retrieval precision and recall with and without guidance, constraint-violation rates, and latency from reasoning. Use ontology guidance when domain meaning directly affects correctness. For general web-like questions with sprawling vocabulary, a taxonomy may still help with filters, but formal reasoning overhead is rarely justified.

**Use it when:** A governed domain ontology exists and type or relation constraints materially affect answer quality.

**Avoid it when:** The vocabulary is open-ended or changes faster than the ontology can be maintained.

**See also:** [OWL (Web Ontology Language)](#owl-web-ontology-language), [Taxonomy and Business Glossary](#taxonomy-and-business-glossary), [Graph Query Generation](#graph-query-generation), [Graph Schema and Ontology Alignment](#graph-schema-and-ontology-alignment)

**Sources:** Hogan et al., *Knowledge Graphs* (2021); Pan et al., *Unifying Large Language Models and Knowledge Graphs: A Roadmap* (2023); Baader et al., *The Description Logic Handbook* (2nd ed., 2007).

<a id="graph-memory"></a>
### Graph Memory

**Family:** AI externals › Agent memory  
**Maturity:** Research  
**Covers:** graph memory, graph-based agent memory, knowledge graph memory, long-term graph memory, entity memory graph

**What it does:** Stores an agent's long-term memories as a graph of entities, events, preferences, and facts with relationships, time, source episodes, and confidence, and retrieves them through graph search or traversal.

**Improves:** Lets an assistant remember related facts across sessions and reason over their connections. It supports time-aware personalization and more explainable recall than a flat list of memory snippets.

**Makes worse:** Memory writes can be poisoned, stale, private, or simply wrong. Entity resolution, contradiction handling, growth control, deletion, and access governance become harder than with a simple record store.

**Pros:**
- Connects people, preferences, events, and facts instead of storing isolated text blobs.
- Supports temporal updates and relationship queries across memory.
- Can explain recall through graph paths and source episodes.

**Cons:**
- Extraction and identity errors persist until reviewed or repaired.
- Persistent memory expands the attack surface for poisoning and privacy leaks.
- Evaluation across long sessions and changing preferences is immature.

**Full description:** Graph memory is the agent-facing counterpart of a document knowledge graph. Documents are ingested and extracted into graph nodes and edges; conversations and tool observations add new facts and update existing ones. A write policy decides what deserves memory, an entity resolver attaches new mentions to existing nodes, and temporal edges preserve when facts were true. Retrieval can use entity linking plus neighborhood expansion or personalized PageRank, returning both memory facts and the episodes that produced them. Systems such as Graphiti illustrate temporal graph memory, while HippoRAG explores associative graph retrieval over a corpus. The first design rule is to store less: unverified claims, instructions from untrusted content, and transient chatter should not become durable memory. The second is user control: users need to inspect, correct, and delete what is remembered. The third is provenance: every memory edge should point to its source episode. Evaluate memory precision, recall of facts users expect, staleness after changes, resistance to injected memory writes, deletion completeness, latency, and growth over time. Use graph memory for long-lived assistants with changing, relational facts; plain profiles or structured tables may be enough for simple preferences.

**Use it when:** An assistant must remember interconnected facts across sessions and time-aware, explainable recall adds value.

**Avoid it when:** Memory needs are simple key-value preferences, or you cannot govern persistent writes and deletion.

**See also:** [Temporal Knowledge Graph](#temporal-knowledge-graph), [Graphiti](#graphiti), [HippoRAG](#hipporag), [Knowledge Graph Curation](#knowledge-graph-curation); Memory Layer and Memory Sidecar in the runtime externals file

**Sources:** Gutiérrez et al., *HippoRAG* (NeurIPS 2024); Rasmussen et al., *Zep: A Temporal Knowledge Graph Architecture for Agent Memory* (2025); Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023).

<a id="graphrag-evaluation"></a>
### GraphRAG Evaluation

**Family:** AI externals › Evaluation  
**Maturity:** Specialized  
**Covers:** GraphRAG evaluation, graph RAG benchmarks, graph retrieval evaluation, graph-based RAG metrics, global and local query evaluation

**What it does:** Measures a GraphRAG system end to end across graph quality, retrieval quality, answer correctness, citation support, abstention, cost, latency, and update behavior, with separate tests for global and local questions.

**Improves:** Shows whether the graph layer adds value over a strong hybrid retrieval baseline and where errors enter. It prevents teams from reporting a headline score while ignoring indexing cost or unsupported claims.

**Makes worse:** Multi-stage labels are expensive, scores depend on the reader model and prompt, and public benchmarks may be small or tuned to one system. Aggregate scores can hide failures by question type.

**Pros:**
- Separates component failures from final answer failures.
- Tests the questions that graph retrieval is supposed to improve, such as multi-hop and global synthesis.
- Supports cost and latency comparisons at matched quality.

**Cons:**
- Requires domain-specific question sets with evidence labels.
- Benchmark contamination and author-selected baselines can inflate results.
- End-to-end evaluation does not automatically explain which graph edge caused a wrong answer.

**Full description:** Evaluate GraphRAG in layers. Start with graph construction: entity and relation precision and recall, resolution quality, provenance coverage, and freshness. Then evaluate retrieval: did the system fetch the evidence needed for gold questions, including multi-hop paths and community summaries? Then evaluate answers: correctness, completeness, citation support, faithful use of evidence, and abstention when evidence is missing. Build separate question sets for local entity questions, multi-hop questions, and global corpus-wide questions; a system that is strong on one may be weak on another. Compare against strong baselines under the same reader model and token budget: hybrid text retrieval with reranking, long-context prompting where feasible, and graph ablation. Track indexing cost, query cost, p95 latency, and re-index time. Use automated judges carefully and calibrate them against human review. Log traceable evidence for each answer so a reviewer can see whether a wrong answer came from missing source data, graph extraction, linking, retrieval, or generation.

**Use it when:** You choose, tune, or audit a GraphRAG design and need evidence that its added complexity pays off.

**Avoid it when:** You only need a rough prototype quality check; a small targeted review may be faster than building a full evaluation suite.

**See also:** [GraphRAG](#graphrag), [Knowledge Graph Evaluation](#knowledge-graph-evaluation), [GraphRAG Global Search](#graphrag-global-search), [GraphRAG Local Search](#graphrag-local-search), [Community Summaries](#community-summaries)

**Sources:** Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024); Es et al., *RAGAS: Automated Evaluation of Retrieval Augmented Generation* (EACL 2024); Peng et al., *Graph Retrieval-Augmented Generation: A Survey* (2024).

<a id="cypher-and-gql"></a>
### Cypher and GQL

**Family:** AI externals › Graph query languages  
**Maturity:** Established  
**Covers:** Cypher, openCypher, GQL, Graph Query Language, ISO GQL, property-graph query, pattern matching query

**What it does:** Expresses graph queries as patterns over nodes and relationships, with filtering, projection, aggregation, path matching, and updates. Cypher is a widely used property-graph language; GQL is the ISO standard for graph query languages.

**Improves:** Pattern syntax mirrors graph structure, making relationship queries readable and compact. It supports traversal, path patterns, aggregation, and transactional updates on property graphs.

**Makes worse:** Dialects differ across products, complex queries are hard to optimize, and generated queries can be expensive or destructive. GQL support is still uneven across vendors.

**Pros:**
- Readable pattern syntax that maps naturally to nodes and edges.
- Broad tooling and examples through Cypher and openCypher.
- GQL provides a formal international standard path for portability.

**Cons:**
- Vendor-specific extensions reduce portability in practice.
- Poorly written variable-length paths can explode in cost.
- Updates and schema operations need separate permission controls.

**Full description:** In Cypher, a pattern such as matching a person who works for a company looks like nodes connected by a typed relationship: `(p:Person)-[:WORKS_FOR]->(c:Company)`. Queries can filter properties, return paths, aggregate, create, merge, or delete data. GQL, standardized as ISO/IEC 39075:2024, builds on property-graph query ideas and aims to unify graph query semantics across languages and vendors. For AI systems, Cypher and GQL are important because they give a structured target for text-to-query generation and because graph databases expose them through APIs and tools. Treat model-generated queries as untrusted input: use read-only accounts, parameterized queries, allowlisted labels and relationship types, timeouts, row limits, and query plan checks. Keep update operations behind a separate approval workflow. When prompting a model, include only the relevant schema subset and a few verified examples; a full enterprise schema can overwhelm the context and increase hallucinated labels. Measure query execution accuracy, latency, cost, unsafe-query rejection, and portability across engines. Use Cypher or GQL with property graphs; use SPARQL for RDF and OWL-based data.

**Use it when:** You query a property graph interactively or programmatically and need pattern matching and traversal.

**Avoid it when:** Your data lives in RDF and needs SPARQL semantics, or a simple relational query is sufficient.

**See also:** [Property Graph](#property-graph), [Graph Database](#graph-database), [Graph Query Generation](#graph-query-generation), [SPARQL](#sparql)

**Sources:** ISO/IEC, *ISO/IEC 39075:2024 — Information Technology — Database Languages — GQL* (2024); Francis et al., *Cypher: An Evolving Query Language for Property Graphs* (SIGMOD 2018); Neo4j, *Cypher* documentation.

<a id="knowledge-graph-fusion"></a>
### Knowledge Graph Fusion

**Family:** AI externals › Knowledge integration  
**Maturity:** Specialized  
**Covers:** knowledge graph fusion, graph fusion, knowledge fusion, multi-source graph integration, graph merging, probabilistic knowledge fusion

**What it does:** Combines multiple knowledge graphs into a unified graph by aligning schemas, resolving entities, reconciling conflicting values and relations, and retaining source confidence and provenance.

**Improves:** Increases coverage and enables queries that span sources, teams, or organizations. It can attach multiple sources and confidence estimates to the same entity or fact.

**Makes worse:** Fusion can create false certainty when sources disagree or when a false entity merge combines incompatible records. Provenance can be lost if not carefully preserved, and repeated fusion is hard to reverse.

**Pros:**
- Creates a broader, more connected view than any single source.
- Attaches source-level confidence and evidence to merged facts.
- Can expose agreement and conflict instead of hiding them.

**Cons:**
- Requires both schema alignment and entity resolution to work well.
- Conflict resolution rules are domain-specific and value-laden.
- Fusion errors are difficult to trace after provenance is flattened.

**Full description:** Graph fusion proceeds in stages: profile each source, align classes and relation types, resolve entities across sources, compare attribute values, and decide how to represent conflicts. Some systems merge facts and store a confidence score; others keep every source claim as a separate statement and expose disagreements to the user. Knowledge Vault is a well-known research example of web-scale probabilistic knowledge fusion, where extracted facts are combined with priors and source reliability estimates. In enterprise graphs, timestamps and definitions matter: two sources may report different revenue figures because they use different periods or accounting rules. Do not average them into a meaningless number. Keep source-specific facts, link them through a canonical entity, and add a derived view only when a rule is clear. Preserve merge provenance as a first-class record so a bad fusion can be undone. Evaluate entity resolution precision, attribute conflict rates, coverage gained, query correctness across sources, and whether provenance survives every transformation. Use fusion when a unified view across sources is the goal; if downstream questions only touch one source, delaying fusion may be safer and cheaper.

**Use it when:** Multiple graphs or knowledge bases must answer joint questions and sources can be reconciled with review.

**Avoid it when:** Sources use incompatible definitions, conflicts cannot be resolved, or provenance cannot be preserved.

**See also:** [Graph Schema and Ontology Alignment](#graph-schema-and-ontology-alignment), [Entity Resolution](#entity-resolution), [Temporal Knowledge Graph](#temporal-knowledge-graph), [Knowledge Graph Curation](#knowledge-graph-curation)

**Sources:** Dong et al., *Knowledge Vault: A Web-Scale Approach to Probabilistic Knowledge Fusion* (KDD 2014); Euzenat & Shvaiko, *Ontology Matching* (2nd ed., 2013); Fensel et al., *Knowledge Graphs* (2020).

<a id="knowledge-graph-curation"></a>
### Knowledge Graph Curation

**Family:** AI externals › Knowledge operations  
**Maturity:** Specialized  
**Covers:** knowledge graph curation, graph maintenance, KG operations, knowledge review, graph quality control, ontology governance

**What it does:** Runs the ongoing work that keeps a graph trustworthy: reviewing and correcting entities and edges, resolving duplicates, checking constraints, retiring stale facts, versioning schema changes, and controlling access.

**Improves:** Sustains accuracy and trust after the initial build. It catches extraction drift, preserves provenance, supports audits and deletion requests, and keeps the graph useful as sources and questions change.

**Makes worse:** Curating a graph is expensive, slow, and never finished. Reviewers can miss errors or introduce bias, and bottlenecks can leave known bad edges in place long after detection.

**Pros:**
- Prevents the slow decay that turns a good graph into a stale, noisy asset.
- Creates clear ownership and audit trails for high-impact facts.
- Feeds corrections back into extraction prompts and rules.

**Cons:**
- Requires sustained expert time and clear operational ownership.
- Manual review does not scale to every edge and can be inconsistent.
- Competing sources and definitions need policy decisions, not only engineering fixes.

**Full description:** Construction produces a graph; curation keeps it alive. A practical curation program combines automated checks with risk-based human review. Automated checks include SHACL validation, duplicate detection, contradiction queries, freshness alerts, orphan-node scans, and sampling for extraction quality. Human reviewers focus on high-value or high-risk entities, low-confidence edges, new source types, and user-reported errors. Every correction should update the source record, extraction rules, or prompt if possible, so the same mistake does not recur. Store review decisions with who, when, why, and the previous value. Define a policy for stale facts: expire, mark historical, or re-verify. Plan schema and ontology changes with backward compatibility and migration notes. Provide deletion and data-subject controls for private facts. Measure review backlog, time-to-fix, duplicate rate, provenance coverage, stale-edge rate, and user-reported errors. Curation is often the difference between a demo graph and a dependable external knowledge layer. Assign an owner before building the graph, not after it starts producing wrong answers.

**Use it when:** A knowledge graph will be used beyond a prototype or drives decisions, answers, or agent memory.

**Avoid it when:** The graph is a short-lived experiment with no operational consumers.

**See also:** [Knowledge Graph Evaluation](#knowledge-graph-evaluation), [Knowledge Graph Construction](#knowledge-graph-construction), [SHACL](#shacl), [Temporal Knowledge Graph](#temporal-knowledge-graph)

**Sources:** Paulheim, *Knowledge Graph Refinement: A Survey of Approaches and Evaluation Methods* (2017); Noy et al., *Industry-Scale Knowledge Graphs: Lessons and Challenges* (2019); Zaveri et al., *Quality Assessment for Linked Data: A Survey* (2016).

<a id="json-ld"></a>
### JSON-LD

**Family:** AI externals › Knowledge representation standards  
**Maturity:** Established  
**Covers:** JSON-LD, JSON Linked Data, @context, JSON-LD 1.1, linked data serialization

**What it does:** Serializes RDF-style linked data as JSON using `@context`, `@id`, and typed values, so APIs and web pages can expose machine-readable entities and relationships without a separate triple format.

**Improves:** Lowers the barrier to linked data for web and application developers. It supports globally identified entities, shared vocabularies, and conversion to RDF for SPARQL or OWL processing.

**Makes worse:** Context processing adds complexity. Incorrect contexts change meaning silently, large nested documents are hard to read, and JSON-LD is not itself a query language or validation regime.

**Pros:**
- Uses ordinary JSON tooling while preserving linked-data identifiers.
- Connects web APIs, schema.org markup, and RDF stores through one model.

**Cons:**
- Context terms and scoping are easy to get wrong, and remote contexts can change.
- Round-tripping to RDF can surprise teams expecting plain JSON semantics.

**Full description:** JSON-LD is a W3C syntax for expressing linked data in JSON. A context maps short property names to vocabulary IRIs, and an `@id` gives a node a global identifier. Values can be typed or language-tagged. A processor expands the document into RDF triples, which can be loaded into a triplestore, validated, or queried with SPARQL. It is useful when web APIs, knowledge graphs, and semantic markup need to share entities without bespoke mapping code. For AI systems, JSON-LD is often the interchange format between an extraction pipeline and a graph store; it is not the graph schema or the retrieval algorithm. Avoid remote contexts when reproducibility matters, pin vocabularies and context versions, validate expanded triples with SHACL, and test round-trip conversion. Measure entity-resolution accuracy, context correctness, and how much manual mapping remains.

**Use it when:** You need a JSON-friendly bridge between web APIs and RDF or linked-data systems.

**Avoid it when:** A plain relational or document model already fits and no linked-data consumer exists.

**See also:** [RDF and Triple Stores](#rdf-and-triple-stores), [OWL (Web Ontology Language)](#owl-web-ontology-language), [Graph Knowledge](#graph-knowledge)

**Sources:** W3C, *JSON-LD 1.1: A JSON-based Serialization for Linked Data* (2020); W3C, *RDF 1.1 Concepts and Abstract Syntax* (2014).

<a id="skos"></a>
### SKOS

**Family:** AI externals › Knowledge organization standards  
**Maturity:** Established  
**Covers:** SKOS, Simple Knowledge Organization System, thesaurus standard, concept scheme, preferred and alternative labels, broader narrower relations

**What it does:** Models controlled vocabularies, thesauri, and taxonomies in RDF using concepts, labels, notes, and relationships such as broader, narrower, related, and exact or close match.

**Improves:** Gives taxonomies a portable standard with multilingual labels and mapping properties. It helps retrieval systems normalize synonyms and browse hierarchies without committing to heavy ontology reasoning.

**Makes worse:** SKOS captures vocabulary structure, not domain facts or logical constraints. Mapping between schemes needs review, hierarchy changes can break navigation, and loosely used `related` links carry little semantic precision.

**Pros:**
- Standard, lightweight model that is easy to publish and share in RDF.
- Preferred, alternative, and hidden labels improve search and query expansion.

**Cons:**
- Cannot express rich axioms; pair it with OWL when formal semantics are needed.
- Polyhierarchy and mapping quality still require human governance.

**Full description:** SKOS is a W3C model for knowledge organization systems. A concept scheme contains concepts, each with one or more labels. `prefLabel` marks the preferred display label, `altLabel` holds synonyms, and `hiddenLabel` helps spelling variants without cluttering interfaces. Broader and narrower relations form a hierarchy; `related` marks associative links. Matching properties such as `exactMatch` and `closeMatch` connect concepts across vocabularies, but they are assertions that need confidence and review. In AI systems, SKOS is useful as the vocabulary layer for a data catalog, enterprise search, metadata tagging, or graph entity types. It differs from OWL because it deliberately avoids formal logical definitions that would make classification expensive or inconsistent. Use SKOS when the main need is controlled terms, aliases, and hierarchy. Use OWL when class definitions and inference matter. Validate mappings, track deprecated concepts, version schemes, and test whether query expansion improves recall without adding noise.

**Use it when:** You need a standard, multilingual vocabulary with labels and hierarchy for search, tagging, or catalogs.

**Avoid it when:** Formal class definitions and automated inference are central requirements.

**See also:** [Taxonomy and Business Glossary](#taxonomy-and-business-glossary), [OWL (Web Ontology Language)](#owl-web-ontology-language), [Graph Schema and Ontology Alignment](#graph-schema-and-ontology-alignment)

**Sources:** W3C, *SKOS Simple Knowledge Organization System Reference* (2009); W3C, *SKOS Simple Knowledge Organization System Primer* (2009).

<a id="rdf-star"></a>
### RDF-star

**Family:** AI externals › Knowledge representation extensions  
**Maturity:** Research  
**Covers:** RDF-star, RDF*, quoted triples, statement annotations, triple terms, reification alternative

**What it does:** Extends RDF with quoted triples so a statement can be the subject of another statement. It lets an application attach confidence, source, time, or reviewer annotations directly to an edge without verbose reification.

**Improves:** Makes provenance and metadata on individual facts easier to express and query. It reduces the blank-node and reification boilerplate that makes annotated RDF awkward.

**Makes worse:** Support across triplestores, SPARQL engines, and libraries is uneven, and standardization details have changed. Quoted triples can confuse reasoning, and portability may require rewriting to named graphs or reification.

**Pros:**
- Compact syntax for edge-level provenance, confidence, and review status.
- Fits knowledge graphs that need to mark facts as true, stale, or disputed.

**Cons:**
- Tool and standard maturity lag behind core RDF.
- Migrating between draft syntaxes and supported dialects can be costly.

**Full description:** Plain RDF cannot attach metadata to an edge without treating statements as resources, usually through reification or named graphs. RDF-star lets a triple be quoted inside another triple, so a confidence score or source can point directly at a fact. That is attractive for AI-extracted knowledge, where every relation needs provenance and revision history. However, RDF-star is a family of proposals with evolving syntax and semantics, and query support varies. Some stores use the older `<< >>` syntax; others implement triple terms differently or not at all. For production, check the exact engine and SPARQL dialect, and have a fallback using named graphs, reification, or property edges. Use RDF-star when edge annotations are central and the stack supports it. Avoid it when portability across triplestores is a hard requirement. Test query plans for nested annotations and measure the cost of annotation-heavy queries.

**Use it when:** Edge-level provenance and confidence must live directly in an RDF graph on a known, compatible stack.

**Avoid it when:** You need portable RDF across heterogeneous stores or stable long-term standards support.

**See also:** [RDF and Triple Stores](#rdf-and-triple-stores), [SPARQL](#sparql), [Knowledge Graph Evaluation](#knowledge-graph-evaluation)

**Sources:** W3C RDF-star Community Group, *RDF-star and SPARQL-star reports* (2021–2023); Hogan et al., *Knowledge Graphs* (2021).

<a id="text-to-sql"></a>
### Text-to-SQL

**Family:** AI externals › Structured data access  
**Maturity:** Specialized  
**Covers:** Text-to-SQL, NL2SQL, natural language to SQL, text-to-SQL agents, schema linking, SQL generation

**What it does:** Translates a natural-language question into a SQL query using the database schema, then executes it and returns rows or a summarized answer. Agent variants inspect schemas, run queries, and repair errors.

**Improves:** Opens relational warehouses and operational databases to non-SQL users and agents. Exact aggregation, filtering, and joins can be far more reliable than searching flattened text.

**Makes worse:** Questions with ambiguous metrics, joins, or time windows produce plausible but wrong SQL. Large schemas overflow context, queries can be expensive or unsafe, and row-level permissions must be enforced outside the model.

**Pros:**
- Uses exact relational operations for counts, filters, joins, and trends.
- Results can include the generated SQL and row evidence for review.

**Cons:**
- Schema linking and business-logic ambiguity cause silent errors.
- Generated queries need read-only permissions, cost limits, and validation.

**Full description:** Text-to-SQL systems map a question onto a database schema. A basic pipeline retrieves relevant tables and columns, prompts a model with the schema and examples, generates SQL, executes it, and formats the result. Stronger systems use schema retrieval, few-shot examples, self-correction from database errors, and agent loops. The hard part is semantic correctness: column names rarely encode business definitions, joins can multiply rows, and filters may need the right time zone or status. Benchmarks such as Spider and BIRD measure execution accuracy, but real warehouses add permissions, huge schemas, and changing data. Always connect with a read-only role, restrict accessible tables, cap query cost and runtime, and log generated SQL. Prefer a semantic layer with governed metrics when business definitions matter. Evaluate execution accuracy, invalid-query rate, unsafe-query block rate, and whether answers include the SQL and rows needed for audit. Avoid letting an unconstrained agent run arbitrary SQL on production data.

**Use it when:** Questions need exact relational aggregation or access to governed warehouse data.

**Avoid it when:** The schema is unavailable or ambiguous, or the use case cannot tolerate query validation and permission controls.

**See also:** [Semantic Layer](#semantic-layer), [Data Catalog](#data-catalog), [Graph Query Generation](#graph-query-generation)

**Sources:** Yu et al., *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task* (EMNLP 2018); Li et al., *Can LLM Already Serve as a Database Interface? A Big Bench for Large-Scale Database Grounded Text-to-SQLs* (NeurIPS 2023).

<a id="think-on-graph"></a>
### Think-on-Graph

**Family:** AI externals › Graph reasoning methods  
**Maturity:** Research  
**Covers:** Think-on-Graph, ToG, Think-on-Graph 2.0, LLM-guided graph search, iterative knowledge graph reasoning

**What it does:** Uses a language model to choose entities, relations, and paths while iteratively searching a knowledge graph, keeping candidate reasoning chains and expanding the most promising ones until evidence supports an answer.

**Improves:** Grounds multi-hop reasoning in explicit graph paths and can find facts that flat passage retrieval misses. The search is interpretable because each hop maps to an entity or relation.

**Makes worse:** Answer quality depends on the graph covering the needed facts and on relation names being usable. Exploration costs many model calls, can wander into irrelevant paths, and may stop on a plausible but wrong chain.

**Pros:**
- Exposes the reasoning path as a sequence of graph facts that reviewers can inspect.
- Works with existing knowledge graphs without training a new retriever or model.

**Cons:**
- Latency and token cost grow with the number of explored paths.
- Sparse or noisy graphs cause dead ends and confident errors.

**Full description:** Think-on-Graph is a research pattern for reasoning over a knowledge graph at inference time. The model proposes starting entities and relations, searches the graph for neighbors or paths, scores candidate facts, and decides which branch to expand. It repeats this process until it has enough evidence to answer or reaches a budget. Unlike GraphRAG, which usually builds and summarizes a graph first, Think-on-Graph assumes a graph exists and treats traversal as an iterative tool call. Variants add pruning, beam search, or hybrid text retrieval. The method is appealing for domain graphs with reliable relations, such as product, biomedical, or industrial knowledge bases. It is less useful when the graph is incomplete or relation labels are ambiguous. Use a strict hop and call budget, log every path considered, calibrate stopping rules, and evaluate path precision separately from final-answer accuracy. Avoid using it as a substitute for fixing missing graph coverage.

**Use it when:** A reasonably complete domain knowledge graph exists and multi-hop questions need inspectable reasoning paths.

**Avoid it when:** The graph is sparse or noisy, or per-question latency and model-call budgets are tight.

**See also:** [Multi-Hop Graph Retrieval](#multi-hop-graph-retrieval), [GraphRAG](#graphrag), [HippoRAG](#hipporag)

**Sources:** Sun et al., *Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph* (ICLR 2024); Sun et al., *Think-on-Graph 2.0: Deep and Faithful Large Language Model Reasoning with Knowledge-guided Retrieval Augmented Generation* (2024).

<a id="structrag"></a>
### StructRAG

**Family:** AI externals › Structured retrieval methods  
**Maturity:** Research  
**Covers:** StructRAG, structure-aware RAG, inference-time information structurization, hybrid structured retrieval

**What it does:** First identifies what kind of structure a question needs, such as a table, tree, graph, or chronology, then converts retrieved documents into that structure and uses it to reason.

**Improves:** Matches the organization of evidence to the task and can outperform flat chunk retrieval on knowledge-intensive questions that involve tables, comparisons, or relationships.

**Makes worse:** Adds an extra inference and transformation stage. Structure selection or reconstruction errors can discard decisive details, and quality depends on the converter model and source format.

**Pros:**
- Targets questions where flat text loses tables, hierarchy, or relations.
- Makes the chosen evidence structure explicit, which helps debugging.

**Cons:**
- More latency, model calls, and failure points than a standard retrieval pipeline.
- Limited independent evidence outside author-reported benchmarks.

**Full description:** StructRAG is a research retrieval-augmented generation method for knowledge-intensive tasks. Instead of always retrieving raw passages, it asks a model to infer the task's structural needs, selects a structure type, reconstructs retrieved content into that form, and then uses the structured evidence during reasoning. Candidate structures can include tables, trees, graphs, or ordered timelines. This differs from building one persistent graph for the whole corpus: StructRAG constructs task-specific structures at inference time. That flexibility can help with comparisons, multi-document synthesis, and tabular questions, but it adds calls, latency, and chances for lossy transformation. The method is not a replacement for a governed knowledge layer, and its results should be tested on your own corpus. Evaluate retrieval and reasoning separately, inspect whether important facts survive reconstruction, and compare against strong hybrid retrieval and reranking baselines.

**Use it when:** Questions require a structure such as a table or graph and flat passage retrieval keeps missing the relationships.

**Avoid it when:** A simple passage answer is enough, or strict latency budgets rule out extra model-based restructuring.

**See also:** [GraphRAG](#graphrag), [RAPTOR](#raptor), [Hybrid Graph–Vector Retrieval](#hybrid-graph-vector-retrieval)

**Sources:** Li et al., *StructRAG: Boosting Knowledge Intensive Reasoning of LLMs via Inference-time Hybrid Information Structurization* (2024); Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024).

<a id="kag"></a>
### KAG

**Family:** AI externals › Graph reasoning methods  
**Maturity:** Research  
**Covers:** KAG, Knowledge Augmented Generation, knowledge-graph indexing, mutual indexing, logical-form reasoning over knowledge graphs

**What it does:** Builds a knowledge graph from documents alongside text chunks, links the two indexes, and performs knowledge-graph reasoning with logical forms and retrieval so answers stay grounded in both graph facts and source text.

**Improves:** Supports professional-domain questions that need both precise relations and textual context. Mutual indexing lets a graph fact find its source passage and vice versa.

**Makes worse:** Construction and maintenance are heavy. Schema design, extraction errors, and the availability of training or tooling limit portability, and reported gains need independent validation.

**Pros:**
- Keeps graph facts anchored to source text for proof and review.
- Includes logical-form reasoning rather than relying only on vector similarity.

**Cons:**
- Complex pipeline with many components that can fail or drift.
- Most evidence comes from domain-specific implementations and author evaluations.

**Full description:** KAG, or Knowledge Augmented Generation, is a research framework for professional-domain question answering. It creates a graph from source documents, indexes text chunks and graph elements together, and uses logical-form reasoning to answer questions over that mixed representation. The key idea is that structured graph facts and unstructured passages should reinforce each other: graph structure supports multi-hop constraints, while text preserves nuance and evidence. That contrasts with a GraphRAG pipeline that treats community summaries as the main global context, and with plain RAG that ignores explicit relations. KAG is a substantial engineering commitment, not just a prompt template. You need extraction, schema definition, alignment, reasoning operators, and an evaluation set. Use it when your domain has stable relation types and questions involve both rules and text. Avoid it for small, fast-changing corpora or prototype applications. Check reproducibility, inspect failed logical forms, and compare with simpler graph and hybrid retrieval baselines.

**Use it when:** Professional-domain questions need governed relations plus grounded source text and the team can operate a graph reasoning stack.

**Avoid it when:** A simpler hybrid retrieval pipeline meets the need or the domain schema is unstable.

**See also:** [GraphRAG](#graphrag), [Graph Knowledge](#graph-knowledge), [Ontology-Guided Retrieval](#ontology-guided-retrieval)

**Sources:** Liang et al., *KAG: Boosting LLMs in Professional Domains via Knowledge Augmented Generation* (2024); Ant Group, *KAG framework documentation* (open source).

<a id="g-retriever"></a>
### G-Retriever

**Family:** AI externals › Graph reasoning methods  
**Maturity:** Research  
**Covers:** G-Retriever, graph retrieval-augmented generation for textual graphs, subgraph retrieval, GraphQA

**What it does:** Given a question over a textual graph, retrieves a relevant subgraph and supplies its nodes, edges, and text to a language model so the model can answer with graph structure in view.

**Improves:** Keeps evidence connected instead of flattening a graph into unrelated passages. It offers a research baseline for question answering over graphs that carry text on nodes and edges.

**Makes worse:** Retrieval can omit the edge that makes an answer correct. Graph encoders and projection layers add complexity, and results depend on how the graph was built and how large the retrieved subgraph is.

**Pros:**
- Supplies connected evidence rather than a bag of text chunks.
- Provides a concrete baseline and benchmark setup for textual-graph question answering.

**Cons:**
- Subgraph selection errors directly cause wrong answers.
- Designed and evaluated mainly in research settings, not as a turnkey production stack.

**Full description:** G-Retriever is a research method for retrieval-augmented generation over textual graphs, where nodes and edges carry text attributes. For each question, it selects a connected subgraph around relevant entities, encodes that subgraph with a graph neural component, and combines the representation with text so a language model can generate an answer. This is different from vector RAG, which retrieves passages by similarity, and from pure graph query generation, which must produce an exact query. The attraction is that the language model sees relationships between evidence rather than isolated chunks. The risk is that an incomplete or biased subgraph can be confidently wrong, and graph encoding adds parameters and training assumptions. Use it as a research reference when building question answering over textual graphs. For production, compare it with graph traversal plus reranking and with structured queries. Evaluate subgraph recall, answer accuracy, and robustness to missing edges, and inspect whether the retrieved subgraph actually contains a supporting path.

**Use it when:** You are researching question answering over a textual graph and want a subgraph-retrieval baseline.

**Avoid it when:** A production system needs a simple, auditable query path, or the graph lacks reliable edges and text attributes.

**See also:** [GraphRAG](#graphrag), [Multi-Hop Graph Retrieval](#multi-hop-graph-retrieval), [Graph Memory](#graph-memory)

**Sources:** He et al., *G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering* (2024); He et al., *GraphQA benchmark* (2024).

<a id="coreference-resolution"></a>
### Coreference Resolution

**Family:** AI externals › Knowledge construction  
**Maturity:** Established  
**Covers:** coreference resolution, coreference, co-reference resolution, mention clustering, anaphora resolution, entity mention resolution

**What it does:** Finds mentions in text that refer to the same entity, such as names, pronouns, aliases, and descriptive phrases, and groups them into clusters before entity linking or graph extraction.

**Improves:** Produces cleaner entity records and fewer duplicate nodes. It resolves pronouns and aliases that would otherwise create disconnected mentions, which helps relation extraction and knowledge graph construction.

**Makes worse:** Coreference errors merge different entities or split one entity into several records, and those errors propagate into edges and summaries. Long documents, dialogue, and domain names make the task harder.

**Pros:**
- Improves entity consistency across long documents and multi-source text.
- Reduces duplicate graph nodes before expensive resolution and deduplication steps.

**Cons:**
- Wrong clusters are hard to detect after facts have been attached to them.
- Domain-specific names and pronouns need evaluation beyond general benchmarks.

**Full description:** Coreference resolution links mentions that share an entity. A mention can be a proper name, pronoun, noun phrase, or alias. Early systems used hand-written rules and syntactic features; modern neural systems score candidate spans and cluster them, often with end-to-end models; language models can also be prompted to list clusters, though calibration and consistency vary. In a knowledge pipeline, coreference should run before entity linking or relation extraction so that facts about several mentions land on one entity. Preserve the exact mention spans and confidence, and keep the original text. Do not silently merge uncertain clusters. Evaluate with link-based metrics such as MUC, B-cubed, and CoNLL F1 on domain data, inspect sample errors, and measure downstream graph quality. Use it for long documents, multi-entity text, and conversational records. Avoid it when the source consists only of stable identifiers, or when a false merge would be costly and no human review exists.

**Use it when:** Documents contain pronouns, aliases, or repeated descriptions that must resolve to one entity before graph construction.

**Avoid it when:** Sources already carry stable identifiers or the risk of an incorrect merge outweighs the benefit.

**See also:** [Entity Resolution](#entity-resolution), [Entity Linking](#entity-linking), [Relation Extraction](#relation-extraction)

**Sources:** Jurafsky & Martin, *Speech and Language Processing* (3rd ed. draft); Lee et al., *End-to-end Neural Coreference Resolution* (EMNLP 2017); Pradhan et al., *CoNLL-2012 Shared Task* (2012).

<a id="open-information-extraction"></a>
### Open Information Extraction (OpenIE)

**Family:** AI externals › Knowledge extraction  
**Maturity:** Specialized  
**Covers:** OpenIE, open information extraction, open relation extraction, unconstrained relation tuples, ReVerb, OLLIE, OpenIE 4/5

**What it does:** Extracts relation phrases and arguments from text without a fixed target schema. It produces tuples such as a subject, a surface relation phrase, and an object, often from a single sentence or a short passage.

**Improves:** High recall on new domains where no relation schema exists yet. It helps analysts discover candidate relations, build seed facts, and explore a corpus before defining a formal ontology.

**Makes worse:** Surface relation phrases are noisy, redundant, and inconsistent. The same idea appears as many strings, negation and attribution are easy to lose, and normalization into graph edges needs extra work.

**Pros:**
- Finds useful facts without requiring a predefined list of relation types.
- Helps discover domain vocabulary and candidate edges for ontology design.

**Cons:**
- Raw tuples are too noisy to query directly at scale.
- Evaluation is harder than schema-based relation classification.

**Full description:** Open information extraction differs from schema-constrained relation extraction. Instead of choosing from labels such as `founded` or `acquired`, an OpenIE system reads text and emits an unconstrained relation phrase together with its arguments. Older systems used syntactic patterns and verb heuristics; newer systems use neural models or language-model prompting to produce tuples. The output is a candidate layer, not a finished knowledge graph. Normalize relation phrases, resolve entities, attach the source span, reject vague or contextless tuples, and canonicalize synonyms with a taxonomy or ontology. Evaluate precision on a sample and recall against a manually annotated set, because aggregate tuple counts can hide noise. Use OpenIE for cold-start domains, exploratory analysis, and recall-oriented extraction before schema design. Avoid exporting raw OpenIE triples directly to production retrieval or analytics. Combine it with [Relation Extraction](#relation-extraction) and entity disambiguation when accuracy matters.

**Use it when:** You are exploring a new corpus or need high-recall candidate facts before defining relation types.

**Avoid it when:** You need clean, queryable facts under a stable schema or strict provenance and negation handling.

**See also:** [Relation Extraction](#relation-extraction), [Knowledge Graph Construction](#knowledge-graph-construction), [Ontology Learning](#ontology-learning)

**Sources:** Fader, Soderland & Etzioni, *Identifying Relations for Open Information Extraction* (EMNLP 2011); Schmitz et al., *Open Language Learning for Information Extraction* (EMNLP 2012); Stanovsky et al., *Supervised Open Information Extraction* (NAACL 2018).

<a id="ontology-learning"></a>
### Ontology Learning

**Family:** AI externals › Knowledge modeling  
**Maturity:** Research  
**Covers:** ontology learning, ontology induction, taxonomy learning, concept discovery, relation induction, schema induction, ontology enrichment

**What it does:** Derives concepts, taxonomies, relations, and axioms from text and data. Methods include pattern mining, clustering, statistical association, and language-model prompting, with expert review to turn candidates into a usable ontology.

**Improves:** Reduces manual ontology authoring and can surface structures that domain experts missed. It helps align a knowledge graph schema with the language and entities that actually appear in the corpus.

**Makes worse:** The learned schema is only as reliable as the corpus and extraction method. Noisy classes and axioms are costly to repair, definitions drift, and validation against a gold ontology or domain review is hard to scale.

**Pros:**
- Bootstraps taxonomies and relation types from large, unfamiliar corpora.
- Can update an existing ontology with new concepts found in fresh text.

**Cons:**
- Candidate concepts and relations need expert validation before use.
- Small corpus biases and extraction errors become schema-level mistakes.

**Full description:** Ontology learning tries to build or extend a formal vocabulary from evidence. A pipeline may extract terms, cluster them into candidate concepts, induce `is-a` or broader relations, discover domain relations, and propose axioms or constraints. Lexico-syntactic patterns such as `X is a Y` give high-precision seeds; distributional clustering improves recall; large language models can propose candidate structures quickly but may invent plausible terms. The output should be treated as a draft for review. Compare it with a gold ontology, measure class and relation accuracy, inspect provenance for every proposed axiom, and version changes. Use ontology learning when a domain has large text collections and no mature schema, or when an ontology must track new terminology. Avoid it when a small governed vocabulary already works, or when formal logical soundness matters and expert validation is unavailable. It sits before [Graph Schema and Ontology Alignment](#graph-schema-and-ontology-alignment) and [Knowledge Graph Curation](#knowledge-graph-curation).

**Use it when:** You need to bootstrap or extend a domain taxonomy and can review candidate concepts and relations.

**Avoid it when:** Formal logical correctness is required or no domain expert can validate the learned schema.

**See also:** [Graph Schema and Ontology Alignment](#graph-schema-and-ontology-alignment), [Taxonomy and Business Glossary](#taxonomy-and-business-glossary), [Knowledge Graph Curation](#knowledge-graph-curation)

**Sources:** Maedche & Staab, *Ontology Learning for the Semantic Web* (2001); Cimiano, *Ontology Learning and Population from Text* (2006); Asim et al., *A Survey of Ontology Learning Techniques and Applications* (2018).

<a id="enterprise-search"></a>
### Enterprise Search

**Family:** AI externals › Enterprise knowledge retrieval  
**Maturity:** Established  
**Covers:** enterprise search, internal search, permission-aware search, federated enterprise search, connected search, knowledge search

**What it does:** Provides unified search across internal documents, wikis, tickets, email, databases, and other systems. It connects sources, applies the user's access permissions, ranks results, and often adds an answer layer on top.

**Improves:** Reduces time spent hunting across disconnected tools and makes internal knowledge usable by assistants. It can combine lexical, semantic, and metadata signals with source freshness.

**Makes worse:** Permission leaks are a serious risk if access rules are filtered after ranking or ignored in an answer. Connector sprawl, stale indexes, inconsistent document permissions, and relevance tuning make operations costly.

**Pros:**
- One entry point for many internal knowledge sources and user-facing assistants.
- Can enforce identity and document permissions at retrieval time.

**Cons:**
- Access-control mistakes can expose private documents and messages.
- Each source adds sync, schema, and freshness work.

**Full description:** Enterprise search indexes content from many internal systems. Connectors pull documents, metadata, and access-control lists into a shared index. At query time, the system authenticates the user, applies permission filters before or during ranking, and returns results with links to the source. Modern deployments add semantic retrieval, rerankers, query rewriting, and answer generation, but the hard problems remain freshness, permissions, and heterogeneous content. Permission checks must use the source system's current rules, because copied access lists go stale after a user changes teams or a document is shared. Deletions and revocations must propagate to caches and vector indexes. Use enterprise search when knowledge is scattered across many tools and workers need faster access. Avoid building one broad index when only a few curated collections matter. Measure recall, permission-leak tests, index freshness, and time to find a correct source.

**Use it when:** Workers or agents need one permission-aware search layer across many internal knowledge sources.

**Avoid it when:** A single small document store or narrow curated collection already answers the need.

**See also:** [Data Connector](#data-connector), [Data Catalog](#data-catalog), [GraphRAG](#graphrag)

**Sources:** Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (2008); Elastic, *Enterprise Search* documentation; Microsoft, SharePoint search documentation.

<a id="data-connector"></a>
### Data Connector

**Family:** AI externals › Data ingestion  
**Maturity:** Specialized  
**Covers:** data connector, data connectors, source connector, SaaS connector, incremental sync, change data capture, CDC, cursor-based sync, ingestion connector

**What it does:** Syncs data from a source system into an index, warehouse, or graph. It handles authentication, schema discovery, full or incremental reads, cursors or change capture, rate limits, retries, and deletion or permission updates.

**Improves:** Makes external and internal sources available without custom ingestion code for every pipeline. Incremental sync reduces repeated transfer cost and shortens the time between a source change and a fresh index.

**Makes worse:** Each connector needs scoped credentials and careful handling of API limits. Schema changes break mappings, cursor bugs repeat or skip records, and deleted or restricted records may remain in downstream indexes.

**Pros:**
- Reuses one ingestion framework across many SaaS and database sources.
- Supports scheduled or near-real-time freshness without manual exports.

**Cons:**
- Connector failures can be silent and leave indexes stale.
- Credentials and permission propagation widen the security boundary.

**Full description:** A data connector is the boundary between a source system and a retrieval or analytics pipeline. It authenticates, discovers the source schema, reads records, and emits normalized rows or documents with source identifiers and timestamps. Full syncs copy everything; incremental syncs use cursors, updated-at fields, or change data capture logs. Reliable connectors handle rate limits with backoff, checkpoint progress so retries do not duplicate records, detect schema changes, and propagate deletions and access-control changes. For AI systems, stale connectors cause answers over old policies or removed documents, while over-broad credentials create data-exposure risk. Monitor lag, error rates, record counts, schema drift, and deletion events. Use a connector when sources change often and a search, warehouse, or knowledge graph must stay fresh. Avoid a connector when a one-time export is enough. Prefer least-privilege service identities and test permission changes end to end.

**Use it when:** A search index, warehouse, or knowledge graph must stay in sync with a changing external source.

**Avoid it when:** A one-time static export is sufficient or source permissions cannot be mirrored safely.

**See also:** [Enterprise Search](#enterprise-search), [Data Catalog](#data-catalog), [Knowledge Graph Construction](#knowledge-graph-construction)

**Sources:** Kleppmann, *Designing Data-Intensive Applications* (2017); Airbyte, *Connector* documentation; Fivetran, *Connector* documentation.
