# Symbolic AI, Search, Planning, and Optimization

Symbolic methods work with explicit facts, rules, graphs, and programs rather than learned weights alone. Search and optimization methods choose actions, plans, structures, or hyperparameters by exploring alternatives under a budget. These internals still matter in modern AI systems: they drive solvers inside reasoning agents, planners in robotics, verification tools, and the procedures that tune model settings. This file covers the symbolic, search, planning, and black-box optimization methods from seed sections 45–46. It also covers cognitive architectures and symbolic learning (Soar, case-based reasoning, version spaces) and active inference. Numerical optimizers such as gradient descent are covered in the training-optimization file, while robot motion planning and model-based control are covered in the robotics-control file.

<a id="symbolic-ai"></a>
### Symbolic AI

**Family:** Symbolic AI › Paradigm  
**Maturity:** Established  
**Covers:** symbolic AI, good old-fashioned AI, GOFAI, classical AI, symbol manipulation

**What it does:** Represents knowledge as explicit symbols, rules, graphs, or logical formulas, then derives answers through defined operations such as matching, deduction, and search.

**Improves:** Transparency, exact rule following, formal guarantees in restricted domains, and the ability to explain each inferential step.

**Makes worse:** Robustness to noisy or ambiguous input, coverage of open-ended situations, and the cost of acquiring and maintaining explicit knowledge.

**Pros:**
- Every step can be inspected, logged, and checked against a rule.
- Supports formal guarantees and repeatable behavior in narrow domains.

**Cons:**
- Requires people to encode rules and update them as the world changes.
- Struggles with perception, language ambiguity, common sense, and rare exceptions.

**Full description:** A symbolic system separates a knowledge base of facts and rules from an inference procedure. The engine applies operations to that knowledge to prove a query, derive a new fact, or choose an action. Symbolic AI is strong when the domain is narrow, the rules are stable, and exactness matters, as in tax calculation, access control, compilers, and hardware verification. It is weak when rules conflict, exceptions multiply, or the input must first be interpreted from messy text or images. Modern systems often combine the two styles: a neural model converts language or pixels into a structured query, and a symbolic engine applies the policy or checks the result. Measure coverage of the rule set, behavior on out-of-scope inputs, maintenance cost, and the quality of the derivation trace, not only answer accuracy.

**Use it when:** The rules are explicit and stable, and you need an auditable or formally checkable result.

**Avoid it when:** Inputs are noisy, rules change constantly, or the task needs broad common sense that cannot be written down in time.

**See also:** [Expert System](#expert-system); [Neuro-Symbolic AI](#neuro-symbolic-ai)

**Sources:** Russell & Norvig, *Artificial Intelligence: A Modern Approach* (4th ed., 2020); Newell & Simon, "Computer Science as Empirical Inquiry: Symbols and Search" (1976).

<a id="rule-based-system"></a>
### Rule-Based System

**Family:** Symbolic AI › Knowledge execution  
**Maturity:** Established  
**Covers:** rule-based system, production system, production rule system, if-then rule engine

**What it does:** Stores condition-action rules and repeatedly matches those conditions against a working memory of facts, firing applicable rules to add, change, or remove facts.

**Improves:** Direct encoding of policy and business logic, incremental rule updates, deterministic behavior, and explainability.

**Makes worse:** Predictability when many rules interact, matching cost as the rule set grows, and maintainability when exceptions and priorities conflict.

**Pros:**
- Domain experts can often read and review the rules directly.
- Produces a clear audit trail of which rule fired and why.

**Cons:**
- Large rule sets develop conflicts, ordering dependencies, and hidden interactions.
- Does not learn from data and can loop or fail on incomplete facts.

**Full description:** A production rule has a condition (the left-hand side) and an action (the right-hand side). In a forward-chaining cycle, the matcher finds rules whose conditions are satisfied by working memory, a conflict-resolution policy selects one or more rules, and the actions update memory. The Rete algorithm indexes partial matches so the system does not test every rule against every fact from scratch. Rule systems are useful for access control, claims processing, workflow routing, and eligibility checks. They fail when rules are contradictory, when negation or priorities are handled informally, or when no rule covers a new case. Production deployments need cycle detection, rule priority discipline, versioning, regression tests for decisions, and a clear boundary between deterministic policy rules and learned components. Do not let a language model silently bypass the rule engine when policy compliance is required.

**Use it when:** Decisions follow explicit, repeatable rules and stakeholders must be able to inspect them.

**Avoid it when:** Most decisions depend on exceptions, learned patterns from noisy data, or large numbers of interacting constraints.

**See also:** [Forward and Backward Chaining](#forward-and-backward-chaining); [Expert System](#expert-system); [Knowledge Base](#knowledge-base)

**Sources:** Forgy, "Rete: A Fast Algorithm for the Many Pattern/Many Object Pattern Match Problem" (1982); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="expert-system"></a>
### Expert System

**Family:** Symbolic AI › Knowledge application  
**Maturity:** Established  
**Covers:** expert system, knowledge-based system, expert system shell, MYCIN-style system

**What it does:** Combines a domain knowledge base with an inference engine to reproduce the decisions of a human expert in a narrow field and to explain its recommendations.

**Improves:** Access to scarce expertise, consistent application of known rules, and explanations that cite the relevant facts and rules.

**Makes worse:** Knowledge-acquisition cost, brittleness outside the encoded domain, and the risk that users over-trust a confident-looking recommendation.

**Pros:**
- Can preserve expert knowledge and make it available at any time.
- Provides rule-level explanations that are easy to audit.

**Cons:**
- Building and maintaining the knowledge base is slow and expensive.
- Performs poorly at the edge of its knowledge and cannot learn from new cases by itself.

**Full description:** An expert system typically has a knowledge base, a working memory, an inference engine, and an explanation module. Early systems such as MYCIN elicited diagnostic rules from physicians and chained backward from a hypothesis to supporting evidence. The shell, which is the reusable inference machinery without the domain rules, can be separated from the domain knowledge. Expert systems work well for classification and diagnosis when the domain is narrow, stable, and already documented. They struggle when experts disagree, when reasoning depends on tacit perceptual skill, or when the number of exceptions makes the rule base unmaintainable. Modern implementations may use a language model to extract facts or explain results, but they still need a controlled rule base and a defined scope. Evaluate agreement with experts, coverage of known edge cases, abstention behavior, and how quickly the knowledge base can be corrected after an error.

**Use it when:** A narrow, stable domain has scarce expertise that can be captured as explicit rules.

**Avoid it when:** The domain changes quickly, most knowledge is tacit, or decisions require robust perception and open-world judgment.

**See also:** [Rule-Based System](#rule-based-system); [Knowledge Base](#knowledge-base); [Inference Engine](#inference-engine)

**Sources:** Buchanan & Shortliffe, *Rule-Based Expert Systems: The MYCIN Experiments* (1984); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="knowledge-base"></a>
### Knowledge Base

**Family:** Symbolic AI › Knowledge storage  
**Maturity:** Established  
**Covers:** knowledge base, KB, fact store, knowledge store, rule base

**What it does:** Stores structured facts, relationships, and sometimes rules that an inference engine, retrieval system, or planner can query.

**Improves:** Consistency across a domain, grounded answers, reuse of facts across tasks, and support for multi-step queries that need joins or inference.

**Makes worse:** Curation and schema cost, freshness, and the chance that stale, partial, or contradictory facts quietly drive wrong conclusions.

**Pros:**
- Gives a system a single, inspectable source of domain facts.
- Allows many applications to share and reason over the same knowledge.

**Cons:**
- Needs ownership, validation, and versioning to stay accurate.
- Schema changes and contradictory updates are expensive to manage.

**Full description:** A knowledge base can be implemented as relational tables, logic facts, a graph, a document store with metadata, or a collection of rules and assertions. What makes it a knowledge base, rather than a generic data store, is that its contents have explicit meaning and are used for inference or grounded retrieval. Useful metadata includes who asserted a fact, when, under which conditions, and how confident the source is. Knowledge bases power policy checks, product catalogs, scientific facts, and retrieval grounding. Their common failure is not missing software but missing governance: duplicated entities, stale records, conflicting values, and unrestricted writes. A reliable pipeline validates constraints, tracks provenance, resolves contradictions, and keeps an audit trail. When evaluating a knowledge base, measure completeness, contradiction rate, freshness, query latency, and whether downstream answers cite the exact facts they used.

**Use it when:** Domain facts must be shared, queried, and traced across several tasks or agents.

**Avoid it when:** Facts are highly volatile, nobody owns curation, or a simple operational database already meets the query needs without inference.

**See also:** [Knowledge Representation](#knowledge-representation); [Ontology](#ontology); [Knowledge Graph Reasoner](#knowledge-graph-reasoner)

**Sources:** Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020); Gruber, "Toward Principles for the Design of Ontologies Used for Knowledge Sharing" (1993).

<a id="knowledge-representation"></a>
### Knowledge Representation

**Family:** Symbolic AI › Formal modeling  
**Maturity:** Established  
**Covers:** knowledge representation, KR, semantic networks, frames, logic-based representation

**What it does:** Chooses a formal structure for facts, categories, relations, actions, and uncertainty so that a machine can store knowledge and reason over it.

**Improves:** Machine-interpretable meaning, reuse across queries, consistency checking, and the ability to derive facts that were not stored explicitly.

**Makes worse:** Modeling effort, expressiveness-versus-tractability trade-offs, and fidelity when a tidy formal model must represent a messy world.

**Pros:**
- Makes hidden assumptions and relationships explicit.
- Enables automated inference, validation, and explanation.

**Cons:**
- Every representation leaves out some distinctions that later turn out to matter.
- Expressive languages can make reasoning slow or undecidable.

**Full description:** Common representations include logic, production rules, semantic networks, frames, description logics, probabilistic graphs, and learned embeddings. Each offers a different balance between expressive power and the cost of inference. A highly expressive first-order theory can describe almost anything, but general theorem proving is hard; a restricted description logic gives up some expressiveness to keep reasoning decidable. Important design choices include whether the world is closed (unknown facts are false) or open (unknown facts are merely unknown), how time and change are modeled, and how uncertainty is attached to claims. A good representation makes the important queries cheap and the important constraints checkable. A poor one hides ambiguity in field names or forces brittle workarounds. Evaluate a representation by the queries it supports, its inference cost, and how gracefully it handles corrections.

**Use it when:** You need explicit semantics, shared vocabularies, or automated inference over a well-understood domain.

**Avoid it when:** The domain is mostly perceptual or open-ended, or the modeling cost exceeds the value of exact inference.

**See also:** [Description Logic](#description-logic); [Ontology](#ontology); [Knowledge Base](#knowledge-base)

**Sources:** Brachman & Levesque, *Knowledge Representation and Reasoning* (2004); Davis, Shrobe & Szolovits, "What Is a Knowledge Representation?" (1993).

<a id="inference-engine"></a>
### Inference Engine

**Family:** Symbolic AI › Reasoning control  
**Maturity:** Established  
**Covers:** inference engine, reasoning engine, inference procedure, deductive engine

**What it does:** Applies inference rules to a knowledge base and a query until it derives an answer, a proof, or a new set of facts.

**Improves:** Automation of deductions, separation of domain knowledge from control logic, and the ability to justify a conclusion with a derivation chain.

**Makes worse:** Search blow-up, sensitivity to rule ordering, and the engineering needed to guarantee termination and consistent updates.

**Pros:**
- Reusable across knowledge bases because the reasoning procedure is separate from the facts.
- Can produce a justification that a user or auditor can inspect.

**Cons:**
- Latency can grow sharply as the rule set and fact base grow.
- Debugging unexpected conclusions is hard without good derivation traces.

**Full description:** An inference engine repeatedly chooses an inference step, applies it, and updates the working state. It may run forward from known facts, backward from a goal, or use a general rule such as resolution or natural deduction. Practical engines add indexing to find relevant rules, memoization to avoid repeating subgoals, truth maintenance to retract conclusions when facts change, and time or memory limits to bound search. They are used in rule systems, theorem provers, database query planners, and verification tools. In a hybrid AI system, a language model might translate a question into a formal query, while the inference engine supplies a sound answer and a proof object. The main evaluation questions are soundness (does it only derive valid conclusions?), completeness within the supported fragment, runtime, and whether users can understand the derivation.

**Use it when:** A conclusion must follow from explicit facts and rules, and a justification is required.

**Avoid it when:** The knowledge is mostly probabilistic or perceptual, or the rule base is too inconsistent for reliable deduction.

**See also:** [Forward and Backward Chaining](#forward-and-backward-chaining); [Automated Theorem Prover](#automated-theorem-prover); [Unification and Resolution](#unification-and-resolution)

**Sources:** Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020); Kowalski, *Logic for Problem Solving* (1979).

<a id="forward-and-backward-chaining"></a>
### Forward and Backward Chaining

**Family:** Symbolic AI › Inference strategy  
**Maturity:** Established  
**Covers:** forward chaining, backward chaining, data-driven inference, goal-driven inference

**What it does:** Forward chaining starts from known facts and applies rules to derive new facts; backward chaining starts from a query or goal and works backward to the facts that would support it.

**Improves:** Forward chaining reacts to new facts and can compute all consequences; backward chaining focuses work on the current question and avoids deriving unrelated facts.

**Makes worse:** Forward chaining can derive many irrelevant conclusions, while backward chaining can revisit subgoals and struggle when rules are numerous or goals are ambiguous.

**Pros:**
- Both strategies produce explainable chains from facts to conclusions.
- Backward chaining avoids much of the irrelevant work of exhaustive forward inference.

**Cons:**
- Forward chaining can explode combinatorially in a busy rule base.
- Backward chaining needs cycle checks and memoization to avoid repeated or endless subgoal search.

**Full description:** In a forward-chaining engine, the agenda holds facts and rules that may now apply. The engine matches rules, fires them, and adds conclusions until no rule applies or a limit is reached. This suits monitoring, alerting, compliance checks, and other tasks where new facts arrive continuously. In backward chaining, the engine takes a goal, finds rules whose conclusion matches that goal, and recursively tries to prove each premise. This suits diagnosis, query answering, and logic programming. Real systems often combine the approaches: forward inference maintains a base of facts, and backward inference answers selected queries. Negation, priorities, and changing facts complicate both because a previously derived conclusion may need retraction. Practical controls include cycle detection, depth limits, rule indexing, and a truth-maintenance system. Evaluate which strategy matches the query pattern, how latency scales, and whether failed proofs return useful diagnostics.

**Use it when:** The choice follows from the task: forward for continuous fact updates and complete consequences, backward for focused goal-directed queries.

**Avoid it when:** Rules are inconsistent or negation is poorly specified, or without adding safeguards against cycles and runaway search.

**See also:** [Inference Engine](#inference-engine); [Rule-Based System](#rule-based-system); [Logic Programming](#logic-programming)

**Sources:** Kowalski, *Logic for Problem Solving* (1979); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="propositional-logic"></a>
### Propositional Logic

**Family:** Symbolic AI › Formal logic  
**Maturity:** Established  
**Covers:** propositional logic, Boolean logic, sentential logic, propositional calculus

**What it does:** Represents statements as Boolean variables combined with connectives such as AND, OR, NOT, and implication, and determines whether a formula is true under an assignment.

**Improves:** Exact, decidable reasoning; simple semantics; and direct translation into SAT problems that fast solvers can handle.

**Makes worse:** Compactness on real domains, because objects, relations, and quantifiers must be expanded into many propositions, and reasoning cost on hard formulas.

**Pros:**
- Has precise semantics and well-understood decision procedures.
- Maps cleanly to SAT solving, circuit verification, and bounded planning.

**Cons:**
- Cannot directly express quantified statements about arbitrary objects and relations.
- Formula size can grow exponentially when a relational domain is flattened.

**Full description:** Propositional logic builds formulas from atomic propositions and truth-functional connectives. Truth tables define the meaning; common inference rules include modus ponens and resolution. Many problems are translated into conjunctive normal form and passed to a SAT solver. This works well for finite hardware circuits, configuration constraints, bounded planning, and combinatorial puzzles. The limitation is representation: saying "every user has an ID" requires enumerating users, and adding a new object can require changing the formula. Some encodings add auxiliary variables to keep formulas smaller, which changes solver performance. The satisfiability problem is NP-complete in general, although modern solvers exploit structure in practice. Measure formula size, solve time, and proof or core size when using propositional logic in production.

**Use it when:** The domain is finite, rules are Boolean, and you can use SAT-style tooling.

**Avoid it when:** You need objects, relations, quantifiers, or open-ended domains that would require huge ground formulas.

**See also:** [SAT Solver](#sat-solver); [First-Order Logic](#first-order-logic); [Unification and Resolution](#unification-and-resolution)

**Sources:** Enderton, *A Mathematical Introduction to Logic* (2nd ed., 2001); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="first-order-logic"></a>
### First-Order Logic

**Family:** Symbolic AI › Formal logic  
**Maturity:** Established  
**Covers:** first-order logic, FOL, predicate logic, first-order predicate calculus

**What it does:** Extends propositional logic with objects, predicates, functions, variables, and quantifiers so that statements about whole domains can be written compactly.

**Improves:** Expressiveness for relations and general rules, compact axioms, formal semantics, and a foundation for ontologies, verification, and theorem proving.

**Makes worse:** Decidability and solver speed, and the chance of subtle errors in quantification, scope, and axioms.

**Pros:**
- Expresses rich relational knowledge that propositional logic must enumerate.
- Has standard semantics and mature proof systems.

**Cons:**
- General entailment is only semi-decidable, so a prover may never finish on a false conjecture.
- Writing a consistent, complete axiom set requires real expertise.

**Full description:** First-order logic defines terms and formulas over a domain of objects. Predicates describe properties or relations, functions produce objects, and quantifiers state that a formula holds for all or some objects. An interpretation assigns meaning to symbols, and entailment means that a formula is true in every model of the premises. Proof procedures include resolution, tableaux, and natural deduction. Useful decidable fragments include monadic logic and description logics, which are often better choices when they fit the domain. First-order logic is used for program verification, mathematical foundations, knowledge bases, and as a target for semantic parsing. General provers need timeouts, clause selection, and careful treatment of equality. When a model produces a proof, check that every step is valid mechanically; when it fails, distinguish "not provable" from "not proved within the budget."

**Use it when:** You need quantified relational rules and formal proofs, and the problem fits a tractable fragment or a bounded query.

**Avoid it when:** You need guarantees of termination on arbitrary theories or must represent noisy uncertain knowledge without extensions.

**See also:** [Description Logic](#description-logic); [Automated Theorem Prover](#automated-theorem-prover); [Unification and Resolution](#unification-and-resolution)

**Sources:** Enderton, *A Mathematical Introduction to Logic* (2nd ed., 2001); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="description-logic"></a>
### Description Logic

**Family:** Symbolic AI › Formal logic  
**Maturity:** Specialized  
**Covers:** description logic, DL, TBox, ABox, OWL profiles foundations

**What it does:** Provides decidable fragments of first-order logic for concepts, roles, and individuals, with reasoners that classify concepts and check consistency.

**Improves:** Automated reasoning over ontologies, subsumption checks, instance classification, and consistency checking with predictable decidability.

**Makes worse:** Expressiveness, worst-case reasoning cost, and the modeling expertise needed to avoid constructs that break decidability or performance.

**Pros:**
- Gives clear semantics plus decidable reasoning for well-chosen fragments.
- Standardized through ontology languages such as OWL and supported by mature reasoners.

**Cons:**
- Cannot express every rule or uncertainty pattern without moving to extensions.
- Reasoning can be unexpectedly slow on large or badly modeled ontologies.

**Full description:** Description logics describe concepts (unary predicates), roles (binary relations), and individuals. A terminology box (TBox) holds axioms such as "every manager is an employee," and an assertion box (ABox) holds facts about named individuals. Constructors allow intersection, union, negation, existential and universal restrictions, and cardinality constraints. A reasoner checks whether concepts are satisfiable, whether one concept subsumes another, and which individuals belong to a concept. The OWL 2 profiles are practical standards built on related trade-offs between expressiveness and tractability. Adding arbitrary rules can restore expressiveness but may remove decidability. Description logics are useful when a schema must be validated automatically, when classifications must be proven, and when a shared vocabulary needs precise meaning. Evaluate consistency, classification time, coverage of the intended axioms, and how the ontology handles updates and open-world assumptions.

**Use it when:** You need formal, decidable semantics for an ontology and automated classification or consistency checks.

**Avoid it when:** The domain needs probabilistic or fuzzy reasoning, arbitrary arithmetic rules, or rapid schema evolution without expert modeling.

**See also:** [Ontology](#ontology); [Knowledge Representation](#knowledge-representation); [First-Order Logic](#first-order-logic)

**Sources:** Baader, Calvanese, McGuinness, Nardi & Patel-Schneider (eds.), *The Description Logic Handbook* (2nd ed., 2007); W3C OWL 2 Overview (2012).

<a id="ontology"></a>
### Ontology

**Family:** Symbolic AI › Shared vocabulary  
**Maturity:** Established  
**Covers:** ontology, formal ontology, domain ontology, upper ontology

**What it does:** Defines a shared vocabulary of concepts, types, properties, and relations, together with rules that constrain how they can be used.

**Improves:** Data integration, consistent meaning across teams and systems, automated classification, and richer retrieval over typed relationships.

**Makes worse:** Up-front modeling cost, resistance to change, and semantic drift when different groups use the same term with different intent.

**Pros:**
- Makes domain assumptions explicit and machine-checkable.
- Enables interoperability and reasoning across separately built systems.

**Cons:**
- Needs sustained governance, not just a one-time file.
- A too-rigid ontology slows teams down and gets bypassed.

**Full description:** An ontology often describes classes, relations, attributes, axioms, and sometimes instances. A lightweight ontology is close to a controlled vocabulary or schema; a formal ontology adds logical axioms that allow a reasoner to infer new classifications or detect contradictions. Upper ontologies define very general categories such as process, object, and agent, while domain ontologies describe a specific field such as clinical care or supply chains. Ontologies help when many systems must share meaning, when queries depend on class hierarchies, and when a knowledge graph needs a stable schema. They fail when they are built in isolation from the people who will maintain them, or when they try to encode every possible exception. Practical evaluation covers how well the ontology answers competency questions, its consistency, its documentation, and whether data can be mapped into it without losing important distinctions.

**Use it when:** Several systems need a precise shared vocabulary with hierarchical and relational reasoning.

**Avoid it when:** The vocabulary is unstable, the value of formal semantics is small, or nobody can maintain the model.

**See also:** [Description Logic](#description-logic); [Knowledge Representation](#knowledge-representation); [Knowledge Graph Reasoner](#knowledge-graph-reasoner)

**Sources:** Gruber, "Toward Principles for the Design of Ontologies Used for Knowledge Sharing" (1993); Noy & McGuinness, *Ontology Development 101* (2001).

<a id="logic-programming"></a>
### Logic Programming

**Family:** Symbolic AI › Declarative programming  
**Maturity:** Established  
**Covers:** logic programming, Prolog, Datalog-style rules, declarative logic programs

**What it does:** Expresses programs as facts and logical rules, and lets a query engine derive answers by unification, backtracking, and search.

**Improves:** Compact declarative specifications, rule-based querying, symbolic pattern matching, and separation of what must hold from how to search for it.

**Makes worse:** Performance predictability, debugging of backtracking, and reasoning about negation, cuts, and side effects in practical languages.

**Pros:**
- Rules read close to their logical meaning and can be inspected.
- Built-in backtracking and unification make symbolic search concise.

**Cons:**
- The search strategy can be slow or non-terminating without careful ordering.
- Real implementations add non-logical features that complicate the declarative reading.

**Full description:** A logic program is a set of clauses, often Horn clauses, meaning that the head is true if all goals in the body are true. A query is answered by unifying it with clause heads, proving the resulting subgoals, and backtracking when a branch fails. Prolog is the best-known general-purpose language in this style and includes depth-first search with a left-to-right goal order. Datalog restricts the language to finite, function-free rules and is used for databases, access policies, and program analysis because it has clearer termination properties. Logic programming is useful for symbolic pattern matching, parsing, planning, and knowledge-intensive reasoning. Its main practical risks are infinite recursion, ordering-dependent termination, and unintended interactions with negation and extra-logical predicates. Engineers can control behavior with mode declarations, indexing, tabling, and bounded search, and should test termination as seriously as correctness.

**Use it when:** The problem is naturally stated as facts and inference rules, especially with recursive structure or symbolic search.

**Avoid it when:** You need predictable performance on large numeric workloads or cannot test termination and negation semantics.

**See also:** [Unification and Resolution](#unification-and-resolution); [Forward and Backward Chaining](#forward-and-backward-chaining); [Program Synthesis](#program-synthesis)

**Sources:** Lloyd, *Foundations of Logic Programming* (2nd ed., 1987); Kowalski, *Logic for Problem Solving* (1979).

<a id="unification-and-resolution"></a>
### Unification and Resolution

**Family:** Symbolic AI › Inference mechanism  
**Maturity:** Established  
**Covers:** unification, resolution, resolution principle, most general unifier, Skolemization

**What it does:** Unification finds substitutions that make two symbolic expressions identical; resolution uses that operation to derive a new clause from two clauses that contain complementary literals.

**Improves:** General-purpose mechanical theorem proving, compact inference rules, and a sound basis for logic programming and symbolic deduction.

**Makes worse:** Search branching, clause explosion, and proof length when formulas need many auxiliary clauses or equality reasoning.

**Pros:**
- One inference rule can handle propositional and first-order reasoning.
- Unification enables compact pattern matching over symbolic structures.

**Cons:**
- Proof search requires heuristics and can explode even when a proof is short.
- Equality, functions, and large axiom sets need extra control to stay efficient.

**Full description:** Unification takes two terms and computes a most general substitution under which they match. For example, matching `parent(x, alice)` with `parent(bob, y)` gives `x = bob` and `y = alice`. Resolution converts formulas to clause form, introduces Skolem functions to remove existential quantifiers, and repeatedly resolves complementary literals until the empty clause is derived or no more useful steps remain. For first-order logic, Robinson's resolution principle is sound and refutation-complete: if a set of clauses is unsatisfiable, a refutation exists. The challenge is finding it. Modern provers use saturation, ordering, selection functions, indexing, and equality handling. Unification also appears in type inference, term rewriting, and Prolog execution. Evaluate provers by correctness, time and memory limits, proof checkability, and how well they handle the theory fragments you need.

**Use it when:** You need general symbolic inference, theorem proving, or pattern matching over terms with variables.

**Avoid it when:** The problem is better expressed as a finite SAT/SMT instance or a restricted rule system with predictable runtime.

**See also:** [Automated Theorem Prover](#automated-theorem-prover); [First-Order Logic](#first-order-logic); [Logic Programming](#logic-programming)

**Sources:** Robinson, "A Machine-Oriented Logic Based on the Resolution Principle" (1965); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="automated-theorem-prover"></a>
### Automated Theorem Prover

**Family:** Symbolic AI › Formal verification  
**Maturity:** Established  
**Covers:** automated theorem prover, ATP, automated reasoning, proof assistant automation

**What it does:** Searches for a formal proof that a conjecture follows from axioms and inference rules, using resolution, tableaux, rewriting, or other proof calculi.

**Improves:** Verification of mathematical claims, hardware, protocols, and software; discovery of nontrivial proofs; and checkable certificates for conclusions.

**Makes worse:** Search time and memory on hard problems, dependence on axiom quality, and the cost of translating real systems into formal logic.

**Pros:**
- Proofs can be checked mechanically, which limits trust in the prover itself.
- Can find conclusions that are impractical to derive by hand.

**Cons:**
- General first-order provers may not terminate on unprovable goals.
- Real verification still requires substantial modeling and lemma engineering.

**Full description:** An automated theorem prover takes axioms and a conjecture and searches for a derivation of the conjecture or a refutation of its negation. Resolution provers work by clause saturation; tableau provers build semantic trees; rewriting and induction are important for algebraic and software verification. Interactive proof assistants automate some steps while keeping a human in charge of the overall proof, which is often the practical choice for large developments. The proof object matters: if an independent checker validates each inference, a bug in the search heuristic cannot fabricate a theorem. Applications include software and hardware verification, protocol analysis, cryptography, and formal mathematics. The hard parts are usually representation, lemma discovery, and proof engineering rather than raw inference. Evaluate success rate on a representative benchmark, runtime, proof size, and whether the prover is sound, complete for its supported fragment, and usable when it fails.

**Use it when:** A claim must be proven mechanically or a proof certificate is needed.

**Avoid it when:** The specification itself is uncertain, the domain needs probabilistic reasoning, or the budget cannot support formalization and proof search.

**See also:** [Unification and Resolution](#unification-and-resolution); [SMT Solver](#smt-solver); [SAT Solver](#sat-solver)

**Sources:** Harrison, *Handbook of Practical Logic and Automated Reasoning* (2009); Robinson, "A Machine-Oriented Logic Based on the Resolution Principle" (1965).

<a id="sat-solver"></a>
### SAT Solver

**Family:** Symbolic AI › Constraint solving  
**Maturity:** Established  
**Covers:** SAT solver, Boolean satisfiability, CDCL solver, conflict-driven clause learning

**What it does:** Determines whether a Boolean formula has an assignment that makes it true, and usually returns a satisfying assignment or a proof that none exists.

**Improves:** Exact solving of finite combinatorial problems, hardware verification, bounded planning, configuration, and many encodings of scheduling and routing.

**Makes worse:** Worst-case runtime on hard instances, formula-size blowup from encoding, and the difficulty of extracting a human-readable explanation from a proof.

**Pros:**
- Highly optimized solvers handle industrial formulas with millions of clauses.
- Produces exact answers and checkable unsatisfiability certificates.

**Cons:**
- Runtime can vary wildly between similar instances.
- The encoding decides whether the solver performs well or gets stuck.

**Full description:** A SAT solver takes a formula, usually in conjunctive normal form, and searches for a truth assignment. Modern conflict-driven clause learning (CDCL) solvers combine unit propagation, watched literals, variable branching heuristics, conflict analysis, clause learning, restarts, and clause deletion. If the formula is unsatisfiable, the solver can produce a proof trace or an unsatisfiable core, which is a subset of clauses that already cannot be satisfied. Applications include circuit equivalence checking, bounded model checking, planning as satisfiability, dependency resolution, and scheduling. The main practical skill is encoding: choosing variables carefully, adding symmetry breaking, avoiding unnecessary clauses, and using cardinality constraints when needed. Evaluating a solver on one instance is not enough; benchmark on a distribution of realistic instances and report timeouts, memory, and proof-checking results.

**Use it when:** You can encode the problem as a finite Boolean constraint problem and need an exact answer.

**Avoid it when:** The problem is continuous, has huge numeric ranges, or changes too quickly to encode and solve repeatedly.

**See also:** [Propositional Logic](#propositional-logic); [SMT Solver](#smt-solver); [Constraint Satisfaction Problem](#constraint-satisfaction-problem)

**Sources:** Biere, Heule, van Maaren & Walsh (eds.), *Handbook of Satisfiability* (2009); Marques-Silva & Sakallah, "GRASP: A Search Algorithm for Propositional Satisfiability" (1999).

<a id="smt-solver"></a>
### SMT Solver

**Family:** Symbolic AI › Constraint solving  
**Maturity:** Established  
**Covers:** SMT solver, satisfiability modulo theories, theory solver, Z3-style solver

**What it does:** Extends SAT solving with background theories such as arithmetic, arrays, bit-vectors, strings, and uninterpreted functions, and checks whether a formula is satisfiable modulo those theories.

**Improves:** Exact reasoning about real programs and hardware, compact symbolic encodings, and automated generation of counterexamples.

**Makes worse:** Solver complexity, sensitivity to theory combinations, and the effort needed to model the problem and choose a fragment the solver handles well.

**Pros:**
- Handles expressive constraints such as integer arithmetic and bit-precise operations that pure SAT cannot.
- Can return models and proofs that support verification and debugging.

**Cons:**
- Nonlinear arithmetic and quantified formulas can be very hard or undecidable.
- Performance depends heavily on solver, theory, and formula structure.

**Full description:** An SMT solver combines a SAT engine with theory-specific decision procedures. The SAT core searches truth assignments, while theory solvers check whether arithmetic, arrays, or other constraints are consistent and feed learned lemmas back to the core. The DPLL(T) architecture is a common foundation. SMT is used for program verification, symbolic execution, test generation, compiler optimization checks, and configuration problems that mix Boolean choices with numbers. It is most effective on bounded or quantifier-free formulas with clear theory support. Quantifiers, nonlinear real arithmetic, and combinations of many theories can make solving unpredictable. When a formula is satisfiable, the model is often a useful test input; when it is unsatisfiable, the proof can show which assumptions conflict. Evaluate correctness, model validation, timeout behavior, and whether the encoded formula actually captures the intended specification.

**Use it when:** Your constraint problem needs exact reasoning over arithmetic, arrays, bit-vectors, or program constructs.

**Avoid it when:** The formula is dominated by hard nonlinear arithmetic or quantifiers, or an approximate solver is acceptable.

**See also:** [SAT Solver](#sat-solver); [Automated Theorem Prover](#automated-theorem-prover); [Constraint Satisfaction Problem](#constraint-satisfaction-problem)

**Sources:** de Moura & Bjørner, "Z3: An Efficient SMT Solver" (2008); Barrett, Conway, Deters, Hadarean, Jovanović, King, Reynolds & Tinelli, "CVC4" (2011).

<a id="constraint-satisfaction-problem"></a>
### Constraint Satisfaction Problem

**Family:** Symbolic AI › Constraint reasoning  
**Maturity:** Established  
**Covers:** constraint satisfaction problem, CSP, constraint programming, constraint propagation

**What it does:** Represents a problem as variables with finite domains and constraints over those variables, then searches and propagates constraints to find a valid assignment.

**Improves:** Declarative modeling of scheduling, resource allocation, coloring, and configuration, with strong pruning from constraint propagation.

**Makes worse:** Modeling complexity, worst-case exponential search, and unpredictable behavior when constraints are loose, global, or poorly ordered.

**Pros:**
- Constraints are stated directly instead of encoded into low-level search steps.
- Propagation and backtracking can prune large parts of the search space.

**Cons:**
- Hard instances still require exponential search.
- Choosing variable order, value order, and propagation strength is a skill.

**Full description:** A CSP consists of variables, each with a domain of possible values, and constraints that restrict which combinations are allowed. A solver interleaves backtracking search with constraint propagation. Arc consistency removes unsupported values from domains; global constraints such as all-different capture common structures with specialized propagators. Heuristics choose the next variable (often the most constrained) and value (often the least constraining). Applications include timetabling, rostering, bin packing, register allocation, and product configuration. CSP tooling overlaps with SAT, SMT, and integer programming; the right choice depends on domain structure, numeric constraints, and optimization objectives. A good model reduces symmetry and introduces auxiliary variables only when they strengthen propagation. Evaluate solve rate, time to first solution, proof of optimality or infeasibility, and how robust the model is to small changes in problem size.

**Use it when:** The problem has finite-domain variables and combinatorial constraints that can be stated declaratively.

**Avoid it when:** The problem is continuous, dominated by complex arithmetic, or requires real-time solutions on instances too large for exact search.

**See also:** [SAT Solver](#sat-solver); [SMT Solver](#smt-solver); [Program Synthesis](#program-synthesis)

**Sources:** Dechter, *Constraint Processing* (2003); Mackworth, "Consistency in Networks of Relations" (1977).

<a id="program-synthesis"></a>
### Program Synthesis

**Family:** Symbolic AI › Automated programming  
**Maturity:** Research  
**Covers:** program synthesis, deductive synthesis, inductive synthesis, sketch-based synthesis, example-based synthesis

**What it does:** Automatically constructs a program that satisfies a specification, which may be logical constraints, input-output examples, a grammar, or a partial sketch.

**Improves:** Automation of small repetitive programming tasks, generation of verified transformations, and filling gaps in incomplete programs.

**Makes worse:** Scalability as program length grows, ambiguity when examples under-specify intent, and the difficulty of guaranteeing correctness for realistic specifications.

**Pros:**
- Can produce programs with correctness guarantees when the specification is formal.
- Useful for data wrangling, compiler peepholes, and small verified kernels.

**Cons:**
- Search space grows rapidly with program size and available components.
- Example-based specifications are often ambiguous and admit many wrong programs.

**Full description:** Deductive synthesis derives a program from a specification using logical rules; inductive synthesis generalizes from examples or traces; sketch-based synthesis fills holes in a program template; and version-space or enumerative methods search over a grammar of programs. Modern systems often use a neural model to propose candidate programs or guide search, then a verifier or test harness to check them. The central problem is the specification gap: a few examples rarely pin down the intended behavior, so the synthesizer may choose a simple program that fits the examples but fails elsewhere. Practical systems therefore add negative examples, types, preconditions, and verification. Program synthesis is strongest for small, well-specified transformations and increasingly useful as a component of coding agents. Evaluate on held-out inputs, inspect the search-space assumptions, and require synthesizers to report ambiguity or failure instead of returning an unjustified program.

**Use it when:** The specification is precise enough to check candidate programs and the desired program is small or structurally constrained.

**Avoid it when:** Requirements are vague, the task needs large system design, or no oracle can verify the generated code.

**See also:** [SMT Solver](#smt-solver); [Neuro-Symbolic AI](#neuro-symbolic-ai); [Semantic Parser](#semantic-parser)

**Sources:** Gulwani, Polozov & Singh, "Program Synthesis" (2017); Alur, Bodík, Dallal, Fisman, Garg, Juniwal, Kress-Gazit, Madhusudan, Martin, Raghothaman, Seshia, Sridharan, Venkatesh & Udupa, "Syntax-Guided Synthesis" (2013).

<a id="neuro-symbolic-ai"></a>
### Neuro-Symbolic AI

**Family:** Symbolic AI › Hybrid learning and reasoning  
**Maturity:** Research  
**Covers:** neuro-symbolic AI, neural-symbolic integration, hybrid AI, third-wave AI

**What it does:** Combines neural networks that learn from data with symbolic components such as logic, rules, graphs, or solvers that enforce constraints and reason explicitly.

**Improves:** Grounding, data efficiency, hard-constraint satisfaction, and explainability by pairing pattern recognition with exact symbolic operations.

**Makes worse:** System complexity, training and debugging difficulty, and latency from moving between continuous representations and discrete symbolic structures.

**Pros:**
- Lets each part do what it does best: perception learns from data, the solver enforces rules.
- Produces intermediate structures that people and downstream tools can inspect.

**Cons:**
- The neural-to-symbolic interface is a common source of errors and lost information.
- End-to-end training is hard when the symbolic step is non-differentiable.

**Full description:** Neuro-symbolic systems come in several shapes. A neural perception front end can convert text, images, or sensor data into a formal query or program that a solver executes. A symbolic knowledge base can guide a neural model through constraints, features, or losses. Tightly integrated systems use differentiable logic so that soft rules are trained with gradients. The approach is attractive when a task needs both noisy perception and exact reasoning, such as question answering over a database, program repair, planning under hard rules, or safety filters. The main design requirement is a clear contract between the components: a typed schema, a specification of what each side guarantees, and a fallback when parsing or solving fails. Do not call a pipeline neuro-symbolic if the symbolic component is decorative. Evaluate task accuracy, constraint satisfaction, latency, and whether errors come from perception, translation, or reasoning.

**Use it when:** Noisy inputs must be connected to rules or constraints that need exact enforcement or explanation.

**Avoid it when:** A purely statistical model or a purely symbolic system already solves the problem, or no stable formal interface can be defined.

**See also:** [Symbolic AI](#symbolic-ai); [Differentiable Logic](#differentiable-logic); [Program Synthesis](#program-synthesis)

**Sources:** Garcez & Lamb, "Neurosymbolic AI: The 3rd Wave" (2023); Marcus, "The Next Decade in AI: Four Steps Towards Robust Artificial Intelligence" (2020).

<a id="differentiable-logic"></a>
### Differentiable Logic

**Family:** Symbolic AI › Hybrid learning and reasoning  
**Maturity:** Research  
**Covers:** differentiable logic, differentiable fuzzy logic, logic tensor networks, soft logic constraints

**What it does:** Replaces hard logical operators with smooth relaxations so that the satisfaction of logical formulas can be optimized with gradient descent alongside a neural network.

**Improves:** Injection of domain knowledge into training, soft constraint satisfaction, and end-to-end learning from noisy examples.

**Makes worse:** Approximation error between soft and hard logic, optimization difficulty, and the risk that a model appears to satisfy rules without guaranteeing them.

**Pros:**
- Rules become differentiable losses that can be trained with standard backpropagation.
- Supports learning when data are noisy and the knowledge is only approximately true.

**Cons:**
- The choice of fuzzy operator affects outcomes and has no single correct answer.
- Soft satisfaction at training time does not guarantee hard satisfaction at inference time.

**Full description:** Boolean connectives are generalized to operations on truth values in the interval from zero to one, typically using a t-norm, a t-conorm, and a negation. Predicates become neural networks that output truth values for objects or tuples. A formula's aggregate truth value becomes a term in the loss, so minimizing loss raises rule satisfaction. Quantifiers are approximated by aggregating over objects, often with product, sum, or p-norm operations. Logic tensor networks are one framework in this family. Applications include rule-regularized classifiers, concept learning, and semantic interpretation. The practical risks are gradient paths through deep formulas, competition between the data loss and rule loss, and a false sense of safety when constraints are only soft. For hard requirements, add a symbolic check or solver at inference time. Evaluate accuracy, rule-violation rate, calibration, and sensitivity to constraint weights.

**Use it when:** Domain rules are soft preferences that should shape learning while a separate check can handle hard constraints.

**Avoid it when:** A safety or compliance rule must be guaranteed on every output.

**See also:** [Neuro-Symbolic AI](#neuro-symbolic-ai); [Fuzzy Logic](#fuzzy-logic); [Knowledge Representation](#knowledge-representation)

**Sources:** van Krieken, Acar & van Harmelen, "Analyzing Differentiable Fuzzy Logic Operators" (2022); Serafini & Garcez, "Logic Tensor Networks: Deep Learning and Logical Reasoning from Data and Knowledge" (2016).

<a id="fuzzy-logic"></a>
### Fuzzy Logic

**Family:** Symbolic AI › Uncertainty and approximate reasoning  
**Maturity:** Established  
**Covers:** fuzzy logic, fuzzy set theory, fuzzy inference system, membership function, t-norm

**What it does:** Represents partial truth with degrees of membership and applies linguistic rules to map inputs to outputs through fuzzification, rule evaluation, and defuzzification.

**Improves:** Handling of gradual boundaries, smooth interpolation between rules, and interpretable control when sensor values are noisy or qualitative.

**Makes worse:** Formal guarantees, calibration of membership functions, and scalability when the number of input variables and rules grows.

**Pros:**
- Rules such as "if temperature is warm, fan speed is medium" are readable.
- Produces smooth outputs without a sharp switch between rule regions.

**Cons:**
- Membership functions and operators must be tuned, and different choices change behavior.
- Interpretability drops as rule bases grow or parameters are learned.

**Full description:** A fuzzy set assigns each element a membership degree, usually between zero and one. A fuzzy inference system defines linguistic variables, maps crisp inputs to memberships, evaluates rules using operators such as minimum or product, aggregates the rule outputs, and converts the result back to a crisp value with a defuzzification method such as a centroid. Mamdani systems use fuzzy consequents; Takagi-Sugeno systems use functions of the inputs. Fuzzy logic is not the same as probability: membership expresses a graded category, not a frequency or subjective belief. It has been used for decades in control, appliances, and industrial systems with low-dimensional inputs. It struggles in high-dimensional perception problems and cannot supply the probabilistic uncertainty estimates that Bayesian methods provide. Evaluate the closed-loop behavior, robustness to sensor noise, safety limits, and whether the rule base remains understandable after tuning.

**Use it when:** Experts can state gradual rules for a low- or medium-dimensional control or classification problem.

**Avoid it when:** You need calibrated probabilities, high-dimensional perception, or formal guarantees.

**See also:** [Fuzzy Neural Network](#fuzzy-neural-network); [Differentiable Logic](#differentiable-logic); [Rule-Based System](#rule-based-system)

**Sources:** Zadeh, "Fuzzy Sets" (1965); Mamdani & Assilian, "An Experiment in Linguistic Synthesis with a Fuzzy Logic Controller" (1975).

<a id="fuzzy-neural-network"></a>
### Fuzzy Neural Network

**Family:** Symbolic AI › Neuro-fuzzy systems  
**Maturity:** Specialized  
**Covers:** fuzzy neural network, neuro-fuzzy system, ANFIS, adaptive neuro-fuzzy inference system

**What it does:** Embeds fuzzy membership functions and rule inference inside a trainable network so that rule parameters can be learned from data.

**Improves:** Data-driven tuning of interpretable fuzzy controllers, smooth function approximation, and handling of gradual or uncertain input boundaries.

**Makes worse:** Interpretability as the network grows, scalability to high-dimensional inputs, and the risk of local minima during training.

**Pros:**
- Starts from readable fuzzy rules and refines them with data.
- Can outperform a hand-tuned controller when the initial rules are reasonable.

**Cons:**
- Learned parameters can make the original rules hard to understand.
- The number of rules explodes quickly as inputs or membership sets increase.

**Full description:** An ANFIS-style network represents a fuzzy inference system as a layered directed graph: an input layer, membership-function layer, rule-firing layer, normalization layer, consequent layer, and output aggregation. Gradient descent tunes premise and consequent parameters, often combined with least-squares estimation in a hybrid training loop. Deeper neuro-fuzzy models add more representation layers. These systems are suited to low-dimensional control, fault detection, sensor fusion, and function approximation where linguistic rules provide a useful starting point. They are not a general solution for high-dimensional perception; grid partitioning of input space grows exponentially with the number of variables. Evaluation should track accuracy, rule count, readability, stability, and generalization, and should prune redundant rules or constrain membership functions to keep the model usable.

**Use it when:** You have useful fuzzy rules for a low-dimensional problem and data to refine them.

**Avoid it when:** Inputs are high-dimensional images or language, or readability must survive training.

**See also:** [Fuzzy Logic](#fuzzy-logic); [Neuro-Symbolic AI](#neuro-symbolic-ai); [Rule-Based System](#rule-based-system)

**Sources:** Jang, "ANFIS: Adaptive-Network-Based Fuzzy Inference System" (1993); Kosko, *Neural Networks and Fuzzy Systems* (1992).

<a id="semantic-parser"></a>
### Semantic Parser

**Family:** Symbolic AI › Language to structure  
**Maturity:** Established  
**Covers:** semantic parser, semantic parsing, natural language to logical form, meaning representation parser

**What it does:** Translates natural language into a machine-executable meaning representation such as a logical form, database query, program, or graph pattern.

**Improves:** Grounding language in a schema, exact execution over structured data, and checkable intermediate representations that reduce unsupported answers.

**Makes worse:** Coverage of ambiguity and paraphrase, dependence on annotated examples, and brittleness when the user's wording or schema differs from training data.

**Pros:**
- The output can be executed and checked instead of trusted as free text.
- Separates language understanding from database or solver semantics.

**Cons:**
- Schema linking, aggregation, and quantifier scope are frequent failure points.
- Building labeled data and keeping the parser aligned with schema changes is costly.

**Full description:** A semantic parser maps an utterance and a context, often including a schema, to a formal target. Historical approaches used grammars and combinatory categorial grammar; modern systems use sequence-to-sequence models or language models constrained to emit valid queries. The target is then executed by a SQL engine, graph database, logic engine, or program interpreter. Errors can occur at several stages: wrong entity or column linking, wrong aggregation, wrong join, or an ambiguous question that the parser resolves silently. Practical systems validate the generated query against the schema, enforce read-only permissions, and ask for clarification when confidence is low. Evaluation should use execution accuracy on held-out questions, not only exact match to one reference query, and should include paraphrase and unseen-schema tests. A semantic parser is a strong choice when exact answers matter and the domain has a stable structured store.

**Use it when:** Users ask questions over a structured database or knowledge graph and answers must come from exact queries.

**Avoid it when:** The task is open-ended, no stable schema exists, or a natural-language answer is enough without execution.

**See also:** [Program Synthesis](#program-synthesis); [Knowledge Base](#knowledge-base); [Neuro-Symbolic AI](#neuro-symbolic-ai)

**Sources:** Berant, Chou, Frostig & Liang, "Semantic Parsing on Freebase from Question-Answer Pairs" (2013); Kamath & Das, "A Survey on Semantic Parsing" (2019).

<a id="knowledge-graph-reasoner"></a>
### Knowledge Graph Reasoner

**Family:** Symbolic AI › Graph reasoning  
**Maturity:** Specialized  
**Covers:** knowledge graph reasoner, knowledge graph reasoning, link prediction, multi-hop graph reasoning, knowledge graph embedding

**What it does:** Infers missing links or answers queries over a knowledge graph by traversing paths, applying rules and constraints, or scoring entities and relations with learned embeddings.

**Improves:** Multi-hop question answering, recommendation, entity resolution, and use of structured facts that are not explicitly stored as a single record.

**Makes worse:** Sensitivity to graph incompleteness and noise, combinatorial path search, and reduced auditability when learned embeddings replace explicit paths.

**Pros:**
- Can combine exact graph paths with learned similarity for flexible reasoning.
- Symbolic paths provide evidence that a retrieval or answer can be checked.

**Cons:**
- Missing or wrong edges propagate directly into conclusions.
- Embedding-based link prediction is hard to audit and generalizes poorly to entirely new entities.

**Full description:** Symbolic graph reasoners use description-logic reasoning, Datalog rules, path queries, or graph algorithms such as personalized PageRank. Embedding methods score triples and perform link prediction, while graph neural networks propagate information along edges. Hybrid systems retrieve candidate paths or neighborhoods, then rerank them with a learned model or a language model. Two assumptions matter: the open-world assumption treats a missing edge as unknown, while the closed-world assumption treats it as false. Evaluation must avoid leakage from reverse edges or future timestamps and should test multi-hop queries separately from one-hop lookup. Practical safeguards include provenance on every edge, confidence scores, temporal splits, and path faithfulness checks so that a generated explanation matches the graph evidence. Measure link-prediction ranking quality, answer accuracy on held-out paths, latency, and calibration of confidence.

**Use it when:** A curated graph exists and questions need relationships or multi-hop facts that a simple lookup cannot answer.

**Avoid it when:** The graph is too incomplete or noisy, or the task needs open-ended reasoning outside the graph schema.

**See also:** [Knowledge Base](#knowledge-base); [Ontology](#ontology); [Semantic Parser](#semantic-parser)

**Sources:** Bordes, Usunier, Garcia-Durán, Westón & Yakhnenko, "Translating Embeddings for Modeling Multi-relational Data" (2013); Ji, Gao, Luo & Peng, "A Survey on Knowledge Graphs: Representation, Acquisition, and Applications" (2022).

<a id="breadth-first-search"></a>
### Breadth-First Search

**Family:** Search › Uninformed graph search  
**Maturity:** Established  
**Covers:** breadth-first search, BFS, level-order search, breadth-first traversal

**What it does:** Explores a search space level by level with a queue, expanding every state at depth d before any state at depth d + 1.

**Improves:** Completeness on finite branching graphs, shortest-path optimality when every step has the same cost, and simple behavior with clear guarantees.

**Makes worse:** Memory use, because the frontier can grow exponentially with depth, and time when the goal lies far from the start.

**Pros:**
- Finds a shortest solution when all steps have equal cost.
- Is complete when the reachable state space has finite branching and a solution exists.

**Cons:**
- Must keep a large frontier, which often runs out of memory before time runs out.
- Explores shallow regions exhaustively even when a heuristic could point elsewhere.

**Full description:** BFS uses a first-in, first-out queue of partial paths or states. It marks each generated state as visited, stores parent pointers for path reconstruction, and checks the goal when a node is generated or popped depending on whether a shortest path is required. For a branching factor `b` and solution depth `d`, time is `O(b^d)` and frontier memory is also exponential. On a finite graph with unit costs, the first goal popped has the fewest edges. If costs differ, BFS is not optimal; uniform-cost search is the weighted counterpart. Bidirectional BFS can reduce the search by growing frontiers from both ends. Use BFS for shortest unweighted paths, shallow puzzles, and graph reachability. Evaluate frontier size, not just runtime, and do not use BFS where depth or branching makes exponential memory impossible.

**Use it when:** You need a shortest unweighted path or the goal is likely shallow and the frontier fits in memory.

**Avoid it when:** The branching factor or depth is large, memory is tight, or edge costs differ.

**See also:** [Depth-First Search](#depth-first-search); [Iterative Deepening Search](#iterative-deepening-search); [Uniform-Cost Search and Dijkstra's Algorithm](#uniform-cost-search-and-dijkstras-algorithm)

**Sources:** Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020); Cormen, Leiserson, Rivest & Stein, *Introduction to Algorithms* (4th ed., 2022).

<a id="depth-first-search"></a>
### Depth-First Search

**Family:** Search › Uninformed graph search  
**Maturity:** Established  
**Covers:** depth-first search, DFS, depth-first traversal, backtracking search

**What it does:** Follows one branch as far as possible, using a stack or recursion, and backtracks to the most recent alternative when it cannot continue.

**Improves:** Memory efficiency, because the frontier is proportional to depth, and natural support for backtracking and constraint pruning.

**Makes worse:** Completeness and solution quality, because DFS can follow an infinite or very deep branch and does not prefer shallow solutions.

**Pros:**
- Uses only `O(bm)` memory for branching factor `b` and maximum depth `m`.
- Fits recursive implementations and backtracking over choices.

**Cons:**
- Can get trapped in a deep or cyclic branch and miss a shallow goal.
- Finds an arbitrary solution rather than a least-cost one.

**Full description:** DFS starts at the initial state and expands one child at a time until it reaches a dead end, a goal, or a depth limit, then returns to try another sibling. A visited set prevents cycles in graph search but changes the order in which duplicates are handled; a path-based cycle check keeps every alternative available. On infinite state spaces DFS is not complete, because one infinite branch can consume the entire budget. It is also not optimal even when it finds a goal. DFS is the skeleton for depth-limited search, iterative deepening, backtracking constraint solvers, and many planners. Child ordering, variable ordering, and pruning rules determine its practical speed. Use DFS when memory is the binding constraint, solutions are known to be deep, or constraint propagation prunes branches aggressively. Measure memory, the fraction of search spent on dead ends, and whether a depth limit or cycle policy is needed.

**Use it when:** Memory is limited and you can bound depth or rely on pruning to avoid bad branches.

**Avoid it when:** You need a shortest or shallowest solution, or the state space contains cycles or infinite branches.

**See also:** [Breadth-First Search](#breadth-first-search); [Iterative Deepening Search](#iterative-deepening-search); [Constraint Satisfaction Problem](#constraint-satisfaction-problem)

**Sources:** Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020); Cormen, Leiserson, Rivest & Stein, *Introduction to Algorithms* (4th ed., 2022).

<a id="iterative-deepening-search"></a>
### Iterative Deepening Search

**Family:** Search › Uninformed graph search  
**Maturity:** Established  
**Covers:** iterative deepening search, IDS, iterative deepening depth-first search, IDDFS

**What it does:** Runs depth-limited depth-first searches with limits 0, 1, 2, and so on until it finds a goal, combining DFS memory use with BFS-like coverage by depth.

**Improves:** Memory efficiency and completeness for finite branching, and it finds a shallowest solution without storing the whole breadth-first frontier.

**Makes worse:** Running time, because it re-expands upper levels of the tree many times, and it still does not handle weighted action costs directly.

**Pros:**
- Uses `O(bd)` memory for solution depth `d`, far less than breadth-first search.
- Is complete and returns a shallowest solution when all step costs are equal.

**Cons:**
- Recomputes nodes at earlier depths on every iteration.
- Has no natural optimality criterion when actions have different costs.

**Full description:** Iterative deepening performs a depth-limited DFS with a cutoff at limit `k`. If the search returns a goal, it stops; if every branch is cut off, it increments `k` and starts again. Most of the repeated work is near the deepest level, so for a large branching factor the overhead over one ideal depth-limited search is modest, though it is still real. Memory stays linear in depth because only the current path and pending siblings are kept. The method is complete when branching is finite and the goal depth is bounded. It is the basis for iterative deepening A* (IDA*), which adds a cost threshold and heuristic and is useful when memory is tight. Cycle checking, child ordering, and a transposition table can change performance. Use IDS when BFS would exhaust memory and the solution depth is unknown but not too large. Evaluate runtime, peak memory, and the cost of re-expanding expensive states.

**Use it when:** You need BFS-like guarantees under a tight memory budget and solution depth is unknown.

**Avoid it when:** State expansions are very expensive, edge costs vary, or a strong heuristic makes A* much cheaper.

**See also:** [Depth-First Search](#depth-first-search); [Breadth-First Search](#breadth-first-search); [A* Search](#a-star-search)

**Sources:** Korf, "Depth-First Iterative-Deepening: An Optimal Admissible Tree Search" (1985); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="uniform-cost-search-and-dijkstras-algorithm"></a>
### Uniform-Cost Search and Dijkstra's Algorithm

**Family:** Search › Optimal graph search  
**Maturity:** Established  
**Covers:** uniform-cost search, UCS, Dijkstra's algorithm, cheapest-first search

**What it does:** Expands the path or node with the lowest accumulated cost using a priority queue, so that with nonnegative edge costs the first goal removed from the queue is optimal.

**Improves:** Shortest-path optimality with additive costs, handling of variable action costs, and a clean algorithm for routing and weighted planning.

**Makes worse:** Memory use and exploration of large low-cost regions before reaching a goal, and correctness assumptions break when edges have negative costs.

**Pros:**
- Is optimal for nonnegative additive costs without needing a heuristic.
- One core algorithm serves both implicit search and shortest paths in graphs.

**Cons:**
- Stores a frontier proportional to explored nodes, and can be slow on very large graphs.
- Negative-weight edges are outside its guarantees.

**Full description:** Uniform-cost search keeps a priority queue ordered by path cost `g(n)`. It pops the cheapest node, skips entries that are outdated, and relaxes each outgoing edge by testing whether the path through the current node improves the stored cost of a neighbor. Dijkstra's algorithm is the same idea on an explicit graph, commonly used for road networks, network routing, and dependency costs. Testing for a goal when a node is popped, rather than when it is generated, is necessary for optimality. With a binary heap the usual bound is `O((V + E) log V)` when all reachable vertices are explored. A* adds a heuristic to focus the search; bidirectional Dijkstra can reduce the explored region on long routes. Negative edges require another algorithm unless costs can be reweighted. Evaluate memory, tie-breaking, and whether path cost is a faithful model of the real objective.

**Use it when:** Costs are nonnegative and additive, and you need a least-cost path or plan.

**Avoid it when:** The graph is huge and unguided Dijkstra would expand too much, or edge costs can be negative.

**See also:** [A* Search](#a-star-search); [Breadth-First Search](#breadth-first-search); [Trajectory Optimization](#trajectory-optimization)

**Sources:** Dijkstra, "A Note on Two Problems in Connexion with Graphs" (1959); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="a-star-search"></a>
### A* Search

**Family:** Search › Heuristic best-first search  
**Maturity:** Established  
**Covers:** A* search, A star, A*, admissible heuristic, consistent heuristic

**What it does:** Expands the node with the lowest estimated total cost `f(n) = g(n) + h(n)`, where `g` is cost so far and `h` estimates the remaining cost to the goal.

**Improves:** Optimality with a suitable heuristic while expanding fewer nodes than uniform-cost search, and a clean way to inject domain knowledge into search.

**Makes worse:** Memory use, because the frontier can still grow exponentially, and performance when a weak or badly scaled heuristic makes it behave like uniform-cost search.

**Pros:**
- Returns an optimal solution when the heuristic is admissible and graph-search conditions are handled correctly.
- Usually expands far fewer nodes than Dijkstra's algorithm on well-behaved problems.

**Cons:**
- Must store the frontier and may exhaust memory on large problems.
- Designing an admissible, consistent, and informative heuristic can be difficult.

**Full description:** A* orders nodes by `g(n) + h(n)`. A heuristic is admissible if it never overestimates the true remaining cost; with an admissible heuristic on a tree, the first goal reached is optimal. For graph search, a consistent heuristic that satisfies the triangle inequality lets A* avoid reopening closed nodes. If the heuristic is admissible but inconsistent, a closed node may need reopening when a cheaper path appears. Setting `h = 0` gives uniform-cost search; overweighting `h` in weighted A* trades optimality for speed. Heuristics often come from relaxed problems, straight-line distance, pattern databases, or learned estimators. When the heuristic is also used inside a planning or reasoning system, check that its cost scale matches the real objective. Evaluate solution cost, expanded nodes, peak memory, and behavior under deadline limits.

**Use it when:** You have an informative, safe heuristic and need an optimal path or plan with better focus than Dijkstra.

**Avoid it when:** No reliable heuristic exists, memory is very tight, or a bounded-suboptimal answer is acceptable and faster.

**See also:** [Greedy Best-First Search](#greedy-best-first-search); [Uniform-Cost Search and Dijkstra's Algorithm](#uniform-cost-search-and-dijkstras-algorithm); [Beam Search in Planning](#beam-search-in-planning)

**Sources:** Hart, Nilsson & Raphael, "A Formal Basis for the Heuristic Determination of Minimum Cost Paths" (1968); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="greedy-best-first-search"></a>
### Greedy Best-First Search

**Family:** Search › Heuristic best-first search  
**Maturity:** Established  
**Covers:** greedy best-first search, greedy search, heuristic-only best-first search

**What it does:** Expands the node that a heuristic estimates is closest to the goal, without including the cost already paid in the priority.

**Improves:** Speed when the heuristic is informative, quickly producing a solution in many search and planning problems.

**Makes worse:** Optimality and completeness on infinite spaces, because a misleading heuristic can draw search into a costly or endless branch.

**Pros:**
- Is simple and often finds a solution with far fewer expansions than uniform-cost search.
- Works with any heuristic and is easy to combine with a visited set or depth bound.

**Cons:**
- Can return a very expensive solution even when a cheaper one exists.
- A bad heuristic can cause dead ends, loops without safeguards, or massive exploration.

**Full description:** Greedy best-first search stores generated nodes in a priority queue ordered only by `h(n)`. It tends to follow the most promising-looking path toward the goal. In a finite graph with an explicit visited set, it eventually explores reachable states, but on an infinite state space a finite heuristic can still lead it down an infinite branch. It has no optimality guarantee. The method is useful when the goal is to find a feasible plan quickly and a heuristic from a relaxed problem, simulation, or learned model is reliable. Weighted A* with a large weight behaves similarly while offering some control over suboptimality. Practical concerns include duplicate states, tie-breaking, and the cost of computing `h`. Compare it against A* and beam search on success rate, solution cost, expanded nodes, and latency; do not report only runtime.

**Use it when:** Any feasible solution is useful and a cheap heuristic reliably points toward the goal.

**Avoid it when:** Solution cost matters, the heuristic may be misleading, or the state space has infinite branches.

**See also:** [A* Search](#a-star-search); [Beam Search in Planning](#beam-search-in-planning); [Breadth-First Search](#breadth-first-search)

**Sources:** Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020); Pearl, *Heuristics: Intelligent Search Strategies for Computer Problem Solving* (1984).

<a id="beam-search-in-planning"></a>
### Beam Search in Planning

**Family:** Search › Bounded heuristic search  
**Maturity:** Established  
**Covers:** beam search in planning, beam search, beam width, fixed-width heuristic search

**What it does:** Expands only the best `w` partial plans or states at each step, keeping a fixed-width beam and discarding the rest, where `w` is the beam width.

**Improves:** Predictable memory and time on very large search spaces, fast approximate planning, and parallel evaluation of candidate successors.

**Makes worse:** Completeness and optimality, because a narrow beam can discard the only path to a goal, and plan quality is sensitive to the scoring function.

**Pros:**
- Memory and work per step scale with beam width rather than the full frontier.
- Easy to combine with learned heuristics, language-model planners, or simulation scores.

**Cons:**
- Provides no optimality or completeness guarantee unless the beam covers every candidate.
- A scoring error early can remove every viable continuation.

**Full description:** Beam search generates successors for each candidate in the current beam, scores them, sorts them, and keeps the top `w`. In planning, candidates may be partial action sequences, partial plans, or states, and the score may come from a relaxed planning graph, a learned value model, or a heuristic over goal distance. A beam width of one becomes greedy hill climbing over sequences; larger widths improve diversity at higher cost. Without care, all beam entries converge to near-duplicates, so diversity scoring, deduplication, and successor variety matter. Beam search under a latency budget is an anytime, approximate method rather than an exact planner. It is related to the beam search used in text generation, but the planning version evaluates partial plans or states rather than token sequences. Evaluate success rate and plan cost across beam widths and scoring functions, and report the wall-clock budget alongside quality.

**Use it when:** Your search space is huge, an approximate plan is acceptable, and you can score partial progress reliably.

**Avoid it when:** Plans must be complete, optimal, or verified against hard constraints that a narrow beam might discard.

**See also:** [Greedy Best-First Search](#greedy-best-first-search); [Monte Carlo Tree Search](#monte-carlo-tree-search); [Hierarchical Task Network Planning](#hierarchical-task-network-planning)

**Sources:** Lowerre, *The Harpy Speech Recognition System* (1976); Ghallab, Nau & Traverso, *Automated Planning and Acting* (2016); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="monte-carlo-tree-search"></a>
### Monte Carlo Tree Search

**Family:** Search › Sampling-based planning  
**Maturity:** Established  
**Covers:** Monte Carlo tree search, MCTS, UCT, upper confidence bounds applied to trees, rollout, PUCT

**What it does:** Builds an asymmetric search tree by repeatedly selecting a promising node with a bandit rule, expanding it, estimating the outcome by simulation or a value model, and backing up the result.

**Improves:** Decision quality in huge, stochastic, or combinatorial spaces where a full game tree cannot be expanded, with anytime behavior that improves as the budget grows.

**Makes worse:** Stability, because estimates are noisy and depend on the simulator or value model, and efficiency in sparse-reward or poorly modeled domains.

**Pros:**
- Focuses computation on promising branches and can stop at any time.
- Handles stochastic transitions and very large branching factors better than plain minimax.

**Cons:**
- Needs many simulations for reliable action choices, and variance can dominate small budgets.
- Performance depends strongly on the tree policy, exploration constant, and learned priors.

**Full description:** Each iteration has four phases: selection, expansion, simulation or evaluation, and backpropagation. The tree policy often uses UCT, which selects a child by maximizing its average value plus an exploration term proportional to the square root of the log of the parent visit count divided by the child visit count. AlphaZero-style systems replace long random rollouts with learned policy priors and value estimates, and select with a PUCT variant. Backups update visit counts and value estimates along the path. MCTS is used in games, planning with simulators, combinatorial optimization, and search over candidate actions. Practical issues include parallel tree updates, transposition handling, stochastic outcomes, and evaluation against strong baselines at equal compute. Report win rate or return as a function of simulation budget, and test whether a learned value model or simulator bias creates blind spots.

**Use it when:** You have a simulator or value estimate, a large branching factor, and compute that can be spent adaptively.

**Avoid it when:** The dynamics are deterministic and a direct dynamic program is cheap, or the simulator is too inaccurate to trust.

**See also:** [Minimax](#minimax); [Beam Search in Planning](#beam-search-in-planning); [POMDP](#pomdp)

**Sources:** Coulom, "Efficient Selectivity and Backup Operators in Monte-Carlo Tree Search" (2006); Kocsis & Szepesvári, "Bandit Based Monte-Carlo Planning" (2006); Browne et al., "A Survey of Monte Carlo Tree Search Methods" (2012); Silver et al., "Mastering the Game of Go with Deep Neural Networks and Tree Search" (2016).

<a id="minimax"></a>
### Minimax

**Family:** Search › Adversarial search  
**Maturity:** Established  
**Covers:** minimax, minimax algorithm, adversarial search, zero-sum game tree search

**What it does:** Computes the value of a game state by assuming that one player maximizes the outcome and the opponent minimizes it, alternating choices through the game tree until terminal utilities are reached.

**Improves:** Exact optimal decisions in finite deterministic two-player zero-sum games with perfect information, and a clean foundation for pruning and game-playing systems.

**Makes worse:** Tractability, because the tree grows exponentially with depth and branching, and applicability when information is hidden, outcomes are stochastic, or utility is hard to define.

**Pros:**
- Gives an optimal decision in the modeled game with clear assumptions.
- Is simple to reason about and combines naturally with alpha-beta pruning.

**Cons:**
- Full search is impractical beyond small games without depth limits or pruning.
- Assumes a rational opponent, perfect information, and a fixed utility function.

**Full description:** At a MAX node, minimax takes the maximum value over children; at a MIN node, it takes the minimum. Terminal nodes carry utilities, and a depth-limited version applies an evaluation function at the cutoff. Minimax returns the value of the game under optimal play from both sides. In real games, depth limits cause horizon effects, where a position looks good only because bad consequences lie beyond the cutoff. Alpha-beta pruning returns the same root value as full minimax while skipping branches that cannot affect the result; move ordering determines how much is pruned. Chance nodes require expectiminimax, and imperfect information requires belief states or other methods. Minimax is used for small games, game-theoretic analysis, and as a reference for heuristic game agents. Evaluate decision quality against a baseline, node counts, search depth, and whether evaluation-function errors dominate.

**Use it when:** You have a small finite zero-sum perfect-information game and can compute terminal or cutoff values.

**Avoid it when:** The game is large, stochastic, partially observable, or not zero-sum, unless you extend the model appropriately.

**See also:** [Alpha-Beta Pruning](#alpha-beta-pruning); [Monte Carlo Tree Search](#monte-carlo-tree-search); [POMDP](#pomdp)

**Sources:** von Neumann & Morgenstern, *Theory of Games and Economic Behavior* (1944); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020); Knuth & Moore, "An Analysis of Alpha-Beta Pruning" (1975).

<a id="alpha-beta-pruning"></a>
### Alpha-Beta Pruning

**Family:** Search › Adversarial search  
**Maturity:** Established  
**Covers:** alpha-beta pruning, alpha-beta search, alpha cutoff, beta cutoff, alpha-beta efficiency

**What it does:** Tracks bounds on the best score each player can still guarantee during minimax search and skips branches that cannot change the final decision.

**Improves:** Search speed while preserving the same root value as minimax, with good move ordering often allowing roughly twice the search depth for the same work.

**Makes worse:** Benefit predictability, because poor move ordering prunes little, and implementation complexity around bounds and fail-soft or fail-hard behavior.

**Pros:**
- Returns the exact minimax decision while visiting fewer nodes.
- Is a standard optimization in game engines and planning search.

**Cons:**
- Still has exponential worst-case cost and cannot solve huge game trees alone.
- Speedups depend on move ordering and good bounds propagation.

**Full description:** Alpha is a lower bound on the value that MAX can already guarantee; beta is an upper bound on what MIN can hold MAX to. During search, if alpha becomes greater than or equal to beta at a node, the remaining children cannot affect the ancestor's choice, so they are pruned. With perfect move ordering, the search complexity drops from `O(b^d)` to about `O(b^(d/2))`, which effectively doubles the search depth at the same cost. Move ordering can use transposition tables, iterative deepening, principal variation search, killer moves, and history heuristics. Alpha-beta does not change the evaluation function or make the opponent model more realistic; it only removes irrelevant work. Combine it with depth limits and a static evaluation function, or use Monte Carlo tree search when the branching or depth is too large. Measure nodes visited, pruning rate, and playing strength at a fixed time budget.

**Use it when:** You are doing exact depth-limited minimax and can order moves well or search small trees.

**Avoid it when:** The game is too large for exact search, outcomes are stochastic, or information is hidden.

**See also:** [Minimax](#minimax); [Monte Carlo Tree Search](#monte-carlo-tree-search); [POMDP](#pomdp)

**Sources:** Knuth & Moore, "An Analysis of Alpha-Beta Pruning" (1975); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="pomdp"></a>
### POMDP

**Family:** Search › Planning under uncertainty  
**Maturity:** Specialized  
**Covers:** POMDP, partially observable Markov decision process, belief MDP, partially observable planning

**What it does:** Formalizes sequential decisions when the true state is hidden, so the agent maintains a belief distribution over possible states and uses observations to update it before choosing actions.

**Improves:** Principled planning under hidden state, sensor noise, and uncertainty, including the value of taking actions that gather information.

**Makes worse:** Computational tractability, because exact belief-space planning is hard and continuous beliefs are infinite objects, and model specification becomes demanding.

**Pros:**
- Models partial observability explicitly instead of pretending the state is known.
- Supports information-gathering actions and robust behavior under uncertainty.

**Cons:**
- Exact solution methods are impractical for large state spaces.
- Requires transition, observation, and reward models that are often hard to estimate.

**Full description:** A POMDP is defined by states, actions, a transition model, observations, an observation model, a reward function, and a discount factor. Because the agent cannot see the state directly, it tracks a belief `b(s)` over states. After taking action `a` and receiving observation `o`, it updates the belief with Bayes' rule, multiplying the prior prediction by the observation likelihood and normalizing. The resulting decision process is a belief-state MDP, but exact value iteration over continuous beliefs is generally intractable. Practical solvers use point-based value iteration, Monte Carlo tree search over histories such as POMCP, or approximate methods such as QMDP. POMDPs appear in robot localization, fault diagnosis, dialogue management, and maintenance planning. Evaluate policies against simulated hidden states, check belief calibration, and report performance across observation noise levels rather than only average reward.

**Use it when:** Hidden state and noisy observations change which action is best, and you can estimate a usable model.

**Avoid it when:** The state is effectively fully observed, the horizon is long and large, or no reliable observation model can be built.

**See also:** [Belief-State Planning](#belief-state-planning); [Monte Carlo Tree Search](#monte-carlo-tree-search); [Minimax](#minimax)

**Sources:** Kaelbling, Littman & Cassandra, "Planning and Acting in Partially Observable Stochastic Domains" (1998); Russell & Norvig, *Artificial Intelligence: A Modern Approach* (2020).

<a id="belief-state-planning"></a>
### Belief-State Planning

**Family:** Search › Planning under uncertainty  
**Maturity:** Specialized  
**Covers:** belief-state planning, belief-space planning, conformant planning, contingent planning

**What it does:** Searches over belief states, which are sets or distributions of possible world states, to find action sequences or policies that reach a goal despite hidden state and partial observations.

**Improves:** Robust plans under uncertainty, handling of hidden variables and sensor noise, and explicit branching on observations when information matters.

**Makes worse:** State-space size, which can grow exponentially as variables become uncertain, and plan complexity when every possible observation requires a branch.

**Pros:**
- Produces plans that account for several possible worlds instead of assuming one state.
- Can separate conformant plans that need no observations from contingent policies that use them.

**Cons:**
- Belief-space search is expensive in both time and memory.
- A wrong belief representation or sensor model can create false confidence.

**Full description:** In nondeterministic belief-state planning, a belief is a set of possible states; in probabilistic planning, it is a probability distribution. Conformant planning seeks an action sequence that reaches the goal in every possible initial state without observing anything. Contingent planning builds a policy tree that branches on observations, often using AND-OR search: an action node succeeds if all possible outcomes succeed, while an observation branch needs only the actual outcome path. Approximate methods represent beliefs with particles, determinize the problem, or combine belief tracking with Monte Carlo tree search. Belief-state planning is used in robot navigation, fault diagnosis, and robust workflow planning. The representation must preserve correlations between variables; factored beliefs help but complicate updates. Evaluate policy success across hidden states, worst-case performance, plan size, and whether observation assumptions hold in the real environment.

**Use it when:** The world is partially known, actions may have several outcomes, and a plan must work across those possibilities.

**Avoid it when:** The state is fully observable and deterministic, or the belief space is too large for the available solver.

**See also:** [POMDP](#pomdp); [Monte Carlo Tree Search](#monte-carlo-tree-search); [STRIPS and PDDL](#strips-and-pddl)

**Sources:** Kaelbling, Littman & Cassandra, "Planning and Acting in Partially Observable Stochastic Domains" (1998); Ghallab, Nau & Traverso, *Automated Planning and Acting* (2016).

<a id="strips-and-pddl"></a>
### STRIPS and PDDL

**Family:** Search › Classical planning representation  
**Maturity:** Established  
**Covers:** STRIPS planning, Stanford Research Institute Problem Solver, PDDL, Planning Domain Definition Language, action schema, precondition-effect model

**What it does:** Represents planning domains as logical facts and actions with preconditions and add or delete effects; PDDL is a standard language for writing such domains and problem instances.

**Improves:** Compact formal planning models, shared input for many planners, automated plan search, and checkable plan semantics.

**Makes worse:** Modeling effort, expressiveness limits of basic fragments, and search cost on combinatorial domains.

**Pros:**
- Gives planners a clean, declarative problem description and a reusable benchmark format.
- Plans can be checked independently against the action definitions.

**Cons:**
- Basic STRIPS cannot express numeric change, continuous time, or uncertainty directly.
- A small modeling error can produce a valid plan for the wrong problem.

**Full description:** In STRIPS, a state is a set of true positive facts, and an action schema has parameters, preconditions, an add list, and a delete list. Facts not mentioned by an effect keep their previous value, which is the frame assumption. PDDL generalizes this with typed objects, predicates, parameters, numeric fluents, conditional effects, derived predicates, durative actions, constraints, and preferences. Planners search the state space using forward search, backward regression, partial-order planning, or heuristic search. Common heuristics come from deleting negative preconditions and solving a relaxed problem. PDDL is the common input language for planning competitions and many research planners. When using it in a larger AI system, validate the plan with an independent checker, test the domain against hand-built edge cases, and keep the model separate from any model-generated suggestions. For continuous motion, combine task planning with trajectory optimization.

**Use it when:** The task is discrete, actions have clear preconditions and effects, and a planner can search over symbolic states.

**Avoid it when:** The problem is dominated by continuous dynamics, real-time control, or vague goals that cannot be formalized cleanly.

**See also:** [Hierarchical Task Network Planning](#hierarchical-task-network-planning); [A* Search](#a-star-search); [Trajectory Optimization](#trajectory-optimization)

**Sources:** Fikes & Nilsson, "STRIPS: A New Approach to the Application of Theorem Proving to Problem Solving" (1971); McDermott et al., "PDDL—The Planning Domain Definition Language" (1998); Ghallab, Nau & Traverso, *Automated Planning and Acting* (2016).

<a id="hierarchical-task-network-planning"></a>
### Hierarchical Task Network Planning

**Family:** Search › Hierarchical planning  
**Maturity:** Specialized  
**Covers:** HTN, hierarchical task network planning, hierarchical planning, compound tasks, primitive tasks, planning methods

**What it does:** Decomposes high-level compound tasks into subtasks using domain methods until only primitive actions remain, respecting ordering and constraint conditions.

**Improves:** Encoding of expert procedural knowledge, reuse of known decompositions, and planning at several levels of abstraction.

**Makes worse:** Flexibility and completeness, because the chosen decomposition methods may miss valid plans, and authoring a good method library takes effort.

**Pros:**
- Scales to structured domains where a goal-level planner would face a huge search space.
- Captures how tasks are normally done, not only what goal to achieve.

**Cons:**
- Search over decompositions can still branch heavily.
- A method library may be incomplete or badly suited to novel situations.

**Full description:** An HTN planner starts with a task network: a set of tasks plus constraints on their order. Compound tasks are reduced by methods, which have preconditions and specify subtasks with additional constraints. Primitive tasks correspond to executable actions with effects. The planner chooses an unexpanded task, selects an applicable method, replaces the task with its decomposition, and backtracks when constraints fail. Partial-order planning leaves independent tasks unordered until constraints require an order. HTN planning is useful in logistics, game AI, workflow composition, and robot task planning because human experts often know standard procedures. It can be more efficient than classical planning but less general, since it depends on the supplied methods. Hybrid systems use HTN for routine decomposition and classical planning for subgoals. Evaluate plan validity, planning time, method coverage, and performance when the task library is incomplete.

**Use it when:** Experts can describe reusable procedures and the domain has a strong hierarchical structure.

**Avoid it when:** Goals are novel and open-ended, the method library is unreliable, or complete optimal planning is required.

**See also:** [STRIPS and PDDL](#strips-and-pddl); [Beam Search in Planning](#beam-search-in-planning); [Trajectory Optimization](#trajectory-optimization)

**Sources:** Erol, Hendler & Nau, "HTN Planning: Complexity and Expressivity" (1994); Ghallab, Nau & Traverso, *Automated Planning and Acting* (2016).

<a id="d-star-and-d-star-lite"></a>
### D-Star and D-Star Lite

**Family:** Search › Incremental path planning  
**Maturity:** Specialized  
**Covers:** D*, D* Lite, Dynamic A*, Dynamic A* Lite, incremental heuristic search, replanning

**What it does:** Maintains and repairs a shortest-path search when edge costs change or new obstacles appear, reusing earlier work instead of planning from scratch after every map update.

**Improves:** Replanning speed in dynamic environments, robot navigation when the map is revealed online, and efficiency after small local changes.

**Makes worse:** Implementation complexity, memory for stored search values, and performance when changes are large or the heuristic is weak.

**Pros:**
- Much cheaper than full replanning for small map corrections.
- Designed for mobile robots that discover obstacles while moving.

**Cons:**
- Correct implementation is more intricate than A*.
- Worst-case behavior can still be expensive, and assumptions about what is known must be stated carefully.

**Full description:** D* (Dynamic A*) searches for a path through a partially known grid or graph. It tracks cost estimates, expands states, and when new information changes edge costs or blocks a route, it repairs only the affected part of the search. D* Lite builds on Lifelong Planning A* and is often simpler and faster: it stores `g` values and one-step lookahead `rhs` values, maintains a priority queue of inconsistent states, and updates keys when affected edges change. It is commonly used with a robot that plans from its current position toward a goal, moves, observes new obstacles, and replans locally. The key assumptions are a known goal, a graph whose edge costs can be updated, and nonnegative costs. For partially observable settings with probabilistic uncertainty, use a POMDP-style belief planner. Evaluate total planning time across a sequence of map updates, path cost, and memory, not only single-plan time.

**Use it when:** The graph or map changes incrementally and full replanning after every change is too slow.

**Avoid it when:** The environment changes globally and unpredictably, or a simple A* replan already meets the latency budget.

**See also:** [A* Search](#a-star-search); [Belief-State Planning](#belief-state-planning); [Trajectory Optimization](#trajectory-optimization)

**Sources:** Stentz, "Optimal and Efficient Path Planning for Partially-Known Environments" (1994); Koenig & Likhachev, "D* Lite" (2002).

<a id="trajectory-optimization"></a>
### Trajectory Optimization

**Family:** Search › Continuous planning and control  
**Maturity:** Established  
**Covers:** trajectory optimization, optimal control, direct trajectory optimization, collocation, shooting methods, differential dynamic programming

**What it does:** Finds a sequence of states and controls that minimizes a cost while satisfying system dynamics and constraints over a time horizon.

**Improves:** High-quality continuous control, smooth motion, explicit handling of actuator limits and obstacles, and direct optimization of a physical objective.

**Makes worse:** Global optimality and reliability, because most formulations are nonconvex, and it depends on an accurate dynamics model and a good initial guess.

**Pros:**
- Handles continuous states, controls, and constraints that symbolic planners cannot represent well.
- Can be used inside receding-horizon control for robotics and vehicles.

**Cons:**
- Can converge to poor local optima or fail from a bad initial trajectory.
- Real-time use requires fast solvers and careful constraint handling.

**Full description:** A trajectory optimization problem typically minimizes a sum of stage costs and a terminal cost subject to `x[k+1] = f(x[k], u[k])` and constraints on states and controls. Shooting methods optimize controls and simulate the states forward; direct collocation treats both states and controls as decision variables and adds defect constraints. The resulting nonlinear program is solved by sequential quadratic programming, interior-point methods, or specialized algorithms such as iterative LQR and differential dynamic programming. Obstacle avoidance, contact, and actuator limits can be included explicitly, though contact introduces nonsmooth behavior. In robotics, a planner may choose a route and a trajectory optimizer smooths and times it; model predictive control repeats the optimization as the system moves. Evaluate constraint satisfaction, cost, solve time, robustness to model error, and behavior from varied initial guesses.

**Use it when:** You have a dynamics model and need smooth continuous control or motion that respects physical limits.

**Avoid it when:** The dynamics are unknown or highly stochastic, the horizon is long and discrete, or you cannot verify the model or solver output.

**See also:** [STRIPS and PDDL](#strips-and-pddl); [A* Search](#a-star-search); [POMDP](#pomdp)

**Sources:** Betts, *Practical Methods for Optimal Control and Estimation Using Nonlinear Programming* (2nd ed., 2010); Tassa, Mansard & Todorov, "Control-Limited Differential Dynamic Programming" (2014).

<a id="bayesian-optimization"></a>
### Bayesian Optimization

**Family:** Search › Black-box optimization  
**Maturity:** Established  
**Covers:** Bayesian optimization, BO, Gaussian-process optimization, surrogate-based optimization, acquisition function

**What it does:** Optimizes an expensive black-box function by fitting a probabilistic surrogate model to evaluated points and choosing the next point with an acquisition function that trades off predicted improvement against uncertainty.

**Improves:** Sample efficiency on costly evaluations, such as hyperparameter tuning, materials experiments, and simulations, and provides uncertainty-aware search with noisy observations.

**Makes worse:** Scaling to high-dimensional or mostly categorical spaces, surrogate fitting cost, and performance when the kernel or prior is badly chosen.

**Pros:**
- Often finds good configurations in far fewer evaluations than random or grid search.
- Explicitly balances exploration and exploitation and can handle observation noise.

**Cons:**
- Gaussian-process surrogates usually scale poorly in the number of observations.
- High-dimensional, discrete, and constrained problems need special models and acquisition strategies.

**Full description:** A surrogate model, often a Gaussian process, gives a posterior mean and uncertainty for every candidate point. An acquisition function such as expected improvement, upper confidence bound, or probability of improvement decides where to evaluate next. After observing the result, the surrogate is updated and the loop repeats. Gaussian-process optimization is Bayesian optimization with a Gaussian process surrogate; tree-based surrogates are common for categorical hyperparameters. Practical variants add trust regions for high-dimensional search, batch acquisition for parallel experiments, multi-fidelity evaluations, and constraints for infeasible regions. Typical uses are hyperparameter optimization, automated experiment design, and simulation-based engineering. The reported cost should include surrogate fitting and acquisition optimization, not just the number of expensive calls. Compare against random search and local search, and check sensitivity to the kernel, noise model, and search-space scaling.

**Use it when:** Each evaluation is expensive, the input dimension is modest, and a few dozen to a few hundred evaluations are affordable.

**Avoid it when:** Evaluations are cheap, the space is very high-dimensional or mostly categorical, or a reliable surrogate cannot be fitted.

**See also:** [Hyperparameter Optimization](#hyperparameter-optimization); [Random Search](#random-search); [Evolutionary Algorithm](#evolutionary-algorithm)

**Sources:** Shahriari, Swersky, Wang, Adams & de Freitas, "Taking the Human Out of the Loop: A Review of Bayesian Optimization" (2016); Rasmussen & Williams, *Gaussian Processes for Machine Learning* (2006); Snoek, Larochelle & Adams, "Practical Bayesian Optimization of Machine Learning Algorithms" (2012).

<a id="evolutionary-algorithm"></a>
### Evolutionary Algorithm

**Family:** Optimization › Evolutionary methods  
**Maturity:** Established  
**Covers:** evolutionary algorithm, EA, evolutionary computation, population-based metaheuristic

**What it does:** Maintains a population of candidate solutions and repeatedly selects, recombines, and mutates them so that fitter traits become more common over generations.

**Improves:** Derivative-free search over non-differentiable, multimodal, discrete, or mixed search spaces, with easy parallelism and useful diversity across candidates.

**Makes worse:** Sample efficiency, because many candidate evaluations are usually needed, and reproducibility when selection noise or randomness dominates small populations.

**Pros:**
- Requires only a fitness signal, not gradients or a differentiable model.
- Explores several regions of a search space at once and adapts to discrete representations.

**Cons:**
- Can be expensive when each fitness evaluation is slow.
- Has no general convergence guarantee and needs careful tuning and repeated seeds.

**Full description:** An evolutionary algorithm represents candidates in a genotype, evaluates them with a fitness function, and applies selection, variation, and replacement. Selection favors higher fitness but often keeps randomness so the population does not collapse too early. Crossover combines parts of two parents; mutation introduces new variation; replacement decides which offspring survive. Elitism preserves the best solution found so far. The family includes genetic algorithms, genetic programming, evolution strategies, differential evolution, and related population methods. Evolutionary search is most useful when the objective is a black box, is noisy, or contains discontinuities and local optima that defeat gradient methods. Practical concerns include representation design, population size, selection pressure, and premature convergence. Evaluate best-so-far quality against the number of evaluations, variance across random seeds, and wall-clock cost including simulation or training.

**Use it when:** The objective is a black box or poorly suited to gradients and you can evaluate many candidates in parallel.

**Avoid it when:** Evaluations are very expensive and a sample-efficient surrogate method is available, or the search space has a strong differentiable structure.

**See also:** [Genetic Algorithm](#genetic-algorithm); [Evolution Strategies](#evolution-strategies); [CMA-ES](#cma-es)

**Sources:** Eiben & Smith, *Introduction to Evolutionary Computing* (2nd ed., 2015); Bäck, Fogel & Michalewicz, *Evolutionary Computation 1: Basic Algorithms and Operators* (2000).

<a id="genetic-algorithm"></a>
### Genetic Algorithm

**Family:** Optimization › Evolutionary methods  
**Maturity:** Established  
**Covers:** genetic algorithm, GA, binary genetic algorithm, crossover, mutation, selection, elitism

**What it does:** Encodes candidate solutions as chromosomes, usually bitstrings, permutations, or real vectors, and evolves a population using selection, crossover, and mutation.

**Improves:** Derivative-free search on discrete or combinatorial problems, broad exploration of the search space, and easy parallel evaluation of individuals.

**Makes worse:** Evaluation cost, convergence reliability, and fine-grained local optimization, because crossover can disrupt good partial solutions and selection can eliminate diversity too early.

**Pros:**
- Is simple to implement and works with arbitrary black-box fitness functions.
- Naturally supports permutations, schedules, and other non-continuous representations.

**Cons:**
- Needs many fitness evaluations and careful encoding design.
- Can converge prematurely to a mediocre solution without diversity controls.

**Full description:** A genetic algorithm initializes a population of chromosomes, evaluates fitness, selects parents by methods such as tournament, rank, or fitness-proportionate selection, and produces children with crossover and mutation. Crossover exchanges segments; mutation flips bits, swaps elements, or perturbs values depending on the encoding. Generational algorithms replace the whole population; steady-state algorithms replace a few individuals. Elitism carries the best solutions forward. Encoding is central: a permutation for routing needs order-preserving crossover, while a real-valued problem may work better with specialized variation or an evolution strategy. Genetic algorithms are used for scheduling, feature selection, network design, and combinatorial optimization. Hybrid memetic methods apply local search to offspring. Use multiple seeds, report variance, track population diversity, and compare against simpler search methods under the same evaluation budget.

**Use it when:** The problem has a natural chromosome encoding and a fitness function that is cheap enough to evaluate many times.

**Avoid it when:** Fitness evaluations are costly and structured gradient or surrogate methods are available, or when a single local search already solves the problem.

**See also:** [Evolutionary Algorithm](#evolutionary-algorithm); [Genetic Programming](#genetic-programming); [CMA-ES](#cma-es)

**Sources:** Holland, *Adaptation in Natural and Artificial Systems* (1975); Goldberg, *Genetic Algorithms in Search, Optimization, and Machine Learning* (1989).

<a id="genetic-programming"></a>
### Genetic Programming

**Family:** Optimization › Evolutionary methods  
**Maturity:** Specialized  
**Covers:** genetic programming, GP, tree-based genetic programming, symbolic regression, expression trees

**What it does:** Evolves executable programs or expression trees by selecting, recombining, and mutating code fragments and scoring them on how well they satisfy a task or fit data.

**Improves:** Automatic discovery of symbolic models and formulas, interpretable expressions, and search when no functional form or gradient is available.

**Makes worse:** Program size, evaluation cost, overfitting, and safety when the evolved programs are executed without constraints.

**Pros:**
- Can produce readable mathematical expressions that describe a discovered relationship.
- Does not assume a fixed model form, so it can fit nonlinear structure directly.

**Cons:**
- Tends to produce bloated programs unless complexity is penalized.
- Requires many evaluations and can overfit small datasets.

**Full description:** In tree-based genetic programming, a candidate is an expression tree whose leaves come from a terminal set (variables and constants) and whose internal nodes come from a function set (arithmetic operations, conditionals, or domain-specific primitives). Crossover swaps subtrees between parents; mutation changes a node, a subtree, or a terminal. Fitness measures error on training data, sometimes plus a parsimony penalty that favors smaller programs. Genetic programming has been used for symbolic regression, control policies, feature construction, and program repair. The main failure is bloat: trees grow larger without improving out-of-sample performance. Use validation data, limit tree depth or node count, simplify expressions after evolution, and run in a sandbox if the programs can execute arbitrary operations. Evaluate held-out error, expression size, and variance across runs; do not present a discovered formula as causal without external evidence.

**Use it when:** You want an inspectable symbolic model and have enough data and compute to search over expression structures.

**Avoid it when:** The data are large and noise-dominated, generated programs would be unsafe to run, or a simpler regression model performs comparably.

**See also:** [Genetic Algorithm](#genetic-algorithm); [Evolutionary Algorithm](#evolutionary-algorithm); [Program Synthesis](#program-synthesis)

**Sources:** Koza, *Genetic Programming: On the Programming of Computers by Means of Natural Selection* (1992); Poli, Langdon & McPhee, *A Field Guide to Genetic Programming* (2008).

<a id="evolution-strategies"></a>
### Evolution Strategies

**Family:** Optimization › Evolutionary methods  
**Maturity:** Specialized  
**Covers:** evolution strategies, ES, (mu, lambda)-ES, (mu + lambda)-ES, natural evolution strategies

**What it does:** Optimizes continuous parameters by sampling offspring from a distribution around parents, selecting the fittest candidates, and updating the distribution's mean, step size, or covariance.

**Improves:** Black-box continuous optimization, parallel scaling, and search on noisy or non-differentiable objectives where only a fitness value is available.

**Makes worse:** Sample efficiency in high-dimensional parameter spaces and reliability on deceptive landscapes, because progress depends on random sampling rather than gradient information.

**Pros:**
- Works with any fitness function and parallelizes naturally across offspring.
- Simple selection schemes are easy to implement and analyze.

**Cons:**
- Often needs many evaluations, especially for large parameter vectors.
- Step size and search-distribution settings strongly affect success.

**Full description:** An evolution strategy samples `λ` offspring from a search distribution, usually a Gaussian with mean `m` and covariance or step size, evaluates them, and forms the next generation from the best. Comma selection uses only offspring; plus selection keeps the best parents as well. Recombination can mix parent parameters, and adaptation rules adjust the global step size. Natural evolution strategies estimate a search gradient from fitness rankings. Evolution strategies are used for continuous policy search, aerodynamic design, and optimization of non-differentiable simulators. Their scaling depends heavily on the parameterization: a diagonal or low-dimensional search distribution is cheap but ignores correlations, while a full covariance model can learn them. Evaluate performance as a function of the number of environment rollouts or function calls, inspect variance across seeds, and compare against gradient-based or Bayesian alternatives.

**Use it when:** You have a continuous black-box objective, parallel evaluation capacity, and relatively modest parameter dimension.

**Avoid it when:** Gradients are available and reliable, or the parameter dimension is so large that sampling is hopelessly inefficient.

**See also:** [CMA-ES](#cma-es); [Evolutionary Algorithm](#evolutionary-algorithm); [Differential Evolution](#differential-evolution)

**Sources:** Beyer & Schwefel, "Evolution Strategies – A Comprehensive Introduction" (2002); Salimans, Ho, Chen, Sidor & Sutskever, "Evolution Strategies as a Scalable Alternative to Reinforcement Learning" (2017).

<a id="cma-es"></a>
### CMA-ES

**Family:** Optimization › Evolutionary methods  
**Maturity:** Specialized  
**Covers:** CMA-ES, covariance matrix adaptation evolution strategy, IPOP-CMA-ES, separable CMA-ES

**What it does:** Adapts a Gaussian search distribution's mean, step size, and full covariance matrix so that the population learns correlations and scaling between continuous optimization variables.

**Improves:** Derivative-free optimization of non-separable, ill-conditioned, or multimodal continuous functions, with strong performance on moderate-dimensional benchmarks.

**Makes worse:** Scaling to high dimensions, because maintaining and factoring the covariance matrix costs quadratic memory and cubic time per iteration on top of the number of evaluations.

**Pros:**
- Learns variable dependencies and is largely invariant to order-preserving transformations.
- Rank-based selection makes it robust to noise and to monotone changes in fitness scaling.

**Cons:**
- Full covariance makes each generation expensive beyond moderate dimensions.
- Needs many function evaluations and has no general global-optimality guarantee.

**Full description:** CMA-ES samples `λ` candidates from a multivariate Gaussian with mean `m` and covariance proportional to `C`. It ranks candidates by fitness, updates the mean as a weighted average of the best, adapts the global step size using cumulative step-size adaptation, and updates `C` with rank-one and rank-`μ` terms before eigendecomposition. Restart variants such as IPOP increase the population size when a run converges, which helps on multimodal landscapes. Separable or diagonal variants trade some correlation modeling for speed in high dimensions. The method is popular for continuous black-box tasks, policy search, controller tuning, and adversarial input search. It is easy to parallelize because the offspring in a generation are independent. Evaluate best-so-far fitness against function evaluations, wall-clock time, dimension, and restart policy. On expensive objectives, combine it with a surrogate or reduce the dimension first.

**Use it when:** You have a continuous black-box objective of moderate dimension and can evaluate candidates in parallel.

**Avoid it when:** The dimension is very high, each evaluation is very expensive, or the space is mostly discrete.

**See also:** [Evolution Strategies](#evolution-strategies); [Evolutionary Algorithm](#evolutionary-algorithm); [Bayesian Optimization](#bayesian-optimization)

**Sources:** Hansen & Ostermeier, "Completely Derandomized Self-Adaptation in Evolution Strategies" (2001); Hansen, "The CMA Evolution Strategy: A Tutorial" (2016).

<a id="differential-evolution"></a>
### Differential Evolution

**Family:** Optimization › Evolutionary methods  
**Maturity:** Specialized  
**Covers:** differential evolution, DE, DE/rand/1/bin, difference vectors, trial vector

**What it does:** Evolves real-valued candidate vectors by adding the scaled difference of two population members to a third, crossing the mutant with the target, and keeping the fitter of the two.

**Improves:** Simple global optimization over continuous, non-differentiable, or multimodal objectives with few tuning parameters.

**Makes worse:** Convergence speed on expensive or high-dimensional problems and reliability when the population loses diversity or control parameters are poorly chosen.

**Pros:**
- Has a compact algorithm and naturally adapts step sizes from the spread of the population.
- Requires no gradients and handles continuous variables directly.

**Cons:**
- Can stagnate or converge prematurely on deceptive or rotated landscapes.
- Needs many function evaluations and careful handling of constraints.

**Full description:** For each target vector `x_i`, differential evolution selects distinct population members `a`, `b`, and `c`, forms a mutant `v = x_a + F(x_b - x_c)`, and performs crossover with probability `CR` to produce a trial vector `u`. If `u` is at least as fit as `x_i`, it replaces the target in the next generation. The scale factor `F` and crossover rate `CR` control exploration and mixing. Variants differ in how parents are chosen, including best-so-far strategies, and adaptive versions update `F` and `CR` online. Constraints can be handled by penalties, repair, or feasibility rules. Differential evolution is used for engineering design, parameter fitting, and continuous optimization where gradients are unavailable. Evaluate across random seeds, function-evaluation budgets, and dimensions; compare against CMA-ES and particle swarm optimization, and add local search or surrogates when evaluations are costly.

**Use it when:** The objective is continuous and black-box, the dimension is modest, and a simple population method fits the budget.

**Avoid it when:** Evaluations are very expensive, the problem is high-dimensional and rotated, or constraints require exact feasibility.

**See also:** [Genetic Algorithm](#genetic-algorithm); [CMA-ES](#cma-es); [Particle Swarm Optimization](#particle-swarm-optimization)

**Sources:** Storn & Price, "Differential Evolution – A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces" (1997); Das & Suganthan, "Differential Evolution: A Survey of the State-of-the-Art" (2011).

<a id="particle-swarm-optimization"></a>
### Particle Swarm Optimization

**Family:** Optimization › Swarm intelligence  
**Maturity:** Specialized  
**Covers:** particle swarm optimization, PSO, swarm intelligence, personal best, global best, inertia weight

**What it does:** Moves a swarm of candidate solutions through a continuous search space, with each particle's velocity pulled toward its own best position and the best positions found by its neighbors or the swarm.

**Improves:** Simple continuous optimization, quick early progress on smooth landscapes, easy parallelization, and no need for gradients.

**Makes worse:** Reliability on multimodal or high-dimensional problems, because particles can collapse into one basin, and handling of discrete or constrained domains.

**Pros:**
- Has few parameters and a compact update rule.
- Particles share information, so good regions can attract the swarm quickly.

**Cons:**
- Can converge prematurely and stall far from a good solution.
- Performance depends on topology, inertia, and velocity limits, with no strong guarantees.

**Full description:** Each particle has a position, velocity, personal best, and a neighborhood best. Its velocity update combines inertia from the previous velocity with attraction toward the personal and group bests; the position then moves by the velocity. The inertia weight and acceleration coefficients control how much the swarm explores versus exploits. Global-best topology converges quickly, while ring or local-best topologies preserve more diversity. Constriction-factor variants improve stability. Particle swarm optimization has been used for engineering design, feature selection, and controller tuning. It is not well suited to mixed discrete spaces without redesigning the update rule, and it can stall on rotated, ill-conditioned landscapes. Use multiple runs, report median and spread, test parameter sensitivity, and compare against differential evolution or CMA-ES under the same evaluation budget.

**Use it when:** You want a fast, simple continuous optimizer for a modest-dimensional black-box problem and can tolerate variable results.

**Avoid it when:** You need reliable convergence on hard high-dimensional or multimodal objectives, or the variables are mostly discrete.

**See also:** [Differential Evolution](#differential-evolution); [Evolutionary Algorithm](#evolutionary-algorithm); [Simulated Annealing](#simulated-annealing)

**Sources:** Kennedy & Eberhart, "Particle Swarm Optimization" (1995); Clerc & Kennedy, "The Particle Swarm—Explosion, Stability, and Convergence in a Multidimensional Complex Space" (2002).

<a id="simulated-annealing"></a>
### Simulated Annealing

**Family:** Optimization › Local search  
**Maturity:** Established  
**Covers:** simulated annealing, SA, temperature schedule, Metropolis acceptance, thermodynamic annealing

**What it does:** Proposes small random changes to a current solution and accepts worse changes with a probability that decreases as a temperature parameter falls, allowing early escapes from local optima.

**Improves:** Global optimization on discrete or continuous landscapes with many local optima, simple implementation, anytime behavior, and easy addition of domain-specific moves.

**Makes worse:** Runtime and tuning, because a good cooling schedule is essential, and parallel efficiency when moves are sequential.

**Pros:**
- Is simple, general, and often effective on combinatorial scheduling and routing problems.
- Early high-temperature moves escape local optima that trap plain hill climbing.

**Cons:**
- Results depend strongly on the cooling schedule and move operator.
- Theoretical convergence guarantees require impractically slow cooling, and there is no guarantee at a fixed budget.

**Full description:** Simulated annealing starts with a current solution and a temperature `T`. It generates a neighbor and accepts it immediately if it is better; if it is worse, it accepts with probability `exp(Δ/T)`, where `Δ` is the change in objective. The temperature is reduced on a schedule, such as geometric cooling `T ← αT`, until a stopping budget is reached. At high temperature the search wanders broadly; at low temperature it behaves like local search. Replica exchange or parallel tempering runs several temperatures and swaps states to improve mixing. Applications include VLSI placement, traveling-salesperson search, scheduling, and spin-glass optimization. Good move design is often more important than the schedule. Evaluate best solution against iteration budget, try several schedules and seeds, and combine with restarts or a local optimizer for final refinement.

**Use it when:** You have a combinatorial landscape with natural local moves and can afford many cheap evaluations.

**Avoid it when:** Evaluations are expensive, the search space is continuous and high-dimensional without a good move operator, or a deterministic solver is available.

**See also:** [Ant Colony Optimization](#ant-colony-optimization); [Genetic Algorithm](#genetic-algorithm); [Particle Swarm Optimization](#particle-swarm-optimization)

**Sources:** Kirkpatrick, Gelatt & Vecchi, "Optimization by Simulated Annealing" (1983); Metropolis, Rosenbluth, Rosenbluth, Teller & Teller, "Equation of State Calculations by Fast Computing Machines" (1953).

<a id="ant-colony-optimization"></a>
### Ant Colony Optimization

**Family:** Optimization › Swarm intelligence  
**Maturity:** Specialized  
**Covers:** ant colony optimization, ACO, ant system, pheromone trail, MAX-MIN ant system, ant colony system

**What it does:** Constructs candidate solutions step by step with artificial ants that choose moves using pheromone trails and a heuristic, then reinforces trails on good solutions while evaporation weakens old trails.

**Improves:** Constructive combinatorial optimization, routing and scheduling problems, and parallel exploration that combines domain heuristics with learned trail information.

**Makes worse:** Runtime on large instances, parameter tuning, and convergence reliability when pheromone trails stagnate on one suboptimal structure.

**Pros:**
- Builds feasible solutions incrementally, which fits routing and sequencing constraints well.
- Pheromone updates provide a simple memory of what worked across iterations.

**Cons:**
- Needs many iterations and can be slower than specialized solvers on structured instances.
- Parameters such as evaporation rate, pheromone strength, and heuristic weight need tuning.

**Full description:** In the Ant System, each artificial ant builds a solution by repeatedly choosing a component with probability influenced by the pheromone level raised to `α` and a heuristic desirability raised to `β`. When a tour or schedule is complete, the ant deposits pheromone on its chosen edges in proportion to solution quality, and existing pheromone evaporates by a factor. Elitist and MAX-MIN variants strengthen the best solutions and bound pheromone levels to avoid stagnation; the Ant Colony System uses local updates and different transition rules. ACO has been applied to the traveling salesperson problem, vehicle routing, network design, and scheduling. It is a constructive metaheuristic rather than an exact method. Evaluate solution quality against runtime and iterations, tune parameters on representative instances, add restarts or diversity when trails stagnate, and compare with local search and mixed-integer solvers on the same problem sizes.

**Use it when:** The problem has a natural step-by-step construction rule and a heuristic that can guide ants toward feasible solutions.

**Avoid it when:** A strong exact solver is available for the instance size, or the problem is continuous, dynamic, and latency-sensitive.

**See also:** [Simulated Annealing](#simulated-annealing); [Genetic Algorithm](#genetic-algorithm); [Particle Swarm Optimization](#particle-swarm-optimization)

**Sources:** Dorigo, Maniezzo & Colorni, "Ant System: Optimization by a Colony of Cooperating Agents" (1996); Dorigo & Stützle, *Ant Colony Optimization* (2004).

<a id="hyperparameter-optimization"></a>
### Hyperparameter Optimization

**Family:** Optimization › Model selection  
**Maturity:** Established  
**Covers:** hyperparameter optimization, hyperparameter tuning, HPO, automated model selection, AutoML hyperparameter search

**What it does:** Searches over settings that control training or model behavior, such as learning rate, regularization strength, depth, or batch size, by evaluating candidates under a fixed budget and validation protocol.

**Improves:** Model quality, reproducibility, and fair comparison of configurations, and it can reveal interactions that manual tuning misses.

**Makes worse:** Compute cost, experiment complexity, and the risk of overfitting the validation set or leaking test information into selection.

**Pros:**
- Replaces ad hoc tuning with a recorded, repeatable search procedure.
- Can find large quality gains when the default configuration is poor.

**Cons:**
- Many trials are expensive, and search can consume more compute than a single final training run.
- Picking the best of many noisy validation runs biases the reported score upward.

**Full description:** Hyperparameter optimization has four design choices: the search space, the objective, the budget, and the search strategy. The search space declares each hyperparameter's type and range, often on a log scale for learning rates. The objective is a validation metric with a fixed evaluation protocol. Search strategies include grid search, random search, Bayesian optimization, bandit methods such as successive halving and Hyperband, evolutionary population training, and early-stopping policies. A robust workflow uses nested cross-validation or a separate final test set, multiple seeds for noisy metrics, and experiment tracking that records every trial. HPO should include the cost of the search in any comparison, not just the score of the winning configuration. When the search space is large, first use low-fidelity trials, then confirm promising settings at full budget. Evaluate best-so-far quality, variance, total compute, and generalization on unseen data.

**Use it when:** Quality depends strongly on settings, trials can run in parallel, and you can define a trustworthy validation metric.

**Avoid it when:** Compute is tightly constrained, defaults are adequate, or the validation signal is too noisy or leaky to guide selection.

**See also:** [Bayesian Optimization](#bayesian-optimization); [Grid Search](#grid-search); [Random Search](#random-search); [Hyperband](#hyperband)

**Sources:** Bergstra & Bengio, "Random Search for Hyper-Parameter Optimization" (2012); Feurer & Hutter, "Hyperparameter Optimization" (2019); scikit-learn User Guide, "Tuning the hyper-parameters of an estimator".

<a id="grid-search"></a>
### Grid Search

**Family:** Optimization › Hyperparameter search  
**Maturity:** Established  
**Covers:** grid search, exhaustive hyperparameter search, Cartesian grid, parameter sweep

**What it does:** Evaluates every combination of predefined hyperparameter values, often using cross-validation, and selects the configuration with the best validation score.

**Improves:** Simplicity, reproducibility, exhaustive coverage of a small finite grid, and easy parallelization.

**Makes worse:** Scalability, because the number of trials grows exponentially with the number of hyperparameters, and resolution, because a coarse grid can miss narrow good regions.

**Pros:**
- Is easy to understand, implement, and explain to reviewers.
- Covers every point in the specified grid and is trivial to parallelize.

**Cons:**
- Wastes trials on combinations of hyperparameters that barely matter.
- A fixed grid scales poorly to continuous or high-dimensional search spaces.

**Full description:** Grid search takes a finite set of candidate values for each hyperparameter and evaluates the Cartesian product. If there are `n` hyperparameters with `m` values each, it runs `m^n` configurations per fold or split. Cross-validation then averages scores across folds, and the best mean score selects the winner. Grid search works best for one to three important hyperparameters when each trial is cheap, and when prior knowledge narrows the values enough to use a fine grid. Use logarithmic spacing for learning rates and other multiplicative settings. To reduce wasted work, run a coarse grid first and then refine locally, or switch to random search when several hyperparameters matter. Use nested validation when selecting hyperparameters and reporting final performance. Evaluate total trials, score variance across folds, and whether the chosen point lies on the boundary of the grid, which often signals that the range is wrong.

**Use it when:** You have a small number of discrete settings, cheap trials, and want a simple, transparent sweep.

**Avoid it when:** The search space is large, continuous, or expensive, or when only a few hyperparameters are likely to matter.

**See also:** [Random Search](#random-search); [Hyperparameter Optimization](#hyperparameter-optimization); [Bayesian Optimization](#bayesian-optimization)

**Sources:** Bergstra & Bengio, "Random Search for Hyper-Parameter Optimization" (2012); scikit-learn User Guide, "Tuning the hyper-parameters of an estimator".

<a id="random-search"></a>
### Random Search

**Family:** Optimization › Hyperparameter search  
**Maturity:** Established  
**Covers:** random search, random hyperparameter search, log-uniform sampling, quasi-random search

**What it does:** Samples hyperparameter combinations from chosen distributions, often log-uniform for learning rates, and evaluates each sampled configuration.

**Improves:** Search efficiency when only a few hyperparameters strongly affect performance, flexibility for mixed types, and a simple parallel baseline that explores each important dimension more densely than grid search.

**Makes worse:** Efficiency from adaptivity, because it ignores previous outcomes, and variance, because a small budget can miss the good region by chance.

**Pros:**
- Is trivial to implement and parallelize, including with heterogeneous resource pools.
- Often outperforms grid search at the same trial budget when the effective dimension is low.

**Cons:**
- Produces duplicate or uninformative samples and does not focus on promising regions.
- Results vary between random seeds, and a badly chosen distribution can miss feasible values.

**Full description:** Random search defines an independent distribution for each hyperparameter, samples configurations, and evaluates them using a fixed validation protocol. For a fixed budget, it assigns more distinct values to each hyperparameter than grid search when only a few dimensions matter, which is the main argument in Bergstra and Bengio's analysis. Use log-uniform sampling for quantities that span orders of magnitude, such as learning rate and weight decay, and uniform or discrete distributions for the rest. Quasi-random sequences such as Sobol or Latin hypercube samples can cover the space more evenly. Random search is an excellent baseline and a good complement to early-stopping methods such as Hyperband. Report the budget, best-so-far curve, and spread across random seeds; do not compare a lucky random run with a single default without repeating both.

**Use it when:** You need a strong simple baseline, have parallel capacity, or have many hyperparameters with a few dominant ones.

**Avoid it when:** Trials are very expensive and a surrogate or early-stopping method could use the budget better, or the optimum lies in a very narrow region.

**See also:** [Grid Search](#grid-search); [Hyperparameter Optimization](#hyperparameter-optimization); [Bayesian Optimization](#bayesian-optimization); [Hyperband](#hyperband)

**Sources:** Bergstra & Bengio, "Random Search for Hyper-Parameter Optimization" (2012); scikit-learn User Guide, "Tuning the hyper-parameters of an estimator".

<a id="hyperband"></a>
### Hyperband

**Family:** Optimization › Multi-fidelity hyperparameter search  
**Maturity:** Specialized  
**Covers:** Hyperband, bandit-based hyperparameter optimization, successive halving, multi-fidelity hyperparameter optimization

**What it does:** Evaluates many configurations at small resource budgets, keeps the best performers, and promotes them to larger budgets in successive halving rounds across several budget brackets.

**Improves:** Compute efficiency, early rejection of weak configurations, and practical search over many hyperparameter settings when full training is expensive.

**Makes worse:** Reliability when low-budget performance poorly predicts final performance, and fairness to configurations that learn slowly at first.

**Pros:**
- Spends most compute on promising configurations instead of training every trial fully.
- Easily parallelized and effective when a cheap fidelity signal exists.

**Cons:**
- A configuration that starts slowly can be eliminated before its advantage appears.
- Requires training that can pause, resume, and report intermediate metrics.

**Full description:** Successive halving samples `n` configurations, gives each an initial budget such as a few epochs or a data subset, keeps the top `1/η` fraction, and multiplies their budgets by `η` until one or a few remain. Hyperband runs several brackets that trade off the number of initial configurations against the starting budget, then selects the best result. The approach treats hyperparameter search as a resource-allocation problem and is closely related to multi-armed bandit methods. It assumes performance at a low fidelity is correlated with performance at full budget; if the correlation is weak, good configurations may be pruned. Variants combine Bayesian optimization with Hyperband or run asynchronously. Evaluate final quality against total compute, check rank correlation between low and high fidelity, and include the cost of repeated training when comparing with ordinary random search.

**Use it when:** You can train at several fidelities and need to search many configurations under a fixed compute budget.

**Avoid it when:** Training cannot be interrupted, low-fidelity results are misleading, or only a few full-budget trials are possible.

**See also:** [Random Search](#random-search); [Hyperparameter Optimization](#hyperparameter-optimization); [Population-Based Training](#population-based-training)

**Sources:** Li, Jamieson, DeSalvo, Rostamizadeh & Talwalkar, "Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization" (2018); Jamieson & Talwalkar, "Non-stochastic Best Arm Identification and Hyperparameter Optimization" (2016).

<a id="population-based-training"></a>
### Population-Based Training

**Family:** Optimization › Online hyperparameter search  
**Maturity:** Specialized  
**Covers:** population-based training, PBT, exploit and explore, weight sharing across workers

**What it does:** Trains a population of models in parallel, periodically copies weights and hyperparameters from better workers to worse workers, then perturbs the copied hyperparameters.

**Improves:** Adaptive hyperparameter schedules that change during training, efficient use of parallel compute, and performance on long-running training jobs where static schedules are suboptimal.

**Makes worse:** Compute and orchestration cost, noise in comparisons, and diversity loss when the population collapses to copies of one worker.

**Pros:**
- Learns hyperparameter schedules jointly with model weights instead of fixing them in advance.
- Uses every worker's training progress and can improve on static tuning.

**Cons:**
- Requires many parallel workers and regular checkpointing and evaluation.
- Noisy validation or overly aggressive exploitation can spread a lucky or overfit configuration.

**Full description:** Each worker in the population trains a model with its own hyperparameters. At fixed intervals, all workers are evaluated on a validation metric. Exploit copies weights and hyperparameters from the top performers to the bottom performers; explore then perturbs the copied hyperparameters, for example by resampling or multiplying learning rate and regularization values. This continues training, so a good setting can emerge mid-run without restarting from scratch. Population-based training has been used for reinforcement-learning agents and image models, and it can discover schedules that match or beat hand-tuned ones. Implementations need synchronous or carefully bounded asynchronous checkpoints, a reliable validation metric, and a population large enough to maintain diversity. Watch for validation overfitting, worker failures, and leakage. Evaluate final performance, total worker compute, variance, and whether gains survive on a held-out test set.

**Use it when:** You have a long training job, many parallel workers, and hyperparameters whose best values may change over training.

**Avoid it when:** You have only one worker, validation is noisy or expensive, or jobs are short enough that ordinary tuning is cheaper.

**See also:** [Hyperband](#hyperband); [Hyperparameter Optimization](#hyperparameter-optimization); [Evolutionary Algorithm](#evolutionary-algorithm)

**Sources:** Jaderberg, Dalibard, Osindero, Czarnecki, Donahue, Razavi, Vinyals, Green, Dunning, Simonyan, Fernando & Kavukcuoglu, "Population Based Training of Neural Networks" (2017).

<a id="neural-architecture-search"></a>
### Neural Architecture Search

**Family:** Optimization › Architecture search  
**Maturity:** Specialized  
**Covers:** neural architecture search, NAS, cell-based NAS, weight-sharing NAS, differentiable architecture search, DARTS, hardware-aware NAS

**What it does:** Searches over candidate neural network architectures using a search space, a search strategy, and an estimate of how well each candidate performs, then returns an architecture for training or deployment.

**Improves:** Automation of architecture design, discovery of efficient blocks, and optimization for hardware constraints such as latency, memory, or energy.

**Makes worse:** Compute cost, reproducibility, and generalization, because searched architectures can overfit the search task or fail to transfer to new data, resolutions, or hardware.

**Pros:**
- Can discover efficient cells or backbones that human designers might not try.
- Hardware-aware variants can optimize the exact deployment target.

**Cons:**
- Search can consume enormous compute and produce hard-to-reproduce results.
- Search-space biases and proxy metrics limit how much the result tells you about other settings.

**Full description:** A NAS method defines a search space of operations, connections, widths, and sometimes kernel sizes. A search strategy explores it using reinforcement learning, evolution, Bayesian optimization, or gradient relaxation. Performance estimation can use full training, low-fidelity trials, a trained accuracy predictor, or weight sharing inside a supernetwork. DARTS relaxes discrete architecture choices into softmax weights and optimizes them with gradients, while once-for-all approaches train a supernet and extract subnetworks. Hardware-aware NAS adds measured or predicted latency and energy to the objective. NAS is essentially hyperparameter optimization at the level of architecture; it is expensive and sensitive to validation design. Most teams should first compare against strong established backbones, then run NAS only when the deployment constraint or domain justifies the search cost. Report search compute, multiple seeds, final held-out accuracy, and transfer across tasks and hardware.

**Use it when:** You have substantial compute, a clear deployment constraint, and reason to believe a better architecture exists in a defined search space.

**Avoid it when:** A standard architecture already meets the requirement, or you cannot afford reproducible multi-seed search and evaluation.

**See also:** [Hyperparameter Optimization](#hyperparameter-optimization); [Population-Based Training](#population-based-training); [Evolutionary Algorithm](#evolutionary-algorithm)

**Sources:** Zoph & Le, "Neural Architecture Search with Reinforcement Learning" (2017); Elsken, Metzen & Hutter, "Neural Architecture Search: A Survey" (2019); Liu, Simonyan & Yang, "DARTS: Differentiable Architecture Search" (2019).

## Cognitive architectures and symbolic learning

<a id="soar"></a>
### Soar

**Family:** Cognitive architectures › Symbolic problem solving  
**Maturity:** Established  
**Covers:** Soar, Soar cognitive architecture, Soar 9, problem spaces, automatic subgoaling, Soar chunking

**What it does:** Provides a general architecture for intelligent agents. It combines working memory, production rules, problem spaces, impasse-driven subgoals, and learning mechanisms such as chunking, reinforcement learning, and semantic and episodic memory.

**Improves:** Integrates planning, execution, and learning in one inspectable system. Chunking compiles the results of subgoal problem solving into rules, which can speed up later decisions and transfer to similar situations.

**Makes worse:** Requires substantial knowledge engineering, and hand-written rules are brittle when perception, language, or environments are noisy. Large rule sets are hard to maintain, and the architecture does not learn end-to-end from raw data without added perception and learning systems.

**Pros:**
- Explicit working memory and rule traces make behavior easier to inspect than a neural policy.
- Mature open-source implementation with several learning mechanisms and decades of applications.

**Cons:**
- Knowledge acquisition and debugging dominate development effort.
- Does not provide modern perceptual or language understanding by itself.

**Full description:** Soar is a cognitive architecture developed by Laird, Newell, Rosenbloom, and collaborators. Its classic decision cycle elaborates working memory with production rules, proposes and selects operators, applies one, and produces output. When knowledge is insufficient to choose or apply an operator, Soar creates an impasse and a substate, where it can reason or plan. When the substate produces a result, chunking creates a new production that summarizes the reasoning, allowing a later similar situation to reach the result in one step. Soar 9 added semantic and episodic memory and reinforcement learning to the original procedural rules and chunking. Researchers use Soar for cognitive modeling, interactive task learning, game AI, and symbolic control. It remains useful when explicit, inspectable knowledge and learning from experience matter more than scale on raw perceptual data. Measure task success, rule count, transfer, runtime, and whether chunked rules preserve intended behavior; test for overgeneral or stale chunks.

**Use it when:** You need an explicit cognitive architecture with inspectable rules, planning, and experience-based learning in a structured domain.

**Avoid it when:** The task demands large-scale perception, open-world language, or end-to-end learning from raw data.

**See also:** [Rule-Based System](#rule-based-system); [Case-Based Reasoning](#case-based-reasoning); [Version Spaces](#version-spaces); [Active Inference](#active-inference)

**Sources:** Laird, Newell & Rosenbloom, "SOAR: An Architecture for General Intelligence" (1987); Rosenbloom, Laird & Newell, *The Soar Papers: Research on Integrated Intelligence* (1993); Laird, *The Soar Cognitive Architecture* (2012).

<a id="case-based-reasoning"></a>
### Case-Based Reasoning

**Family:** Reasoning › Memory-based problem solving  
**Maturity:** Established  
**Covers:** case-based reasoning, CBR, case base, 4R cycle, retrieve reuse revise retain, analogical problem solving

**What it does:** Solves a new problem by retrieving similar past cases from a case base, reusing or adapting their solutions, revising the proposal after evaluation, and retaining the verified case for future use.

**Improves:** Reuses experience without retraining a model and produces answers grounded in concrete precedents. It supports incremental learning from new cases and works in domains where general rules are hard to write but example problems and solutions exist.

**Makes worse:** Depends heavily on the similarity metric and case quality. Superficial similarity can retrieve a misleading precedent, adaptation knowledge is hard to acquire, and the case base can grow stale, inconsistent, or hard to search and govern.

**Pros:**
- Decisions can be explained by citing the cases that informed them.
- Adding a verified case is a simple form of incremental learning.

**Cons:**
- Weak retrieval or adaptation can cause confident negative transfer.
- Case bases need curation, privacy controls, and retirement of obsolete cases.

**Full description:** Aamodt and Plaza described case-based reasoning as a four-step cycle: retrieve, reuse, revise, and retain. A case records a problem description, the chosen solution, and its outcome. Retrieval ranks cases by similarity using features, rules, nearest neighbors, or embeddings. Reuse may copy a solution, substitute values, or adapt it by combining parts of several cases. Revision tests the proposed solution through simulation, execution, or human feedback. Retain stores the corrected case only when it is likely to be useful and trustworthy. Classic applications include help desks, design, diagnosis, and planning; modern assistants use related ideas when they retrieve past episodes or successful trajectories as examples. The method is transparent and data-efficient, but it is only as good as its cases and similarity measure. Use it for recurring problems with captured solutions and a path for verifying revisions. Measure retrieval precision, adaptation success, stale-case rate, and outcome quality on held-out problems.

**Use it when:** Similar problems recur, past solutions and outcomes are recorded, and users benefit from precedent-based explanations.

**Avoid it when:** Problems are novel, similarity is misleading, case outcomes were never verified, or the case base contains sensitive data that cannot be governed.

**See also:** [Soar](#soar); [Version Spaces](#version-spaces); [Knowledge Representation](#knowledge-representation); [Expert System](#expert-system)

**Sources:** Aamodt & Plaza, "Case-Based Reasoning: Foundational Issues, Methodological Variations, and System Approaches" (AI Communications, 1994); López de Mántaras et al., "Retrieval, Reuse, Revision, and Retention in Case-Based Reasoning" (Knowledge Engineering Review, 2005).

<a id="version-spaces"></a>
### Version Spaces

**Family:** Concept learning › Hypothesis search  
**Maturity:** Established  
**Covers:** version space, version spaces, candidate elimination, candidate-elimination algorithm, S and G boundary sets, version space algebra

**What it does:** Represents all hypotheses in a predefined hypothesis language that remain consistent with observed labeled examples. Candidate elimination maintains compact most-specific (S) and most-general (G) boundary sets and removes candidates that contradict new examples.

**Improves:** Gives an exact, incremental, symbolic account of concept learning and shows how much ambiguity remains. It supports active learning by selecting examples that split the version space and provides a formal basis for inductive search.

**Makes worse:** Needs a finite, well-defined hypothesis space, clean labels, and a generality partial order. Boundary sets can grow exponentially, noisy examples can eliminate every hypothesis, and simple representations limit use on high-dimensional or perceptual data.

**Pros:**
- Produces interpretable bounds on which concepts fit the data.
- Makes uncertainty and informative example selection explicit.

**Cons:**
- Brittle when labels are noisy or inconsistent.
- Exponential boundary growth and limited concept classes constrain scale.

**Full description:** Mitchell introduced version spaces and the candidate-elimination algorithm for inductive concept learning. A hypothesis space defines candidate concepts and a partial order of generality. The version space is the subset consistent with all examples seen so far. It is bounded by S, the set of most specific consistent hypotheses, and G, the set of most general consistent hypotheses. For a positive example, S generalizes and overly specific members of G are removed; for a negative example, G specializes and overly general members of S are removed. Learning stops when one hypothesis remains or when all remaining hypotheses classify new examples alike. Haussler showed that boundary sets can grow exponentially even for simple conjunction concepts. Version space algebras extend the idea to structured objects and programs by combining spaces with operations such as union and join. Use version spaces in small symbolic domains with reliable labels, active queries, or formal analysis. Do not expect them to tolerate label noise or scale like statistical learners.

**Use it when:** You learn concepts from clean labeled examples in a small symbolic hypothesis language and need exact bounds or query guidance.

**Avoid it when:** Labels are noisy, the hypothesis space is huge or unspecified, or inputs are raw perceptual data.

**See also:** [Case-Based Reasoning](#case-based-reasoning); [Soar](#soar); [Knowledge Representation](#knowledge-representation); [Ontology](#ontology)

**Sources:** Mitchell, "Version Spaces: A Candidate Elimination Approach to Rule Learning" (IJCAI 1977); Mitchell, "Generalization as Search" (Artificial Intelligence, 1982); Mitchell, *Machine Learning* (1997), chapter 2; Hirsh, "Polynomial-Time Learning with Version Spaces" (AAAI 1992).

## Probabilistic action and inference

<a id="active-inference"></a>
### Active Inference

**Family:** Decision-making › Free-energy inference  
**Maturity:** Research  
**Covers:** active inference, active inference agent, expected free energy, active inference planning

**What it does:** Equips an agent with a probabilistic generative model and treats perception and action as inference. The agent updates beliefs to minimize variational free energy and chooses policies that minimize expected free energy over predicted future observations.

**Improves:** Unifies belief updating, planning, exploration, and preference satisfaction under one objective. Expected free energy balances expected cost against expected information gain, giving a principled way to explore uncertain states and compare policies.

**Makes worse:** Requires a hand-specified or learned generative model, preferences, and expensive approximate inference or planning. Results are sensitive to priors and approximation choices, high-dimensional scaling is hard, and empirical support for some claims remains contested.

**Pros:**
- Provides a single Bayesian objective for perception, action, and exploration.
- Makes uncertainty and epistemic value explicit in policy selection.

**Cons:**
- Model specification and inference cost can dominate small problems.
- Theoretical scope and empirical predictions are still debated.

**Full description:** Active inference comes from the free energy principle in computational neuroscience. An agent maintains beliefs over hidden states and parameters of a generative model. Variational free energy is an upper bound on surprise, so reducing it improves the fit between predictions and observations. The agent can reduce surprise by changing beliefs, through perception, or by acting on the world. To choose actions, it evaluates policies by expected free energy, which combines expected cost relative to preferred outcomes with expected uncertainty or ambiguity. Minimizing that objective can produce goal-directed behavior and information-seeking exploration. Implementations use discrete POMDPs with variational message passing or continuous models with gradient-based inference; deep active inference amortizes inference with neural networks. The framework is influential in neuroscience, robotics, and cognitive science, but its empirical status and advantage over reinforcement learning or model predictive control are still researched. Start with small controlled problems, compare against strong POMDP and RL baselines, and report compute, priors, and sensitivity.

**Use it when:** You model perception and action under uncertainty in a small or medium Bayesian control problem and want exploration to follow from the objective.

**Avoid it when:** The generative model is hard to specify, compute is tight, or a standard planner or reinforcement-learning baseline already performs well.

**See also:** [POMDP](#pomdp); [Belief-State Planning](#belief-state-planning); [Bayesian Optimization](#bayesian-optimization); [Soar](#soar)

**Sources:** Friston, *The Free-Energy Principle: A Unified Brain Theory?* (Nature Reviews Neuroscience, 2010); Parr, Pezzulo & Friston, *Active Inference: The Free Energy Principle in Mind, Brain, and Behavior* (MIT Press, 2022).
