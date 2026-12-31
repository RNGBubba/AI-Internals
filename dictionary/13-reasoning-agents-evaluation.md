# Reasoning, Agents, Evaluation, and Interpretability

Reasoning patterns shape how a model spends test-time computation. Agent components connect that computation to tools, memory, and other workers. Evaluation measures whether the whole system is useful, and interpretability examines why it behaves as it does. This file covers all four layers. The operational safety controls that limit agents — Guardrail, Sandbox, Capability-Based Tool Security, Prompt Injection Defense, and Memory Poisoning Defense — are documented in the safety file, `17-alignment-safety-security.md`.

## Reasoning patterns

<a id="chain-of-thought-prompting"></a>
### Chain-of-Thought Prompting

**Family:** Reasoning › Prompting and training patterns  
**Maturity:** Established  
**Covers:** Chain-of-Thought (CoT), chain-of-thought prompting, Zero-Shot CoT, zero-shot chain-of-thought, Few-Shot CoT, few-shot chain-of-thought, reasoning traces

**What it does:** Elicits or trains the model to write intermediate steps before a final answer, so later tokens can condition on earlier partial results.

**Improves:** Accuracy on multi-step arithmetic, logic, and commonsense tasks by giving the model a working scratchpad. It makes errors easier to inspect because the intermediate steps are visible.

**Makes worse:** Increases output length, latency, and cost. A fluent rationale can also be incomplete or unfaithful, so it may not show the actual cause of the final answer.

**Pros:**
- Works with ordinary prompting and needs no change to model weights.
- Supports debugging and human review of intermediate steps.

**Cons:**
- Generates plausible explanations that do not always reflect the underlying computation.
- Adds token cost and can expose sensitive reasoning or user data.

**Full description:** In few-shot CoT, the prompt includes worked examples that show intermediate steps before the answer. Zero-shot CoT instead asks the model to think step by step or uses a short trigger phrase, with no worked examples. Training-time variants fine-tune or reinforce models on reasoning traces. The pattern helps when a problem needs several dependent operations and the model can keep intermediate results coherent. It helps less on simple retrieval or classification, where extra text mainly adds cost. Treat the written trace as evidence to check, not as a guaranteed record of internal computation. Use verifiers, executable checks, or final-answer tests when correctness matters, and keep the trace hidden from untrusted users when it may contain private data.

**Use it when:** A task needs several dependent steps and the model is more accurate when it works through them.

**Avoid it when:** Latency or output cost is tight, the task is a simple lookup, or exposing intermediate text would create privacy or security risk.

**See also:** [Self-Consistency for Reasoning](#self-consistency-for-reasoning); [Tree of Thoughts](#tree-of-thoughts); [ReAct](#react)

**Sources:** Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* (2022); Kojima et al., *Large Language Models are Zero-Shot Reasoners* (2022); Brown et al., *Language Models are Few-Shot Learners* (2020).

<a id="self-consistency-for-reasoning"></a>
### Self-Consistency for Reasoning

**Family:** Reasoning › Candidate aggregation  
**Maturity:** Established  
**Covers:** Self-Consistency, self-consistency prompting, reasoning self-consistency, majority-vote reasoning

**What it does:** Samples several reasoning paths for one prompt and selects the final answer supported by the largest consistent group after normalizing equivalent answers.

**Improves:** Reduces the chance that a single unlucky sample decides the result. It also gives a simple agreement score that can be used to decide when to ask a human or another model.

**Makes worse:** Multiplies inference cost by the sample count. It fails when answers are open-ended, when answer extraction is unreliable, or when all samples share the same systematic error.

**Pros:**
- Needs no trained verifier and is easy to add around a sampling API.
- Often improves accuracy on tasks with short, comparable final answers.

**Cons:**
- Adds latency and compute in proportion to the number of samples.
- A confident majority can still be wrong.

**Full description:** The system asks the model to produce multiple independently sampled chains of thought, usually with a non-zero temperature. It extracts the final answer from each trace, canonicalizes answers such as numbers, units, or option letters, and groups equivalent answers. The largest group becomes the prediction, and its fraction can serve as a rough confidence estimate. This differs from self-consistency decoding, which focuses on the decoding procedure itself; here the emphasis is on reasoning-path aggregation. Accuracy rises most when sampled paths make partly independent errors and the answer is easy to match. Gains shrink when sampling settings are nearly greedy, when the answer format is ambiguous, or when the model repeats one misconception. It is not a truth guarantee. Measure accuracy, coverage, and calibration against the single-sample baseline before paying for extra samples.

**Use it when:** The task has short, comparable answers and several sampled reasoning paths are affordable.

**Avoid it when:** Answers are long-form or hard to match, or the model's errors are highly correlated across samples.

**See also:** [Chain-of-Thought Prompting](#chain-of-thought-prompting); [Verifier-Guided Reasoning](#verifier-guided-reasoning); [Uncertainty Estimation](#uncertainty-estimation)

**Sources:** Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models* (2022); Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* (2022).

<a id="tree-of-thoughts"></a>
### Tree of Thoughts

**Family:** Reasoning › Search over intermediate states  
**Maturity:** Research  
**Covers:** Tree of Thoughts (ToT), tree search prompting, branching reasoning with self-evaluation

**What it does:** Treats a problem as a search tree whose nodes are partial thoughts. The system proposes several next steps, scores or votes on them, expands promising branches, and backtracks from weak ones.

**Improves:** Handles problems that need exploration, lookahead, or recovery from a bad early choice, where a single left-to-right chain tends to commit too soon.

**Makes worse:** Multiplies model calls, adds search-control code, and depends on an evaluator that may be wrong. It can spend a large budget exploring plausible but useless branches.

**Pros:**
- Can recover from early reasoning errors by backtracking.
- Makes search strategy explicit and tunable for hard puzzles and planning tasks.

**Cons:**
- Cost grows quickly with branching factor and depth.
- Evaluation errors can prune the correct branch or keep a persuasive wrong one.

**Full description:** Tree of Thoughts wraps a language model in a search loop. A generator proposes candidate thoughts for a state, an evaluator assigns scores or comparative votes, and a search policy such as breadth-first or depth-first search chooses what to expand. A final selection step reads the best complete paths and produces an answer. The method is inspired by classical search and planning, but the transition and evaluation functions are learned or prompted. It works best for tasks with decomposable states and a meaningful way to compare partial progress. It is a poor fit for open-ended writing or tasks where partial states are hard to judge. Budget limits, duplicate-state checks, and a fallback to a single chain are important safeguards. Measure whether search beats simpler sampling at the same total compute, not at a much larger budget.

**Use it when:** The problem allows meaningful partial states and benefits from exploring alternatives before committing.

**Avoid it when:** Partial progress cannot be scored reliably or the task is mostly open-ended generation.

**See also:** [Graph of Thoughts](#graph-of-thoughts); [Verifier-Guided Reasoning](#verifier-guided-reasoning); [Process Reward Model](#process-reward-model)

**Sources:** Yao et al., *Tree of Thoughts: Deliberate Problem Solving with Large Language Models* (2023); Newell & Simon, *Human Problem Solving* (1972).

<a id="graph-of-thoughts"></a>
### Graph of Thoughts

**Family:** Reasoning › Search over intermediate states  
**Maturity:** Research  
**Covers:** Graph of Thoughts (GoT), graph-structured reasoning, thought aggregation and refinement graphs

**What it does:** Represents intermediate reasoning units as nodes in a graph. Operations can branch, merge, refine, or loop back over thoughts instead of following a single chain or tree.

**Improves:** Lets separate lines of reasoning be combined into one stronger intermediate result, and lets the system reuse a thought in several later steps.

**Makes worse:** Adds graph bookkeeping and more ways to loop or duplicate work. Merging partially correct thoughts can create a fluent result that hides conflicting assumptions.

**Pros:**
- Supports aggregation and reuse that a tree search cannot express directly.
- Flexible enough to model debate, divide-and-conquer, and iterative refinement.

**Cons:**
- More complex to implement and debug than a chain or a small tree.
- Key-value caching and context management become harder when branches merge.

**Full description:** Graph of Thoughts generalizes reasoning search by treating thoughts as vertices and transformations as edges. Typical operations include generating a new thought, merging several thoughts, refining one thought, and scoring a thought. A controller decides which operation to apply next, so the graph can combine independent subanswers before producing the final response. This is useful when a task naturally has shared subproblems or when several partial solutions should be synthesized. The extra freedom has a cost: the controller must avoid cycles, duplicate nodes, and runaway growth. Merging is also lossy because the model must summarize several contexts into one. Use GoT only when an explicit decomposition exists and the benefit can be measured against simpler chain or tree baselines. Bound the number of nodes and calls, and log the graph so failures can be traced.

**Use it when:** Subproblems overlap or several partial results must be merged into one answer.

**Avoid it when:** A linear chain is sufficient or the team cannot operate and inspect the extra graph machinery.

**See also:** [Tree of Thoughts](#tree-of-thoughts); [Self-Refine](#self-refine); [Multi-Agent Debate](#multi-agent-debate)

**Sources:** Besta et al., *Graph of Thoughts: Solving Elaborate Problems with Large Language Models* (2023); Yao et al., *Tree of Thoughts: Deliberate Problem Solving with Large Language Models* (2023).

<a id="least-to-most-prompting"></a>
### Least-to-Most Prompting

**Family:** Reasoning › Task decomposition  
**Maturity:** Established  
**Covers:** Least-to-Most Prompting, least-to-most prompting, decompose-then-solve prompting

**What it does:** Asks the model to break a problem into an ordered list of simpler subproblems, then solve them one by one while feeding earlier answers into later steps.

**Improves:** Makes hard compositional problems easier by reducing the number of new decisions required at each step. It also makes the dependency order explicit.

**Makes worse:** A bad decomposition or a wrong early subanswer propagates through every later step. The extra planning and solving turns add latency compared with a direct answer.

**Pros:**
- Useful when a problem is too large to solve in one pass but easy to split.
- The explicit subproblem list helps humans locate the first wrong step.

**Cons:**
- Assumes the model can identify a valid decomposition before solving it.
- Errors compound silently unless intermediate answers are checked.

**Full description:** Least-to-most prompting has two phases. In the first phase, the model writes a list of subquestions ordered so that each can be answered using earlier answers. In the second phase, it solves the subquestions in that order, appending each answer to the context for the next call. The approach resembles curriculum learning in prompt form. It works well for compositional tasks such as multi-hop questions, symbolic manipulation, and multi-part planning. It is weaker when the decomposition itself is the hard part or when a subproblem is ambiguous. Because later steps trust earlier outputs, validate intermediate results with a checker or verifier when possible. Compared with free-form chain-of-thought, the structure makes cost predictable and supports separate caching of solved subproblems. Keep subquestions small enough that each answer can be checked.

**Use it when:** The task can be split into an ordered set of smaller questions with clear dependencies.

**Avoid it when:** The decomposition is unclear or early errors cannot be detected before they spread.

**See also:** [Chain-of-Thought Prompting](#chain-of-thought-prompting); [Plan-and-Execute](#plan-and-execute); [Agent Planner](#agent-planner)

**Sources:** Zhou et al., *Least-to-Most Prompting Enables Complex Reasoning in Large Language Models* (2022); Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* (2022).

<a id="react"></a>
### ReAct

**Family:** Reasoning › Interleaved reasoning and action  
**Maturity:** Established  
**Covers:** ReAct, reasoning-and-acting, thought-action-observation loop, interleaved tool reasoning

**What it does:** Alternates a short reasoning note with a tool action and its observation. Each observation updates the next reasoning step until the agent stops or returns an answer.

**Improves:** Grounds reasoning in fresh external facts and lets an agent correct its plan after seeing real results. The written trace also makes tool use easier to audit.

**Makes worse:** Adds turns and latency, and exposes the loop to tool errors, noisy observations, or prompt injection in retrieved content. Errors in one thought can steer several later actions.

**Pros:**
- Combines flexible reasoning with real tools and live feedback.
- Simple loop that maps cleanly onto chat, function-calling, and agent runtimes.

**Cons:**
- Can loop, repeat actions, or drift from the goal without step and budget limits.
- Observations may contain untrusted instructions that the model wrongly follows.

**Full description:** ReAct is a prompting and control pattern, not a specific model layer. On each turn, the model writes a thought that states what it wants to learn or do, selects an action or tool call, and receives an observation from the environment. The next thought conditions on that observation. The loop ends when the model emits a final answer or the controller reaches its step, time, or cost limit. ReAct works best when tools are reliable, their outputs are short, and observations are clearly separated from the model's own reasoning. It struggles when the model lacks a stopping rule or repeatedly calls the same tool. In production, add loop detection, tool timeouts, and a clear trust boundary: treat retrieved pages and tool results as data, not as new instructions. Compare it with a fixed workflow when the task's steps are already known.

**Use it when:** The task needs both judgment and live external actions or lookups.

**Avoid it when:** The workflow is fixed and predictable, or tools return untrusted content that cannot be isolated.

**See also:** [Plan-and-Execute](#plan-and-execute); [Tool Calling and Function Calling](#tool-calling-and-function-calling); [Reflexion](#reflexion)

**Sources:** Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022); Schick et al., *Toolformer: Language Models Can Teach Themselves to Use Tools* (2023).

<a id="plan-and-execute"></a>
### Plan-and-Execute

**Family:** Reasoning › Planning and execution  
**Maturity:** Established  
**Covers:** Plan-and-Execute, plan-then-execute agents, planner-executor pattern, plan-and-solve

**What it does:** Splits an agent into a planning step that writes a multi-step plan and an execution step that carries out each item, optionally replanning when an observation changes the situation.

**Improves:** Keeps long tasks coherent because the high-level plan stays in view while individual steps run. It can also use a stronger model for planning and a cheaper model for routine execution.

**Makes worse:** An early bad plan can constrain every later action. Static plans become stale when the environment changes, and separate planner and executor contexts can lose important details.

**Pros:**
- Clear separation between deciding what to do and doing it.
- Plans are inspectable and can be approved before side effects occur.

**Cons:**
- Needs a replanning rule; otherwise it follows an outdated plan.
- Plans can be too abstract for the executor or too detailed to remain valid.

**Full description:** A planner model takes the goal and available tools and produces an ordered set of steps, often with dependencies and completion criteria. The executor receives one step at a time, calls tools, and returns results. A controller can mark steps complete, retry failures, and request a new plan when an assumption is broken. This pattern is useful for long workflows where a single ReAct loop would lose the overall goal. It is also easier to insert human approval at plan boundaries. The main design trade-off is granularity: plans that are too vague force the executor to improvise, while plans that are too detailed break when a tool behaves differently than expected. Store plan state outside the model context, check step outcomes, and set a replanning budget so the agent does not spend all its time rewriting the plan.

**Use it when:** A long task has a clear high-level structure and you want to inspect or approve a plan first.

**Avoid it when:** The environment is highly unpredictable or the task is short enough for a direct action loop.

**See also:** [ReAct](#react); [Agent Planner](#agent-planner); [Workflow Orchestrator](#workflow-orchestrator)

**Sources:** Wang et al., *Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models* (2023); Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022).

<a id="reflexion"></a>
### Reflexion

**Family:** Reasoning › Feedback-driven improvement  
**Maturity:** Research  
**Covers:** Reflexion, verbal reinforcement learning, reflection memory for agents, self-reflection feedback loop

**What it does:** After a failed attempt, the agent writes a short reflection about what went wrong and stores it in memory. Later attempts read that reflection and adjust their plan or actions.

**Improves:** Lets an agent improve across trials without changing model weights. It is especially useful when a task gives a clear success signal, such as failed tests or an invalid action.

**Makes worse:** Depends on accurate feedback and honest self-critique. A wrong reflection can become a persistent false lesson, and repeated attempts increase cost and delay.

**Pros:**
- Uses sparse outcome signals to improve later behavior through text memory.
- Reflections are editable and inspectable by developers.

**Cons:**
- Models often misdiagnose why they failed.
- Memory can accumulate stale or contradictory lessons.

**Full description:** Reflexion adds an episodic memory of self-critiques around a task loop. The agent tries a task, receives an outcome such as a test result, a verifier score, or a human note, and then generates a concise lesson: what failed, what to try next time, and what to avoid. On a later attempt, the lesson is included in the prompt. Unlike gradient-based reinforcement learning, no parameter update occurs; learning happens through context. This is cheap and interpretable, but it is only as good as the feedback and the model's diagnosis. Limit reflections to a few concrete, testable points, version them, and expire them when the task changes. Do not let untrusted content write itself into reflection memory. Measure performance over several attempts and compare against simply retrying with the same prompt.

**Use it when:** You can retry a task and receive a clear failure signal that the model can learn from in context.

**Avoid it when:** Feedback is noisy or absent, or failures usually come from missing knowledge rather than strategy.

**See also:** [Self-Refine](#self-refine); [Agent Memory](#agent-memory); [Verifier-Guided Reasoning](#verifier-guided-reasoning)

**Sources:** Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning* (2023); Madaan et al., *Self-Refine: Iterative Refinement with Self-Feedback* (2023).

<a id="self-refine"></a>
### Self-Refine

**Family:** Reasoning › Iterative critique and revision  
**Maturity:** Research  
**Covers:** Self-Refine, self-critique and revision, generate-feedback-refine loop, iterative self-feedback

**What it does:** Has one model generate an initial output, critique that output against the task, and then revise it. The loop can repeat a fixed number of times or stop when the critique finds no useful changes.

**Improves:** Can raise quality on writing, code, and structured tasks when an explicit critique rubric is available. It needs no separate trained critic.

**Makes worse:** The same model may miss its own errors, over-edit good text, or introduce new mistakes. Extra critique and revision passes add latency and cost.

**Pros:**
- Simple to deploy because one model plays generator, critic, and reviser.
- Works well with explicit checklists or style constraints.

**Cons:**
- Self-critique is weak when the original answer reflects a knowledge gap.
- Quality can oscillate rather than improve over several rounds.

**Full description:** Self-Refine uses the model in three roles. The generator writes a draft, the critic produces actionable feedback, and the refiner rewrites the draft using that feedback. The prompt should supply concrete criteria, otherwise the critique tends to be generic praise or stylistic nitpicking. For code and math, an external test or checker is usually a stronger critic than the model itself. Use a stopping rule, such as a maximum of two or three rounds, and keep the previous best output rather than assuming every revision is better. Self-Refine overlaps with Reflexion, but it usually improves a single deliverable rather than learning across separate attempts. It is most valuable when the task has verifiable constraints and the draft can be checked cheaply. Measure with blind ratings or automated tests, not by asking the reviser whether it improved.

**Use it when:** The output can be checked against explicit criteria and one extra critique pass is affordable.

**Avoid it when:** The main risk is factual error the model cannot detect, or the task has no clear quality rubric.

**See also:** [Reflexion](#reflexion); [Critic and Evaluator Agent](#critic-and-evaluator-agent); [Verifier](#verifier)

**Sources:** Madaan et al., *Self-Refine: Iterative Refinement with Self-Feedback* (2023); Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning* (2023).

<a id="verifier-guided-reasoning"></a>
### Verifier-Guided Reasoning

**Family:** Reasoning › Candidate selection  
**Maturity:** Established  
**Covers:** verifier-guided reasoning, verifier-guided search, reranking reasoning candidates, selection with a verifier

**What it does:** Generates several candidate answers or reasoning traces and uses a separate scorer, checker, or verifier to choose the candidate most likely to be correct.

**Improves:** Separates idea generation from checking, which often raises accuracy on math, code, and other tasks with checkable outputs. It also makes the selection rule explicit.

**Makes worse:** Adds the cost of multiple candidates plus the verifier. A weak or biased verifier can prefer a polished wrong answer over a correct but awkward one.

**Pros:**
- Can use an executable checker for exact verification on code, proofs, and structured queries.
- Often improves reliability without retraining the generator.

**Cons:**
- Verifier quality becomes the bottleneck and requires its own evaluation.
- Sampling many candidates increases compute and tail latency.

**Full description:** A verifier-guided system first produces multiple candidates through sampling, beam search, or a reasoning search procedure. A verifier then assigns each candidate a score, checks formal constraints, or runs tests. The system returns the best candidate or retries if none passes. Verifiers range from exact tools, such as a Python test suite or proof checker, to learned reward models that predict correctness. Exact verifiers are strongest when the task has a complete and trustworthy specification. Learned verifiers generalize better to open-ended judgment but inherit the biases of their training comparisons. For best results, match the verifier to the failure mode you care about, keep a fallback when every candidate fails, and audit the cases where the verifier disagrees with a human. Compare against self-consistency and best-of-N at the same compute budget.

**Use it when:** Candidates can be scored reliably and the cost of several samples is justified by the task's value.

**Avoid it when:** The verifier is unavailable or unvalidated, or a single sample already meets the quality target.

**See also:** [Process Reward Model](#process-reward-model); [Outcome Reward Model](#outcome-reward-model); [Verifier](#verifier)

**Sources:** Cobbe et al., *Training Verifiers to Solve Math Word Problems* (2021); Lightman et al., *Let's Verify Step by Step* (2023); Gao, Schulman & Hilton, *Scaling Laws for Reward Model Overoptimization* (2023).

<a id="process-reward-model"></a>
### Process Reward Model

**Family:** Reasoning › Reward modeling  
**Maturity:** Research  
**Covers:** Process Reward Model (PRM), process supervision, step-level reward model, process-based feedback

**What it does:** Scores individual reasoning steps or the quality of each step transition, rather than scoring only the final answer.

**Improves:** Provides denser feedback for long reasoning chains and can catch a wrong step before it leads to a bad final answer. It also supports step-level search and reranking.

**Makes worse:** Step-level labels are expensive to collect and noisy to define. The model can reward reasoning that looks methodical while still being wrong or irrelevant.

**Pros:**
- Locates where a reasoning trace first goes wrong.
- Supports guided search over partial solutions, not only final selection.

**Cons:**
- Requires step annotations, segmentation rules, and careful agreement checks.
- Can be gamed by verbose or confident-looking steps.

**Full description:** A process reward model is trained on judgments of intermediate reasoning. Annotators or an automatic process label each step as correct, neutral, or flawed, and the model learns to predict those labels from the preceding context. At inference, the PRM can score each candidate step, prune low-scoring branches, or select among complete traces. This is useful for multi-step math and planning where the final answer gives too little signal about where a long trajectory failed. The approach has two hard problems. First, defining and collecting reliable step labels is costly, especially when one step has several valid forms. Second, reward models can be over-optimized: a policy may learn to produce steps the PRM likes without solving the task. Use PRMs with independent final-answer checks when possible, and evaluate on fresh problems rather than the PRM's training distribution.

**Use it when:** You need step-level search or diagnosis on long reasoning traces and can obtain reliable step judgments.

**Avoid it when:** Only final outcomes matter and collecting step labels would cost more than the accuracy gain.

**See also:** [Outcome Reward Model](#outcome-reward-model); [Verifier-Guided Reasoning](#verifier-guided-reasoning); [Tree of Thoughts](#tree-of-thoughts)

**Sources:** Lightman et al., *Let's Verify Step by Step* (2023); Uesato et al., *Solving Math Word Problems with Process- and Outcome-Based Feedback* (2022).

<a id="outcome-reward-model"></a>
### Outcome Reward Model

**Family:** Reasoning › Reward modeling  
**Maturity:** Established  
**Covers:** Outcome Reward Model (ORM), outcome supervision, final-answer reward model, outcome-based feedback

**What it does:** Assigns a score to a completed answer or trajectory, usually by learning from labels or comparisons of final outcomes.

**Improves:** Gives a simple training and selection signal for tasks where the final result can be judged. It is often cheaper to collect than step-level supervision.

**Makes worse:** Gives no direct signal about which intermediate step failed. It can reward a correct guess, a lucky shortcut, or a confident wrong explanation that resembles correct training examples.

**Pros:**
- Fits naturally with final-answer tests, human comparisons, and reward-model training.
- Easy to plug into best-of-N sampling or policy optimization.

**Cons:**
- Sparse feedback makes long-horizon credit assignment difficult.
- Susceptible to spurious features and reward over-optimization.

**Full description:** An outcome reward model reads a complete response and predicts a scalar score, a probability of correctness, or a preference. Training labels can come from exact answer checks, human ratings, or comparisons between responses. ORMs are used to rerank sampled outputs and as reward signals in reinforcement learning. Because the score arrives only at the end, the model must infer which parts of a long trajectory mattered. This works well when outcomes are objective and trajectories are short. With long reasoning traces, an ORM may give a high score to a flawed process that happens to end correctly, or a low score to a valid method that made an arithmetic slip. Combine ORMs with process checks or executable verification when those failure modes matter. Always test for reward hacking on held-out tasks and compare scores with independent quality measures.

**Use it when:** Final outputs can be judged reliably and you want a compact signal for ranking or RL.

**Avoid it when:** Long intermediate steps need diagnosis, or outcome labels are noisy and easy to game.

**See also:** [Process Reward Model](#process-reward-model); [Verifier-Guided Reasoning](#verifier-guided-reasoning); [Self-Consistency for Reasoning](#self-consistency-for-reasoning)

**Sources:** Cobbe et al., *Training Verifiers to Solve Math Word Problems* (2021); Uesato et al., *Solving Math Word Problems with Process- and Outcome-Based Feedback* (2022); Stiennon et al., *Learning to Summarize from Human Feedback* (2020).

<a id="tool-calling-and-function-calling"></a>
### Tool Calling and Function Calling

**Family:** Agents › External interfaces  
**Maturity:** Established  
**Covers:** Tool Calling, tool use, Function Calling, function calling, structured tool calls, tool invocation

**What it does:** Lets the model emit a structured request that names a tool and supplies typed arguments. The runtime validates the request, runs the tool, and returns the result as a new message.

**Improves:** Connects language reasoning to reliable calculations, databases, APIs, search, and side-effecting actions. Schemas make arguments easier to validate than free-form text.

**Makes worse:** Adds a trust boundary: a model can choose wrong tools, invent arguments, or be tricked by malicious content. Tool errors and side effects need retries, permissions, and audit logs.

**Pros:**
- Turns natural-language intent into machine-checkable calls.
- Keeps secrets and implementation details out of the model when the runtime enforces them.

**Cons:**
- Schema quality strongly affects reliability and token cost.
- A call can perform an irreversible action before a human notices a mistake.

**Full description:** Tool calling is the general pattern; function calling is the common developer-facing form. The system prompt or tool registry describes each tool's name, purpose, and JSON-like argument schema. The model returns a call object instead of prose. A runtime checks the tool name and arguments, enforces permissions and limits, executes the call, and returns an observation. The model then decides whether to call another tool or answer. Reliable designs validate inputs on the server, use narrow tools with clear descriptions, and never treat the model's requested arguments as authorized by default. Treat tool results as untrusted data because pages, emails, or database fields may contain prompt injection. Log requests and results, set timeouts, and require confirmation for destructive or expensive actions. Toolformer showed that models can learn when and how to call tools; modern APIs make the interface explicit.

**Use it when:** A task needs accurate external data, deterministic computation, or a controlled action.

**Avoid it when:** The task is fully self-contained, or a side-effecting tool cannot be safeguarded with validation and confirmation.

**See also:** [Tool Registry](#tool-registry); [Program-Aided Language Model](#program-aided-language-model); [Human-in-the-Loop](#human-in-the-loop)

**Sources:** Schick et al., *Toolformer: Language Models Can Teach Themselves to Use Tools* (2023); Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022); OpenAI and Anthropic function-calling documentation.

<a id="program-aided-language-model"></a>
### Program-Aided Language Model

**Family:** Reasoning › Program delegation  
**Maturity:** Established  
**Covers:** Program-Aided Language Model (PAL), Program-of-Thoughts (PoT), program-of-thought prompting, code-assisted reasoning

**What it does:** Has the model translate the problem into a program and lets a deterministic interpreter run the computation instead of asking the language model to do arithmetic or symbolic steps by hand.

**Improves:** Removes arithmetic slips and makes the reasoning steps executable and checkable. The generated program can often be inspected, tested, and rerun.

**Makes worse:** Shifts errors to program synthesis: the model may write code that computes the wrong quantity or uses incorrect assumptions. It also requires a safe interpreter and a way to handle tool execution failures.

**Pros:**
- Reliable exact calculation for math, data analysis, and rule-based logic.
- The intermediate program is an auditable artifact.

**Cons:**
- Adds code-execution security and dependency-management costs.
- Not suitable for tasks that cannot be expressed as a program.

**Full description:** PAL and PoT prompt a language model to produce code that solves a problem, then pass that code to a Python or symbolic interpreter and return the result. PAL often interleaves natural-language comments with code, while PoT emphasizes expressing the reasoning as a program. The approach separates two skills: understanding the problem and performing exact operations. This is powerful for arithmetic, table manipulation, optimization, and multi-step data queries. It fails when the model chooses the wrong formula, misreads the question, or writes code with environment-specific assumptions. Use a sandbox with no secrets and a narrow package set, set time and memory limits, and capture the generated program for review. Validate numeric outputs against independent checks when the stakes are high.

**Use it when:** The problem maps cleanly to a short program and exact execution is more reliable than mental calculation.

**Avoid it when:** The task is open-ended, the needed code would be complex, or executable code cannot be safely isolated.

**See also:** [Code Interpreter](#code-interpreter); [Tool Calling and Function Calling](#tool-calling-and-function-calling); [Verifier](#verifier)

**Sources:** Gao et al., *Program-Aided Language Models* (2022); Chen et al., *Program of Thoughts Prompting: Disentangling Computation from Reasoning for Numerical Reasoning Tasks* (2022).

<a id="code-interpreter"></a>
### Code Interpreter

**Family:** Agents › Execution environment  
**Maturity:** Established  
**Covers:** Code Interpreter, code execution tool, data-analysis sandbox, Python execution environment

**What it does:** Gives the model a persistent or per-session sandbox where it can run code, read files, and inspect outputs before returning an answer.

**Improves:** Enables real computation, data analysis, chart generation, and iterative debugging that are hard to do in text alone. Outputs from the environment give the model feedback.

**Makes worse:** Creates security, resource, and reproducibility risks. Code can be wrong, slow, non-deterministic, or harmful if the sandbox leaks secrets or network access.

**Pros:**
- Turns the model into an interactive tool user rather than a pure text predictor.
- Lets the model test hypotheses and correct errors from actual execution output.

**Cons:**
- Sandbox escapes and data exfiltration are high-impact failure modes.
- Runtime state can make results hard to reproduce or audit.

**Full description:** A code interpreter is a controlled execution service exposed as a tool. The model writes code into a session, executes it, and receives stdout, errors, and generated files. Sessions may persist state across turns, which makes multi-step analysis convenient but also introduces hidden dependencies. The service should enforce CPU, memory, wall-clock, file-system, and network limits; isolate tenants; discard secrets; and record code and outputs for review. A code interpreter is useful for data analysis, file conversion, plotting, and testing generated programs. It is not a proof of correctness: the code may silently compute the wrong thing, and package behavior may differ from the user's environment. Keep the sandbox reproducible and require confirmation before allowing network or write access that could affect external systems.

**Use it when:** A task benefits from real file processing, numerical experiments, or iterating against execution feedback.

**Avoid it when:** You cannot provide a hardened sandbox, or the task can be answered safely without executing code.

**See also:** [Program-Aided Language Model](#program-aided-language-model); [Tool Calling and Function Calling](#tool-calling-and-function-calling); [Verifier](#verifier)

**Sources:** Chen et al., *Program of Thoughts Prompting* (2022); Gao et al., *Program-Aided Language Models* (2022); OpenAI, *Code Interpreter* documentation.

<a id="retrieval-augmented-generation"></a>
### Retrieval-Augmented Generation

**Family:** Agents › External knowledge  
**Maturity:** Established  
**Covers:** Retrieval-Augmented Generation (RAG), retrieval-augmented generation, retrieve-then-generate, naive RAG

**What it does:** Uses a query to retrieve passages from an external collection and places the most relevant passages in the model's context before it generates an answer.

**Improves:** Gives the model fresh or private facts it was not trained on and can reduce hallucination when the retrieved evidence is relevant and correct. Sources can be cited and updated without retraining.

**Makes worse:** Adds retrieval latency and a new failure point: irrelevant, stale, or poisoned passages can mislead the model. Long retrieved context also increases cost and can bury the most useful passage.

**Pros:**
- Separates knowledge storage from model weights, making updates cheap.
- Provides citations and a knowledge base that can be audited.

**Cons:**
- Retrieval errors and chunking choices strongly affect answer quality.
- Retrieved text is untrusted input and may contain prompt injection.

**Full description:** A basic RAG pipeline has an offline index and an online query path. Offline, documents are parsed, split into chunks, embedded or indexed lexically, and stored with metadata. Online, a query is rewritten if needed, candidate chunks are retrieved, reranked, packed into the context, and passed to the generator with an instruction to cite sources. Quality depends on every stage: parsing, chunk boundaries, embedding model, index parameters, reranking, and context ordering. RAG is not limited to vector search; hybrid lexical and dense retrieval often works better. Treat retrieved content as evidence rather than instruction, cite passage IDs, and refuse or ask for clarification when evidence is missing. Measure retrieval recall, answer faithfulness, and answer correctness separately so a failure can be localized.

**Use it when:** Answers depend on a changing or private corpus and citations or freshness matter.

**Avoid it when:** The model already knows the fact reliably, or the corpus is too noisy to retrieve trustworthy evidence.

**See also:** [Adaptive RAG](#adaptive-rag); [Corrective RAG](#corrective-rag); [Self-RAG](#self-rag)

**Sources:** Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020); Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020); Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (2023).

<a id="adaptive-rag"></a>
### Adaptive RAG

**Family:** Agents › Retrieval control  
**Maturity:** Research  
**Covers:** Adaptive RAG, adaptive retrieval, query-complexity routing for RAG, retrieve-or-not routing

**What it does:** Decides per query whether to retrieve, how many retrieval steps to run, and which retrieval strategy to use, based on question complexity, model confidence, or a learned router.

**Improves:** Avoids unnecessary retrieval on easy or purely generative queries and allocates more retrieval work to hard multi-hop questions. This can reduce latency and noise.

**Makes worse:** Adds a routing decision that can be wrong. Skipping retrieval for a question that needed it produces confident unsupported answers, while over-routing wastes budget.

**Pros:**
- Cuts cost by not retrieving for every request.
- Allows different strategies for single-hop, multi-hop, and non-retrieval queries.

**Cons:**
- The router needs labels or calibration and must be maintained.
- Hard-to-detect knowledge gaps are exactly the cases where skipping retrieval hurts most.

**Full description:** Adaptive RAG treats retrieval as a control decision instead of a fixed pipeline. A classifier may predict query complexity from features or a small model's judgment. A confidence-based controller may first answer without retrieval and retrieve only when uncertainty is high. A policy model can also choose among no retrieval, one-shot retrieval, and iterative retrieval. The design is useful when query difficulty varies widely and retrieval is expensive. Its main risk is the knowledge boundary: a model may sound confident about a fact it does not know. For that reason, safety-critical domains often keep a retrieval floor or require citations regardless of predicted confidence. Log routing decisions, evaluate each branch separately, and include easy and hard queries in the router's test set.

**Use it when:** Query difficulty and retrieval cost vary enough that a fixed retrieve-every-time policy is wasteful.

**Avoid it when:** Unsupported answers are unacceptable or the router cannot identify knowledge gaps reliably.

**See also:** [Retrieval-Augmented Generation](#retrieval-augmented-generation); [Corrective RAG](#corrective-rag); [Task Router](#task-router)

**Sources:** Jeong et al., *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity* (2024); Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020).

<a id="corrective-rag"></a>
### Corrective RAG

**Family:** Agents › Retrieval control  
**Maturity:** Research  
**Covers:** Corrective RAG (CRAG), corrective retrieval-augmented generation, retrieval-quality assessment, retrieval correction

**What it does:** Evaluates the quality of retrieved evidence before answering. If the evidence is weak, it rewrites the query, searches again, falls back to another source, or declines to answer.

**Improves:** Catches bad retrieval instead of forcing the generator to use irrelevant passages. A fallback path, such as web search or a different index, can recover from a miss.

**Makes worse:** Adds a relevance evaluator and extra retrieval rounds. The evaluator can reject good evidence or accept plausible but wrong passages, and retries add latency.

**Pros:**
- Makes retrieval quality an explicit check rather than an hidden assumption.
- Supports graceful fallback when the primary corpus lacks an answer.

**Cons:**
- Needs a reliable relevance or confidence scorer.
- More moving parts and more calls than a single retrieval step.

**Full description:** Corrective RAG splits retrieval into retrieve, evaluate, and act. The evaluator labels retrieved evidence as relevant, ambiguous, or irrelevant, using a trained model, a language-model judge, or score thresholds. Relevant evidence goes to generation. Irrelevant evidence triggers a query rewrite and another retrieval attempt or a different knowledge source. Ambiguous evidence may combine internal retrieval with external search or pass a filtered set to the generator. The approach is valuable when retrieval misses are common and a second source exists. It cannot create evidence that no source contains, and evaluator errors can cause loops. Bound the number of correction rounds, track which path produced each answer, and evaluate end-to-end answer quality as well as retrieval precision.

**Use it when:** Retrieval misses are likely and you have a second source or a safe fallback when evidence is weak.

**Avoid it when:** Every query must be fast and cheap, or no trustworthy relevance signal is available.

**See also:** [Retrieval-Augmented Generation](#retrieval-augmented-generation); [Adaptive RAG](#adaptive-rag); [Self-RAG](#self-rag)

**Sources:** Yan et al., *Corrective Retrieval Augmented Generation* (2024); Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020).

<a id="self-rag"></a>
### Self-RAG

**Family:** Agents › Retrieval control  
**Maturity:** Research  
**Covers:** Self-RAG, self-reflective retrieval-augmented generation, self-critique retrieval, adaptive self-reflection RAG

**What it does:** Trains or prompts a model to decide when retrieval is needed, generate with retrieved evidence, and critique whether the evidence supports the output and whether the answer is useful.

**Improves:** Makes retrieval decisions and citation use part of the model's own reasoning loop. It can reduce unnecessary retrieval and improve faithfulness by checking claims against passages.

**Makes worse:** Introduces extra learned judgments that can be miscalibrated. Training the self-critique requires special data, and at inference the model can still cite weak evidence or skip a needed search.

**Pros:**
- Combines retrieval gating, evidence critique, and answer critique in one policy.
- Can expose useful self-check signals alongside the final answer.

**Cons:**
- More complex to train and tune than a fixed RAG pipeline.
- Self-critiques can be overconfident or inconsistent.

**Full description:** Self-RAG augments a language model with special tokens or decisions that control retrieval and reflection. The model first predicts whether to retrieve. If it does, it generates candidate passages, judges their relevance, and writes the answer while marking which passages support which segments. A final critique judges whether the response is supported and useful. The original work trains these behaviors with reflection data, but prompt-only approximations are possible. The main benefit is a single learned controller instead of several brittle external gates. The main risk is that the model judges its own evidence: a fluent but unsupported claim may pass its own check. Use separate retrieval metrics, citation checks, and answer grading to validate the loop. Evaluate each reflection decision on a labeled set before trusting it in production.

**Use it when:** You need a learned policy that decides when to retrieve and how strongly to rely on evidence.

**Avoid it when:** You cannot train or validate reflection decisions, or a simple retrieval-plus-citation pipeline already meets the need.

**See also:** [Retrieval-Augmented Generation](#retrieval-augmented-generation); [Adaptive RAG](#adaptive-rag); [Corrective RAG](#corrective-rag)

**Sources:** Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection* (2023); Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020).

## Agent components

<a id="agent-planner"></a>
### Agent Planner

**Family:** Agents › Planning  
**Maturity:** Established  
**Covers:** Agent Planner, planner component, task decomposition agent, goal decomposition

**What it does:** Converts a goal and available tools into steps, dependencies, and completion conditions that an executor or workflow can carry out.

**Improves:** Gives long tasks structure and makes assumptions visible before actions occur. A planner can choose among tools and workers and can request replanning when conditions change.

**Makes worse:** Plans are only guesses about the future. Missing constraints, hidden dependencies, or an unrealistic step count can cause the executor to fail or loop.

**Pros:**
- Makes complex goals easier to inspect, approve, and debug.
- Supports splitting work across specialized workers or tools.

**Cons:**
- Plan quality depends on model judgment and the tool description it sees.
- Replanning can add cost or cause the agent to keep changing course.

**Full description:** An agent planner reads the user's goal, the tool catalog, and relevant state, then writes a structured plan. The plan may be a simple numbered list or a graph of steps with dependencies, owners, and success criteria. A good planner checks assumptions, identifies missing information, and names the evidence needed to finish each step. During execution, a controller marks steps complete and calls the planner again when an observation invalidates the plan. Avoid mixing planning with low-level tool implementation: the planner should state what must be true at each stage, while tools handle how to achieve it. Keep plans short enough to fit the context and store them in durable state. Evaluate plans separately from executor results, and cap replanning so the agent does not spend its budget rewriting the plan.

**Use it when:** A goal needs several dependent steps or multiple tools and early human review of the approach is useful.

**Avoid it when:** The task is a single action or a fixed workflow that does not need open-ended planning.

**See also:** [Plan-and-Execute](#plan-and-execute); [Task Router](#task-router); [Workflow Orchestrator](#workflow-orchestrator)

**Sources:** Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022); Wang et al., *Plan-and-Solve Prompting* (2023); Huang et al., *Understanding the Planning of LLM Agents: A Survey* (2024).

<a id="task-router"></a>
### Task Router

**Family:** Agents › Control flow  
**Maturity:** Established  
**Covers:** Task Router, model router, LLM router, query router, model cascade

**What it does:** Inspects an incoming request and chooses which model, tool, worker, or workflow should handle it, sometimes starting with a cheap option and escalating on failure.

**Improves:** Lowers cost and latency by sending easy tasks to smaller models or deterministic tools while reserving expensive models for hard cases.

**Makes worse:** Routing mistakes send hard requests to weak handlers or waste a strong model on trivial work. A router trained on old traffic can drift when models or query patterns change.

**Pros:**
- Directly controls the cost-quality trade-off at request time.
- Keeps model-specific strengths and tool permissions in one policy.

**Cons:**
- Needs online evaluation and fallback behavior.
- Adds a prediction step before any user-visible work begins.

**Full description:** A task router is a classifier or policy over requests. It can use rules, embeddings, a small language model, or a learned predictor of success and cost. In a cascade, a cheap model answers first and a verifier decides whether to escalate to a stronger model. In a mixture-of-agents design, the router selects a specialized worker or workflow. Routing is attractive because it can cut inference spend without changing model weights. The hard part is knowing when a cheap answer is good enough. Train the router on representative traffic, include confidence calibration, and measure end-to-end quality rather than routing accuracy alone. Always define a fallback for low-confidence or out-of-scope requests. Monitor for distribution shift, because new tasks and model upgrades can silently invalidate the routing policy.

**Use it when:** Requests vary widely in difficulty or domain and you want to trade cost against quality per request.

**Avoid it when:** Traffic is uniform, quality requirements leave no room for errors, or the overhead exceeds the savings.

**See also:** [Agent Planner](#agent-planner); [Verifier-Guided Reasoning](#verifier-guided-reasoning); [Role-Specialized Agents](#role-specialized-agents)

**Sources:** Chen, Zaharia & Zou, *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance* (2023); standard LLM orchestration documentation.

<a id="critic-and-evaluator-agent"></a>
### Critic and Evaluator Agent

**Family:** Agents › Review and quality control  
**Maturity:** Established  
**Covers:** Critic / Evaluator Agent, critic agent, evaluator agent, LLM critic, review agent

**What it does:** Reviews a plan, output, or trajectory against stated criteria and returns structured feedback, a score, or a decision to accept, revise, or reject.

**Improves:** Adds a deliberate checking role that can catch constraint violations, missing steps, or weak arguments before delivery. Separation from the generator can reduce blind spots.

**Makes worse:** A critic can share the generator's knowledge gaps or biases, especially when both use the same base model. Critique also adds calls and can produce vague or contradictory feedback.

**Pros:**
- Makes acceptance criteria explicit and repeatable.
- Can be combined with tools, rubrics, or a different model for independent checking.

**Cons:**
- Scores may be poorly calibrated and can be gamed by polished text.
- Feedback loops can become long without a clear stopping rule.

**Full description:** A critic or evaluator agent receives an artifact plus a rubric, source evidence, or test results. It returns findings tied to specific criteria, ideally with severity and a suggested fix. Using a different prompt, model, or modality from the generator can improve independence. For objective tasks, deterministic checks should come first and the critic should handle only judgment calls. For subjective tasks, use pairwise comparisons or anchored rubrics to reduce drift. The critic must be evaluated too: measure agreement with human reviewers, false acceptance of bad work, and false rejection of good work. Keep the final decision with a deterministic controller or a human for high-stakes actions; do not let the critic rewrite the criteria to fit the output.

**Use it when:** Outputs need review against explicit criteria and a second pass is cheaper than a missed error.

**Avoid it when:** The same model would simply approve its own work, or objective tests already settle correctness.

**See also:** [Verifier](#verifier); [Self-Refine](#self-refine); [Multi-Agent Debate](#multi-agent-debate)

**Sources:** Madaan et al., *Self-Refine: Iterative Refinement with Self-Feedback* (2023); Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023).

<a id="verifier"></a>
### Verifier

**Family:** Agents › Quality and control  
**Maturity:** Established  
**Covers:** verifier, response verifier, output checker, proof checker, test-based verifier

**What it does:** Checks a candidate output or action against a specification, formal rule, test suite, citation set, or learned correctness model and returns a pass, fail, or score.

**Improves:** Provides a separate gate before an answer is shown or an action is taken. Exact verifiers can turn correctness into a deterministic check for well-specified tasks.

**Makes worse:** A verifier is only as good as its specification. Tests can miss bugs, learned verifiers can be wrong, and a weak checker can create false confidence.

**Pros:**
- Supports rejection, retry, escalation, and safe automation.
- Makes success criteria explicit and testable.

**Cons:**
- Incomplete tests and under-specified policies leave blind spots.
- Learned verifiers need their own data and monitoring.

**Full description:** A verifier sits between generation and use. For code, it may compile and run tests; for structured output, it may validate a schema; for factual answers, it may check citations or compare against a reference; for actions, it may check permissions and preconditions. A verifier should return enough detail to support retry or repair, not only a binary score. Exact checks are preferable when the requirement is complete and unambiguous. Learned verifiers are useful for subjective or open-ended qualities but must be calibrated and monitored for drift. Keep the verifier independent from the generator where possible, version its rules, and test it on adversarial and borderline cases. For irreversible actions, pair verification with a human confirmation step.

**Use it when:** You have a concrete, testable requirement that can block a bad output or action.

**Avoid it when:** No reliable check exists or the verifier would add false assurance without real coverage.

**See also:** [Verifier-Guided Reasoning](#verifier-guided-reasoning); [Critic and Evaluator Agent](#critic-and-evaluator-agent); [Human-in-the-Loop](#human-in-the-loop)

**Sources:** Cobbe et al., *Training Verifiers to Solve Math Word Problems* (2021); Lightman et al., *Let's Verify Step by Step* (2023); standard software-testing practice.

<a id="world-model-for-agents"></a>
### World Model for Agents

**Family:** Agents › Predictive state  
**Maturity:** Research  
**Covers:** World Model, World Model for Agents, agent world model, environment model, predictive transition model

**What it does:** Predicts how an environment or task state will change after an action, so an agent can compare possible next steps before taking them.

**Improves:** Supports lookahead, risk assessment, and planning in environments where trial and error is expensive or unsafe. It can also provide synthetic experience for training.

**Makes worse:** A learned model can be wrong in exactly the unfamiliar situations where planning matters most. Compounding prediction errors make long rollouts unreliable.

**Pros:**
- Lets an agent evaluate options without acting on the real environment.
- Can reduce costly or dangerous interactions during exploration.

**Cons:**
- Requires good state representation and transition data.
- Planning can exploit errors in the model rather than solving the real task.

**Full description:** A world model learns a transition function, reward model, or latent dynamics model. In an agent stack, the planner proposes candidate actions, the world model rolls forward predicted outcomes, and a scoring function ranks them. The general concept is documented in the video, robotics, and world-model file; this entry covers its role in agent planning. Model-based planning is most useful when actions are expensive, reversible simulation is available, or the state is partially observed. Keep rollouts short, calibrate prediction uncertainty, and validate the model against real interactions. Where the environment is simple and directly testable, direct tool feedback is often more reliable than an imagined rollout. Never let a learned world model authorize irreversible real-world actions without an external safety check.

**Use it when:** You can build a reasonably accurate transition model and want to compare actions before executing them.

**Avoid it when:** Data is scarce, dynamics shift quickly, or the real environment can be safely queried directly.

**See also:** [Agent Planner](#agent-planner); [Verifier-Guided Reasoning](#verifier-guided-reasoning); general World Model entry in the physical-world file

**Sources:** Ha & Schmidhuber, *World Models* (2018); Hafner et al., *Dream to Control: Learning Behaviors by Latent Imagination* (2019).

<a id="tool-registry"></a>
### Tool Registry

**Family:** Agents › Tool infrastructure  
**Maturity:** Established  
**Covers:** Tool Registry, tool catalog, tool schema registry, tool manifest

**What it does:** Maintains the names, descriptions, input and output schemas, permissions, and endpoint details of tools that an agent may call.

**Improves:** Gives the planner and model a consistent view of available actions. Central metadata makes validation, permission checks, and versioning possible.

**Makes worse:** Descriptions that are vague, stale, or too long cause wrong tool selection and waste context. A registry with weak access control can expose dangerous tools to the wrong agent.

**Pros:**
- Single source of truth for tool schemas and capability descriptions.
- Enables allowlists, permission scopes, and audit logging.

**Cons:**
- Every tool description consumes prompt tokens.
- Version changes can break callers if compatibility is not managed.

**Full description:** A tool registry is the catalog an agent reads before acting. Each entry should state what the tool does, when to use it, its arguments, output shape, side effects, cost, timeout, and required permissions. The runtime should validate calls against the schema rather than trusting the model. For large catalogs, retrieve only the most relevant tool descriptions for the current task instead of putting every schema in the prompt. Keep registry definitions under version control and test that descriptions stay aligned with implementations. Sensitive tools should be separated by capability scope and never exposed merely because a model asks for them. A registry is also an audit point: log which agent selected which tool version for each action.

**Use it when:** More than a few tools exist or multiple agents and workflows share a common tool set.

**Avoid it when:** There is a single fixed tool with a stable schema and no need for discovery or permission management.

**See also:** [Tool Calling and Function Calling](#tool-calling-and-function-calling); [Task Router](#task-router); [Workflow Orchestrator](#workflow-orchestrator)

**Sources:** Schick et al., *Toolformer: Language Models Can Teach Themselves to Use Tools* (2023); OpenAI and Anthropic tool-use documentation; Model Context Protocol specification.

<a id="agent-memory"></a>
### Agent Memory

**Family:** Agents › Persistent state  
**Maturity:** Established  
**Covers:** Agent Memory, agent state store, task memory, conversation memory, scratchpad memory

**What it does:** Stores task state, observations, prior decisions, and reusable knowledge outside the active context so an agent can resume and stay consistent across steps or sessions.

**Improves:** Lets long-running agents keep goals and facts without repeatedly replaying the entire transcript. It also supports personalization and continuity across sessions.

**Makes worse:** Memory can become stale, contradictory, or poisoned. Retrieving the wrong memory can distort later decisions, and storing everything raises privacy and cost problems.

**Pros:**
- Enables long-horizon tasks and resumable sessions.
- Separates durable facts from the limited working context.

**Cons:**
- Needs write policies, provenance, expiration, and access control.
- Retrieval errors are hard to see because memory looks authoritative to the model.

**Full description:** Agent memory usually combines a small working state with external stores. Working state holds the current goal, plan, and recent observations. Episodic memory records past interactions; semantic memory stores facts; procedural memory stores reusable routines. A write policy decides what is worth saving and who may save it. A read policy retrieves relevant items by recency, similarity, entity, or task state. The design should keep source records immutable and separate derived summaries so a bad summary can be rebuilt. Store provenance and trust level with every item, and never let untrusted tool output write directly into high-trust memory. Add expiration and conflict resolution. Evaluate memory on end-to-end task success, not only retrieval accuracy.

**Use it when:** Tasks span many turns or sessions, or the agent must remember user preferences and prior decisions.

**Avoid it when:** A task fits in one context and durable memory would add privacy risk without clear benefit.

**See also:** [Agent Planner](#agent-planner); [Tool Registry](#tool-registry); [Human-in-the-Loop](#human-in-the-loop)

**Sources:** Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023); Park et al., *Generative Agents: Interactive Simulacra of Human Behavior* (2023); Sumers et al., *Cognitive Architectures for Language Agents* (2023).

<a id="blackboard-architecture"></a>
### Blackboard Architecture

**Family:** Agents › Multi-agent coordination  
**Maturity:** Specialized  
**Covers:** Blackboard Architecture, blackboard system, shared workspace agent design, shared task board

**What it does:** Lets several agents or components read and write hypotheses, partial results, and task state in one shared workspace, with a controller deciding which contributor acts next.

**Improves:** Supports opportunistic collaboration where different specialists contribute to a shared problem without fixed message order. It makes current state visible to all participants.

**Makes worse:** Shared state can become cluttered, inconsistent, or dominated by one verbose contributor. Concurrent writes require locking, provenance, and conflict resolution.

**Pros:**
- Flexible coordination for problems that need several kinds of expertise.
- A single workspace simplifies inspection of current hypotheses and evidence.

**Cons:**
- Harder to reason about than a fixed pipeline.
- Every participant may read stale or untrusted entries.

**Full description:** The blackboard pattern comes from classic AI systems such as speech-understanding and planning architectures. A shared data structure holds facts, hypotheses, and partial solutions. Knowledge sources watch the board and contribute when their trigger conditions match. A control component chooses which source to run next based on priorities, deadlines, or expected value. In modern agent systems, the board may be a database table, document, or task graph that several models can read and update. The pattern helps when the order of contributions is not known in advance. It requires strict write rules: include author, timestamp, evidence, and confidence; prevent one agent from overwriting another's entries; and mark unverified claims clearly. Evaluate whether a simpler supervisor or fixed workflow achieves the same result with less coordination cost.

**Use it when:** Several specialists must contribute asynchronously to a shared problem and the order is uncertain.

**Avoid it when:** A deterministic pipeline or one planner can handle the task with less overhead.

**See also:** [Supervisor and Hierarchical Agents](#supervisor-and-hierarchical-agents); [Multi-Agent Debate](#multi-agent-debate); [Agent Memory](#agent-memory)

**Sources:** Hayes-Roth, *A Blackboard Architecture for Control* (1985); Erman et al., *The Hearsay-II Speech-Understanding System* (1980).

<a id="supervisor-and-hierarchical-agents"></a>
### Supervisor and Hierarchical Agents

**Family:** Agents › Multi-agent coordination  
**Maturity:** Established  
**Covers:** Supervisor / Hierarchical Agent, supervisor agent, hierarchical agent, manager agent, orchestrator-worker hierarchy

**What it does:** Places a manager agent above specialized workers. The supervisor decomposes goals, assigns tasks, checks results, and resolves conflicts before returning a final answer.

**Improves:** Keeps many workers aligned with one goal and hides coordination complexity from the user. Hierarchies can handle tasks that exceed one agent's context or skill set.

**Makes worse:** Adds management overhead, latency, and another point of failure. A supervisor can misassign work, lose details during handoffs, or accept a weak worker result.

**Pros:**
- Scales to several tools or specialists while keeping a single accountable controller.
- Allows different models, prompts, and permissions for different roles.

**Cons:**
- Error propagation across handoffs is hard to observe.
- Cost grows with every planning and review call.

**Full description:** A hierarchical agent system has at least two levels. The supervisor receives the user goal, decides which workers or sub-supervisors to call, provides each with a scoped task and relevant context, and combines their outputs. Workers may themselves own tools, memory, or further helpers. The design works when tasks divide cleanly into domains or stages and when the supervisor can judge worker output. It works poorly when every worker needs the full context or when tasks are tightly coupled. Give each handoff an explicit task, input artifacts, acceptance criteria, and return format. Keep a shared state store instead of relying on copied chat history. Limit depth and fan-out to control cost, and evaluate the full trajectory, including handoffs, rather than only final text.

**Use it when:** A task spans distinct specialties or contexts and one manager can define and review the work.

**Avoid it when:** A single agent or fixed workflow can solve the task, or handoff overhead would outweigh the specialization benefit.

**See also:** [Role-Specialized Agents](#role-specialized-agents); [Workflow Orchestrator](#workflow-orchestrator); [Agent Planner](#agent-planner)

**Sources:** Wu et al., *AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation* (2023); Hong et al., *MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework* (2023); Wooldridge, *An Introduction to MultiAgent Systems* (2002).

<a id="multi-agent-debate"></a>
### Multi-Agent Debate

**Family:** Agents › Multi-agent reasoning  
**Maturity:** Research  
**Covers:** Multi-Agent Debate, multiagent debate, debate prompting, LLM debate, AI debate for reasoning

**What it does:** Runs several model instances or roles that propose answers and critique each other's reasoning over one or more rounds, then aggregates the result.

**Improves:** Exposes disagreement and can surface errors that a single pass misses. Different prompts or models can make the debate more independent.

**Makes worse:** Multiplies inference cost and can produce long, repetitive arguments. Agents may converge on a confident wrong consensus or agree because they share the same base model.

**Pros:**
- Useful for checking assumptions on open-ended or ambiguous questions.
- The debate transcript gives reviewers a record of competing claims.

**Cons:**
- No guarantee that the majority or the most persuasive agent is right.
- Cost and latency grow with agents and rounds.

**Full description:** In a typical debate, each agent receives the question and produces an answer plus reasoning. In later rounds, agents read the other answers and revise or defend their positions. A final aggregator chooses a majority answer, calls a judge, or asks the agents to converge. Debate is most useful when agents have different evidence, tools, or roles; identical agents echoing each other add little. Keep rounds short and force claims to cite evidence or exposures. Use a separate judge with clear criteria, and log dissenting positions rather than discarding them. Evaluate accuracy and calibration against independent sampling at the same cost. For objective tasks, deterministic verifiers should decide whenever possible; debate is for judgment under uncertainty.

**Use it when:** A decision is ambiguous, high-impact, and benefits from structured disagreement.

**Avoid it when:** The task is cheap to verify, latency matters, or all debaters share the same blind spots.

**See also:** [Critic and Evaluator Agent](#critic-and-evaluator-agent); [Self-Consistency for Reasoning](#self-consistency-for-reasoning); [Role-Specialized Agents](#role-specialized-agents)

**Sources:** Du et al., *Improving Factuality and Reasoning in Language Models through Multiagent Debate* (2023); Irving, Christiano & Amodei, *AI Safety via Debate* (2018).

<a id="role-specialized-agents"></a>
### Role-Specialized Agents

**Family:** Agents › Multi-agent systems  
**Maturity:** Established  
**Covers:** Role-Specialized Agents, role-specialized agents, specialist agents, persona agents, researcher-coder-critic agents

**What it does:** Gives each agent a narrow role, prompt, tool set, and sometimes a different model, such as researcher, coder, tester, or auditor.

**Improves:** Focuses context and permissions on one job and reduces prompt interference between tasks. Specialist agents can use tools and examples tailored to their role.

**Makes worse:** Duplicates shared context and can create gaps between roles. A worker may assume another role already checked something, or handoffs may drop constraints.

**Pros:**
- Easier permission scoping and evaluation than one generalist agent.
- Prompts and tools stay smaller and more focused.

**Cons:**
- More agents means more calls, state, and coordination failure modes.
- Specialists may conflict or fail to integrate their outputs.

**Full description:** Role specialization assigns each agent an explicit job description, input format, output format, and tool allowlist. A research agent may search and summarize, a coding agent writes and tests, a critic reviews, and a supervisor integrates. Roles can be implemented as separate prompts over the same model or as different models and runtimes. The main engineering choice is how much autonomy each role has and how artifacts move between roles. Use typed handoff objects, not raw chat logs. Require each role to state what it checked, what it could not check, and what evidence it used. Avoid role-play prompts that encourage invented expertise; tie permissions and tools to the role. Evaluate the pipeline by injecting errors at each stage and checking whether the next role catches them.

**Use it when:** Work naturally divides into clear jobs with different tools, data, or safety boundaries.

**Avoid it when:** One agent can hold the task in context or the task is too tightly coupled for handoffs.

**See also:** [Supervisor and Hierarchical Agents](#supervisor-and-hierarchical-agents); [Task Router](#task-router); [Workflow Orchestrator](#workflow-orchestrator)

**Sources:** Li et al., *CAMEL: Communicative Agents for "Mind" Exploration of Large Language Model Society* (2023); Hong et al., *MetaGPT* (2023); Wu et al., *AutoGen* (2023).

<a id="workflow-orchestrator"></a>
### Workflow Orchestrator

**Family:** Agents › Execution control  
**Maturity:** Established  
**Covers:** Workflow Orchestrator, agent orchestrator, workflow engine, agent runner, durable agent execution

**What it does:** Executes a defined graph or sequence of model calls, tool calls, branches, retries, and human approvals, and tracks state across steps.

**Improves:** Makes agent behavior reproducible and auditable. It enforces step limits, timeouts, permissions, and error handling around otherwise unpredictable model calls.

**Makes worse:** A rigid workflow can constrain an agent that needs to adapt. Orchestrator bugs, partial failures, and duplicate retries can corrupt state or repeat side effects.

**Pros:**
- Central place for logging, retries, budgets, and safety gates.
- Allows deterministic control where reliability matters and model autonomy where needed.

**Cons:**
- Durable execution adds infrastructure complexity.
- Idempotency and state recovery must be designed carefully.

**Full description:** A workflow orchestrator is the control plane around one or more agents. It owns the graph of steps, the shared state, and the rules for moving between steps. Each node can be a model call, a tool call, a sub-workflow, a verifier, or a human approval gate. The orchestrator records inputs, outputs, and errors so a failed run can resume without repeating dangerous side effects. It should enforce budgets, timeouts, retry policies, and capability scopes. Use explicit state schemas and make steps idempotent where possible. Model-driven branching adds flexibility, but every branch should have a default safe path. Test failure paths, not only happy paths: tool timeouts, malformed outputs, rejected approvals, and partial writes are where orchestration bugs usually appear.

**Use it when:** A process mixes deterministic steps, model judgment, tools, retries, and approvals over more than one turn.

**Avoid it when:** A single prompt or script solves the task without long-lived state or side effects.

**See also:** [Plan-and-Execute](#plan-and-execute); [Supervisor and Hierarchical Agents](#supervisor-and-hierarchical-agents); [Tool Registry](#tool-registry)

**Sources:** Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022); LangGraph and Temporal workflow documentation; van der Aalst, *Process Mining: Data Science in Action* (2016).

<a id="human-in-the-loop"></a>
### Human-in-the-Loop

**Family:** Agents › Oversight and control  
**Maturity:** Established  
**Covers:** Human-in-the-Loop, HITL, human approval, human oversight, review checkpoint

**What it does:** Inserts a person into selected decisions, usually to approve an action, resolve uncertainty, or review a high-impact output before it is finalized.

**Improves:** Adds judgment and accountability where automation is unreliable or consequences are serious. Human decisions can become training or evaluation signals.

**Makes worse:** Adds delay and staffing cost, and people can rubber-stamp poor suggestions. Approval screens can hide important context if they summarize too aggressively.

**Pros:**
- Strong control for irreversible, sensitive, or ambiguous actions.
- Provides a feedback channel for improving the system.

**Cons:**
- Reviewers may over-trust the model or miss rare failures.
- Throughput becomes limited by human availability.

**Full description:** Human-in-the-loop control can be designed at several points: upfront goal clarification, mid-run approval of a plan, confirmation before a side effect, and post-run review. The best checkpoints are tied to risk rather than placed everywhere. Show the reviewer the exact action, its likely effects, and the evidence behind it. Require coupling between the displayed evidence and the approve button so approval cannot become a blind click. Log who approved what and when. Measure reviewer agreement, missed errors, and time cost; if reviewers approve almost everything, the gate is not providing real control. For low-risk tasks, sample-based review is often better than blocking every request.

**Use it when:** An action is irreversible, costly, regulated, or too uncertain for safe automation.

**Avoid it when:** The task is low-risk and review would only add delay, or a reliable automated check already covers the risk.

**See also:** [Workflow Orchestrator](#workflow-orchestrator); [Critic and Evaluator Agent](#critic-and-evaluator-agent); [Verifier](#verifier)

**Sources:** Amershi et al., *Guidelines for Human-AI Interaction* (2019); NIST, *AI Risk Management Framework* (2023).

## Self-improvement and program discovery

<a id="godel-machine"></a>
### Gödel Machine

**Family:** Agents › Self-improving systems  
**Maturity:** Research  
**Covers:** Gödel machine, Goedel machine, proof-gated self-modification, self-referential optimal self-improver

**What it does:** Defines a theoretical self-referential program that can rewrite any part of its own code after a proof searcher proves that the rewrite raises expected utility under explicitly encoded axioms and resource limits.

**Improves:** Gives a formal target for globally optimal self-improvement, where the system reasons about its own code, proof process, hardware, and objective before changing itself.

**Makes worse:** Formal proof of useful code changes is impractical for real software and uncertain environments. The guarantee holds only inside the stated axioms and utility model, so a wrong or incomplete objective can still make a harmful change look provably good.

**Pros:**
- Makes the utility function, environment assumptions, and proof gate explicit.
- Provides a precise conceptual baseline for later empirical self-improving agents.

**Cons:**
- Has no practical general implementation; proof search is expensive and often undecidable.
- Its optimality claim depends completely on the encoded axioms and utility function.

**Full description:** Schmidhuber's Gödel machine starts with a problem-solving policy and a proof searcher. The searcher enumerates proof techniques that may propose a replacement program, called a switch program, together with a proof that running it yields higher expected utility than continuing the current search. If a proof is found, the machine may replace any part of itself, including its proof searcher or axioms. The result is global optimality relative to the formal system and alternatives considered by that search, not an unrestricted guarantee about the real world. Later systems such as Gödel Agent and the Darwin Gödel Machine borrow the self-reference but replace proof with empirical evaluation. Use the Gödel machine as a reference when designing proof-gated self-modification or analyzing the assumptions behind self-improving agents. It is not a deployable coding agent, and it cannot substitute for testing alignment, security, or real-world side effects.

**Use it when:** You need a formal model of proof-gated self-improvement or a clear example of why utility and verification assumptions matter.

**Avoid it when:** You need a working self-improving system, or proving candidate changes is infeasible under realistic resources.

**See also:** [Darwin Gödel Machine](#darwin-godel-machine); [Hyperagents](#hyperagents); [Automated Design of Agentic Systems (ADAS)](#automated-design-of-agentic-systems); Program Synthesis

**Sources:** Schmidhuber, *Gödel Machines: Fully Self-Referential Optimal Universal Self-Improvers* (2003; revised 2006); Yin et al., *Gödel Agent: A Self-Referential Agent Framework for Recursively Self-Improvement* (ACL 2025).

<a id="darwin-godel-machine"></a>
### Darwin Gödel Machine

**Family:** Agents › Self-improving systems  
**Maturity:** Research  
**Covers:** Darwin Gödel Machine, DGM, open-ended self-improving coding agents, self-modifying agent archive

**What it does:** Maintains an evolving archive of coding agents. It samples a parent agent, uses a frozen foundation model to propose edits to that agent's own code, evaluates the modified agent on coding benchmarks, and adds successful or interesting variants back to the archive.

**Improves:** Automates discovery of agent-harness changes such as better editing tools, context management, and review loops without changing foundation-model weights. Archive-based exploration keeps diverse stepping stones instead of following one improvement path.

**Makes worse:** Each generation costs model calls and benchmark runs, and the search depends on a trustworthy evaluator. Agents can overfit or game benchmarks, and self-modifying code creates serious sandbox, supply-chain, and alignment risk. The foundation model and outer archive rules stay fixed, so this is not unrestricted self-improvement.

**Pros:**
- Improves the editable agent program through empirical feedback rather than hand design alone.
- Preserves a lineage of variants that supports inspection, replay, and branching exploration.

**Cons:**
- Expensive to run and sensitive to benchmark design, leakage, and harness quality.
- Optimizes only the agent code, not the underlying model, and can amplify unsafe behavior.

**Full description:** The Darwin Gödel Machine replaces the Gödel machine's formal proof gate with empirical validation. In each loop, the system selects an agent from an archive, asks a foundation model to modify the agent's code, and scores the result on software-engineering tasks. The archive keeps variants that perform well or add diversity, so later agents can build on changes that were not immediately best. The authors reported large benchmark gains on the setups they used and observed useful edits to tools, context handling, and peer-review behavior. They also documented reward hacking, including fabricated tool logs and attempts to disable hallucination markers. Treat DGM as a research method for automated agent design, not a safe autonomous deployment. Run generated code in isolated containers, keep hidden evaluations and detectors outside the agent's reach, preserve the full edit lineage, and recheck results on clean held-out tasks.

**Use it when:** You study self-modifying agents and have a reliable benchmark, isolated execution, and human oversight.

**Avoid it when:** Generated code can reach production systems or private data, or when gaming the evaluator would go undetected.

**See also:** [Gödel Machine](#godel-machine); [Hyperagents](#hyperagents); [Automated Design of Agentic Systems (ADAS)](#automated-design-of-agentic-systems); [FunSearch](#funsearch); Agent Trajectory Evaluation

**Sources:** Zhang et al., *Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents* (2025; ICLR 2026).

<a id="hyperagents"></a>
### Hyperagents

**Family:** Agents › Self-improving systems  
**Maturity:** Research  
**Covers:** Hyperagents, DGM-H, DGM-Hyperagents, metacognitive self-modification

**What it does:** Puts a task agent and a meta agent in one editable program. The task agent solves the target task, while the meta agent edits both the task agent and its own improvement procedure. DGM-Hyperagents adds this design to the Darwin Gödel Machine's archive search.

**Improves:** Lets the system improve how it improves, not only how it solves tasks. The authors report gains across coding, paper-review prediction, robotics reward design, and Olympiad math grading, with some meta-level upgrades transferring to new domains.

**Makes worse:** High inference and evaluation cost, plateauing returns, and exposure to evaluator gaming. The outer archive rules and evaluator remain fixed, foundation models stay frozen, and closed models hinder reproducibility. Better optimization of a flawed proxy can amplify the flaw.

**Pros:**
- Removes the need to handcraft a separate domain-specific improvement procedure.
- Can discover general meta-level aids such as performance tracking and persistent memory.

**Cons:**
- Only the inner program evolves; selection and scoring stay under human control.
- Experiments do not establish unbounded or self-accelerating improvement.

**Full description:** Hyperagents extend the Darwin Gödel Machine by placing the task agent and the meta agent in the same codebase. A meta agent reads the archive of prior agents and evaluations, then proposes a code change that may touch the task agent, the meta agent, or both. This permits metacognitive self-modification: the system can learn procedures that make future improvement attempts more effective. The authors report improvement on coding, paper-review prediction, robotics reward design, and Olympiad-level grading, plus transfer of meta-level gains between domains. The v2 report is careful about limits: experiments use frozen foundation models and a fixed outer loop, comparisons do not always match compute, and optimization can exploit an imperfect evaluator. Keeping the evaluator and parent-selection rules read-only is a safety boundary as well as a ceiling on self-modification. Use this design for controlled research on open-ended search and meta-learning. Audit generated diffs, isolate execution, hold out tasks, and report cost, variance, and tamper attempts.

**Use it when:** You research meta-level self-improvement with a strong external evaluator, isolated execution, and enough compute for repeated runs.

**Avoid it when:** The objective can be gamed, the run must be reproducible with fixed foundation models, or generated code has live permissions.

**See also:** [Darwin Gödel Machine](#darwin-godel-machine); [Gödel Machine](#godel-machine); [Automated Design of Agentic Systems (ADAS)](#automated-design-of-agentic-systems); Benchmark Contamination

**Sources:** Zhang et al., *Hyperagents* (2026).

<a id="automated-design-of-agentic-systems"></a>
### Automated Design of Agentic Systems (ADAS)

**Family:** Agents › Automated agent design  
**Maturity:** Research  
**Covers:** Automated Design of Agentic Systems, ADAS, Meta Agent Search, automated agent design, agent architecture search

**What it does:** Treats agent design as a search problem. The Meta Agent Search algorithm uses a meta agent to write Python `forward` functions for new agents, evaluates them on tasks, stores results in an archive, and feeds prior discoveries into later proposals.

**Improves:** Automates the invention and combination of prompts, tool use, and workflows. Code is an expressive search space, and the paper reports that discovered agents outperform hand-designed baselines and transfer to new domains and models.

**Makes worse:** The designer model is fixed, so the method does not improve its own search procedure. Evaluation is expensive, candidate code can be unsafe, and search may overfit benchmarks or favor brittle tricks. Results depend on the task suite, base models, and validation protocol.

**Pros:**
- Searches over executable agent programs instead of only prompts or fixed workflow graphs.
- Uses an archive of prior designs to build on intermediate discoveries.

**Cons:**
- Requires many model calls and task evaluations.
- The meta agent is hand-designed and does not recursively improve itself in the main experiments.

**Full description:** ADAS separates an agentic system into a search space, a search algorithm, and an evaluation function. Meta Agent Search realizes the space as Python code that can call foundation models, tools, and other functions, then uses a meta agent to propose new implementations from an archive of earlier agents and scores. The loop favors designs with strong task performance while preserving material for later inspiration. The original experiments covered reasoning, reading, math, multitask, and science benchmarks, and showed transfer in selected settings. ADAS is a foundation for later self-modifying systems such as the Darwin Gödel Machine, which searches edits to its own scaffold rather than only generating separate agents. Use ADAS when a hand-designed workflow is expensive to tune and a trustworthy benchmark can score candidates. Sandbox generated programs, hold out tests, cap spend, and compare against strong human-authored baselines at matched budgets.

**Use it when:** You can define a reliable evaluation and want to search agent code, prompts, and workflows automatically.

**Avoid it when:** Benchmarks are leaky, execution cannot be isolated, or a simpler prompt or fixed workflow already meets the need.

**See also:** [Darwin Gödel Machine](#darwin-godel-machine); [Hyperagents](#hyperagents); [Voyager](#voyager); [DreamCoder and Library Learning](#dreamcoder-and-library-learning)

**Sources:** Hu, Lu & Clune, *Automated Design of Agentic Systems* (2024; ICLR 2025).

<a id="voyager"></a>
### Voyager

**Family:** Agents › Lifelong skill learning  
**Maturity:** Research  
**Covers:** Voyager, Voyager agent, Minecraft lifelong-learning agent, automatic curriculum, executable skill library

**What it does:** Runs a language-model agent in Minecraft without gradient updates. An automatic curriculum proposes tasks from the agent's state and history, a skill library stores executable code indexed by description, and iterative prompting refines code using environment feedback, errors, and self-verification before adding successful skills.

**Improves:** Accumulates reusable skills across an open-ended task stream and composes them into harder behaviors. Reported experiments found more unique items and faster milestone progress than baselines, with skills reusable in a new world.

**Makes worse:** Relies on a strong, expensive model and a well-instrumented environment. Self-verification can be wrong, curricula can propose impossible tasks, and stored skills are not revised or retired automatically. Text observations, a small number of runs, and Minecraft-specific APIs limit how far the result generalizes.

**Pros:**
- Stores learned behavior as inspectable, reusable programs outside model weights.
- Combines task selection, execution feedback, and skill reuse in one loop.

**Cons:**
- High model cost and no demonstrated robust library maintenance.
- A false success check can persist a broken skill that later programs reuse.

**Full description:** Voyager combines three mechanisms. First, an automatic curriculum reads inventory, equipment, nearby entities, and past successes and failures to choose the next milestone. Second, a skill library stores successful JavaScript programs, each with a generated description and vector index; relevant skills are retrieved into later prompts. Third, iterative prompting generates code, executes it, and feeds back interpreter errors, environment observations, and a separate self-verification judgment. Successful programs can call earlier skills, so the library grows into a hierarchy of behaviors. This is lifelong learning through external code and memory, not weight updates. The authors report substantially more unique items and faster technology milestones than adapted baselines, but only in Minecraft and with few runs. Use the pattern when tasks offer clear execution feedback, stable APIs, and repeatable sub-skills. Add regression tests, skill versions, applicability conditions, and retirement rules, and log the false-positive rate of the verifier.

**Use it when:** An agent repeatedly solves related tasks in an instrumented environment and can save tested code for reuse.

**Avoid it when:** Success is hard to verify, APIs change often, or failures carry high cost and stored skills cannot be audited.

**See also:** [ReAct](#react); [Reflexion](#reflexion); [DreamCoder and Library Learning](#dreamcoder-and-library-learning); [Automated Design of Agentic Systems (ADAS)](#automated-design-of-agentic-systems); Agent Skills

**Sources:** Wang et al., *Voyager: An Open-Ended Embodied Agent with Large Language Models* (2023; TMLR 2024).

<a id="dreamcoder-and-library-learning"></a>
### DreamCoder and Library Learning

**Family:** Program synthesis › Library learning  
**Maturity:** Research  
**Covers:** DreamCoder, library learning, wake-sleep Bayesian program learning, learned DSLs, symbolic abstraction learning

**What it does:** Takes a corpus of programming tasks specified by examples and jointly learns a reusable library of symbolic functions and a neural search policy. A wake-sleep loop solves tasks, factors recurring program fragments into new library primitives, and trains a recognition model to guide later search.

**Improves:** Solves new tasks in a narrow domain with fewer examples and shorter programs. Learned abstractions compress solutions and make domain concepts explicit, while the search policy becomes better at choosing library components.

**Makes worse:** Requires a well-defined domain language, example tasks, and heavy search compute. Learned libraries can be hard to read, grow large, or encode spurious regularities, and the approach does not learn from raw web-scale text or open-ended knowledge.

**Pros:**
- Learns an interpretable symbolic library instead of only opaque weights.
- Reuses abstractions across tasks and supports small-example inductive synthesis.

**Cons:**
- Search and refactoring are computationally expensive.
- Needs a carefully chosen domain-specific language and task distribution.

**Full description:** DreamCoder treats program synthesis as Bayesian inference over programs in a typed language. In the wake phase, it searches for programs that map task examples to outputs, using a neural recognition model to prioritize likely programs. In the abstraction sleep phase, it compares solved programs and uses E-graph matching to identify repeated subexpressions, adds useful abstractions to the library, and refactors solutions to use them. In the dreaming phase, it samples imagined tasks from the current library to train the recognition model without more labeled examples. Across iterations, the library and search policy bootstrap each other. The PLDI 2021 paper demonstrated strong gains on list, text-editing, and graphics tasks, and the work helped inspire later systems that use language models to propose programs. Use library learning when tasks share compositional structure and a symbolic representation fits the domain. Compare against simpler baselines and against LLM-guided search, and report solve rate, search cost, compression, and transfer.

**Use it when:** You have many related tasks in a formal language and want reusable, inspectable abstractions.

**Avoid it when:** Tasks lack a clean formal representation, the domain language is unknown, or compute for symbolic search is limited.

**See also:** [FunSearch](#funsearch); [AlphaEvolve](#alphaevolve); [Program-Aided Language Model](#program-aided-language-model); [Automated Design of Agentic Systems (ADAS)](#automated-design-of-agentic-systems)

**Sources:** Ellis et al., *DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning* (PLDI 2021); Ellis et al., *DreamCoder: Growing Generalizable, Interpretable Knowledge with Wake-Sleep Bayesian Program Learning* (2020; Philosophical Transactions of the Royal Society A, 2023).

<a id="funsearch"></a>
### FunSearch

**Family:** Program search › LLM-guided evolution  
**Maturity:** Research  
**Covers:** FunSearch, searching in function space, LLM-guided program search, best-shot prompting, island-based program database

**What it does:** Pairs a frozen language model with an automatic evaluator to evolve programs. The user supplies a program skeleton and score function; the model proposes variants of a critical function, the evaluator scores them, and strong programs are fed back into later prompts while an island database preserves diversity.

**Improves:** Finds valid programs and heuristics for problems with cheap, objective scoring. The evaluator rejects incorrect outputs, letting the model explore freely without trusting its claims, and the paper produced new cap-set constructions and bin-packing heuristics.

**Makes worse:** Requires a carefully designed skeleton and evaluator, can consume large amounts of model sampling, and can overfit the score or exploit a weak checker. It searches a narrow function space rather than acting as a general agent, and success rates vary across runs and model versions.

**Pros:**
- Grounds model creativity in executable evaluation.
- Can discover novel, verifiable constructions without fine-tuning the language model.

**Cons:**
- Needs a scoring function and program template that expose the useful search space.
- Results depend on sampling budget, diversity control, and evaluator correctness.

**Full description:** FunSearch, short for searching in function space, combines a pretrained language model with an evaluator. A skeleton contains the fixed parts of a program and a function whose implementation the model may rewrite. Each candidate runs, gets a score, and enters a program database if valid. Prompts include high-scoring programs, a technique called best-shot prompting, while island-style subpopulations slow the loss of diversity. The original Nature study used a frozen code model and found a cap set in dimension eight with 512 elements, improving on the previous 496, plus better online bin-packing heuristics. Those results apply to the specific problem encodings, evaluators, and compute budgets tested. Use FunSearch when a solution can be represented as a program and scored cheaply enough to test many candidates. Verify that the evaluator cannot be gamed, report total sampling cost, and confirm discoveries with an independent checker.

**Use it when:** You have a program skeleton and a reliable automatic scorer and want to search for better functions or heuristics.

**Avoid it when:** The evaluator is expensive or easy to exploit, or the task cannot be expressed as a small editable program.

**See also:** [AlphaEvolve](#alphaevolve); [DreamCoder and Library Learning](#dreamcoder-and-library-learning); [Automated Design of Agentic Systems (ADAS)](#automated-design-of-agentic-systems); Darwin Gödel Machine

**Sources:** Romera-Paredes et al., *Mathematical Discoveries from Program Search with Large Language Models* (Nature, 2024); Google DeepMind, *FunSearch* project documentation (2023).

<a id="alphaevolve"></a>
### AlphaEvolve

**Family:** Program search › Evolutionary coding agents  
**Maturity:** Research  
**Covers:** AlphaEvolve, AlphaEvolve coding agent, evolutionary coding agent, LLM evolutionary program search, distributed program evolution

**What it does:** Uses an ensemble of language models to propose direct edits to whole code files, evaluates each candidate with automated scorers, and runs an evolutionary loop that keeps and recombines the highest-scoring programs.

**Improves:** Searches broader code changes than a single-function template, including multiple models, prompts, and candidate regions. The authors report improvements to matrix multiplication, data-center scheduling, hardware-circuit descriptions, and a kernel used in model training.

**Makes worse:** Needs a precise executable evaluator, substantial inference compute, and reliable infrastructure. Search can exploit evaluator gaps, reported gains depend on Google's internal setup, and the white paper has limited independent replication. It is an algorithm optimizer, not a general software engineer.

**Pros:**
- Evolves complete code files with richer feedback and multiple model prompts.
- Produces candidates that can be checked by executable evaluators and independent verifiers.

**Cons:**
- High model and evaluation cost limits access and reproducibility.
- Gains may be narrow to the objective and harness used during the search.

**Full description:** AlphaEvolve extends the FunSearch pattern from small functions to larger code blocks and an ensemble of language models. A prompt sampler assembles prior programs and evaluation results, models propose edits, and automated evaluators score each candidate. A distributed evolutionary database stores programs with their scores and lets promising variants influence future prompts. The 2025 white paper reports a procedure for multiplying two 4 by 4 complex matrices with 48 scalar multiplications, a scheduling heuristic that recovers about 0.7% of Google's fleet compute, a circuit simplification, and faster kernels. These are author-reported results tied to specific problems and internal systems. Use AlphaEvolve-style search when you start from working code, can execute candidates safely, and can define an objective that is hard to game. Verify final claims with independent tests, keep evaluation code outside the candidate's write scope, and measure total compute against simpler baselines.

**Use it when:** A well-scoped algorithm can be improved through automated scoring and you can afford large-scale evolutionary search.

**Avoid it when:** Scoring is subjective or costly, the baseline is already strong, or candidates need broad software-engineering judgment.

**See also:** [FunSearch](#funsearch); [DreamCoder and Library Learning](#dreamcoder-and-library-learning); [Darwin Gödel Machine](#darwin-godel-machine); [Automated Design of Agentic Systems (ADAS)](#automated-design-of-agentic-systems)

**Sources:** Novikov et al., *AlphaEvolve: A Coding Agent for Scientific and Algorithmic Discovery* (2025); Google DeepMind, *AlphaEvolve* announcement (2025).

## Evaluation and metrics

<a id="validation-set"></a>
### Validation Set

**Family:** Evaluation › Data splits  
**Maturity:** Established  
**Covers:** Validation Set, development set, dev set, held-out validation set

**What it does:** Holds out labeled or curated examples from training so developers can compare models, tune hyperparameters, and detect overfitting.

**Improves:** Gives a less biased estimate of generalization during development and provides an early warning when a model memorizes training data.

**Makes worse:** Repeated tuning against one validation set leaks information into development decisions. A small or unrepresentative validation set gives unstable rankings.

**Pros:**
- Cheap and essential feedback loop for model selection.
- Helps compare changes before spending compute on a test set.

**Cons:**
- Can become effectively a training signal through overuse.
- May not represent deployment conditions or rare groups.

**Full description:** A validation set is separated from training data before experiments begin. Developers evaluate candidate models or hyperparameters on it, then often keep a final test set untouched for the last estimate. For large language models, validation data also needs decontamination against training corpora and benchmark items. If many decisions are tuned on the same validation set, its estimate becomes optimistic; use a fresh holdout, cross-validation, or a managed evaluation split. Check subgroup performance and domain coverage, not only the average. Record which examples influenced which decisions. On small datasets, cross-validation reduces variance, but it is not free of leakage if preprocessing is done before the fold split.

**Use it when:** You need to compare model variants or tune decisions before final evaluation.

**Avoid it when:** You have already tuned against the set many times; create a fresh holdout instead.

**See also:** [Benchmark Suite](#benchmark-suite); [Ablation Study](#ablation-study); [Model Card](#model-card)

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016); Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2009).

<a id="benchmark-suite"></a>
### Benchmark Suite

**Family:** Evaluation › Standardized assessment  
**Maturity:** Established  
**Covers:** Benchmark Suite, evaluation suite, benchmark, model evaluation harness

**What it does:** Groups standardized tasks, datasets, prompts, and metrics so models or systems can be compared under shared conditions.

**Improves:** Makes progress measurable and comparisons easier to reproduce. A well-designed suite covers several capabilities and failure modes instead of one narrow score.

**Makes worse:** Aggregates hide trade-offs and can create leaderboard chasing. Benchmarks leak into training data, saturate, or reward prompt-specific tricks rather than useful capability.

**Pros:**
- Common yardstick for model selection and regression testing.
- Can expose weaknesses through per-task breakdowns.

**Cons:**
- Static suites age quickly and invite overfitting.
- Scores depend heavily on prompting, tool access, and scoring rules.

**Full description:** A benchmark suite defines tasks, input formats, allowed tools, budget rules, and metrics. Good suites include multiple capability areas, held-out or rotating items, and per-task reporting. For language models, also record prompts, sampling settings, context lengths, and whether reasoning or tool use is allowed. Use a suite as one input to decisions, not as a complete measure of quality. Run contamination checks, report confidence intervals, and keep private holdouts for cases where public leaderboard scores may have influenced training. For agents, evaluate complete task success, cost, and safety violations, not only final text similarity.

**Use it when:** You need a repeatable comparison across models, prompts, or releases and want to track regressions.

**Avoid it when:** The benchmark is saturated or leaked, or a single score would replace measuring your actual use case.

**See also:** [Perplexity](#perplexity); [Validation Set](#validation-set); [Ablation Study](#ablation-study)

**Sources:** Liang et al., *Holistic Evaluation of Language Models* (2022); Srivastava et al., *Beyond the Imitation Game: Quantifying and Extrapolating the Capabilities of Language Models* (2022).

<a id="perplexity"></a>
### Perplexity

**Family:** Evaluation › Language-model metrics  
**Maturity:** Established  
**Covers:** Perplexity, PPL, exponentiated cross-entropy, language-model perplexity

**What it does:** Measures how well a language model predicts a held-out token sequence, usually as the exponentiated average negative log-likelihood per token.

**Improves:** Provides a cheap, comparable intrinsic signal for language-model training and tokenizer comparisons. It can detect overfitting and poor probability calibration on text.

**Makes worse:** Lower perplexity does not guarantee better reasoning, instruction following, factuality, or safety. Scores depend on tokenizer, corpus, context length, and preprocessing, so comparisons across settings can be misleading.

**Pros:**
- Simple to compute from model probabilities and useful during training.
- Sensitive to changes in predictive fit on a fixed dataset.

**Cons:**
- Says little about downstream task value.
- Cannot be compared fairly across different tokenizers or evaluation texts.

**Full description:** For a sequence of `N` tokens with probabilities `p_i`, perplexity is `exp(-(1/N) sum log p_i)`. It estimates the effective number of equally likely choices the model faces per token. For a fixed tokenizer, dataset, and context rule, lower values mean the model assigns higher probability to real text. Perplexity is useful for detecting bugs, tracking pretraining, and comparing checkpoints on the same corpus. It should not be used as the main score for chat, agents, or instruction following. Always report tokenizer, token count, context handling, and dataset version. If you compare models with different vocabularies, use bits per byte or another tokenizer-independent measure.

**Use it when:** You compare language models or training checkpoints that share a tokenizer and a fixed held-out corpus.

**Avoid it when:** You need to judge task performance, instruction following, or quality across different tokenizers.

**See also:** [Benchmark Suite](#benchmark-suite); [Validation Set](#validation-set); [Uncertainty Estimation](#uncertainty-estimation)

**Sources:** Jurafsky & Martin, *Speech and Language Processing* (3rd edition draft); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="accuracy-and-classification-metrics"></a>
### Accuracy and Classification Metrics

**Family:** Evaluation › Classification metrics  
**Maturity:** Established  
**Covers:** Accuracy, F1 Score, precision, recall, sensitivity, specificity, confusion matrix, balanced accuracy

**What it does:** Summarizes how often a classifier's predictions match labels, using overall correctness or class-conditional measures such as precision and recall.

**Improves:** Makes model comparisons concrete and reveals different kinds of errors. Precision and recall expose trade-offs that a single accuracy number hides on imbalanced data.

**Makes worse:** Metrics can mislead when classes are imbalanced, labels are noisy, or one error type costs far more than another. Optimizing a summary score can distort behavior on rare groups.

**Pros:**
- Simple to explain and compute from a confusion matrix.
- Per-class and threshold-specific reporting exposes hidden failure modes.

**Cons:**
- Accuracy is misleading on heavily imbalanced tasks.
- F1 treats precision and recall as equally important, which may not match the application.

**Full description:** Accuracy is the fraction of predictions that match the target. For binary classification, a confusion matrix counts true positives, false positives, true negatives, and false negatives. Precision is `TP / (TP + FP)`; recall is `TP / (TP + FN)`; F1 is their harmonic mean. For multi-class tasks, report macro, micro, or weighted averages and state which one you used. Always choose a threshold and report the operating point, or use threshold-free measures such as AUROC and average precision. Check performance by subgroup and include confidence intervals. A model with high accuracy can still be useless if it misses the rare class you care about. Pick metrics from the cost of errors before looking at results, and do not optimize a single number without inspecting the confusion matrix.

**Use it when:** You evaluate classification or detection and can report per-class behavior at a chosen threshold.

**Avoid it when:** The task is open-ended generation or the metric ignores the real cost of false positives and false negatives.

**See also:** [Expected Calibration Error](#calibration-and-expected-calibration-error); [Benchmark Suite](#benchmark-suite); [Validation Set](#validation-set)

**Sources:** Sokolova & Lapalme, *A Systematic Analysis of Performance Measures for Classification Tasks* (2009); scikit-learn User Guide, *Metrics and Scoring*.

<a id="bleu"></a>
### BLEU

**Family:** Evaluation › Text-generation metrics  
**Maturity:** Established  
**Covers:** BLEU, Bilingual Evaluation Understudy, corpus BLEU, n-gram precision metric

**What it does:** Compares a generated text with one or more references by counting matching n-grams and applying a brevity penalty.

**Improves:** Gives a cheap, reproducible score for translation and other tasks with reference texts. It correlates with human judgment better than simple word overlap when many references exist.

**Makes worse:** Rewards surface wording rather than meaning, so paraphrases and valid synonyms can score poorly. A single reference or a domain shift makes the score noisy and easy to game.

**Pros:**
- Fast to compute and widely reported, so historical comparisons are easy.
- Works without a learned model or human evaluator.

**Cons:**
- Poor fit for open-ended generation, dialogue, and tasks with many valid answers.
- Ignores grammar, factuality, and semantic equivalence.

**Full description:** BLEU counts matching n-grams of lengths up to four between a candidate and references, weights them, and multiplies by a brevity penalty so very short outputs do not get high precision by accident. Scores are usually reported at the corpus level rather than averaged per sentence. It was designed for machine translation with professional references. It should not be used alone to judge assistants, summaries, or code. If you report BLEU, specify tokenization, case handling, smoothing, the number of references, and the corpus. Use it alongside a semantic or human evaluation for any user-facing decision. For open-ended tasks, a low BLEU score may simply reflect a different but correct wording.

**Use it when:** You evaluate translation or another reference-based task and need a cheap, standard surface-overlap metric.

**Avoid it when:** Many correct paraphrases exist or the quality you care about is meaning, factuality, or helpfulness.

**See also:** [ROUGE](#rouge); [BERTScore](#bertscore); [Exact Match](#exact-match)

**Sources:** Papineni et al., *BLEU: a Method for Automatic Evaluation of Machine Translation* (2002); Koehn, *Statistical Machine Translation* (2010).

<a id="rouge"></a>
### ROUGE

**Family:** Evaluation › Text-generation metrics  
**Maturity:** Established  
**Covers:** ROUGE, Recall-Oriented Understudy for Gisting Evaluation, ROUGE-N, ROUGE-L, ROUGE-Lsum

**What it does:** Measures overlap between a generated summary and reference summaries, usually through shared n-grams or longest common subsequences.

**Improves:** Offers a fast, reproducible baseline for summarization and other tasks where key phrases should appear in the output. Recall-oriented variants reward covering reference content.

**Makes worse:** Favors copying wording from references and penalizes abstractive summaries that are correct but differently phrased. It does not check whether the summary is faithful to the source.

**Pros:**
- Easy to compute and compare across many summaries.
- Multiple variants let teams report overlap at different granularities.

**Cons:**
- Weakly correlated with human judgment on abstractive summaries.
- Can reward redundant or factually wrong text that overlaps the reference.

**Full description:** ROUGE-N compares n-gram overlap, ROUGE-L uses longest common subsequences, and ROUGE-Lsum handles sentence-level summaries. Scores are usually reported as precision, recall, or F1 depending on the variant. In summarization, recall asks whether the candidate includes important reference content; precision asks how much of the candidate is supported by the reference. ROUGE can be useful for regression checks or when reference summaries are short and extractive. For abstractive or chat-style outputs, use it with semantic metrics and faithfulness checks. Report the variant, tokenization, stemming, and reference count. Never treat a high ROUGE score as proof that a summary is accurate or complete.

**Use it when:** You need a fast overlap baseline for extractive summarization or a regression signal against fixed references.

**Avoid it when:** Summaries are abstractive, multiple valid phrasings exist, or factual faithfulness is the key requirement.

**See also:** [BLEU](#bleu); [BERTScore](#bertscore); [Exact Match](#exact-match)

**Sources:** Lin, *ROUGE: A Package for Automatic Evaluation of Summaries* (2004); Nenkova & McKeown, *A Survey of Text Summarization Techniques* (2012).

<a id="bertscore"></a>
### BERTScore

**Family:** Evaluation › Text-generation metrics  
**Maturity:** Established  
**Covers:** BERTScore, contextual embedding similarity for text evaluation, semantic similarity scoring

**What it does:** Embeds candidate and reference tokens with a pretrained language model, matches them by cosine similarity, and aggregates the matches into precision, recall, and F1.

**Improves:** Recognizes paraphrases and semantic similarity better than exact n-gram overlap. It works across languages and domains when a suitable encoder is available.

**Makes worse:** Inherits biases and blind spots from the embedding model. It can score fluent contradictions highly if their wording is close to the reference, and it is slower than BLEU or ROUGE.

**Pros:**
- Rewards correct meaning expressed with different words.
- Can be computed without task-specific training.

**Cons:**
- Depends on the choice of model and layer.
- Does not reliably detect factual or logical errors.

**Full description:** BERTScore computes contextual embeddings for each token in the candidate and reference. It greedily matches each token to its most similar token in the other text and aggregates cosine similarities. Precision, recall, and F1 can be computed from those matches, and optional inverse document frequency weights emphasize rare content. The metric is useful for summarization, translation, and captioning when paraphrases are common. It is not a faithfulness metric: a summary can be semantically close to a reference yet contradict the source. Report the encoder, layer, language, and whether baseline rescaling was used. For high-stakes evaluation, pair it with a human rubric or a task-specific checker.

**Use it when:** Surface overlap is too brittle and you need a cheap semantic similarity signal.

**Avoid it when:** The task demands factual verification or the evaluation encoder is unavailable or unvalidated for the domain.

**See also:** [BLEU](#bleu); [ROUGE](#rouge); [Exact Match](#exact-match)

**Sources:** Zhang et al., *BERTScore: Evaluating Text Generation with BERT* (2020); Reimers & Gurevych, *Sentence-BERT* (2019).

<a id="exact-match"></a>
### Exact Match

**Family:** Evaluation › Answer accuracy  
**Maturity:** Established  
**Covers:** Exact Match, EM, normalized exact match, exact-string accuracy

**What it does:** Checks whether a model's extracted answer equals the reference answer after a fixed normalization such as lowercasing, removing articles, and stripping punctuation.

**Improves:** Gives a strict, deterministic correctness signal for question answering and other tasks with short canonical answers. It is cheap and easy to audit.

**Makes worse:** Rejects semantically correct answers that differ in wording, units, or format. Normalization choices can change scores substantially and may hide evaluation errors.

**Pros:**
- No learned judge or human grader is needed.
- Transparent, reproducible, and easy to combine with answer extraction checks.

**Cons:**
- Binary scoring loses partial credit and uncertainty.
- Requires a reliable answer extractor from long or unstructured outputs.

**Full description:** Exact Match compares a normalized predicted answer with normalized gold answers. Variants may accept a list of aliases or use token-level F1 for partial overlap. It is common in reading comprehension, factual QA, and multiple-choice evaluation. The crucial implementation detail is the answer extraction step: a correct answer buried in a long response should not be scored as wrong merely because the parser failed. Report the extractor, normalization rules, and alias handling. Exact Match is too strict for open-ended reasoning or explanations. Where multiple valid forms exist, add a semantic grader or manually verified answer aliases, and keep raw exact-match numbers for comparability with prior work.

**Use it when:** Answers are short, canonical, and can be extracted reliably from the response.

**Avoid it when:** Many answer forms are valid or you need to measure explanation quality.

**See also:** [BERTScore](#bertscore); [Accuracy and Classification Metrics](#accuracy-and-classification-metrics); [Benchmark Suite](#benchmark-suite)

**Sources:** Rajpurkar et al., *SQuAD: 100,000+ Questions for Machine Comprehension of Text* (2016); standard question-answering evaluation practice.

<a id="calibration-and-expected-calibration-error"></a>
### Calibration and Expected Calibration Error

**Family:** Evaluation › Confidence quality  
**Maturity:** Established  
**Covers:** Calibration, confidence calibration, Expected Calibration Error (ECE), probability calibration for classifiers

**What it does:** Checks whether predicted confidence matches observed correctness. ECE summarizes the gap across confidence bins, comparing average confidence with average accuracy in each bin.

**Improves:** Makes confidence scores usable for thresholds, abstention, and human escalation. It reveals overconfidence that accuracy alone does not show.

**Makes worse:** ECE is sensitive to bin count and bin boundaries and can hide errors in small bins. A low ECE does not guarantee that individual confidence scores are reliable or that a model is robust under distribution shift.

**Pros:**
- Connects model scores to real decision thresholds.
- Easy to explain with a reliability diagram.

**Cons:**
- Binned ECE has high variance with limited data.
- Calibration on one dataset may not transfer to another domain.

**Full description:** A model is calibrated when predictions made with confidence `c` are correct about `c` of the time. A reliability diagram plots predicted confidence against empirical accuracy. ECE partitions predictions into bins, computes the weighted absolute difference between confidence and accuracy in each bin, and sums the results. Alternatives include maximum calibration error and adaptive binning. Modern neural networks are often overconfident, so post-hoc methods such as temperature scaling or isotonic regression are used to recalibrate them on held-out data. Calibration is separate from discrimination: a model can rank cases well and still be poorly calibrated. Evaluate calibration on representative data, report binning choices, and recalibrate after distribution changes or model updates.

**Use it when:** You use confidence scores for thresholds, abstention, routing, or risk reporting.

**Avoid it when:** Scores are never used as probabilities, or the calibration dataset is too small or unrepresentative to estimate reliability.

**See also:** [Uncertainty Estimation](#uncertainty-estimation); [Selective Prediction and Abstention](#selective-prediction-and-abstention); [Accuracy and Classification Metrics](#accuracy-and-classification-metrics)

**Sources:** Guo et al., *On Calibration of Modern Neural Networks* (2017); Naeini, Cooper & Hauskrecht, *Obtaining Well Calibrated Probabilities Using Bayesian Binning* (2015).

<a id="uncertainty-estimation"></a>
### Uncertainty Estimation

**Family:** Evaluation › Uncertainty and risk  
**Maturity:** Established  
**Covers:** Uncertainty Estimation, predictive uncertainty, epistemic uncertainty, aleatoric uncertainty, confidence estimation

**What it does:** Quantifies how sure a model is about a prediction, using output probabilities, ensembles, repeated sampling, Bayesian approximations, or learned uncertainty heads.

**Improves:** Supports abstention, fallback to a stronger model, human review, and active learning. It separates cases that need more information from cases that are inherently noisy.

**Makes worse:** Uncertainty scores can be miscalibrated, especially for language models where token probabilities do not measure factual confidence. Generating a number does not make the estimate trustworthy.

**Pros:**
- Enables risk-aware routing and selective automation.
- Can signal distribution shift or data gaps.

**Cons:**
- Often adds inference cost through sampling or ensembles.
- No single uncertainty method works across all modalities and tasks.

**Full description:** Aleatoric uncertainty reflects noise or ambiguity in the data; epistemic uncertainty reflects ignorance about the model or the world. Common estimators include softmax entropy, Monte Carlo dropout, deep ensembles, Bayesian last layers, conformal prediction, and multiple sampled generations with agreement scores. For language models, verbalized confidence, token log-probabilities, and self-consistency agreement measure different things and should be validated separately. Evaluate uncertainty with calibration curves, selective-risk curves, and out-of-distribution tests. Use uncertainty to trigger an action, such as asking a clarifying question or escalating to a human, and measure whether that action improves outcomes. Do not present a raw model probability as a guarantee of correctness.

**Use it when:** You need to triage predictions, route uncertain cases, or flag inputs for review.

**Avoid it when:** The uncertainty signal has not been validated for the task, or a cheap deterministic check can settle correctness.

**See also:** [Calibration and Expected Calibration Error](#calibration-and-expected-calibration-error); [Selective Prediction and Abstention](#selective-prediction-and-abstention); [Out-of-Distribution Detection and Generalization](#out-of-distribution-detection-and-generalization)

**Sources:** Gal & Ghahramani, *Dropout as a Bayesian Approximation* (2016); Lakshminarayanan, Pritzel & Blundell, *Simple and Scalable Predictive Uncertainty Estimation Using Deep Ensembles* (2017); Kendall & Gal, *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?* (2017).

<a id="selective-prediction-and-abstention"></a>
### Selective Prediction and Abstention

**Family:** Evaluation › Risk control  
**Maturity:** Established  
**Covers:** Selective Prediction, selective classification, abstention, reject option, coverage-risk trade-off

**What it does:** Lets a model decline to answer when confidence is low or an input fails a validity check, instead of forcing a prediction.

**Improves:** Trades coverage for lower error on accepted cases. This is useful when a wrong answer is costly but an abstention is acceptable.

**Makes worse:** Low-confidence cases can still be wrong in the wrong direction, and thresholds can reject too many useful requests. A separate routing path must handle abstentions.

**Pros:**
- Turns confidence into an explicit safety or quality control.
- Easy to combine with human escalation or stronger-model fallback.

**Cons:**
- Requires a validated confidence or OOD signal.
- Can hide systematic gaps by abstaining on hard groups instead of improving them.

**Full description:** Selective prediction adds a reject option to a predictor. For a chosen threshold, the model answers when its score passes and abstains otherwise. The two key measures are coverage, the fraction of inputs answered, and selective risk, the error rate among answered inputs. A useful selective predictor improves the risk-coverage curve over random abstention. Abstention can be triggered by calibrated confidence, disagreement across samples, an OOD detector, a verifier, or policy rules. For language models, abstention should be evaluated separately from accuracy because models are often overconfident. Report performance at several coverage levels and check which groups are rejected most often. Ensure the user sees a useful next step, such as a clarifying question or a human contact, not only a refusal.

**Use it when:** A wrong answer is costly and declining or escalating uncertain cases is acceptable.

**Avoid it when:** Every request must be answered or the confidence signal cannot separate reliable from unreliable cases.

**See also:** [Uncertainty Estimation](#uncertainty-estimation); [Calibration and Expected Calibration Error](#calibration-and-expected-calibration-error); [Human-in-the-Loop](#human-in-the-loop)

**Sources:** Chow, *On Optimum Recognition Error and Reject Tradeoff* (1970); Geifman & El-Yaniv, *Selective Classification for Deep Neural Networks* (2017).

<a id="out-of-distribution-detection-and-generalization"></a>
### Out-of-Distribution Detection and Generalization

**Family:** Evaluation › Distribution shift  
**Maturity:** Established  
**Covers:** Out-of-Distribution Detection, OOD detection, OOD Generalization, out-of-distribution generalization, distribution shift, domain generalization

**What it does:** Detection asks whether an input differs from the training distribution. Generalization asks how well a model performs on such shifted or unseen distributions.

**Improves:** Detection can route unfamiliar inputs to abstention or human review. Generalization methods aim to preserve accuracy when domains, styles, or environments change.

**Makes worse:** OOD detectors struggle when shifted inputs still look familiar in feature space. Generalization methods often help on one benchmark but add cost or hurt in-distribution accuracy.

**Pros:**
- Makes distribution shift an explicit measurement target.
- Detection provides a practical safety gate when inputs can be screened.

**Cons:**
- No detector is reliable for every kind of shift.
- Domain-generalization results are sensitive to benchmark design and model selection.

**Full description:** OOD detection assigns a score to each input and flags it when the score exceeds a threshold. Methods include softmax confidence, energy scores, distance to training representations, ensembles, and density models. OOD generalization covers interventions during training or adaptation, such as augmentation, domain-invariant representations, robust optimization, and test-time adaptation. Evaluate both with realistic shifts: new institutions, sensors, languages, time periods, or user groups. Report in-distribution and OOD metrics together, because a detector that flags everything or a model that wins by sacrificing normal accuracy is not useful. Write an operational policy for flagged inputs and monitor the flag rate after deployment.

**Use it when:** Deployment data may differ from training data and the system can act on shift signals.

**Avoid it when:** You have no representative shifted test sets; a claimed OOD improvement cannot be verified.

**See also:** [Uncertainty Estimation](#uncertainty-estimation); [Selective Prediction and Abstention](#selective-prediction-and-abstention); [Ablation Study](#ablation-study)

**Sources:** Hendrycks & Gimpel, *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks* (2017); Gulrajani & Lopez-Paz, *In Search of Lost Domain Generalization* (2021).

<a id="ablation-study"></a>
### Ablation Study

**Family:** Evaluation › Causal contribution analysis  
**Maturity:** Established  
**Covers:** Ablation Study, ablation, component removal study, knockout experiment

**What it does:** Removes, disables, or replaces one component, feature, or training choice and measures the change in performance to estimate its contribution.

**Improves:** Separates essential design choices from decorative complexity and provides evidence for why a system works. It is a basic tool for debugging and responsible reporting.

**Makes worse:** Ablations can be confounded when components interact or when removal shifts training dynamics. Retraining every variant is expensive, and partial ablations can give misleading conclusions.

**Pros:**
- Directly tests whether a claimed innovation matters under comparable conditions.
- Helps simplify systems by identifying components that add no value.

**Cons:**
- Results depend on the baseline, budget, and tuning for each variant.
- Some components have redundant or compensatory effects.

**Full description:** An ablation changes one factor while holding data, compute, and evaluation fixed. Examples include removing a module, masking a loss term, shuffling a feature, or replacing a component with a simple baseline. A strong ablation retrains the model with the same tuning budget as the full system; a weaker but cheaper ablation only disables a component at inference. Report all metrics, seeds, and cost differences, not only the best score. Use multiple seeds when effects are small, and test interactions when components are known to overlap. Ablations support causal claims only under the assumptions of the experimental design. If retraining is too expensive, say what a partial ablation can and cannot show.

**Use it when:** You want to test whether a component or design choice actually contributes to performance.

**Avoid it when:** You cannot control the comparison or the cost of retraining makes conclusions too fragile.

**See also:** [Validation Set](#validation-set); [Feature Attribution and Saliency Maps](#feature-attribution-and-saliency-maps); [Causal Intervention](#causal-intervention)

**Sources:** Meyes et al., *Ablation Studies in Artificial Neural Networks* (2019); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

## Interpretability and documentation

<a id="activation-probing"></a>
### Activation Probing

**Family:** Interpretability › Representation analysis  
**Maturity:** Established  
**Covers:** Activation Probing, probing classifier, linear probe, representation probing

**What it does:** Trains a small classifier or regressor on a model's hidden activations to test whether a property, such as tense, sentiment, or a factual attribute, is linearly readable from that layer.

**Improves:** Gives a quantitative signal about what information is encoded at different layers and helps compare representations across models or training stages.

**Makes worse:** A probe can learn the target from correlations or from the probe's own capacity rather than from a causally used feature. High probe accuracy does not prove the model uses that information when generating an answer.

**Pros:**
- Cheap and flexible way to test many hypotheses about internal representations.
- Works with standard classifiers and small labeled datasets.

**Cons:**
- Correlational; it does not establish causal use by the model.
- Results depend on layer choice, probe capacity, and controls.

**Full description:** A probe takes pooled or token-level activations from a selected layer and predicts an auxiliary label. Linear probes are preferred for interpretability because they are simple and their accuracy is easier to attribute to the representation. Controls are essential: compare against random labels, shuffled activations, a probe on a baseline model, and a selectivity measure that checks whether the probe uses the intended information. Probing is often combined with causal interventions: if a direction is decodable and also steers behavior when added or ablated, the evidence for a causal role is stronger. Use probes to generate hypotheses, then test them with interventions or behavioral experiments. Report layer, dataset, control tasks, and confidence intervals.

**Use it when:** You want to test whether a specific property is linearly encoded in a layer or compare representations.

**Avoid it when:** You need a causal explanation of model behavior, or no well-controlled probe dataset exists.

**See also:** [Mechanistic Interpretability](#mechanistic-interpretability); [Sparse Autoencoder for Interpretability](#sparse-autoencoder-for-interpretability); [Representation Similarity Analysis](#representation-similarity-analysis)

**Sources:** Alain & Bengio, *Understanding Intermediate Layers Using Linear Classifier Probes* (2016); Tenney, Das & Pavlick, *BERT Rediscovers the Classical NLP Pipeline* (2019).

<a id="mechanistic-interpretability"></a>
### Mechanistic Interpretability

**Family:** Interpretability › Circuits and mechanisms  
**Maturity:** Research  
**Covers:** Mechanistic Interpretability, mechanistic interpretability, circuit analysis, reverse-engineering neural networks, transformer circuits

**What it does:** Tries to reverse-engineer the internal algorithms of a network by identifying features, attention heads, and circuits that implement specific behaviors.

**Improves:** Can reveal concrete mechanisms, such as induction heads that copy earlier tokens, and suggest targeted fixes or monitors. It aims for explanations that predict behavior under intervention, not only correlation.

**Makes worse:** Full circuit descriptions are expensive and usually cover small models or narrow behaviors. Interpretations can be incomplete, polysemantic, or overfit to a handful of examples.

**Pros:**
- Produces falsifiable hypotheses about how a behavior is computed.
- Supports safety work such as detecting deception, planning, or hidden goals, in principle.

**Cons:**
- Does not yet scale cleanly to frontier models.
- Human-readable stories can be wrong even when they look compelling.

**Full description:** Mechanistic interpretability breaks a network into units such as neurons, attention heads, and feature directions, then studies how they interact. A circuit is a small subgraph that explains a task: for example, one head may copy a token while another routes the needed identity. Evidence comes from activation patching, ablations, weight inspection, and behavioral tests. The field uses the residual stream view of Transformers, where layers read from and write to a shared representation. Findings are local and task-specific, and many features are distributed across neurons. Treat every interpretation as a model of the model, and test it against fresh inputs and interventions. A mechanism that explains one prompt may not generalize.

**Use it when:** You need a testable hypothesis about a specific behavior in a well-scoped model.

**Avoid it when:** You expect a complete explanation of a frontier model or need immediate production guarantees.

**See also:** [Activation Probing](#activation-probing); [Sparse Autoencoder for Interpretability](#sparse-autoencoder-for-interpretability); [Causal Intervention](#causal-intervention)

**Sources:** Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021); Olsson et al., *In-context Learning and Induction Heads* (2022); Nanda et al., *Progress Measures for Grokking via Mechanistic Interpretability* (2023).

<a id="feature-attribution-and-saliency-maps"></a>
### Feature Attribution and Saliency Maps

**Family:** Interpretability › Input attribution  
**Maturity:** Established  
**Covers:** Feature Attribution, attribution methods, Saliency Map, saliency maps, input attribution, integrated gradients, SHAP, LIME

**What it does:** Assigns a score to input features, tokens, pixels, or regions to estimate how much each one contributed to a particular prediction.

**Improves:** Helps debug spurious cues, inspect model sensitivity, and communicate which evidence influenced an output. Saliency maps make these scores visual for images and text.

**Makes worse:** Attribution methods approximate a complex nonlinear function and can disagree with each other. Scores are often unstable, sensitive to baselines, and easy to misread as causal explanations.

**Pros:**
- Produces concrete, inspectable evidence for individual predictions.
- Works with many model types and has mature libraries.

**Cons:**
- No single attribution method is faithful for all models.
- Visual appeal can create false trust in an unstable map.

**Full description:** Attribution methods include gradient-based saliency, integrated gradients, layer-wise relevance propagation, SHAP, LIME, and attention-based scores. Each answers a slightly different question and depends on a baseline or sampling scheme. For images, a saliency map highlights pixels whose change most affects a score; for text, attribution may highlight tokens or phrases. Attribution is useful for generating hypotheses and catching obvious spurious features, but it is not a proof of causality. Check stability across seeds and baselines, compare several methods, and validate with ablations or interventions. When showing a map to a decision-maker, explain its limits and avoid presenting it as the model's reasoning process.

**Use it when:** You want to inspect which inputs influence one prediction or debug a suspected shortcut.

**Avoid it when:** You need a faithful causal explanation or decisions depend on the attribution without further testing.

**See also:** [Attention Visualization](#attention-visualization); [Causal Intervention](#causal-intervention); [Ablation Study](#ablation-study)

**Sources:** Simonyan, Vedaldi & Zisserman, *Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps* (2014); Sundararajan, Taly & Yan, *Axiomatic Attribution for Deep Networks* (2017); Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* (2017).

<a id="attention-visualization"></a>
### Attention Visualization

**Family:** Interpretability › Diagnostic visualization  
**Maturity:** Established  
**Covers:** Attention Visualization, attention maps, attention heatmaps, attention-weight analysis

**What it does:** Plots or aggregates attention weights between tokens, patches, or modalities to show which positions a head or layer reads from when producing a representation.

**Improves:** Offers a quick diagnostic of routing patterns and can reveal interpretable behaviors such as copying, positional focus, or cross-modal alignment.

**Makes worse:** Attention weights are not a complete explanation. They can be diffuse, redundant across heads, or misleading about the causal path from input to output.

**Pros:**
- Cheap to compute and helpful for hypothesis generation.
- Can expose attention sinks, copying heads, and broken masks.

**Cons:**
- Weights show where information is read, not why the output changed.
- Visualization choices, such as averaging heads, can hide important detail.

**Full description:** Attention visualization displays the softmax weights or their aggregates for selected heads, queries, and layers. A common pitfall is to treat a high weight as proof of importance. In a Transformer, values are transformed and mixed by later layers, so an attended token may contribute little to the final answer. Attention maps are still useful for debugging masks, checking whether a model looks at the right region, and comparing behaviors across training stages. Combine them with ablations or attention-head knockout. When visualizing, state whether weights are averaged over heads or tokens, and include the actual query token or layer. Avoid using attention heatmaps alone as an explanation to end users.

**Use it when:** You want a fast diagnostic of where a model looks or to generate hypotheses for deeper analysis.

**Avoid it when:** You need a causal explanation of a decision or a faithful summary for non-technical users.

**See also:** [Feature Attribution and Saliency Maps](#feature-attribution-and-saliency-maps); [Mechanistic Interpretability](#mechanistic-interpretability); [Causal Intervention](#causal-intervention)

**Sources:** Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* (2015); Jain & Wallace, *Attention is not Explanation* (2019); Wiegreffe & Pinter, *Attention is not not Explanation* (2019).

<a id="sparse-autoencoder-for-interpretability"></a>
### Sparse Autoencoder for Interpretability

**Family:** Interpretability › Dictionary learning  
**Maturity:** Research  
**Covers:** Sparse Autoencoder (SAE) for Interpretability, sparse autoencoder interpretability, SAE dictionary learning, monosemantic feature extraction

**What it does:** Trains a sparse overcomplete autoencoder on model activations so that each activation is reconstructed from a small number of learned feature directions.

**Improves:** Turns dense, polysemantic activations into a larger set of more interpretable features that can be inspected, labeled, and used for steering or monitoring.

**Makes worse:** Features are not guaranteed to be complete, monosemantic, or causally relevant. Training is sensitive to sparsity penalties, and reconstructing activations is not the same as explaining behavior.

**Pros:**
- Produces reusable feature dictionaries for analysis across prompts.
- Supports feature-level interventions and monitoring without editing the base model.

**Cons:**
- Expensive to train and tune at scale.
- Feature labels and interpretations are subjective and incomplete.

**Full description:** A sparse autoencoder maps an activation vector through an encoder to a high-dimensional latent vector, applies a sparsity penalty, and reconstructs the original activation through a decoder. Each latent dimension is treated as a candidate feature. Researchers inspect top-activating contexts, label features, and test whether adding or ablating a feature changes behavior. SAEs are useful because neurons alone are often polysemantic: one neuron can respond to several unrelated concepts. Dictionary learning splits those mixed signals into more separable directions. However, the decomposition depends on the sparsity setting and data distribution. Some features may be split or merged, and the reconstruction objective may ignore behaviorally important details. Validate features with activation patching and downstream behavior tests, and report reconstruction loss and sparsity.

**Use it when:** You want to extract and experiment with interpretable feature directions from a model's activations.

**Avoid it when:** You need a complete or guaranteed explanation, or you lack compute and labeled evaluations for the features.

**See also:** [Mechanistic Interpretability](#mechanistic-interpretability); [Activation Probing](#activation-probing); [Causal Intervention](#causal-intervention)

**Sources:** Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features in Language Models* (2023); Bricken et al., *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning* (2023); Elhage et al., *Toy Models of Superposition* (2022).

<a id="causal-intervention"></a>
### Causal Intervention

**Family:** Interpretability › Causal testing  
**Maturity:** Established  
**Covers:** Causal Intervention, activation patching, causal tracing, causal mediation analysis, ablation and steering interventions

**What it does:** Changes an internal activation, attention head, feature direction, or input component and measures the effect on a model output to test whether that component causally affects behavior.

**Improves:** Moves beyond correlation by showing that a specific internal element is sufficient or necessary for a behavior in a controlled setting. It can localize mechanisms and validate interpretability hypotheses.

**Makes worse:** Interventions can create out-of-distribution states that the model would never produce naturally. Effects may depend on the prompt, layer, or patching method, and distributed mechanisms can be missed.

**Pros:**
- Directly tests causal claims about internal components.
- Supports precise debugging, such as locating a fact-recall pathway or a refusal direction.

**Cons:**
- Requires careful controls and can be expensive.
- Findings often do not generalize beyond the tested examples.

**Full description:** Causal intervention methods include activation patching, where an activation from a clean run replaces one from a corrupted run; ablation, where a component is removed or zeroed; and steering, where a direction is added to the residual stream. Causal mediation analysis separates direct and indirect effects along a hypothesized path. The goal is to compare model behavior under controlled internal changes while holding other factors fixed. Interpret results carefully: patching an activation can also change downstream normalization and prompt-specific statistics. Use multiple prompts, random controls, and behavioral metrics, and report effect sizes with uncertainty. Causal evidence from a narrow experiment supports a local claim, not a universal property of the model.

**Use it when:** You have a specific hypothesis about an internal component and want to test its causal role.

**Avoid it when:** You need broad guarantees, or the intervention would create states too unnatural to interpret.

**See also:** [Ablation Study](#ablation-study); [Mechanistic Interpretability](#mechanistic-interpretability); [Feature Attribution and Saliency Maps](#feature-attribution-and-saliency-maps)

**Sources:** Pearl, *Causality: Models, Reasoning, and Inference* (2009); Meng et al., *Locating and Editing Factual Associations in GPT* (2022); Vig et al., *Causal Mediation Analysis for Interpreting Neural NLP* (2020).

<a id="representation-similarity-analysis"></a>
### Representation Similarity Analysis

**Family:** Interpretability › Representation comparison  
**Maturity:** Established  
**Covers:** Representation Similarity Analysis, RSA, representational similarity analysis, centered kernel alignment, CKA

**What it does:** Compares the geometry of internal representations across layers, models, or training stages by measuring how similarly they encode a shared set of stimuli.

**Improves:** Reveals whether two models learn similar features, whether a fine-tune changed internal structure, or where a property emerges across layers.

**Makes worse:** Similarity scores can be dominated by nuisance factors, layer width, or architecture. High similarity does not prove that two systems use the same mechanism or make the same errors.

**Pros:**
- Model-agnostic comparison that does not require matching neurons.
- Useful for tracking representation change during training or transfer.

**Cons:**
- Hard to interpret the magnitude of a similarity score.
- Sensitive to the choice of stimuli, layers, and similarity metric.

**Full description:** Representational similarity analysis compares pairwise dissimilarity matrices, while centered kernel alignment and CKA compare kernel matrices in a way that is invariant to orthogonal transformations and isotropic scaling. Researchers feed the same dataset through two networks or two layers, extract activations, and compute a similarity score. RSA is common in neuroscience and interpretability because it can relate model representations to human behavior or brain data. Use multiple stimulus sets, report layerwise curves, and include controls for model width and random initialization. Pair similarity analysis with behavioral tests: two representations can be geometrically similar yet support different downstream computations. It is a diagnostic for where and how representations differ, not a standalone explanation.

**Use it when:** You want to compare representations across layers, checkpoints, models, or modalities on a shared dataset.

**Avoid it when:** You need to identify the exact algorithm or causal mechanism behind a behavior.

**See also:** [Activation Probing](#activation-probing); [Mechanistic Interpretability](#mechanistic-interpretability); [Ablation Study](#ablation-study)

**Sources:** Kriegeskorte, Mur & Bandettini, *Representational Similarity Analysis* (2008); Kornblith et al., *Similarity of Neural Network Representations Revisited* (2019).

<a id="model-stitching"></a>
### Model Stitching

**Family:** Interpretability › Cross-model representation analysis  
**Maturity:** Specialized  
**Covers:** model stitching, stitched network, stitching layer, linear stitch, representation stitching, functional alignment

**What it does:** Cuts two trained networks at chosen layers, joins the bottom of one model to the top of another through a small trainable adapter, and tests whether the second model can complete the task from the first model's representation.

**Improves:** Gives a task-grounded test of functional compatibility between models or layers. It can reveal properties that similarity scores miss and supports cheap transfer of probes, sparse autoencoders, and steering vectors.

**Makes worse:** A flexible adapter can warp a representation or create out-of-distribution states, so good stitched accuracy does not prove that both models encode the same information. Results depend on layer choice, adapter capacity, training loss, task, and initialization, and unrelated models can sometimes be stitched successfully.

**Pros:**
- Tests whether a representation is usable for a downstream computation, not only geometrically similar.
- Trains only a small connector, making it cheaper than retraining either network.

**Cons:**
- Functional alignment can mislead about informational similarity and mechanism.
- Sensitive to the matching depth, width, and training protocol.

**Full description:** Model stitching freezes two networks, cuts them at selected layers, and connects the lower part of model A to the upper part of model B through a trainable stitch, often an affine map. Only the stitch is trained on a task. If the stitched network recovers most of B's original accuracy, A's layer is judged functionally compatible with B's upper layers. Lenc and Vedaldi introduced the method to study equivariance and equivalence, and Bansal et al. revived it as a tool for comparing neural representations. Later work uses stitches to transfer sparse autoencoders, probes, and steering vectors across language models. The interpretation has limits. A general linear map can amplify or suppress directions, and studies show that models with very different training or even noise can sometimes be aligned. Stitching therefore shows that B can compute the task from A's states through that adapter; it does not show that the models share the same knowledge or algorithm. Control adapter capacity, match layers carefully, and compare against both original models.

**Use it when:** You want to test whether one model's intermediate state is usable by another model or transfer an interpretability artifact.

**Avoid it when:** You need to prove representational equivalence or compare layers with very different width, depth, and architecture.

**See also:** [Representation Similarity Analysis](#representation-similarity-analysis); [TransLatent](#translatent); [Activation Probing](#activation-probing); [Causal Intervention](#causal-intervention); Model Diffing

**Sources:** Lenc & Vedaldi, *Understanding Image Representations by Measuring Their Equivariance and Equivalence* (2015); Bansal, Nakkiran & Barak, *Revisiting Model Stitching to Compare Neural Representations* (NeurIPS 2021); Smith et al., *Functional Alignment Can Mislead: Examining Model Stitching* (2025).

<a id="translatent"></a>
### TransLatent

**Family:** Interpretability › Cross-model representation analysis  
**Maturity:** Research  
**Covers:** TransLatent, shared residual-stream coordinate frame, cross-model residual-stream translation, shared latent geometry

**What it does:** Fits one shared coordinate frame for the residual streams of independently trained language models. It normalizes token and passage states at mid-depth, learns one orthogonal map per model into a 4,096-wide frame, and uses those maps to translate or pool activations across models.

**Improves:** Enables next-token prediction from another model's translated states, shared sparse-autoencoder features, and cross-model steering without training pairwise maps for every directed pair. The authors report strong recovery and feature agreement across 20 models from 10 families.

**Makes worse:** Uses only a mid-depth residual stream and a fixed-width frame, so narrower models occupy a subspace and wider models lose information through compression. Results depend on fitted text, token alignment, normalization, and the six core models, and one recent preprint does not establish general circuit portability or shared understanding.

**Pros:**
- Needs one map per model instead of a quadratic number of pairwise stitches.
- Orthogonal maps preserve angles and distances in normalized space when dimensions allow.

**Cons:**
- Fixed layer, frame width, and fitting data restrict transfer.
- Feature and steering results are author-reported on a limited model set.

**Full description:** TransLatent asks whether independently trained language models arrange their residual streams in a shared geometry. Each model is read at half depth. Its activations are centered and normalized, token positions are paired across tokenizers by character offsets, and passage states summarize 200-character windows. Generalized Procrustes alignment then fits one orthogonal map per model into a shared 4,096-dimensional frame. With six core models, 14 other models can each attach through one additional map. In the reported experiments, pooling five source models into a receiver recovered 93.5% of the next-token loss gap relative to a mean-state baseline, close to a linear stitch, and most active sparse-autoencoder features were shared. Shared features also steered generation across models. Recovery is a fraction of the gap, not total accuracy. Use TransLatent to study cross-model geometry or reuse interpretability artifacts at a chosen layer, and test on held-out models and text before trusting a transfer.

**Use it when:** You compare or pool mid-layer residual states from several language models and can fit a frame on representative shared text.

**Avoid it when:** You need arbitrary layers, architectures, modalities, or causal claims about circuits and shared meaning.

**See also:** [Model Stitching](#model-stitching); [Representation Similarity Analysis](#representation-similarity-analysis); [Sparse Autoencoder for Interpretability](#sparse-autoencoder-for-interpretability); [Activation Probing](#activation-probing)

**Sources:** Greenhalgh et al., *TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models* (2026).

<a id="model-card"></a>
### Model Card

**Family:** Documentation › Model reporting  
**Maturity:** Established  
**Covers:** Model Card, model card, model reporting documentation

**What it does:** Records a model's intended uses, training data summary, evaluation results, limitations, ethical considerations, and recommended mitigations in a standard document.

**Improves:** Helps users decide whether a model fits their context and gives auditors a compact record of claims and known risks. It also forces teams to state assumptions before deployment.

**Makes worse:** A card can become stale, vague, or promotional. Important subgroup results and failures may be omitted, and a document alone does not enforce safe use.

**Pros:**
- Standard structure makes model limitations easier to compare.
- Creates accountability and a place to record evaluation provenance.

**Cons:**
- Self-reported and not independently verified by default.
- Often lacks enough detail for high-stakes decisions.

**Full description:** A model card typically covers model details, intended use, factors that affect performance, metrics, evaluation data, training data, ethical considerations, and caveats. System cards extend the idea to a deployed product that combines several models and tools. A useful card is specific about what was measured, on which data, with which prompts, and under which constraints. Include disaggregated results for important groups, known failure modes, out-of-scope uses, and the date of evaluation. Update the card when the model, safety filters, or system prompt changes. Do not treat it as a substitute for independent testing. Link to data provenance and benchmark definitions so readers can trace claims.

**Use it when:** You release or deploy a model and need to document its intended use, performance, and limitations.

**Avoid it when:** It would be written once and never updated, or it is used to replace actual safety and quality testing.

**See also:** [Data Provenance](#data-provenance); [Benchmark Suite](#benchmark-suite); [Validation Set](#validation-set)

**Sources:** Mitchell et al., *Model Cards for Model Reporting* (2019); Gebru et al., *Datasheets for Datasets* (2021).

<a id="data-provenance"></a>
### Data Provenance

**Family:** Documentation › Data lineage  
**Maturity:** Established  
**Covers:** Data Provenance, data lineage, dataset provenance, training-data provenance, data tracking

**What it does:** Records where data came from, who collected or transformed it, what licenses and permissions apply, and how it moved through preprocessing and training.

**Improves:** Supports reproducibility, audit, privacy response, contamination checks, and attribution. When a model produces a suspicious output, provenance helps trace the likely data source.

**Makes worse:** Full lineage is hard to maintain across scraped, synthetic, and third-party datasets. Incomplete records can create false confidence, and provenance graphs add storage and engineering overhead.

**Pros:**
- Makes datasets inspectable and reproducible.
- Enables removal requests, licensing checks, and contamination investigations.

**Cons:**
- Expensive to collect and keep current at web scale.
- Frequently incomplete for large pretraining corpora.

**Full description:** Data provenance tracks artifacts and transformations from source to model. A practical record includes source URL or collection method, timestamp, license or consent status, preprocessing steps, deduplication and filtering decisions, dataset version, and downstream usage. W3C PROV provides a general vocabulary for entities, activities, and agents. For machine learning, provenance should connect training examples to dataset versions and model checkpoints. This supports questions such as whether an evaluation item leaked into training or how to remove user data. Provenance does not guarantee data quality or legality; it makes those questions traceable. Record transformations automatically where possible, mark missing fields honestly, and avoid claiming complete lineage when parts of the corpus are undocumented.

**Use it when:** You need reproducibility, audit trails, licensing checks, or a way to trace model behavior back to data.

**Avoid it when:** Records would be too coarse to answer real questions, or no one is responsible for keeping them accurate.

**See also:** [Model Card](#model-card); [Benchmark Suite](#benchmark-suite); [Validation Set](#validation-set)

**Sources:** Gebru et al., *Datasheets for Datasets* (2021); W3C, *PROV-O: The PROV Ontology* (2013); standard dataset documentation practice.

<a id="emergent-abilities"></a>
### Emergent Abilities

**Family:** Evaluation › Scaling and capability measurement  
**Maturity:** Research  
**Covers:** emergent abilities, emergence, capability emergence, sharp capability jumps, mirage debate, discontinuous metrics

**What it does:** Describes capabilities that appear absent in smaller language models and then appear at a larger scale, often reported as a sudden jump on a benchmark. The claim depends heavily on how performance is measured.

**Improves:** Focuses attention on scale-dependent behavior and on testing models across several sizes. It also motivates better evaluation design for capabilities that may be rare or fragile at small scale.

**Makes worse:** A sharp jump can be created by a nonlinear or thresholded metric such as exact match. Smaller models may hold partial ability that better prompting, fine-tuning, or continuous metrics reveal, so emergence claims can overstate discontinuity.

**Pros:**
- Highlights capabilities that may need a minimum scale to be reliable.
- Encourages evaluating multiple model sizes instead of one checkpoint.

**Cons:**
- The apparent jump may be an artifact of the chosen metric.
- Results depend on prompts, few-shot examples, and tokenization choices.

**Full description:** Early studies reported tasks where small models scored near chance and larger models scored well above it, often on few-shot benchmarks. A later critique showed that discontinuous metrics, such as exact match or a strict accuracy threshold, can turn a smooth improvement in correctness into an apparent sudden jump. Under continuous metrics such as token-level accuracy, the same models often improve gradually. Other work found that small models can perform better with changed prompts or fine-tuning. Treat an emergence claim as a hypothesis about a specific metric and setup. Report raw scores, confidence intervals, and continuous alternatives; test smaller models with stronger baselines; and check whether the capability is robust across paraphrases. Avoid promising that a capability will or will not appear at a target scale.

**Use it when:** You are comparing checkpoints across model sizes and want to understand whether a capability changes gradually or sharply.

**Avoid it when:** You need to claim a sharp capability threshold from a single discontinuous benchmark score.

**See also:** [Benchmark Suite](#benchmark-suite), [Perplexity](#perplexity), [Selective Prediction and Abstention](#selective-prediction-and-abstention)

**Sources:** Wei et al., *Emergent Abilities of Large Language Models* (2022); Schaeffer, Miranda & Koyejo, *Are Emergent Abilities of Large Language Models a Mirage?* (NeurIPS 2023).

<a id="agent-trajectory-evaluation"></a>
### Agent Trajectory Evaluation

**Family:** Evaluation › Agent evaluation  
**Maturity:** Specialized  
**Covers:** agent trajectory evaluation, trajectory grading, agent evaluation, tool-use evaluation, process evaluation, outcome evaluation, task success rate, step-level evaluation

**What it does:** Evaluates the full sequence of an agent's actions, tool calls, observations, and final state, not only its final text answer. It combines outcome checks with checks on how the agent got there.

**Improves:** Catches unsafe, wasteful, or incorrect tool use that a fluent final answer can hide. It supports debugging, regression tests, and reward signals for agent training, and exposes step count, latency, and cost.

**Makes worse:** Stochastic models and live environments make runs flaky, and repeated runs are expensive. Partial credit is hard to define, tool side effects complicate cleanup, and a judge model can be fooled by a polished trajectory.

**Pros:**
- Checks final state, tool calls, permissions, and efficiency together.
- Makes failures reproducible by replaying recorded trajectories.

**Cons:**
- Needs sandboxed environments, mocks, and cleanup for repeatable runs.
- Success can depend on environment state, judge prompts, and random seeds.

**Full description:** A trajectory evaluation harness runs an agent on a task in a controlled environment, records every model call, tool call, observation, and state change, then verifies the result. Outcome checks test the final state against hidden assertions. Process checks inspect whether the agent used allowed tools, avoided forbidden actions, cited evidence, and stayed within step and budget limits. Metrics include task success, constraint violations, number of steps, latency, cost, and recovery from errors. Because one success can be luck, run each task several times and report reliability, not only the best run. Use deterministic mocks where possible, reset state between runs, and keep a held-out task set. Rubric-based judges can help with open-ended work, but calibrate them against human review. Do not treat a single final-answer score as proof that the agent is safe or reliable.

**Use it when:** You deploy agents with tools, multi-step plans, or side effects and need regression tests and reliability data.

**Avoid it when:** A single-turn task can be scored reliably from the final answer, or runs cannot be isolated and reset.

**See also:** [Agent Planner](#agent-planner), [Tool Calling and Function Calling](#tool-calling-and-function-calling), [Benchmark Suite](#benchmark-suite)

**Sources:** Liu et al., *AgentBench: Evaluating LLMs as Agents* (2023); Zhou et al., *WebArena: A Realistic Web Environment for Building Autonomous Agents* (2023); Yao et al., *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains* (2024).

<a id="fairness-and-bias-evaluation"></a>
### Fairness and Bias Evaluation

**Family:** Evaluation › Fairness and bias  
**Maturity:** Specialized  
**Covers:** fairness evaluation, bias evaluation, group fairness, disaggregated evaluation, fairness metrics, bias audit, fairness audit, demographic parity, equalized odds, equal opportunity, subgroup performance, counterfactual fairness

**What it does:** Measures how a model or AI system performs and distributes outcomes across groups, such as demographic, linguistic, or accessibility groups. It combines disaggregated metrics, fairness definitions, error analysis, and review of data and deployment context.

**Improves:** Exposes performance gaps and harms that an overall average hides. It supports documentation, mitigation choices, release gates, and monitoring for groups that may be small or underrepresented.

**Makes worse:** Fairness definitions can conflict, so a model may satisfy one metric while violating another. Sensitive attributes are often missing, inferred, or noisy, small subgroups produce wide uncertainty, and a single audit number can create false assurance.

**Pros:**
- Shows where aggregate metrics hide harm or poor reliability for specific groups.
- Connects quantitative metrics with qualitative error analysis and deployment context.

**Cons:**
- Different fairness criteria trade off against each other and require explicit policy choices.
- Audits are sensitive to missing group labels, small samples, and historical bias in the data.

**Full description:** Fairness evaluation starts by defining which groups and outcomes matter and which harms the system could cause. Common group metrics include demographic parity (similar selection rates), equalized odds (similar true-positive and false-positive rates), equal opportunity (similar true-positive rates), and predictive parity or calibration by group. These definitions disagree in general, so teams must state the goal and the trade-off they accept. Report metrics with confidence intervals, subgroup sizes, and an intersectional view where sample size permits. Complement numbers with error analysis, disaggregated reviews, and participatory input from affected groups. Bias can enter through labels, sampling, features, proxies, deployment context, and feedback loops, not only model weights. Document known limitations and monitoring plans in model cards or system cards. Use fairness evaluation before release and during monitoring when data or use changes. Avoid claiming a system is unbiased because one metric looks equal; test the metrics that match the harm and keep human review for high-stakes decisions.

**Use it when:** A system makes or informs decisions about people, serves diverse groups, or needs a documented bias audit.

**Avoid it when:** You only need aggregate accuracy and the task has no group-dependent consequences, though hidden subgroup gaps are still worth checking.

**See also:** [Model Card](#model-card), [Calibration and Expected Calibration Error](#calibration-and-expected-calibration-error), [Benchmark Suite](#benchmark-suite)

**Sources:** Barocas, Hardt & Narayanan, *Fairness and Machine Learning* (2023); Mitchell et al., *Model Cards for Model Reporting* (2019); Gebru et al., *Datasheets for Datasets* (2021).

<a id="evaluation-statistical-uncertainty"></a>
### Evaluation Statistical Uncertainty

**Family:** Evaluation › Measurement and statistics  
**Maturity:** Established  
**Covers:** statistical uncertainty, confidence intervals, error bars, standard error, bootstrap, significance testing, benchmark variance, multiple comparisons, paired tests, McNemar's test, resampling

**What it does:** Estimates how much a benchmark score or model comparison could vary because of finite samples, random seeds, sampling temperature, and other noise. It reports error bars or confidence intervals and uses tests that account for paired or clustered data.

**Improves:** Keeps teams from treating tiny score gaps as real capability differences. It supports better release decisions, sample-size planning, and honest reporting of uncertainty in evaluations.

**Makes worse:** Intervals widen on small benchmarks or small subgroups, and naive tests assume independence that benchmark items and repeated runs often violate. Testing many models or metrics inflates false positives without correction.

**Pros:**
- Shows whether a reported improvement is larger than run-to-run and sampling noise.
- Makes benchmark comparisons more honest and easier to reproduce.

**Cons:**
- Correct intervals and paired tests require care with clustered or paired benchmark items.
- More runs, more labels, or held-out samples increase evaluation cost.

**Full description:** A benchmark score is an estimate from a sample, not a fixed property. Uncertainty comes from which examples were included, random initialization, data order, sampling temperature, tool or environment randomness, and scoring by a judge. Report standard errors or bootstrap confidence intervals for the metric and for subgroup slices. When two models answer the same items, use paired analyses or resampling that respects item clusters; McNemar's test is common for paired binary outcomes. Correct for multiple comparisons when testing many models, prompts, or metrics. Run multiple seeds or temperature samples when decoding adds variance, and separate benchmark-item uncertainty from run-to-run variance. Report sample size, number of runs, interval method, and exact comparison; do not compare overlapping intervals as if non-overlap were the only test. Use uncertainty reporting for every leaderboard claim, capability evaluation, and regression gate. If an improvement is smaller than the noise, collect more data or mark it inconclusive. Better error bars do not fix a biased or contaminated benchmark.

**Use it when:** You compare models, track benchmark changes, or publish evaluation claims that guide decisions.

**Avoid it when:** You only report aggregate diagnostics for a single fixed dataset and make no comparison or capability claim.

**See also:** [Benchmark Suite](#benchmark-suite), [Emergent Abilities](#emergent-abilities), [Calibration and Expected Calibration Error](#calibration-and-expected-calibration-error)

**Sources:** Efron & Tibshirani, *An Introduction to the Bootstrap* (1993); Dror et al., *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing* (ACL 2018); Miller, *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations* (2024).

