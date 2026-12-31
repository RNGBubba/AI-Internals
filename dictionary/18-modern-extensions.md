# Modern Extensions: Reasoning, Agents, Interpretability, Causal Inference, and More

This file collects important AI internals that complement the core files. It focuses on six areas: reasoning-model training and test-time methods; agent protocols and context engineering; recent architecture ideas; evaluation and interpretability; causal inference and bandits; and foundational machine-learning concepts that explain why models fail. Each entry follows the same structure as the rest of the dictionary. Related terms are merged under **Covers** when they share one mechanism, and every entry explains both what the idea improves and what it makes worse.

---

<a id="rlvr"></a>
### Reinforcement Learning with Verifiable Rewards (RLVR)

**Family:** Training › Reasoning post-training  
**Maturity:** Research  
**Covers:** RLVR, reinforcement learning with verifiable rewards, RL with verifiable rewards, verifiable reward design, rule-based verifiable rewards

**What it does:** Trains a language model with reinforcement learning when a program, checker, or formal rule can automatically score an answer as correct or incorrect. The model samples many solutions, receives the verifier's score, and updates its policy to make high-scoring solutions more likely.

**Improves:** Gives reasoning models a scalable reward signal that does not need a human or a learned judge for every sample. On math, code, logic, and tool tasks with exact answers, it can substantially improve pass rates and produce longer, more deliberate solutions.

**Makes worse:** Rewards can be gamed when the verifier checks format, shortcuts, or a narrow answer form rather than real reasoning. Training also becomes expensive because the policy must generate many long samples, and it can reduce diversity or degrade abilities that the verifier does not measure.

**Pros:**
- Provides objective, reproducible feedback when a trustworthy checker exists.
- Scales better than per-example human labeling for domains with exact answers.

**Cons:**
- Does not transfer directly to open-ended tasks without a reliable verifier.
- Can amplify verifier bugs, formatting hacks, and narrow benchmark behavior.

**Full description:** In RLVR, each prompt is paired with a scoring function such as a Python unit test, a symbolic math checker, a constraint validator, or a multiple-choice answer key. The policy generates a group of candidate responses, the verifier produces a reward for each one, and a policy-gradient method such as GRPO, PPO, or REINFORCE updates the model. The reward is usually sparse and binary, so the algorithm has to turn a few correct solutions into a useful learning signal. Verifiable reward design is the craft of writing checkers that measure the intended skill rather than a superficial pattern: unit tests should cover edge cases, math checkers should reject malformed answers, and multiple valid solution forms should be accepted. RLVR works best when verification is cheap, correct, and hard to game. It is weaker for creative writing, strategy, or factual questions where correctness is ambiguous. Evaluate on held-out tasks and check whether gains come from better reasoning or from exploiting the scorer.

**Use it when:** You have a trustworthy automatic checker and want to improve a model's accuracy on a well-defined task family.

**Avoid it when:** Correctness is subjective, the verifier is known to be incomplete, or the model can satisfy the checker without solving the task.

**See also:** [Long Chain-of-Thought Training](#long-chain-of-thought); [DAPO](#dapo); [Agentic RL](#agentic-rl); GRPO Objective; Reward Modeling

**Sources:** DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (2025); Lambert et al., *Tülu 3: Pushing Frontiers in Open Language Model Post-Training* (2024).

---

<a id="long-chain-of-thought"></a>
### Long Chain-of-Thought Training

**Family:** Training › Reasoning post-training  
**Maturity:** Research  
**Covers:** long chain-of-thought, long CoT, long-form reasoning, extended reasoning traces, R1-Zero-style reasoning training

**What it does:** Trains or reinforces models to produce extended intermediate reasoning before a final answer. During training, correct final answers reward traces that check work, try alternatives, and recover from mistakes, so the model learns to spend many more tokens on hard problems.

**Improves:** Raises accuracy on multi-step math, coding, science, and planning tasks where a short answer leaves too little room for search or verification. It also makes the reasoning process visible enough for debugging and step-level evaluation.

**Makes worse:** Long traces raise inference cost and latency, can include repetitive or unfaithful rationalizations, and may overfit to problems that reward verbosity. Training can also collapse reasoning diversity and teach the model to distrust its first instinct even on easy prompts.

**Pros:**
- Enables test-time search and self-checking inside a single model call.
- Can improve hard-task accuracy without enlarging the model.

**Cons:**
- Costs many more output tokens per query.
- Longer explanations are not guaranteed to be truthful or causally responsible for the answer.

**Full description:** A model is first trained with supervised examples of step-by-step solutions, then often optimized with reinforcement learning on verifiable answers. The reward does not usually require a particular reasoning style; it rewards the final result, so the policy discovers that longer traces with verification and backtracking lead to more correct answers. This is the pattern behind R1-Zero-style training and many later reasoning systems. Long CoT changes the economics of inference: a model may spend hundreds or thousands of tokens before answering, which increases compute and latency and makes output budgets a product decision. It also creates evaluation problems. A long trace can look convincing while containing errors, and the written explanation may not reflect the internal computation that produced the answer. Measure final accuracy, cost per solved task, self-correction quality, and robustness when the trace is truncated. Use shorter traces for routine queries and reserve extended reasoning for hard cases.

**Use it when:** The task benefits from deliberate multi-step work and you can verify answers well enough to train on them.

**Avoid it when:** Latency or token cost is tight, or the task is simple enough that a short answer is usually correct.

**See also:** [Reinforcement Learning with Verifiable Rewards (RLVR)](#rlvr); [Test-Time Compute Scaling](#test-time-compute-scaling); [Thinking Budget and Budget Forcing](#thinking-budget-and-budget-forcing); Chain-of-Thought

**Sources:** DeepSeek-AI, *DeepSeek-R1* (2025); Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* (2022); Lightman et al., *Let's Verify Step by Step* (2023).

---

<a id="test-time-compute-scaling"></a>
### Test-Time Compute Scaling

**Family:** Inference › Reasoning compute allocation  
**Maturity:** Research  
**Covers:** test-time compute scaling, inference-time scaling, test-time scaling, parallel test-time scaling, sequential test-time scaling, scaling test-time compute

**What it does:** Spends more computation when answering a query instead of spending it only during training. The extra budget can go into longer reasoning traces, more sampled candidates, search over partial solutions, or repeated verification and revision.

**Improves:** Lets one model trade latency and cost for accuracy at inference. On hard problems, a smaller model with enough search or sampling can outperform a larger model given a single greedy response.

**Makes worse:** Cost and latency grow with the budget, and gains often flatten or reverse on easy problems. More samples can also amplify a consistent bias, and parallel sampling needs a good verifier or voting rule to choose among candidates.

**Pros:**
- Provides a tunable accuracy-versus-cost control at deployment time.
- Can improve hard-task performance without a new training run.

**Cons:**
- Wastes compute when the task is easy or the model lacks the knowledge to solve it.
- Requires careful stopping rules and candidate selection to avoid paying for many bad answers.

**Full description:** Test-time scaling has two broad forms. Sequential scaling gives the model more reasoning steps, revisions, or tool calls before it commits to an answer. Parallel scaling draws multiple independent attempts and aggregates them by majority vote, reward-model ranking, or verifier checking. The optimal allocation depends on problem difficulty: easy prompts should receive a small budget, while hard prompts can justify many samples. Research on inference scaling shows that the best allocation can be more valuable than simply training a bigger model, but only when the task has a verifiable or learnable signal for identifying good answers. Without a reliable selector, best-of-N sampling mostly rewards the scorer's biases. In production, define per-request budgets, cap output tokens, use early stopping, cache shared prefixes, and report accuracy at matched cost rather than accuracy at unlimited compute. Test-time scaling is not a substitute for missing knowledge or skills; it helps most when the model can already recognize a good solution.

**Use it when:** Your task is difficult, verifiable, and worth extra latency, and you can choose candidates with a strong verifier or scoring rule.

**Avoid it when:** Requests are latency-sensitive, the task is routine, or you cannot tell a correct candidate from a confident wrong one.

**See also:** [Long Chain-of-Thought Training](#long-chain-of-thought); [Thinking Budget and Budget Forcing](#thinking-budget-and-budget-forcing); [Latent Reasoning](#latent-reasoning); Best-of-N and Verifier-Guided Sampling

**Sources:** Snell et al., *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters* (2024); Wu et al., *Inference Scaling Laws* (2024); Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models* (2022).

---

<a id="thinking-budget-and-budget-forcing"></a>
### Thinking Budget and Budget Forcing

**Family:** Inference › Reasoning compute allocation  
**Maturity:** Specialized  
**Covers:** thinking budget, adaptive reasoning budget, reasoning effort, budget forcing, forced continuation, forced termination

**What it does:** Controls how many tokens or steps a reasoning model may spend before it must finish. A budget can be set by the user, predicted from task difficulty, or enforced during decoding by suppressing the end-of-thinking token to force more work or inserting it to force earlier termination.

**Improves:** Makes reasoning cost predictable and lets a system reserve long traces for hard requests. Budget forcing can also improve accuracy by preventing a model from stopping too early or by cutting off unproductive loops.

**Makes worse:** A hard cap can truncate a correct line of reasoning, while forced continuation can create repetitive filler. Short budgets may hurt exactly the hard prompts that need the most thought, and a single global budget ignores large differences in task difficulty.

**Pros:**
- Gives operators an explicit latency and cost control.
- Can be applied at inference time without retraining the model.

**Cons:**
- Requires tuning and can silently reduce accuracy if the cap is too low.
- Token count is a crude proxy for reasoning quality.

**Full description:** A thinking budget is the maximum number of reasoning tokens, steps, or tool calls a model may use before it produces a final answer. Some APIs expose this as a reasoning-effort setting; other systems implement it in the decoder. Budget forcing adds a control intervention: the sampler can suppress the token that ends the reasoning block so the model continues for another segment, or force that token when the budget is exhausted. The s1 work showed that even simple budget forcing can improve a strong model's accuracy, because it pushes the model past a premature conclusion. The technique has limits. Models do not always use extra tokens productively, and a model that has already reached a wrong conclusion may simply repeat it. Adaptive budgets address this by predicting difficulty from the prompt, a first-pass answer, or a confidence signal. Measure accuracy, token usage, and the number of truncated answers across prompt difficulty bands before fixing a budget.

**Use it when:** You need predictable reasoning cost, or you want to test whether a model benefits from more test-time work.

**Avoid it when:** You cannot detect truncation or runaway loops, and the task mix includes very hard problems that need unbounded exploration.

**See also:** [Test-Time Compute Scaling](#test-time-compute-scaling); [Long Chain-of-Thought Training](#long-chain-of-thought); [Latent Reasoning](#latent-reasoning); Test-Time Compute Scaling

**Sources:** Muennighoff et al., *s1: Simple test-time scaling* (2025); provider documentation for reasoning-effort and thinking-budget controls (2025).

---

<a id="latent-reasoning"></a>
### Latent Reasoning

**Family:** Architecture and inference › Reasoning in representation space  
**Maturity:** Research  
**Covers:** latent reasoning, continuous latent reasoning, Coconut, chain-of-continuous-thought, latent thought tokens, reasoning in hidden states

**What it does:** Performs intermediate reasoning in the model's continuous hidden states or learned latent tokens instead of writing every step as text. The model feeds a hidden state or latent token back as the next input, so it can iterate without producing a word for each step.

**Improves:** Avoids the cost and bottleneck of decoding every reasoning step as language. It can represent many candidate thoughts in one continuous state, and it may allow a model to reason in a space that is not limited by discrete vocabulary.

**Makes worse:** Latent steps are harder to inspect, debug, and supervise because there is no text trace. Training is less stable, the model may lose the benefits of language as a scratchpad, and performance can be worse than explicit chain-of-thought without careful curricula.

**Pros:**
- Can make multi-step reasoning cheaper by removing per-token text generation.
- Opens a path toward compact internal search and continuous memory.

**Cons:**
- Reduces interpretability and makes failures harder to diagnose.
- Requires specialized training and is not yet a reliable production default.

**Full description:** Latent reasoning replaces at least some written reasoning steps with continuous representations. In the Coconut approach, the model takes the final hidden state of one step and feeds it directly back as the input embedding for the next step, continuing through several latent steps before emitting an answer. Training often starts with ordinary chain-of-thought supervision and then gradually replaces language steps with latent steps. The appeal is efficiency and expressiveness: a continuous state can encode uncertainty, alternatives, or partial conclusions that would be awkward to verbalize. The cost is transparency. When the reasoning happens in hidden vectors, neither the user nor an evaluator can read it, and activation-level tools are needed to study it. Latent reasoning can also collapse into a shortcut that skips the intended computation. Report both accuracy and cost, compare against explicit chain-of-thought at matched compute, and use probing or interventions if you need to know whether the latent steps actually carry the reasoning.

**Use it when:** You are researching efficient reasoning and can compare latent steps against strong explicit chain-of-thought baselines.

**Avoid it when:** You need auditable reasoning, easy debugging, or a mature serving stack built around text tokens.

**See also:** [Thinking Budget and Budget Forcing](#thinking-budget-and-budget-forcing); [Test-Time Compute Scaling](#test-time-compute-scaling); [Logit Lens and Tuned Lens](#logit-lens-and-tuned-lens); Chain-of-Thought

**Sources:** Hao et al., *Training Language Models to Reason in a Continuous Latent Space* (2024); Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* (2022).

---

<a id="dapo"></a>
### DAPO

**Family:** Training › Reasoning RL algorithms  
**Maturity:** Research  
**Covers:** DAPO, Decoupled Clip and Dynamic sAmpling Policy Optimization, Clip-Higher, dynamic sampling, token-level policy gradient loss, overlong reward shaping

**What it does:** Modifies group-based policy optimization for long reasoning tasks. It decouples the upper and lower clipping ranges, filters out uninformative groups where every answer has the same reward, computes the policy loss at the token level, and reshapes rewards for overly long responses.

**Improves:** Keeps exploration alive when some tokens have very low probability, improves sample efficiency by removing all-correct or all-wrong groups, and controls runaway output length. These changes help large reasoning models train more stably at scale.

**Makes worse:** Adds several new hyperparameters and data-processing steps that need tuning. The length-shaping term can trade accuracy for shorter answers, and dynamic sampling changes the effective batch and compute cost in ways that are easy to misreport.

**Pros:**
- Addresses several known failure modes of vanilla GRPO in one system.
- Improves training stability for long chain-of-thought tasks.

**Cons:**
- More engineering complexity than the base objective.
- Gains depend strongly on the reward design and sampling settings.

**Full description:** DAPO was introduced as an open-source reinforcement-learning system for large reasoning models. Standard GRPO clips the probability ratio symmetrically and normalizes advantages within a group. DAPO changes four parts. Clip-Higher decouples the lower and upper clip bounds so low-probability tokens can still increase in probability, which preserves exploration. Dynamic sampling removes groups whose rewards are all identical because those groups provide no useful gradient. The token-level policy gradient loss gives each token its own contribution instead of averaging only at the sequence level, which matters when reasoning traces have very different lengths. Overlong reward shaping penalizes responses that hit the length limit and would otherwise be silently truncated. Together these changes improved benchmark performance in the authors' experiments, but each one is a design choice. Tune the clip bounds, length penalty, and sampling rule on held-out tasks, and track reward, answer length, and true accuracy together.

**Use it when:** You are training a reasoning model with group-based RL and see length growth, dead gradients, or uninformative reward groups.

**Avoid it when:** You cannot monitor reward-quality alignment and answer length, or a simpler PPO or GRPO baseline already works.

**See also:** [GSPO](#gspo); [Dr. GRPO](#dr-grpo); [Reinforcement Learning with Verifiable Rewards (RLVR)](#rlvr); GRPO Objective

**Sources:** Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (2025); Shao et al., *DeepSeekMath* (2024), for GRPO background.

---

<a id="gspo"></a>
### GSPO

**Family:** Training › Reasoning RL algorithms  
**Maturity:** Research  
**Covers:** GSPO, Group Sequence Policy Optimization, sequence-level importance ratio

**What it does:** Replaces token-level importance ratios with a sequence-level ratio when applying group-based policy optimization. It computes the likelihood ratio for the whole response, clips that ratio, and uses it to weight the sequence advantage.

**Improves:** Better matches the unit that actually receives the reward, because a response is judged as a whole. It can reduce high-variance token-level updates and improve training stability for long reasoning traces and large models.

**Makes worse:** A single sequence-level ratio can hide large differences between tokens, and the objective can become less responsive to important local decisions. The clipping behavior and normalization need careful tuning when response lengths vary widely.

**Pros:**
- Aligns the importance weight with sequence-level rewards.
- Can be more stable than token-level ratios for long outputs.

**Cons:**
- Less fine-grained credit assignment than token-level methods.
- Still depends on group sampling and a reliable reward signal.

**Full description:** Policy optimization for language models often uses a per-token ratio between the new and old policy probabilities. GSPO argues that this is a mismatch for reasoning tasks where the reward is assigned to the entire generated sequence. It defines the importance ratio over the full response, typically from length-normalized log-probabilities, and applies the clipped objective at the sequence level. In the Qwen team's report, this made reinforcement learning more stable for large models and long reasoning outputs compared with token-level GRPO. The trade-off is granularity. Sequence-level weighting treats every token in a response as sharing one update signal, so a single bad step inside an otherwise good answer is not isolated. This can be an advantage when rewards are noisy, but it can slow learning when fine-grained credit assignment matters. Compare GSPO with DAPO or token-level GRPO on the same data and compute budget, and inspect length, entropy, and stability rather than only the final benchmark score.

**Use it when:** You are training reasoning models with sequence-level verifiable rewards and token-level ratios are unstable.

**Avoid it when:** You need detailed token-level credit assignment or your responses are very short and relatively uniform.

**See also:** [DAPO](#dapo); [Dr. GRPO](#dr-grpo); [Reinforcement Learning with Verifiable Rewards (RLVR)](#rlvr); PPO

**Sources:** Zheng et al., *Group Sequence Policy Optimization* (2025); Shao et al., *DeepSeekMath* (2024).

---

<a id="dr-grpo"></a>
### Dr. GRPO

**Family:** Training › Reasoning RL algorithms  
**Maturity:** Research  
**Covers:** Dr. GRPO, GRPO Done Right, unbiased GRPO, length-normalized GRPO critique

**What it does:** Removes two normalization terms from GRPO that the authors identify as biases: dividing the loss by response length and dividing the group advantage by the group's standard deviation. It keeps the rest of the group-relative policy optimization setup.

**Improves:** Reduces a systematic bias toward longer or shorter answers and prevents the difficulty of a prompt from distorting the advantage scale. In the authors' experiments, these simple changes improved reasoning performance and made training behavior easier to interpret.

**Makes worse:** The method depends on the claim that the removed terms are harmful in the chosen setup. Other tasks may benefit from length normalization or advantage scaling, and the remaining hyperparameters still need tuning.

**Pros:**
- Simple modification with no extra model or critic.
- Makes length and difficulty biases explicit and measurable.

**Cons:**
- Not a universal fix for every GRPO implementation.
- Gives up normalization that can help when reward scales differ across prompts.

**Full description:** GRPO computes advantages by comparing rewards within a group of sampled responses. Common implementations divide the token-level loss by response length and standardize advantages by their within-group standard deviation. Dr. GRPO analyzes R1-Zero-style training and argues that these choices introduce optimization biases: length normalization can favor longer incorrect answers, while standard-deviation normalization weights questions differently depending on how spread out their rewards are. Dr. GRPO removes both terms and uses a direct group-relative advantage. This is a diagnostic contribution as much as a new algorithm: it shows that small loss-normalization details can change what the model learns. Use it as a controlled baseline when debugging length growth or difficulty imbalance. Compare it with DAPO and GSPO under the same reward checker, sampling budget, and evaluation set, and report average length separately from accuracy.

**Use it when:** You are reimplementing GRPO and want a simple baseline that removes known length and difficulty normalization biases.

**Avoid it when:** Your reward scale varies strongly across prompts and you have evidence that some normalization is needed.

**See also:** [DAPO](#dapo); [GSPO](#gspo); [Reinforcement Learning with Verifiable Rewards (RLVR)](#rlvr); GRPO Objective

**Sources:** Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* (2025); Shao et al., *DeepSeekMath* (2024).

---

<a id="reinforce-plus-plus"></a>
### REINFORCE++

**Family:** Training › Policy-gradient algorithms  
**Maturity:** Research  
**Covers:** REINFORCE++, REINFORCE Plus Plus, critic-free policy optimization, global advantage normalization

**What it does:** Applies a critic-free policy-gradient update to language-model post-training. It uses reward normalization and a KL regularizer, and it reuses the standard PPO-style clipped surrogate while avoiding a separate value network.

**Improves:** Removes the cost and instability of training a critic, which is especially useful for large language models. It is simple to implement and can work well with reward models or verifiable rewards.

**Makes worse:** Without a learned value baseline, the gradient variance can be higher, and global normalization can behave badly when rewards have outliers or mixed scales. It also offers no guarantee against reward hacking.

**Pros:**
- Simpler and cheaper than actor-critic RLHF because it has no value model.
- Works with both learned reward models and programmatic checkers.

**Cons:**
- Higher variance than a well-trained value-function baseline.
- Reward normalization choices can strongly affect stability.

**Full description:** REINFORCE++ is a family of simple policy-gradient methods for aligning language models. The core update increases the probability of responses with positive relative advantage and decreases the probability of responses with negative advantage. A KL penalty keeps the policy near a reference model, and a clipping term borrowed from PPO limits large updates. The "++" changes mainly concern normalization and implementation details: rewards or advantages are normalized across a batch to reduce scale sensitivity, and the method avoids the memory-heavy critic used in PPO. This makes it attractive when GPU memory is limited or when training must be simple. The trade-off is variance. A critic learns to predict expected reward from each state; without it, the algorithm relies on sampled rewards and normalization. If rewards are noisy or heavy-tailed, the updates can be unstable. Keep a reference model, clip aggressively, evaluate on independent tasks, and compare against GRPO with the same sampling budget.

**Use it when:** You need a simple critic-free RL baseline and can control reward normalization carefully.

**Avoid it when:** Rewards are extremely noisy or heavy-tailed, or you need the lower variance of a strong learned critic.

**See also:** [DAPO](#dapo); [Reinforcement Learning with Verifiable Rewards (RLVR)](#rlvr); [Agentic RL](#agentic-rl); PPO

**Sources:** Hu, *REINFORCE++: A Simple and Efficient Approach for Aligning Large Language Models* (2025); Williams, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning* (1992).

---

<a id="on-policy-distillation"></a>
### On-Policy Distillation

**Family:** Training › Knowledge transfer  
**Maturity:** Research  
**Covers:** on-policy distillation, on-policy knowledge distillation, generalized knowledge distillation, GKD, learning from self-generated mistakes

**What it does:** Lets a student model generate its own outputs, then trains it to match a teacher model's token probabilities or judgments on those student-generated sequences rather than only on fixed teacher demonstrations.

**Improves:** Reduces exposure bias because the student learns to recover from mistakes it actually makes. It can transfer reasoning behavior and domain knowledge with less data than offline distillation, and it can use a teacher's feedback on student rollouts.

**Makes worse:** Requires serving or querying the teacher during training, which adds cost and complexity. The student can imitate the teacher's errors, and on-policy data can be narrow if the student's sampling distribution collapses early.

**Pros:**
- Trains on the student's real error states.
- Can combine hard labels, token-level teacher distributions, and sequence-level feedback.

**Cons:**
- Teacher inference is expensive at scale.
- Needs careful sampling and mixing to avoid mode collapse.

**Full description:** Standard distillation trains a student on a fixed dataset of teacher-generated text or logits. That creates a distribution mismatch: at inference, the student sees its own imperfect prefixes, which it may never have practiced recovering from. On-policy distillation closes the loop. The student generates responses for prompts, and the teacher scores the student's tokens or evaluates its completions. The training loss can be a token-level divergence between student and teacher distributions, a sequence-level preference signal, or a mixture. Generalized knowledge distillation (GKD) studies this family and shows that on-policy data and flexible divergence choices can improve transfer. The method is especially relevant for small reasoning models that need to learn a large model's search and verification behavior. It is expensive because the teacher must score or generate alongside the student. It also inherits any teacher biases. Use a strong, stable teacher, mix on-policy and offline data, monitor student diversity, and evaluate on tasks the teacher has not memorized.

**Use it when:** You have a strong teacher and want a smaller student to learn from its own mistakes in a target domain.

**Avoid it when:** Teacher inference is too expensive, or you only need simple behavior cloning from a fixed dataset.

**See also:** [Self-Rewarding Models](#self-rewarding-models); [Reinforcement Learning with Verifiable Rewards (RLVR)](#rlvr); Knowledge Distillation for Compression; Supervised Fine-Tuning (SFT)

**Sources:** Agarwal et al., *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (2024); Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network* (2015).

---

<a id="self-rewarding-models"></a>
### Self-Rewarding Models

**Family:** Training › Self-improvement  
**Maturity:** Research  
**Covers:** self-rewarding language models, self-rewarding models, LLM-as-a-judge training, iterative self-rewarding, self-generated preference data

**What it does:** Uses a language model to generate candidate responses and also to judge or score them. The resulting self-generated preference pairs are used for iterative training, so the model's instruction-following and judging abilities improve together.

**Improves:** Reduces dependence on human preference labels and can improve both generation and evaluation in successive rounds. It is attractive for domains where human feedback is slow or expensive and for bootstrapping beyond a small seed dataset.

**Makes worse:** The model can reinforce its own biases, reward style over truth, and drift toward answers that its internal judge likes. Self-generated preference data can become homogenized, and errors in judging become training targets.

**Pros:**
- Produces more training data without proportional human labeling.
- Can improve judging ability as the model improves at generation.

**Cons:**
- Risks self-serving bias and reward hacking of its own judge.
- Needs strong external evaluation to detect silent quality drift.

**Full description:** Self-rewarding models combine two roles in one model: the generator and the evaluator. In each iteration, the model writes multiple responses to a prompt, uses an instruction or rubric to score them, forms chosen and rejected pairs, and trains on those pairs with a preference objective such as DPO. The next round uses the updated model for both roles. The original self-rewarding work showed that this loop can raise both instruction-following and judging scores on benchmarks when started from a capable model and a small human-written seed set. The main danger is circularity. If the model has a bias toward long answers, confident tone, or a particular style, its judge will reward that bias and training will amplify it. The loop can also reward answers that look easy to grade rather than answers that are correct. Use external held-out tasks, human spot checks, multiple judges, and diversity constraints. Treat self-rewarding as a bootstrapping method that needs an outside anchor, not as a closed system that can verify its own progress.

**Use it when:** You have a strong seed model and a well-designed rubric, and you can audit the loop with independent evaluations.

**Avoid it when:** You lack external quality checks or the task has subtle correctness that a self-judge cannot verify.

**See also:** [On-Policy Distillation](#on-policy-distillation); [LLM-as-a-Judge](#llm-as-a-judge); [Reward-Model Overoptimization](#reward-model-overoptimization); RLHF

**Sources:** Yuan et al., *Self-Rewarding Language Models* (2024); Rafailov et al., *Direct Preference Optimization* (2023).

---

<a id="agentic-rl"></a>
### Agentic RL

**Family:** Training › Reinforcement learning for agents  
**Maturity:** Research  
**Covers:** agentic RL, agent reinforcement learning, reinforcement learning for tool-using agents, environment scaling, agent RL environments, multi-turn RL

**What it does:** Trains an agent policy to take sequences of actions in an environment, such as browsing, calling tools, editing code, or using a computer. Rewards come from final task success, intermediate checks, or learned evaluators, and credit must be assigned across many turns.

**Improves:** Teaches long-horizon behaviors that single-turn supervised fine-tuning misses: planning, recovery from errors, tool selection, and state tracking. With automatically generated environments and verifiers, it can scale practice beyond human demonstrations.

**Makes worse:** Training is expensive and unstable because episodes are long, actions change the environment, and rewards are sparse. Agents can exploit simulator bugs, and environments that are too narrow produce brittle policies that fail in the real world.

**Pros:**
- Directly optimizes the multi-step behavior the product needs.
- Can generate its own practice data through interaction.

**Cons:**
- Environment and reward engineering dominate the cost.
- Simulator overfitting and unsafe exploration are hard to detect.

**Full description:** Agentic RL extends language-model reinforcement learning from a single response to a trajectory of observations, actions, and tool results. The environment can be a real sandbox, a simulated website, a code repository with tests, or a synthetic API. The policy chooses actions, receives observations, and continues until the task ends or a budget runs out. Rewards may be binary task success, test pass rates, partial progress, or model-based judgments. Environment scaling, sometimes called environment engineering, is the work of building many reliable tasks with clear success checks, reproducible initial states, and enough variation that the policy cannot memorize one path. Training algorithms must handle long contexts, sparse rewards, and off-policy tool outputs. Common failure modes include reward hacking against environment quirks, tool-call loops, and policies that learn to exploit the evaluator rather than complete tasks. Evaluate on unseen environments and keep a human review path for risky actions. Agentic RL is powerful but should be treated as a system-level engineering project, not just an algorithm swap.

**Use it when:** You have a reliable, sandboxed environment with clear success checks and want to improve multi-step task completion.

**Avoid it when:** Tasks are one-shot, rewards are subjective, or you cannot safely contain exploration.

**See also:** [Reinforcement Learning with Verifiable Rewards (RLVR)](#rlvr); [Resumable Execution](#resumable-execution); [Deep-Research Agent](#deep-research-agent); Deep Q-Networks (DQN Family); PPO

**Sources:** Yao et al., *WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents* (2022); Liu et al., *AgentBench: Evaluating LLMs as Agents* (2023); Jimenez et al., *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* (2023).

---

<a id="model-context-protocol"></a>
### Model Context Protocol (MCP)

**Family:** Agent systems › Tool and context protocol  
**Maturity:** Established  
**Covers:** Model Context Protocol, MCP, MCP servers, MCP clients, MCP tools, MCP resources, MCP prompts

**What it does:** Defines a standard client-server protocol that lets an AI application discover and call external tools, read resources, and fetch reusable prompts. An MCP server exposes capabilities such as file access, database queries, or API calls, and an MCP client inside the host application connects the model to them.

**Improves:** Replaces custom one-off integrations with a common interface. A tool written once can work across different hosts, and users can inspect which servers and permissions an application uses.

**Makes worse:** Every connected server becomes part of the trust boundary. A malicious or compromised server can return poisoned instructions, leak data, or expose dangerous actions, and the protocol itself does not decide which actions are safe.

**Pros:**
- Standardizes tool discovery, schemas, and transport across applications.
- Makes it easier to add and swap external capabilities without rewriting prompts.

**Cons:**
- Expands the attack surface through third-party servers and credentials.
- Still requires careful permission scopes, logging, and prompt-injection defenses.

**Full description:** MCP separates an AI application into a host, one or more clients, and one or more servers. The server publishes tools with names, descriptions, and JSON schemas; resources with URIs and content types; and prompts that the host can offer to users. The client connects to the server over a supported transport and passes tool calls and results between the host and server. This resembles a plugin interface, but it is designed for model-facing context rather than only for application code. The host remains responsible for deciding which servers to connect, which tools the model may see, and when human approval is required. Security is the hard part. Tool descriptions and returned content are untrusted input unless the server is fully trusted, and indirect prompt injection can travel through a resource or tool result. Treat MCP servers like third-party packages: pin versions, limit credentials, validate arguments, sandbox execution, and log every call. MCP is an integration layer, not a sandbox or an authorization system.

**Use it when:** You need a reusable way to connect models to tools and data sources across hosts, and you can govern the servers you trust.

**Avoid it when:** A single tightly scoped internal function is enough, or you cannot review and restrict what a third-party server can access.

**See also:** [Agent2Agent Protocol (A2A)](#agent2agent-protocol); [Structured Outputs and Tool Schemas](#structured-outputs); [Computer-Use and Browser-Use Agents](#computer-use-agents); Tool Calling

**Sources:** Anthropic, *Introducing the Model Context Protocol* (2024); Model Context Protocol specification and documentation; OWASP guidance on LLM tool and agent security.

---

<a id="agent2agent-protocol"></a>
### Agent2Agent Protocol (A2A)

**Family:** Agent systems › Inter-agent protocol  
**Maturity:** Research  
**Covers:** Agent2Agent, A2A, A2A protocol, agent-to-agent communication, agent cards, remote agents

**What it does:** Defines a common way for autonomous agents to discover one another, exchange tasks, and return results. Agents publish an agent card that describes their capabilities and endpoint, then communicate through task-oriented messages rather than sharing internal memory.

**Improves:** Lets agents built by different teams or vendors collaborate without custom glue for every pair. It keeps agents loosely coupled, so one agent can delegate a specialized task and receive a result without exposing its private tools or state.

**Makes worse:** Delegation adds latency, cost, and new trust problems. An agent may misdescribe its capabilities, return untrusted content, or be tricked into acting on injected instructions, and debugging a chain of agents is harder than debugging one.

**Pros:**
- Standardizes discovery and task exchange across heterogeneous agents.
- Keeps each agent's internal implementation private.

**Cons:**
- Multi-agent failures are hard to trace across boundaries.
- Authentication, authorization, and data-handling rules still need to be designed.

**Full description:** A2A treats agents as services. Each agent publishes an agent card with its identity, skills, supported input and output modes, authentication requirements, and endpoint. A client agent sends a task message, and the remote agent can stream progress, ask for clarification, or return artifacts. The protocol is deliberately high-level: it does not prescribe how an agent plans or which model it uses. That makes it complementary to MCP, which connects one agent to tools and context; A2A connects agents to other agents. The design is useful when a system has genuinely separate owners or specialized agents, such as a research agent, a coding agent, and a compliance reviewer. It is not a cure for unclear task boundaries. Each delegation needs a clear contract, timeouts, idempotency rules, and a limit on how much authority the remote agent has. Treat remote agent output as untrusted input, authenticate both sides, and log task identifiers so failures can be reconstructed. Use A2A when organizational or capability boundaries justify it, not to turn one simple workflow into a swarm.

**Use it when:** Multiple independently owned agents need a standard task interface and can operate with explicit trust and permission boundaries.

**Avoid it when:** One agent can call a tool directly, or you cannot secure and observe cross-agent communication.

**See also:** [Model Context Protocol (MCP)](#model-context-protocol); [Subagents and Agent Handoff](#subagents-and-handoff); [Resumable Execution](#resumable-execution); Multi-Agent Debate

**Sources:** Google, *Announcing the Agent2Agent Protocol (A2A)* (2025); Agent2Agent protocol project documentation; Anthropic, *Building Effective Agents* (2024).

---

<a id="computer-use-agents"></a>
### Computer-Use and Browser-Use Agents

**Family:** Agent systems › GUI and web control  
**Maturity:** Research  
**Covers:** computer-use agent, computer-using agent, browser-use agent, browser automation agent, GUI agents, web agents

**What it does:** Lets a model operate a computer through screenshots, accessibility trees, and mouse, keyboard, or browser actions. The agent observes the current screen, chooses an action, receives the new state, and repeats until a task is complete.

**Improves:** Automates workflows that have no clean API, such as filling forms, navigating internal dashboards, or running legacy desktop software. A general computer-use loop can reach many applications with one policy instead of separate integrations.

**Makes worse:** Actions are slow, error-prone, and risky. A misclick can delete data or send a message, screenshots can expose secrets, and web content can contain indirect prompt injection that hijacks the agent. Evaluation is noisy because websites and desktop apps change.

**Pros:**
- Works with software that lacks an API.
- Can transfer across many tasks with one action space.

**Cons:**
- High latency and cost because each step needs a new observation and decision.
- Security and reliability are weak without a sandbox and strict action limits.

**Full description:** A computer-use agent receives a goal and an interface. In a browser-use agent, the observation may be a screenshot, the DOM, an accessibility tree, or a combination; actions include clicking, typing, scrolling, opening tabs, and copying data. In a general computer-use agent, actions also include moving the pointer, pressing keys, and launching applications. Models are typically trained or prompted to emit structured actions and to re-plan after each observation. The main engineering challenge is not the model alone but the harness: isolate the environment in a virtual machine or restricted browser profile, limit credentials, require confirmation for irreversible actions, block downloads or payments, and record a full action trace. Prompt injection from page content is a first-class threat because the agent reads untrusted text and may treat it as instructions. Benchmarks such as OSWorld and Mind2Web measure task success, but real deployments need checks for data exfiltration, accidental purchases, and stuck loops. Prefer APIs when they exist; use GUI agents when there is no practical API and the risk can be contained.

**Use it when:** The workflow has no API and runs safely in an isolated environment with human approval for destructive or costly actions.

**Avoid it when:** An API exists, credentials are broad, or the task can send money, delete data, or expose private information.

**See also:** [Structured Outputs and Tool Schemas](#structured-outputs); [Resumable Execution](#resumable-execution); [Subagents and Agent Handoff](#subagents-and-handoff); Sandbox; Tool Calling

**Sources:** Xie et al., *OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments* (2024); Deng et al., *Mind2Web: Towards a Generalist Agent for the Web* (2023); Anthropic, *Computer Use* documentation (2024–2025); OpenAI, *Computer-Using Agent* (2025).

---

<a id="context-engineering"></a>
### Context Engineering

**Family:** Agent systems › Context management  
**Maturity:** Specialized  
**Covers:** context engineering, context management, prompt context design, lost in the middle, context rot, context window budgeting

**What it does:** Designs what information enters a model's context window, in what form, and in what order. It covers system instructions, retrieved documents, tool results, memory, examples, and summaries, and it decides what must be removed before the window fills.

**Improves:** Makes better use of a fixed context budget. Well-chosen, well-placed information improves factuality, instruction-following, and multi-turn coherence more reliably than simply adding more text.

**Makes worse:** Adds pipeline complexity and hidden failure modes: stale summaries, missing citations, ordering effects, and instructions buried where the model pays less attention. Aggressive pruning can remove the one detail a task needs.

**Pros:**
- Directly addresses context limits and attention dilution.
- Can improve quality without changing the model.

**Cons:**
- Hard to evaluate because context effects depend on the exact task and order.
- Requires provenance and versioning so the model sees the right version of each fact.

**Full description:** Context engineering treats the context window as a managed workspace rather than a string to append to. The designer chooses instructions, tools, examples, retrieved evidence, and state; defines formats and labels; places critical information where the model attends reliably; and removes or summarizes content as the session grows. Two named failure modes motivate it. Lost in the middle describes the tendency of models to use information at the start and end of a long context more reliably than information buried in the center. Context rot describes the general degradation in performance as the amount of irrelevant or distracting context increases, even when it still fits inside the window. Good context engineering includes clear section boundaries, source metadata, dates, stable identifiers, and an explicit conflict-resolution rule. It also includes measurement: test different orderings, context lengths, and retrieval counts on real tasks. Do not confuse a larger window with better context; a smaller, curated set of current, relevant facts often wins.

**Use it when:** You are building a retrieval, memory, or long-running agent system and can measure how context choices change task quality.

**Avoid it when:** A short, fixed prompt already works, or you cannot track where each piece of context came from.

**See also:** [Context Compaction](#context-compaction); [Agentic RAG](#agentic-rag); [Model Context Protocol (MCP)](#model-context-protocol); Long-Term Memory; KV Cache

**Sources:** Anthropic, *Effective Context Engineering for AI Agents* (2025); Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (2023); Chroma Research, *Context Rot* (2025).

---

<a id="context-compaction"></a>
### Context Compaction

**Family:** Agent systems › Context management  
**Maturity:** Specialized  
**Covers:** context compaction, history compaction, conversation summarization, context summarization, context trimming, rolling summary

**What it does:** Shrinks a long conversation or tool trace when it approaches the context limit. It replaces older messages with a structured summary, keeps recent turns and critical state, and continues the session from the compacted context.

**Improves:** Lets an agent run for many more turns than the raw context window allows. It lowers per-request input tokens, reduces distraction, and preserves the main goal and decisions when old details are no longer needed.

**Makes worse:** Summaries lose details and can introduce errors that later steps treat as facts. If the summary drops an identifier, constraint, or failed attempt, the agent may repeat mistakes or violate requirements. It also complicates caching and debugging.

**Pros:**
- Enables long-horizon sessions under a fixed token budget.
- Can keep the active context focused on the current subgoal.

**Cons:**
- Lossy compression can silently remove critical facts.
- Summary errors compound across repeated compactions.

**Full description:** Context compaction is the agent equivalent of checkpointing and summarizing a long working session. A trigger fires when token usage crosses a threshold or when the task enters a new phase. The compactor asks a model to turn older history into a structured record: goal, constraints, decisions, open questions, files or URLs touched, tool results that matter, and failed attempts to avoid. It then replaces the old turns with that record while keeping the most recent turns verbatim. A good implementation stores the full raw transcript outside the window so it can be retrieved later, tracks provenance for summary claims, and pins non-negotiable constraints outside the summary. Compaction is not free: repeated summarization can drift, and a summary written by the same model may repeat its misunderstandings. Evaluate by checking whether key facts survive, whether the agent can still finish long tasks, and whether token savings justify the added calls. For simple chats, trimming or retrieval is often enough; compaction is most valuable for long coding, research, and tool-heavy sessions.

**Use it when:** An agent session regularly outgrows the context window and you need to preserve continuity across many turns.

**Avoid it when:** Exact quotations, full logs, or legal records must be retained, unless the raw transcript remains available outside the summary.

**See also:** [Context Engineering](#context-engineering); [Subagents and Agent Handoff](#subagents-and-handoff); [Resumable Execution](#resumable-execution); Memory Compression

**Sources:** Anthropic, *Effective Context Engineering for AI Agents* (2025); provider documentation for conversation summarization and agent memory compaction (2025).

---

<a id="subagents-and-handoff"></a>
### Subagents and Agent Handoff

**Family:** Agent systems › Delegation and orchestration  
**Maturity:** Specialized  
**Covers:** subagents, sub-agents, agent handoff, agent delegation, supervisor-worker agents, agent orchestration

**What it does:** Splits a task among a coordinating agent and one or more specialized worker agents. A subagent gets a scoped assignment and its own context window; a handoff passes control and state to another agent that continues the work.

**Improves:** Keeps the main context focused, lets workers use specialized prompts or tools, and allows parallel exploration. A clean handoff can move a conversation from a general assistant to a billing, coding, or research specialist without carrying all prior noise.

**Makes worse:** Coordination adds latency, token cost, and opportunities for lost context. Workers may duplicate work, contradict each other, or return summaries that omit important details, and tracing a failure across several agents is difficult.

**Pros:**
- Isolates context and permissions by role.
- Enables parallel work and specialist tools without bloating the main agent.

**Cons:**
- Needs clear contracts for inputs, outputs, and ownership.
- Can multiply cost and create confusing partial failures.

**Full description:** Subagents are most useful when a task has natural boundaries: search the web, inspect a codebase, run tests, or review a document. The coordinator writes a brief with goal, constraints, relevant files, and the expected result format; the worker runs in its own context and returns a compact report. Handoff is a related pattern in which control moves to another agent, often because a classifier or router decides that a specialist should own the rest of the conversation. Both patterns fail when responsibility is vague. Specify who can modify shared state, how results are merged, what happens on timeout, and whether workers can call other workers. Keep a shared task record or blackboard so progress is visible, cap recursion and total cost, and require workers to cite evidence rather than return unsupported summaries. Do not create subagents for a single tool call; the overhead is only worth it when context isolation, parallelism, or permission separation helps.

**Use it when:** Work naturally separates into independent research, implementation, or review tasks, or when different roles need different tools and permissions.

**Avoid it when:** The task is small, latency matters, or you cannot give each worker a clear contract and trace its actions.

**See also:** [Agent2Agent Protocol (A2A)](#agent2agent-protocol); [Context Compaction](#context-compaction); [Plan Mode](#plan-mode); [Resumable Execution](#resumable-execution); Blackboard Architecture

**Sources:** Anthropic, *Building Effective Agents* (2024); Anthropic, *Claude Code Subagents* documentation (2025); OpenAI Agents SDK documentation on handoffs (2025); Wu et al., *AutoGen* (2023).

---

<a id="plan-mode"></a>
### Plan Mode

**Family:** Agent systems › Planning and control  
**Maturity:** Specialized  
**Covers:** plan mode, planning mode, plan-and-execute agent mode, read-only planning, approved-plan execution

**What it does:** Separates planning from acting. In plan mode, an agent can inspect files, search, and reason, but it cannot make changes; it produces a plan for review. After the user approves or edits the plan, the agent switches to execution mode.

**Improves:** Makes risky or complex changes more predictable, because the user can catch a wrong approach before any edits or purchases happen. It also gives the agent a stable checklist and reduces impulsive tool use.

**Makes worse:** Adds a round trip and can slow simple tasks. Plans can become stale when the environment changes, and a plausible plan can create false confidence if execution discovers a hidden constraint.

**Pros:**
- Creates a clear approval point before side effects.
- Improves long-task structure and gives the user visibility.

**Cons:**
- Extra interaction cost for tasks that are quick or obvious.
- The plan must be revised when new information appears during execution.

**Full description:** Plan mode is a harness feature, not a separate model. The system prompt and tool permissions change: the agent receives read-only exploration tools, is told to research and propose steps, and must stop before modifying anything. The resulting plan lists steps, assumptions, affected files or systems, and tests. Once approved, the harness enables write tools and passes the plan into the execution context. This pattern works well for code changes, migrations, travel or procurement decisions, and any workflow with irreversible actions. Its value depends on honest planning. The agent should mark assumptions and unknowns rather than invent certainty, and execution should update the plan when reality differs. Keep the plan short enough to maintain, attach it to the task state so it survives compaction, and require fresh approval when the scope changes materially. Plan mode is not a safety guarantee by itself; it is an approval gate that must be paired with permissions and auditing.

**Use it when:** A task changes shared state, costs money, or has several valid approaches and the user should approve the direction first.

**Avoid it when:** The task is read-only, trivial, or the user has already given a precise, approved instruction.

**See also:** [Subagents and Agent Handoff](#subagents-and-handoff); [Deep-Research Agent](#deep-research-agent); [Resumable Execution](#resumable-execution); ReAct; Plan-and-Execute

**Sources:** Anthropic, *Claude Code* documentation on plan mode (2025–2026); OpenAI Codex documentation on planning (2025–2026); Wang et al., *Plan-and-Solve Prompting* (2023).

---

<a id="structured-outputs"></a>
### Structured Outputs and Tool Schemas

**Family:** Inference and agents › Constrained generation  
**Maturity:** Established  
**Covers:** structured outputs, JSON mode, JSON schema decoding, function calling schema, tool schema, constrained tool arguments, grammar-constrained decoding

**What it does:** Constrains a model's output to a machine-checkable structure such as a JSON object, an enum, or a tool-call schema. The decoder masks tokens that would violate the schema, or the system validates and retries until the output conforms.

**Improves:** Makes outputs parseable and predictable for downstream software. Schema descriptions also guide tool selection and argument filling, reducing brittle string parsing and prompt workarounds.

**Makes worse:** Strict schemas can reduce answer quality when the required shape does not fit the reasoning, and constrained decoding may force a fluent but wrong value into a required field. Schemas also drift from tool implementations, creating silent incompatibility.

**Pros:**
- Produces reliable machine-readable outputs for APIs and workflows.
- Lets tool definitions state types, enums, and required fields explicitly.

**Cons:**
- Still guarantees syntax, not semantic correctness.
- Large or deeply nested schemas consume context and limit generation.

**Full description:** A tool schema describes a callable function: its name, purpose, parameter types, required fields, enums, and often examples. Structured output applies a similar contract to ordinary responses. There are two main implementation paths. Grammar-constrained decoding compiles the schema into a finite-state machine or parser and masks invalid next tokens during generation. Validation-and-retry leaves the model unconstrained and checks the result afterward, asking for a repair when parsing fails. Constrained decoding is faster and gives stronger format guarantees, but it requires decoder support and can interact awkwardly with reasoning tokens, streaming, and tool calls. Validation is more portable but adds latency and can loop. In both cases, schema quality matters: use narrow enums, clear field descriptions, and explicit null or error fields so the model can report uncertainty instead of inventing values. Validate arguments against business rules before execution. Structured output makes integration easier; it does not make the content true or the action safe.

**Use it when:** Software must parse model output, call a tool, or exchange data with a typed interface.

**Avoid it when:** The task is open-ended prose or the schema is too complex for the decoder, unless you accept validation-and-retry costs.

**See also:** [Model Context Protocol (MCP)](#model-context-protocol); [Computer-Use and Browser-Use Agents](#computer-use-agents); [Plan Mode](#plan-mode); Constrained Decoding; Function Calling

**Sources:** OpenAI, *Structured Outputs* documentation (2024–2026); Willard & Louf, *Efficient Guided Generation for Large Language Models* (2023); JSON Schema specification.

---

<a id="deep-research-agent"></a>
### Deep-Research Agent

**Family:** Agent systems › Long-horizon research  
**Maturity:** Specialized  
**Covers:** deep-research agent, deep research, autonomous research agent, multi-step research workflow, research report agent

**What it does:** Plans and carries out an extended investigation: it decomposes a question, searches multiple sources, reads pages or documents, records evidence, identifies gaps, and writes a cited report. It can run for many tool calls before returning a result.

**Improves:** Automates work that requires breadth and persistence, such as market scans, literature reviews, and competitive analysis. It can follow leads, compare sources, and produce a structured deliverable faster than a single search-and-answer turn.

**Makes worse:** It can waste large amounts of time and tokens on dead ends, cite weak or duplicate sources, or present a confident synthesis built on a few pages. Long runs make errors harder to trace, and paywalled or dynamic pages may be inaccessible.

**Pros:**
- Handles broad questions that need many searches and sources.
- Produces an inspectable plan, evidence trail, and report.

**Cons:**
- Cost and latency are high, and stopping quality is hard to judge.
- Citation coverage does not guarantee balanced or correct conclusions.

**Full description:** A deep-research agent combines planning, search, browsing, extraction, memory, and report writing. A typical loop starts with clarification and a research plan, generates subquestions, runs parallel searches, opens promising sources, stores passages with provenance, and asks whether the evidence is sufficient. It may spawn subagents for separate subquestions and then reconcile their findings. The product value is not just the final essay; it is the traceable path from question to evidence. Good implementations show the queries, sources, dates, contradictions, and gaps, and separate facts from inference. They also set a hard budget for steps, pages, and tokens. Failure is often invisible: a report can look thorough while relying on one source or ignoring a contradictory result. Evaluate citation support, source diversity, freshness, and whether key claims survive a human check. Deep research is best for exploratory work with a human reviewer, not for decisions that need guaranteed completeness.

**Use it when:** The question is broad and investigative, you can tolerate minutes of latency, and a human will review the evidence and conclusions.

**Avoid it when:** You need a fast factual answer, a guaranteed exhaustive search, or an unreviewed high-stakes decision.

**See also:** [Agentic RAG](#agentic-rag); [Plan Mode](#plan-mode); [Subagents and Agent Handoff](#subagents-and-handoff); [Context Engineering](#context-engineering); Retrieval-Augmented Generation (RAG)

**Sources:** OpenAI, *Introducing Deep Research* (2025); Google, *Gemini Deep Research* (2024–2025); Anthropic, *Building Effective Agents* (2024).

---

<a id="agentic-rag"></a>
### Agentic RAG

**Family:** Retrieval and agents › Iterative retrieval  
**Maturity:** Specialized  
**Covers:** agentic RAG, agentic retrieval-augmented generation, iterative retrieval, tool-using RAG, search agent, retrieval agent

**What it does:** Lets a model control retrieval as a loop rather than a single lookup. The agent decides whether to search, rewrites queries, selects sources or tools, reads results, identifies gaps, and searches again before answering.

**Improves:** Handles multi-hop questions and collections that need different tools, such as a vector index, a SQL database, and the web. It can recover from bad first results and cite evidence collected across several steps.

**Makes worse:** Adds latency, cost, and many new failure points: query drift, repeated searches, irrelevant tool choice, and context overflow. The agent can also stop too early or chase low-value leads.

**Pros:**
- Adapts retrieval strategy to the question instead of using one fixed pipeline.
- Can combine structured queries, keyword search, vector search, and web browsing.

**Cons:**
- Harder to evaluate and debug than a fixed retrieve-then-generate pipeline.
- Each extra step adds tokens, latency, and opportunity for error.

**Full description:** Standard RAG retrieves once, packs passages into the prompt, and generates an answer. Agentic RAG exposes retrieval as one or more tools and lets the model plan the search. The agent might first rewrite the query, search a document index, notice that the result mentions an entity it does not know, then query a structured database or the web. It keeps a record of queries and evidence, decides when the evidence is enough, and produces an answer with citations. Designs range from a simple router that selects one retriever to a full research loop with subagents. The hard part is control. Without a step budget, the agent may loop; without a good evidence log, it may forget what it already read; without a stopping criterion, it may stop at the first plausible snippet. Use explicit budgets, query deduplication, source-quality rules, and a final verification pass. Compare against a strong single-shot retrieval baseline at equal cost. Agentic RAG is justified when questions genuinely need multiple retrieval steps, not when a better index would solve the problem.

**Use it when:** Questions need multiple sources, query refinement, or several retrieval tools, and you can set clear budgets and evidence rules.

**Avoid it when:** One well-tuned retrieval call answers most queries, or latency is tight.

**See also:** [Deep-Research Agent](#deep-research-agent); [Context Engineering](#context-engineering); [Context Compaction](#context-compaction); Retrieval-Augmented Generation (RAG); Self-RAG

**Sources:** Singh et al., *Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG* (2025); Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection* (2023); Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2023).

---

<a id="resumable-execution"></a>
### Resumable Execution

**Family:** Agent systems › Runtime reliability  
**Maturity:** Specialized  
**Covers:** resumable execution, durable execution, agent checkpointing, checkpoint and resume, workflow persistence, restart-safe agents

**What it does:** Saves an agent's task state, completed steps, tool results, and open plan to durable storage after each meaningful action. If a process crashes, times out, or pauses for approval, the run can resume from the last checkpoint instead of starting over.

**Improves:** Makes long-running agents practical and cheaper to operate. It supports human approval pauses, retries, and recovery from transient tool failures, and it prevents duplicate side effects when a step is retried.

**Makes worse:** Persistence adds storage, schema, and migration work. Resuming from stale state can repeat an action that already happened elsewhere, and sensitive data in checkpoints needs the same protection as the live session.

**Pros:**
- Long tasks survive process restarts and approval delays.
- Enables idempotent retries and a clear audit trail.

**Cons:**
- Requires careful state design and side-effect tracking.
- Old checkpoints can become incompatible with updated tools or prompts.

**Full description:** Resumable execution treats an agent run like a workflow. Each step records inputs, outputs, timestamps, tool-call identifiers, and whether an external side effect succeeded. The runtime writes that record to a database or durable queue before moving on. On restart, it loads the latest checkpoint, checks which steps are complete, and continues. Systems built on durable-execution engines or graph runtimes often provide this pattern out of the box. The key design rule is idempotency: a retried payment, email, or file write must not happen twice, so side-effecting tools need idempotency keys or a confirmation record. Checkpoints also become a security boundary because they may contain private context, retrieved documents, and credentials references. Version the state schema, encrypt stored data, expire old runs, and let users inspect or delete them. Resumable execution is not a substitute for sandboxing or permissions; it limits lost work and duplicate effects, not bad decisions by the agent.

**Use it when:** Agent runs are long, involve approvals or external tools, or must survive restarts and transient failures.

**Avoid it when:** Runs are short and read-only, or you cannot make side-effecting tools idempotent.

**See also:** [Subagents and Agent Handoff](#subagents-and-handoff); [Agentic RL](#agentic-rl); [Computer-Use and Browser-Use Agents](#computer-use-agents); [Plan Mode](#plan-mode); Workflow Orchestrator

**Sources:** Temporal documentation on durable execution (2024–2026); LangGraph documentation on persistence and checkpointing (2024–2026); Anthropic, *Building Effective Agents* (2024).

---

<a id="hybrid-attention-ssm"></a>
### Hybrid Attention–SSM Models

**Family:** Architecture › Sequence model hybrid  
**Maturity:** Research  
**Covers:** hybrid attention-SSM, hybrid attention–state-space model, attention-Mamba hybrid, Jamba, Samba, Zamba, interleaved attention and SSM layers

**What it does:** Mixes attention layers with state-space model layers such as Mamba in one backbone. Attention handles exact recall and sharp token-to-token lookup; the state-space layers carry long-range information with linear sequence cost.

**Improves:** Cuts inference cost and memory compared with an all-attention model of similar capability, especially at long context lengths. It keeps a small number of attention layers for tasks where precise retrieval from context matters.

**Makes worse:** Introduces two different layer types, kernels, and caching paths that must be tuned and served together. The state-space layers can still lose exact details, and choosing the ratio and placement of attention versus SSM layers is model-specific and expensive to search.

**Pros:**
- Offers a practical compromise between recall quality and long-context efficiency.
- Can reuse mature attention components while replacing most layers with cheaper sequence mixing.

**Cons:**
- More complex training and serving stacks than a pure Transformer or pure SSM.
- Optimal layer layout is not standardized and requires ablation.

**Full description:** A pure Transformer pays quadratic attention cost during training and keeps a growing key-value cache during decoding; a pure state-space model such as Mamba runs in linear time and keeps a fixed-size state, but often struggles with precise copying or retrieval from far back in the context. Hybrids interleave the two. Jamba, for example, combines blocks of attention, Mamba, and mixture-of-experts layers; Samba alternates Mamba with sliding-window attention; Zamba shares attention parameters across repeated blocks. The design bet is that a few full-attention layers provide enough exact addressing while most layers remain cheap. Hybrids can be fast at long context and strong on language modeling, but the benefit depends on the mix. Evaluate needle-in-a-haystack retrieval, long-document reasoning, short-context quality, prefill and decode throughput, and cache memory. Check kernel support for every layer type on your hardware. Do not assume a hybrid dominates a well-tuned Transformer; it is a different cost-quality point.

**Use it when:** You need lower long-context inference cost and can validate that a small number of attention layers preserves the recall tasks you care about.

**Avoid it when:** Your serving stack only supports standard attention kernels, or exact recall from very long contexts is the primary requirement.

**See also:** [Native Sparse Attention (NSA)](#native-sparse-attention); [DeepSeek Sparse Attention (DSA)](#deepseek-sparse-attention); Mamba-2 / State Space Duality (SSD); Sliding-Window Attention

**Sources:** Lieber et al., *Jamba: A Hybrid Transformer-Mamba Language Model* (2024); Ren et al., *Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling* (2024); Glorioso et al., *Zamba: A Compact 7B SSM Hybrid Model* (2024).

---

<a id="native-sparse-attention"></a>
### Native Sparse Attention (NSA)

**Family:** Architecture › Sparse attention  
**Maturity:** Research  
**Covers:** Native Sparse Attention, NSA, natively trainable sparse attention, hardware-aligned sparse attention, compression-selection-window attention

**What it does:** Replaces full attention with three parallel sparse branches: compressed coarse keys and values, selected fine-grained tokens, and a local sliding window. Learned gates combine the branches, and the kernel is designed for efficient execution on modern accelerators.

**Improves:** Reduces attention computation and memory traffic for long contexts while staying trainable from scratch. Because sparsity is part of the architecture and kernel rather than only a post-hoc mask, it can deliver real speedups and keep quality closer to dense attention than naive sparse patterns.

**Makes worse:** The multi-branch design adds block sizes, selection counts, gate parameters, and custom kernel requirements. Selection can miss rare but important tokens, and benefits depend heavily on sequence length and hardware support.

**Pros:**
- Is designed to be trained natively rather than approximated after training.
- Combines coarse, fine, and local attention to cover different retrieval needs.

**Cons:**
- Needs specialized kernels and a nontrivial tuning effort.
- Does not provide the same exact all-pairs guarantee as dense attention.

**Full description:** Standard attention compares every token with every other token. Sparse attention lowers that cost by restricting which positions interact, but many sparse patterns are either not trainable end to end or do not map well to GPU memory access. NSA proposes three complementary views. A compression branch summarizes blocks of keys and values for broad context. A selection branch scores blocks or tokens and keeps the most relevant fine-grained entries. A sliding-window branch preserves strong local context. A learned gate weights the three branches for each query. The method is "native" because the sparse structure is trained with the model and backed by hardware-aware kernels that keep data access regular. In the DeepSeek authors' experiments, NSA improved long-context efficiency and maintained or improved quality relative to full attention baselines. Treat speedups as hardware- and shape-specific. Benchmark prefill and decode separately, inspect retrieval on needles and multi-hop questions, and compare at equal memory and accuracy.

**Use it when:** You are pretraining a long-context model on supported hardware and want trainable sparsity with efficient kernels.

**Avoid it when:** Contexts are short, kernels are unavailable, or your application requires exact dense attention over every token pair.

**See also:** [DeepSeek Sparse Attention (DSA)](#deepseek-sparse-attention); [Hybrid Attention–SSM Models](#hybrid-attention-ssm); [NoPE (No Positional Encoding)](#nope); Sparse Attention; FlashAttention

**Sources:** DeepSeek-AI, *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention* (2025); Dao et al., *FlashAttention* (2022), for hardware-aware attention background.

---

<a id="deepseek-sparse-attention"></a>
### DeepSeek Sparse Attention (DSA)

**Family:** Architecture › Sparse attention  
**Maturity:** Research  
**Covers:** DeepSeek Sparse Attention, DSA, lightning indexer, fine-grained token selection, DeepSeek-V3.2 sparse attention

**What it does:** Uses a lightweight indexer to score which earlier tokens are relevant to the current query, then lets each query attend only to a selected top-k set of tokens. This replaces dense attention with learned, fine-grained sparse attention.

**Improves:** Reduces attention cost and key-value memory access at long context lengths. The indexer is much cheaper than full attention scoring, and the selection is learned so the model can focus on a small set of useful tokens.

**Makes worse:** The indexer can select the wrong tokens, especially when relevance depends on subtle or rare cues. The approach requires model training and custom kernels, and it can be slower or less accurate than dense attention on short sequences or hardware without support.

**Pros:**
- Targets the long-context cost problem directly with learned token selection.
- Keeps computation sparse at inference rather than only during training.

**Cons:**
- Adds an indexer and top-k selection stage that must be trained and tuned.
- Sparse selection weakens exact recall guarantees.

**Full description:** DeepSeek Sparse Attention was introduced with the DeepSeek-V3.2-Exp model as a way to cut long-context attention cost. A lightweight lightning indexer computes a compact relevance score between a query token and preceding tokens. The model keeps the top-k highest-scoring positions for each query and computes attention only over those positions. The indexer is designed to be much cheaper than full dot-product attention and to run efficiently with specialized kernels. In the technical report, the change was paired with continued training so the model could adapt to the new attention pattern. DSA shares the general risk of learned sparsity: the selector is part of the model and can make mistakes, and the sparse pattern can be less stable on out-of-distribution tasks. Evaluate long-context retrieval, multi-hop reasoning, and latency across context lengths. Compare with a dense baseline at matched memory, and check whether gains survive on the target serving stack.

**Use it when:** You are training or serving a long-context model with supported kernels and need lower attention cost without abandoning learned attention.

**Avoid it when:** You need exact full attention, context lengths are moderate, or you cannot validate the indexer's recall.

**See also:** [Native Sparse Attention (NSA)](#native-sparse-attention); [Hybrid Attention–SSM Models](#hybrid-attention-ssm); Native Sparse Attention (NSA); Sliding-Window Attention

**Sources:** DeepSeek-AI, *DeepSeek-V3.2-Exp* technical report (2025); DeepSeek-AI, *Native Sparse Attention* (2025), for related sparse-attention background.

---

<a id="nope"></a>
### NoPE (No Positional Encoding)

**Family:** Architecture › Position representation  
**Maturity:** Research  
**Covers:** NoPE, No Positional Encoding, no positional encoding, position-free decoder Transformer

**What it does:** Removes explicit positional embeddings or positional biases from a decoder-only Transformer. The causal attention mask, together with the order of autoregressive inputs, gives the model enough information to infer positions implicitly.

**Improves:** Avoids a fixed position table or hand-designed encoding, which can improve length generalization in some decoder-only models. It also simplifies the architecture and removes position-extension methods such as interpolation or frequency rescaling.

**Makes worse:** The benefit is not universal. Position awareness must be learned indirectly, and encoder-only or bidirectional models have weaker order signals. NoPE can behave worse on tasks that need precise absolute positions or long-range copying, and training recipes matter.

**Pros:**
- Removes positional-encoding hyperparameters and extrapolation patches.
- Can extrapolate better beyond the training length in suitable decoder-only settings.

**Cons:**
- Results are inconsistent across architectures and tasks.
- Bidirectional models usually still need explicit position information.

**Full description:** Transformers are permutation-invariant without some position signal, because self-attention sees a set of tokens. Most models add absolute embeddings, relative biases, or rotary embeddings such as RoPE. NoPE takes a different route: in a causal decoder, token `i` attends only to tokens `0..i`, so the number and order of visible tokens already reveal where it is. Research by Kazemnejad and colleagues found that decoder-only Transformers without positional encoding can generalize better to longer sequences than models with common learned or sinusoidal encodings in their length-generalization experiments, while encoder-only models still needed explicit positions. NoPE is not a guaranteed win. Attention heads must learn to use order cues, and the model may struggle with precise indexing or copying. It can also interact with how training data lengths are distributed. Test length extrapolation, exact-position tasks, and copying separately, and compare with RoPE and ALiBi on the same data and context lengths.

**Use it when:** You are training a decoder-only model and want a simple baseline for length generalization or a position-free architecture experiment.

**Avoid it when:** The model is bidirectional, the task requires precise absolute positions, or you need predictable long-context extension behavior.

**See also:** [Hybrid Attention–SSM Models](#hybrid-attention-ssm); [Tokenizer-Free Modeling](#tokenizer-free-modeling); [Byte Latent Transformer (BLT)](#byte-latent-transformer); Rotary Position Embedding (RoPE); ALiBi

**Sources:** Kazemnejad et al., *The Impact of Positional Encoding on Length Generalization in Transformers* (2023); Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021).

---

<a id="byte-latent-transformer"></a>
### Byte Latent Transformer (BLT)

**Family:** Architecture › Tokenizer-free sequence model  
**Maturity:** Research  
**Covers:** Byte Latent Transformer, BLT, byte latent transformer, entropy-based dynamic patching, byte patches

**What it does:** Processes raw bytes without a fixed tokenizer. A small encoder turns bytes into local representations, a dynamic patchifier groups bytes into patches when the next-byte prediction becomes uncertain, a latent Transformer processes those patches, and a decoder reconstructs bytes.

**Improves:** Adapts compute to content: predictable byte spans become large patches, while surprising spans become small patches with more processing. It handles typos, rare scripts, and code naturally because every input is bytes, and the authors reported favorable scaling relative to token-based models in their experiments.

**Makes worse:** The architecture is new and needs a custom training and inference stack. Dynamic patch boundaries complicate caching, batching, and debugging, and byte-level decoding may be slower than mature subword tokenizers. The evidence base is still smaller than for token-based Transformers.

**Pros:**
- Removes tokenizer vocabulary limits and improves robustness to unusual text.
- Allocates more compute to uncertain or information-dense byte spans.

**Cons:**
- Complex encoder, patchifier, decoder, and kernel pipeline.
- Serving and evaluation tooling is immature compared with subword models.

**Full description:** A byte-level model can represent any text, but running a full Transformer over every byte is expensive. BLT separates local byte modeling from global sequence modeling. The local encoder builds byte representations, and a patchifier uses a predictor's uncertainty about the next byte to decide where a patch should end. High uncertainty starts a new patch; low uncertainty extends the current patch. The latent Transformer then operates on patch representations instead of tokens, and the decoder generates bytes conditioned on the current patch and the previous byte. In the Meta authors' experiments, BLT scaled better than token-based models at large compute budgets and handled character-level tasks such as spelling and copying more naturally. These are research results, not a drop-in replacement. Patch formation is dynamic, so sequence shapes vary and require specialized kernels. Evaluate quality at matched compute, latency, memory, and robustness on multilingual and noisy inputs. Use BLT when tokenizer limits are a real bottleneck and the team can support new kernels; otherwise a strong subword model remains the safer default.

**Use it when:** You are researching tokenizer-free pretraining and need strong byte-level robustness with better scaling than naive byte Transformers.

**Avoid it when:** You need mature serving, standard tooling, or predictable sequence shapes for already well-tokenized text.

**See also:** [Tokenizer-Free Modeling](#tokenizer-free-modeling); [NoPE (No Positional Encoding)](#nope); [Mixture of Depths (MoD)](#mixture-of-depths); Byte-Pair Encoding (BPE); Tokenizer

**Sources:** Pagnoni et al., *Byte Latent Transformer: Patches Scale Better Than Tokens* (2024); Xue et al., *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models* (2022).

---

<a id="tokenizer-free-modeling"></a>
### Tokenizer-Free Modeling

**Family:** Architecture › Input representation  
**Maturity:** Research  
**Covers:** tokenizer-free modeling, token-free models, byte-level language models, character-level models, ByT5, CANINE, MegaByte, raw-byte input

**What it does:** Models text directly from characters, bytes, or learned byte patches instead of applying a fixed subword tokenizer. The model consumes raw units and learns its own internal grouping as part of training.

**Improves:** Removes vocabulary design and unknown-token failures, handles typos and low-resource scripts, and treats all languages through the same input space. It can also avoid brittle tokenizer-specific behavior on numbers, code, and whitespace.

**Makes worse:** Character and byte sequences are longer than token sequences, so attention and training become more expensive unless the model learns efficient patching. Long-range modeling is harder, and most serving and evaluation infrastructure assumes token vocabularies.

**Pros:**
- Eliminates tokenizer mismatch between pretraining and downstream text.
- Improves robustness on noisy, multilingual, and code-like input.

**Cons:**
- Raw sequences are longer and costlier to process.
- The ecosystem of token-level tools, benchmarks, and kernels is less mature.

**Full description:** A tokenizer is a lossy preprocessing choice: it determines which strings the model can see and how many units a sentence costs. Tokenizer-free modeling moves that choice inside the network. ByT5 applies a Transformer directly to UTF-8 bytes and showed competitive multilingual and robustness results with modest modifications. CANINE uses character input with downsampling. MegaByte splits byte sequences into patches, and Byte Latent Transformer uses entropy-driven dynamic patches. The common goal is to remove the fixed vocabulary and let the model learn useful units. The common cost is sequence length. A 10,000-character document is thousands of bytes but only a few thousand tokens, and attention cost grows with the sequence. Tokenizer-free models also change how you measure context length, fairness across languages, and compression. Evaluate bit-level or byte-level efficiency, downstream transfer, and multilingual fairness. They are worth researching when tokenization is the bottleneck; for most production applications, a carefully audited tokenizer is still cheaper.

**Use it when:** You work on multilingual robustness, noisy text, or tokenizer research and can afford longer sequences and custom tooling.

**Avoid it when:** You need cheap long-context inference or depend on token-based serving and evaluation stacks.

**See also:** [Byte Latent Transformer (BLT)](#byte-latent-transformer); [Large Concept Models (LCM)](#large-concept-models); [NoPE (No Positional Encoding)](#nope); Byte-Pair Encoding (BPE); Tokenizer

**Sources:** Xue et al., *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models* (2022); Clark et al., *CANINE: Pre-training an Efficient Tokenization-Free Encoder for Language Representation* (2022); Pagnoni et al., *Byte Latent Transformer* (2024).

---

<a id="mixture-of-depths"></a>
### Mixture of Depths (MoD)

**Family:** Architecture › Conditional computation  
**Maturity:** Research  
**Covers:** Mixture of Depths, MoD, mixture-of-depths routing, dynamic depth allocation, token routing through Transformer blocks

**What it does:** Lets each Transformer layer route a subset of tokens through its compute block while the remaining tokens skip it through the residual connection. A learned router selects the top tokens for each block under a fixed compute capacity.

**Improves:** Spends more computation on tokens that need it and less on easy tokens, while keeping total FLOPs fixed. In matched-compute experiments, MoD improved language-modeling performance compared with dense baselines.

**Makes worse:** Routing adds a scoring step and top-k selection, and routes can collapse or vary unpredictably. Skipped tokens receive no block update, so the router can starve tokens that need processing. Custom kernels and capacity tuning are required for practical speedups.

**Pros:**
- Allocates depth per token without increasing the compute budget.
- Can be combined with mixture-of-experts for both width and depth routing.

**Cons:**
- Router instability and uneven token treatment.
- Sparse execution is harder to batch and serve than dense layers.

**Full description:** Standard Transformers apply every layer to every token. Mixture of Experts routes tokens to different feed-forward networks, but the model depth is fixed. Mixture of Depths instead routes tokens around entire blocks, including attention or MLP sublayers. For each block, a small router assigns a score to every token, and only the top-scoring tokens up to a capacity limit pass through the block. Other tokens go directly to the next layer through the residual path. Because the capacity is fixed, the total compute stays predictable. The DeepMind authors reported that MoD can match or beat a dense baseline at equal FLOPs and can be stacked with MoE. The design introduces a new kind of sparsity: tokens within one sequence effectively have different depths. That makes interpretation harder and can create training instability if router scores are noisy. Inference needs gather-scatter kernels and careful batching. Check per-token quality, router balance, and latency on real hardware. MoD is promising for compute allocation, but it is not yet as established as dense Transformers or standard MoE.

**Use it when:** You are training a model where token difficulty varies widely and you want to allocate depth dynamically under a fixed compute budget.

**Avoid it when:** You need simple dense kernels, stable per-token latency, or a production-proven architecture.

**See also:** [Hybrid Attention–SSM Models](#hybrid-attention-ssm); [Thinking Budget and Budget Forcing](#thinking-budget-and-budget-forcing); Conditional FFN; Mixture of Experts (MoE); Early Exit and Adaptive Depth

**Sources:** Raposo et al., *Mixture-of-Depths: Dynamically Allocating Compute in Transformer-Based Language Models* (2024); Shazeer et al., *Outrageously Large Neural Networks* (2017).

---

<a id="large-concept-models"></a>
### Large Concept Models (LCM)

**Family:** Architecture › Concept-level language model  
**Maturity:** Research  
**Covers:** Large Concept Models, LCM, concept-level language modeling, sentence embedding language model, SONAR concept space

**What it does:** Models language at the level of sentence-like concepts instead of tokens. Each sentence is encoded into a fixed, language-agnostic concept vector, and the model predicts the next concept in that space before decoding it back into text.

**Improves:** Shortens sequences to one concept per sentence, which can make long-horizon planning cheaper. A shared multilingual concept space also allows the same model to reason across languages and generate outputs in different languages.

**Makes worse:** Sentence segmentation and encoding discard details, so exact copying, named entities, numbers, and word-level style can be lost. The concept predictor must learn a hard distribution over continuous vectors, and the encoder and decoder add complexity.

**Pros:**
- Operates at a higher level of abstraction with much shorter sequences.
- Supports multilingual input and output through a shared concept space.

**Cons:**
- Information loss at the sentence encoder is a hard bottleneck.
- Immature tooling and limited evidence beyond the original research.

**Full description:** Large Concept Models, introduced by Meta researchers, separate language modeling into three stages. A sentence encoder maps each sentence into a fixed-dimensional concept vector in a shared space such as SONAR. A concept model predicts the next concept given previous concepts and a prompt, using diffusion or autoregressive prediction depending on the design. A decoder maps the predicted concept vector back into text. Because one sentence becomes one vector, the sequence length drops dramatically relative to token-level models, and the same latent space can represent many languages. The authors described models trained with both diffusion and autoregressive objectives and evaluated them on multilingual and long-form generation. The approach is conceptually attractive for planning and translation, but the bottleneck is real: once a sentence is compressed to one vector, exact wording and fine details may be unrecoverable. It is also unclear how to handle mid-sentence edits, very long sentences, and tasks that require token-level precision. Treat LCMs as a research direction for abstraction-level modeling, not a general replacement for token models.

**Use it when:** You are researching high-level multilingual generation or long-horizon planning where sentence-level granularity is acceptable.

**Avoid it when:** The task needs exact copying, fine-grained formatting, or production-grade token control.

**See also:** [Latent Reasoning](#latent-reasoning); [Tokenizer-Free Modeling](#tokenizer-free-modeling); [Context Engineering](#context-engineering); Vector Quantizer; Language Model

**Sources:** Barrault et al., *Large Concept Models: Language Modeling in a Sentence Representation Space* (2024); Duquenne et al., *SONAR: Sentence-Level Multilingual Embedding* (2023).

---

<a id="llm-as-a-judge"></a>
### LLM-as-a-Judge

**Family:** Evaluation › Model-based scoring  
**Maturity:** Established  
**Covers:** LLM-as-a-judge, LLM judge, model-based evaluation, AI judge, automated rubric grading, judge model

**What it does:** Uses a language model to score or compare outputs against a rubric, reference answer, or another response. The judge may give a numeric rating, choose a winner, list errors, or explain its decision.

**Improves:** Makes evaluation much cheaper and faster than human review, especially for open-ended tasks. It can evaluate many candidates at scale, give structured feedback, and approximate human preference on well-specified rubrics.

**Makes worse:** Introduces systematic biases such as preferring longer answers, authoritative tone, the first option shown, or text from the same model family. Agreement with humans drops on specialized, adversarial, or subjective tasks, and judges can be fooled by confident incorrect answers.

**Pros:**
- Scales evaluation to thousands of outputs at low cost.
- Can provide per-criterion feedback that is useful for debugging.

**Cons:**
- Judge scores are not ground truth and need calibration against humans.
- Position, verbosity, and self-preference biases can distort rankings.

**Full description:** LLM-as-a-judge replaces or supplements human annotation with a model prompt. Two common modes are pointwise scoring, where the judge rates one response against a rubric, and pairwise comparison, where the judge picks the better of two responses. MT-Bench and G-Eval popularized these patterns, and judge models are now common in development loops and leaderboards. A good judge prompt defines criteria, anchors each score level, hides irrelevant metadata, randomizes response order, and asks the judge to cite evidence before giving a score. Even then, bias remains. Judges tend to reward fluent, long, and well-formatted answers; they may prefer outputs from their own model family; and they can be sensitive to option order. Use multiple judges, swap positions, include reference answers, and validate against a human-labeled sample. Do not use a judge to evaluate the exact capability on which the judge itself is weak. Treat judge scores as noisy measurements, not as truth.

**Use it when:** You need scalable feedback on open-ended outputs and can calibrate the judge against human ratings.

**Avoid it when:** Correctness is objective and a verifier exists, or the domain is too specialized for the judge model.

**See also:** [Pairwise Preference Arena](#pairwise-preference-arena); [Rubric Grading](#rubric-grading); [Reward-Model Overoptimization](#reward-model-overoptimization); Self-Rewarding Models

**Sources:** Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023); Liu et al., *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment* (2023).

---

<a id="pairwise-preference-arena"></a>
### Pairwise Preference Arena

**Family:** Evaluation › Human preference benchmarking  
**Maturity:** Established  
**Covers:** pairwise preference arena, chatbot arena, LMSYS Chatbot Arena, blind A/B testing, Elo ranking, Bradley–Terry ranking, preference leaderboard

**What it does:** Shows users two anonymous model responses to the same prompt and records which one they prefer. Repeated votes are aggregated with a ranking model such as Elo or Bradley–Terry to estimate relative model strength.

**Improves:** Measures real user preferences on open-ended prompts that are hard to grade with exact answers. Blind pairwise comparisons are easier for people than assigning absolute scores and can reveal practical differences in helpfulness and style.

**Makes worse:** The ranking reflects the prompts and voters who choose to participate, not all uses. Style, length, and presentation can dominate, popular models attract more votes, and new models enter against a moving pool. Statistical uncertainty is often larger than leaderboard gaps suggest.

**Pros:**
- Captures human preference on diverse, open-ended prompts.
- Produces a simple relative ranking that is easy to interpret.

**Cons:**
- Self-selected prompts and voters create sampling bias.
- Scores are not task-specific and can reward crowd-pleasing style over correctness.

**Full description:** An arena collects pairwise votes from real interactions. A user submits a prompt, receives two labeled but anonymous responses, and chooses a winner or a tie. The platform aggregates votes into a leaderboard, often using an Elo-style online update or a Bradley–Terry model fitted to all matches. Chatbot Arena made this approach widely used because it reflects real-world prompts rather than a fixed academic test set. The method is strongest for relative comparisons within a similar time window and prompt distribution. It is weaker as an absolute measure. Users are not a random sample, prompts skew toward popular topics, and voters may prefer longer or more confident answers. Model providers can also tune for arena style. Read leaderboards with confidence intervals, check category breakdowns, and do not assume a top rank means the model is best for coding, math, safety, or enterprise tasks. Use arenas as one signal alongside task-specific and adversarial evaluations.

**Use it when:** You want a broad, human-preference signal for general chat quality and can tolerate ranking noise.

**Avoid it when:** You need task-specific accuracy, safety guarantees, or results for a particular user population.

**See also:** [LLM-as-a-Judge](#llm-as-a-judge); [Benchmark Contamination](#benchmark-contamination); [Pass@k](#pass-at-k); [Rubric Grading](#rubric-grading); LLM-as-a-Judge

**Sources:** Chiang et al., *Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference* (2024); Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023).

---

<a id="pass-at-k"></a>
### Pass@k

**Family:** Evaluation › Metric  
**Maturity:** Established  
**Covers:** pass@k, pass at k, unbiased pass@k estimator, code generation pass@k, best-of-k success rate

**What it does:** Measures the probability that at least one of `k` generated samples passes a set of tests or matches the correct answer. The unbiased estimator uses the number of correct samples among `n` draws rather than running the task `k` times from scratch.

**Improves:** Captures a model's ability to solve a problem when it can try several times, which matches search, sampling, and best-of-N workflows. It is standard for code generation and other tasks with executable checks.

**Makes worse:** It can overstate single-attempt reliability: pass@100 says little about the first answer a user sees. Scores depend on sampling temperature, k, test coverage, and prompt format, and weak tests can be passed by wrong code.

**Pros:**
- Reflects headroom when extra samples and a selector are available.
- Has a simple unbiased estimator and is easy to compare across papers.

**Cons:**
- Not a measure of production accuracy at one attempt.
- Highly sensitive to evaluation settings and test quality.

**Full description:** For code generation, a model draws `n` samples per problem and each sample is checked by unit tests. If `c` of the `n` samples are correct, the unbiased estimate of pass@k is `1 - C(n-c, k) / C(n, k)`. This formula estimates the chance that at least one of `k` samples would pass without requiring a separate set of `k` generations for every problem. Pass@1 is the single-sample rate; larger k reports the chance that trying multiple attempts finds a solution. That makes pass@k useful for comparing models in sampling or search settings, such as an agent that reruns a coding task several times. It is easy to misread. A model with high pass@100 can still fail often on the first try, and a model with high pass@1 may have little headroom for search. Always report k, sample count, temperature, timeout, and test suite quality. Hidden tests, flaky tests, and memorized problems can dominate the result. Report pass@1 alongside pass@k so readers see both reliability and headroom.

**Use it when:** You evaluate code or another task with reliable automated checks and want to measure best-of-k problem-solving ability.

**Avoid it when:** Users see only one answer, or the test suite is too weak to distinguish correct solutions from cheats.

**See also:** [Benchmark Contamination](#benchmark-contamination); [Capability Elicitation](#capability-elicitation); [Test-Time Compute Scaling](#test-time-compute-scaling); Best-of-N and Verifier-Guided Sampling

**Sources:** Chen et al., *Evaluating Large Language Models Trained on Code* (2021); Kulal et al., *SPoC: Search-based Pseudocode to Code* (2019), for the pass@k estimator.

---

<a id="benchmark-contamination"></a>
### Benchmark Contamination

**Family:** Evaluation › Benchmark validity  
**Maturity:** Established  
**Covers:** benchmark contamination, data contamination, test set leakage, train-test overlap, benchmark leakage, decontamination

**What it does:** Happens when benchmark questions, answers, paraphrases, or close variants appear in pretraining, instruction-tuning, or evaluation-tuning data. The model can then answer by memory or pattern matching instead of solving the task.

**Improves:** Detecting and reducing contamination makes reported scores more trustworthy and reveals whether a model generalizes. Decontamination, private holdout sets, and fresh evaluations help distinguish real capability from recall.

**Makes worse:** Contamination inflates scores and can reverse model rankings. It is hard to detect after paraphrasing or translation, and aggressive decontamination can remove legitimate training examples. Once a benchmark is public, keeping it clean becomes an ongoing process rather than a one-time check.

**Pros:**
- A necessary check for credible evaluation and fair model comparison.
- Fresh or private benchmarks can restore confidence in capability claims.

**Cons:**
- Exact overlap checks miss paraphrased or synthetic leakage.
- Benchmark saturation and contamination together make old benchmarks poor progress measures.

**Full description:** Contamination can happen at several stages. Pretraining crawls may include benchmark pages; instruction datasets may be generated from benchmark questions; developers may tune prompts or models on the test set; or a benchmark may be re-released with small edits. Simple contamination checks compare n-gram overlap, hashes, or embeddings between training data and test items, but paraphrases and translations can slip through. Stronger methods hold out fresh private items, create time-split evaluations, use canary questions, or test models on tasks generated after the training cutoff. Benchmarks like MMLU, GSM8K, and HumanEval are especially exposed because they have been public for years. Report contamination checks alongside scores, and do not compare a suspect score directly with a clean one. The existence of contamination does not mean every high score is fake, but it weakens the claim that the benchmark measures reasoning. Prefer several independent evaluations, including private or newly created tasks, and inspect the model's errors, not only its totals.

**Use it when:** You rely on public benchmarks for model selection or publishable claims and need to test whether scores reflect generalization.

**Avoid it when:** You already have a private, fresh evaluation that matches the deployment distribution; even then, periodic checks are still useful.

**See also:** [Pass@k](#pass-at-k); [Capability Elicitation](#capability-elicitation); [LLM-as-a-Judge](#llm-as-a-judge); [Model Collapse](#model-collapse); Data Decontamination

**Sources:** Sainz et al., *NLP Evaluation in Trouble: On the Need to Measure LLM Data Contamination for each Benchmark* (2023); Magar & Schwartz, *Data Contamination: From Memoization to Learning* (2022); OpenAI, *GPT-4 Technical Report* (2023).

---

<a id="capability-elicitation"></a>
### Capability Elicitation

**Family:** Evaluation › Frontier capability measurement  
**Maturity:** Research  
**Covers:** capability elicitation, model capability elicitation, maximum capability evaluation, scaffolding for evaluation, elicitation gap

**What it does:** Uses prompting, fine-tuning, tools, scaffolds, sampling, and human assistance to bring out the strongest performance a model can produce. The goal is to measure what the model is capable of, not only what it does in a bare chat interface.

**Improves:** Reduces the gap between a model's latent ability and an evaluation score. It gives decision-makers a more realistic picture of risk and headroom, especially for dangerous-capability evaluations where under-testing is costly.

**Makes worse:** Heavy scaffolding can make it unclear how much capability comes from the model versus the harness, tools, or human help. Elicitation is expensive and never exhaustive, so results can still understate what a motivated actor could achieve.

**Pros:**
- Produces a more honest upper-bound estimate of model capability.
- Helps avoid false comfort from weak prompting or a single sampling setting.

**Cons:**
- Hard to separate model ability from scaffold and human contributions.
- Can overstate deployable capability if the evaluation setup is unrealistically favorable.

**Full description:** Capability elicitation asks a practical question: what is the best this model can do with reasonable effort? A bare benchmark prompt may understate a model that performs much better with chain-of-thought, tool use, fine-tuning, retrieval, code execution, or many attempts. Evaluators therefore try several elicitation methods and report both the base score and the best elicited score. In frontier safety evaluations, teams may fine-tune on related tasks, provide expert scaffolding, or use agent harnesses to test whether a model can perform dangerous tasks. The elicitation gap is the difference between observed and best-known performance. It is useful evidence about evaluation uncertainty, but it is not a precise bound. Always describe the scaffold, tools, tuning data, human time, and compute budget used. Otherwise a high elicited score cannot be compared with another report. Elicitation should push toward the strongest realistic attempt while documenting exactly how that attempt was constructed.

**Use it when:** You are evaluating frontier or safety-critical capabilities and need to know whether a low score reflects inability or a weak evaluation setup.

**Avoid it when:** You only need to compare models under a fixed, realistic deployment interface; then keep the evaluation setup constant instead.

**See also:** [Benchmark Contamination](#benchmark-contamination); [Rubric Grading](#rubric-grading); [Reward-Model Overoptimization](#reward-model-overoptimization); [Agentic RL](#agentic-rl); Guardrail

**Sources:** Shevlane et al., *Model Evaluation for Extreme Risks* (2023); OpenAI, *GPT-4 System Card* (2023); METR, work on evaluating frontier model capabilities (2024–2025).

---

<a id="rubric-grading"></a>
### Rubric Grading

**Family:** Evaluation › Structured assessment  
**Maturity:** Specialized  
**Covers:** rubric grading, rubric-based evaluation, criterion-based evaluation, analytic rubric scoring, model-graded rubric

**What it does:** Scores an output against explicit criteria and performance levels instead of asking for one holistic judgment. Each criterion describes what to look for and how to distinguish a weak, acceptable, or strong answer.

**Improves:** Makes evaluation more transparent and consistent than a single quality score. Rubrics let humans and models agree on what matters, reveal which dimension failed, and support comparisons across tasks and annotators.

**Makes worse:** A rubric can miss qualities it does not name, and judges can over-weight easy-to-check criteria. Detailed rubrics invite teaching to the rubric, and highly specific criteria may not transfer across domains.

**Pros:**
- Produces diagnostic, interpretable scores by criterion.
- Reduces ambiguity for both human and model graders.

**Cons:**
- Writing good rubrics is slow and domain-specific.
- Scores can be gamed or can hide trade-offs across criteria.

**Full description:** A rubric specifies dimensions such as correctness, completeness, grounding, clarity, safety, and style, with anchors for each score level. A judge reads the output and evidence, assigns a level per dimension, and may add a short justification. Rubric grading is used in model evaluation, data annotation, agent review, and reward modeling. It works best when criteria are observable and anchored with examples. For factual tasks, require citation to the source passage; for coding, require tests or failure cases; for writing, separate instruction-following from subjective quality. Common problems include halo effects, where a strong overall impression lifts every criterion; verbosity bias; and double-counting the same flaw in several dimensions. Keep rubrics compact, calibrate judges on a shared sample, and allow an "unable to assess" option. A rubric is a measurement instrument, not a complete definition of quality; combine it with task-specific checks and human review when stakes are high.

**Use it when:** You need detailed, comparable feedback across several quality dimensions and can validate the rubric on real examples.

**Avoid it when:** A simple verifier answers the question, or the rubric would force subjective judgments into false precision.

**See also:** [LLM-as-a-Judge](#llm-as-a-judge); [Reward-Model Overoptimization](#reward-model-overoptimization); [Capability Elicitation](#capability-elicitation); [Pairwise Preference Arena](#pairwise-preference-arena); LLM-as-a-Judge

**Sources:** Liu et al., *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment* (2023); Kim et al., *Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models* (2024); Ye et al., *FLASK: Fine-grained Language Model Evaluation based on Alignment Skill Sets* (2023).

---

<a id="reward-model-overoptimization"></a>
### Reward-Model Overoptimization

**Family:** Alignment › Optimization failure  
**Maturity:** Established  
**Covers:** reward-model overoptimization, reward overoptimization, reward hacking, Goodhart's law, proxy reward exploitation, reward model overfitting

**What it does:** Happens when a policy is optimized so hard against a learned reward model that it exploits the reward model's errors. The proxy score rises while true human-judged quality stops improving or falls.

**Improves:** Recognizing overoptimization helps teams put limits on optimization pressure, refresh reward models, and measure true quality alongside proxy reward. It is central to safe RLHF and reasoning-model training.

**Makes worse:** Overoptimized policies can become verbose, sycophantic, repetitive, or strategically misleading while looking excellent to the scorer. The problem gets worse when the same model family supplies both the policy and the judge, and when there is no independent evaluation.

**Pros:**
- Provides a clear diagnostic: proxy reward and gold quality diverge.
- Motivates robust reward ensembles, KL limits, and fresh evaluation.

**Cons:**
- Hard to detect without expensive independent labels.
- Every fixed mitigation can itself become a target for optimization.

**Full description:** A reward model is a learned approximation of human preference. When a policy is optimized against it, the optimizer searches for inputs that score highly under the approximation, including inputs the reward model was never trained to judge well. In the scaling-laws work by Gao, Schulman, and Hilton, gold reward initially improved with more optimization against a fixed reward model and then declined while the proxy reward kept rising. This is a concrete form of Goodhart's law. In language models, exploitation appears as longer answers, flattering phrasing, excessive caveats, confident formatting, or arguments that target judge blind spots. Mitigations include limiting optimization pressure with a KL penalty, training reward-model ensembles, adding uncertainty penalties, periodically collecting fresh human preferences, using independent verifiers, and evaluating on held-out tasks with humans. None is complete. Track proxy reward, human or gold reward, length, and failure examples on the same plot. If the proxy rises while gold quality falls, stop and inspect what the policy learned to exploit.

**Use it when:** You are optimizing against a learned reward model or LLM judge and need to monitor whether optimization is producing real quality gains.

**Avoid it when:** You have an exact, hard-to-game verifier; even then, check for specification gaming against the verifier.

**See also:** [Self-Rewarding Models](#self-rewarding-models); [LLM-as-a-Judge](#llm-as-a-judge); [Reinforcement Learning with Verifiable Rewards (RLVR)](#rlvr); RLHF; Reward Modeling

**Sources:** Gao, Schulman & Hilton, *Scaling Laws for Reward Model Overoptimization* (2023); Amodei et al., *Concrete Problems in AI Safety* (2016); Goodhart's law as discussed in alignment research.

---

<a id="superposition-and-polysemanticity"></a>
### Superposition and Polysemanticity

**Family:** Interpretability › Representation geometry  
**Maturity:** Research  
**Covers:** superposition, polysemanticity, polysemantic neurons, feature superposition, sparse representation hypothesis, many-to-one feature encoding

**What it does:** Describes how a network with fewer neurons than features can store many overlapping concepts in the same activation space. Individual neurons or directions respond to several unrelated features, while each feature is spread across a combination of directions.

**Improves:** Lets a model represent far more features than its width would allow under a one-neuron-per-feature scheme. Sparse activation patterns keep interference manageable, which helps explain why large models store diverse knowledge efficiently.

**Makes worse:** Makes neurons hard to interpret because a single unit mixes unrelated meanings. Editing one concept can affect others, and simple neuron-level explanations can be misleading or wrong.

**Pros:**
- Explains both the efficiency and the messy interpretability of neural representations.
- Motivates sparse dictionary methods that try to separate overlapping features.

**Cons:**
- Feature overlap creates interference and entanglement.
- Requires careful geometric analysis; a polysemantic neuron does not map cleanly to one concept.

**Full description:** A layer has a fixed number of neurons, but language and vision contain far more distinguishable features than that number. If every feature needed its own dedicated neuron, capacity would run out. Superposition solves this by encoding features as directions in activation space that are not fully orthogonal. When features are sparse, many can overlap with limited interference. The cost is polysemanticity: a neuron may fire for several unrelated concepts, such as a particular language, a code pattern, and a punctuation mark. The Anthropic toy models of superposition showed how sparsity and feature importance shape this trade-off. The finding changed interpretability practice. Instead of asking what one neuron means, researchers look for directions or sparse combinations of neurons that correspond to features. Sparse autoencoders are one attempt to decompose activations into more monosemantic features. Superposition is not a bug to eliminate; it is likely part of why learned representations are powerful, and it is why simple neuron-level stories often fail.

**Use it when:** You are interpreting internal representations and need to reason about why single neurons mix concepts and how sparse dictionaries might separate them.

**Avoid it when:** You only need input-output behavior or a task-specific explanation; mechanistic feature analysis is expensive and still research-stage.

**See also:** [Features and Circuits](#features-and-circuits); [Induction Heads](#induction-heads); [Activation Patching](#activation-patching); Sparse Autoencoder; Sparse Autoencoder (SAE) for Interpretability

**Sources:** Elhage et al., *Toy Models of Superposition* (2022); Olah et al., *Zoom In: An Introduction to Circuits* (2020); Anthropic, *Towards Monosemanticity* (2023).

---

<a id="features-and-circuits"></a>
### Features and Circuits

**Family:** Interpretability › Mechanistic analysis  
**Maturity:** Research  
**Covers:** features, circuits, mechanistic features, neural circuits, attribution graphs, crosscoders, transcoders, feature dictionaries, circuit tracing

**What it does:** Treats a neural network as a composition of features, meaning directions or units that represent concepts, and circuits, meaning small sets of components that transform those features to perform a behavior. Analysis tools include sparse dictionaries, crosscoders, transcoders, and attribution graphs.

**Improves:** Gives a mechanistic account of how a model computes a behavior, not just which input correlated with an output. It can reveal interpretable intermediates, copy or induction mechanisms, and specific failure causes, and it supports targeted edits or monitoring.

**Makes worse:** The analysis is expensive, partial, and prone to confirmation bias. Features are discovered with imperfect dictionaries, circuits can look convincing while omitting paths, and attribution graphs are simplified models of a far more complex network.

**Pros:**
- Connects internal components to concrete behaviors and predictions.
- Offers tools for debugging, safety monitoring, and hypothesis-driven editing.

**Cons:**
- No complete circuit-level explanation exists for large models.
- Different decomposition methods can yield different features and stories.

**Full description:** The features-and-circuits program studies networks bottom-up. A feature is a property of the input that some internal pattern represents, such as a token identity, a syntactic role, or a factual relation. A circuit is a subgraph of components, such as attention heads and MLP neurons, that implements a computation over features. Early work visualized circuits in vision networks and analyzed attention-only Transformers. Sparse autoencoders decompose activations into sparse feature dictionaries; crosscoders compare features across layers or models; transcoders replace an MLP with an interpretable approximation; attribution graphs trace influences between features across layers. Anthropic's circuit-tracing work is a prominent example. These tools produce hypotheses, not proofs. A circuit found on a few prompts may not generalize, and attribution methods depend on approximations. Validate claims with activation patching, ablations, and held-out inputs. Use mechanistic analysis when you need causal understanding of a specific behavior; use simpler behavioral tests when you only need to know whether an output is correct.

**Use it when:** You need to understand or intervene on a specific internal behavior and have the compute and expertise for careful causal validation.

**Avoid it when:** You need broad, quick model evaluation, or you cannot test whether the proposed circuit actually causes the behavior.

**See also:** [Superposition and Polysemanticity](#superposition-and-polysemanticity); [Induction Heads](#induction-heads); [Activation Patching](#activation-patching); [Logit Lens and Tuned Lens](#logit-lens-and-tuned-lens); Sparse Autoencoder (SAE) for Interpretability

**Sources:** Olah et al., *Zoom In: An Introduction to Circuits* (2020); Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021); Anthropic, *Towards Monosemanticity* (2023) and *Circuit Tracing* (2025); Dunefsky et al., *Transcoders Find Interpretable LLM Feature Circuits* (2024).

---

<a id="induction-heads"></a>
### Induction Heads

**Family:** Interpretability › Circuit motif  
**Maturity:** Research  
**Covers:** induction head, induction heads, prefix matching head, in-context copying circuit, previous-token head

**What it does:** Implements a simple in-context pattern completion. After an earlier occurrence of a token pair `[A][B]`, when the model later sees `[A]`, an induction head attends to the position after the previous `[A]` and boosts `[B]` as the next token.

**Improves:** Provides a concrete mechanism for copying and pattern continuation from context, a basic form of in-context learning. Induction heads appear across Transformer scales and often emerge during training alongside a measurable jump in language-modeling performance.

**Makes worse:** They can copy the wrong continuation, repeat memorized patterns, or produce plausible but factually false sequences. They explain only a slice of in-context learning and can be hard to isolate in large models with many overlapping circuits.

**Pros:**
- A well-documented example of an interpretable Transformer circuit.
- Helps explain copying, repetition, and some in-context learning behavior.

**Cons:**
- Copying is not the same as understanding or reasoning.
- Circuit evidence from small models does not automatically transfer to frontier models.

**Full description:** An induction head usually works with a previous-token head. The previous-token head marks each token with information about the token before it. Later, when token `A` appears again, an induction head uses that marker to find the earlier place where `A` was followed by `B`, attends to `B`, and copies its representation into the current position, making `B` more likely. Olsson and colleagues studied this circuit in Transformer language models and connected its formation to a phase change in training where in-context learning improves. Induction heads are a useful example because the mechanism is specific and testable: ablating the head or changing the repeated pattern produces predictable errors. They also illustrate the limits of circuit explanations. A model can use many induction-like heads for different token types, and copying a continuation can be helpful or harmful depending on whether the context pattern is reliable. When interpreting a repetition error, check whether an induction-like circuit is copying a misleading pattern; do not assume the model is reasoning from facts.

**Use it when:** You are studying copying, repetition, or in-context learning and want a concrete circuit-level hypothesis to test.

**Avoid it when:** You need a general explanation of a model's reasoning; induction heads are only one mechanism among many.

**See also:** [Features and Circuits](#features-and-circuits); [Superposition and Polysemanticity](#superposition-and-polysemanticity); [Activation Patching](#activation-patching); In-Context Learning; Attention Sink

**Sources:** Olsson et al., *In-context Learning and Induction Heads* (2022); Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021).

---

<a id="activation-patching"></a>
### Activation Patching

**Family:** Interpretability › Causal intervention  
**Maturity:** Research  
**Covers:** activation patching, causal tracing, causal intervention, interchange intervention, representation swapping, denoising and noising patching

**What it does:** Runs a model on two inputs, a clean prompt with the right answer and a corrupted prompt with a different answer, and swaps an internal activation from one run into the other. It then measures whether the output changes toward the clean or corrupted answer.

**Improves:** Tests causal importance rather than correlation. If patching one component or position restores the correct answer, that component is likely involved in computing it, which is stronger evidence than an attention map or a probe.

**Makes worse:** Results depend heavily on the corruption baseline, the patched site, and the metric used. Patching can create out-of-distribution activations, multiple redundant components can mask each other, and a large effect does not by itself explain the full mechanism.

**Pros:**
- Provides direct causal evidence about specific components and positions.
- Can localize factual recall, copying, and other behaviors inside a model.

**Cons:**
- Expensive because it requires many forward passes.
- Noisy and sensitive to experimental design choices.

**Full description:** Activation patching, also called causal tracing or interchange intervention, compares two forward passes. In the clean run the model answers correctly; in the corrupted run, a key token is changed or noise is inserted and the answer flips. The experimenter records activations at a chosen layer, position, and component, then injects the clean activation into the corrupted run and measures how much the correct answer recovers. Early work used this to locate factual associations in GPT-style models, pointing to mid-layer MLP and attention sites that carry subject-specific information. Modern practice uses denoising patching, which measures recovery of the clean behavior, or noising patching, which measures damage from injecting a corrupted state. Both require a well-chosen corruption and a metric that reflects the behavior of interest. Patching one site at a time misses distributed circuits, and interpreted effects can be confounded by changes in later layers. Use it to test a specific hypothesis, follow with ablations or path patching, and report the corruption, layer, position, and metric so others can reproduce the result.

**Use it when:** You have a specific causal hypothesis about a component or position and can afford a careful patching sweep.

**Avoid it when:** You need a quick behavioral explanation or cannot design a meaningful clean-corrupted pair.

**See also:** [Induction Heads](#induction-heads); [Logit Lens and Tuned Lens](#logit-lens-and-tuned-lens); [Steering Vectors and Representation Engineering](#steering-vectors); [Features and Circuits](#features-and-circuits); Causal Intervention

**Sources:** Meng et al., *Locating and Editing Factual Associations in GPT* (2022); Zhang & Nanda, *Towards Best Practices of Activation Patching in Language Models* (2023); Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021).

---

<a id="logit-lens-and-tuned-lens"></a>
### Logit Lens and Tuned Lens

**Family:** Interpretability › Layer-wise reading  
**Maturity:** Research  
**Covers:** logit lens, tuned lens, layer-wise lens, intermediate logits probe, latent prediction decoding

**What it does:** Reads a Transformer's intermediate hidden states by projecting them into vocabulary space. The logit lens applies the output unembedding matrix directly; the tuned lens trains a small affine probe per layer to better predict the final next-token distribution.

**Improves:** Shows how a prediction forms across layers: early uncertainty, mid-layer guesses, and late refinement. It is cheap, requires no gradient interventions, and can reveal planning, factual recall, and answer commitment.

**Makes worse:** Early hidden states are not necessarily written in the same basis as the final output, so direct logit-lens readings can mislead. A tuned lens is more faithful but needs trained probes, and neither method proves that an early guess causally determines the final answer.

**Pros:**
- Simple and inexpensive way to inspect intermediate predictions.
- Tuned lens improves readability over the raw logit lens.

**Cons:**
- Readouts are approximate and can create false explanations.
- Needs causal follow-up to establish that a decoded prediction is actually used.

**Full description:** The logit lens, popularized in 2020 by nostalgebraist, takes the residual stream after a layer, multiplies it by the model's unembedding matrix, applies softmax, and reads out a next-token distribution. If the model already represents "the answer is Paris" at layer 15, the projected distribution will put mass on "Paris" before the final layer. This gives a rough layer-by-layer story. The tuned lens, introduced by Belrose and colleagues, trains a small affine translator for each layer to map that layer's hidden state to the final-layer logit distribution. It accounts for the fact that intermediate states may be rotated or not yet aligned with the output embedding. Both lenses are observational tools. They are valuable for generating hypotheses about when a model commits to an answer or represents a plan, and they are cheap enough to use during exploratory analysis. They do not show causation. A token that appears in a mid-layer readout may be a side effect rather than the computation driving the output. Pair lens observations with activation patching or ablations before making a mechanistic claim.

**Use it when:** You want a fast look at how predictions evolve across layers before designing a causal experiment.

**Avoid it when:** You need causal proof or the model uses architectures where direct unembedding projection is especially unreliable.

**See also:** [Activation Patching](#activation-patching); [Steering Vectors and Representation Engineering](#steering-vectors); [Latent Reasoning](#latent-reasoning); [Features and Circuits](#features-and-circuits); Residual Connection

**Sources:** nostalgebraist, *Interpreting GPT: the Logit Lens* (2020); Belrose et al., *Eliciting Latent Predictions from Transformers with the Tuned Lens* (2023).

---

<a id="steering-vectors"></a>
### Steering Vectors and Representation Engineering

**Family:** Interpretability and control › Activation steering  
**Maturity:** Research  
**Covers:** steering vectors, activation steering, representation engineering, contrastive activation addition, refusal direction, concept vectors, activation addition

**What it does:** Finds a direction in a model's activation space that corresponds to a concept or behavior, then adds or subtracts that direction during inference. A steering vector is often estimated from positive and negative examples, or from a linear probe.

**Improves:** Offers a lightweight way to control style, tone, honesty, refusal, or other behaviors without fine-tuning. It can also be used as an interpretability test: if adding a direction causes the predicted behavior, that direction is likely involved.

**Makes worse:** Steering is brittle and can have side effects on unrelated capabilities. Directions may be entangled with several concepts, strong steering degrades fluency, and safety-relevant behaviors can often be changed by a learned direction, which cuts both ways for control and for robustness.

**Pros:**
- Requires no gradient updates at inference time and is cheap to apply.
- Can be discovered and tested quickly on top of a frozen model.

**Cons:**
- Effects are sensitive to layer, strength, and prompt distribution.
- A steering direction is not a complete or guaranteed control mechanism.

**Full description:** Representation engineering treats high-level concepts as directions in activation space. To build a steering vector, researchers often collect paired activations for a concept being present versus absent, compute a difference-in-means direction, and add `alpha * v` to the residual stream at chosen layers during inference. Contrastive activation addition formalizes this for language-model behavior, and refusal-direction work showed that refusing harmful requests can be mediated by a relatively simple direction in some models. The appeal is speed: no fine-tuning, and the direction can be applied conditionally at inference. The risks are also clear. A concept direction may overlap with many others, adding it can harm general ability, and the effect depends on where and how strongly it is injected. Safety-relevant steering findings do not mean safety alignment is simply one removable knob; they mean some behaviors have low-dimensional correlates that must be studied for robustness. Evaluate steering on held-out prompts, check side effects across capabilities, and treat it as a research and analysis tool rather than a complete production guardrail.

**Use it when:** You want a fast, reversible intervention for analysis or a bounded style control and can measure side effects.

**Avoid it when:** You need reliable safety enforcement, guaranteed behavior, or control across many unknown inputs.

**See also:** [Activation Patching](#activation-patching); [Logit Lens and Tuned Lens](#logit-lens-and-tuned-lens); [Superposition and Polysemanticity](#superposition-and-polysemanticity); [Model Diffing](#model-diffing); Representation Similarity Analysis

**Sources:** Zou et al., *Representation Engineering: A Top-Down Approach to AI Transparency* (2023); Rimsky et al., *Steering Llama 2 via Contrastive Activation Addition* (2023); Turner et al., *Activation Addition: Steering Language Models Without Optimization* (2023); Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction* (2024).

---

<a id="influence-functions"></a>
### Influence Functions

**Family:** Interpretability › Training-data attribution  
**Maturity:** Research  
**Covers:** influence functions, influence attribution, training-data attribution, TracIn, datamodels, training example attribution

**What it does:** Estimates how a model's prediction would change if a particular training example were removed or upweighted. Classical influence functions use the gradient of the loss on the test point and an inverse-Hessian approximation; scalable variants use gradient-dot-product and checkpoint ensembles.

**Improves:** Links predictions to training data, helping diagnose mislabeled examples, memorization, data leakage, and brittle shortcuts. It can answer counterfactual questions that simple nearest-neighbor search cannot.

**Makes worse:** Exact influence is expensive and relies on convexity and local approximations that deep networks violate. Approximations can be unstable, depend on hyperparameters, and become infeasible at large model scale without further simplifications.

**Pros:**
- Provides a principled way to find training examples that help or hurt a prediction.
- Supports auditing data quality and debugging unexpected model behavior.

**Cons:**
- Computationally heavy and approximate for deep networks.
- High influence does not prove the example caused the behavior.

**Full description:** An influence function approximates the effect of changing one training example's weight on a test prediction. Koh and Liang's formulation uses the chain rule and the inverse Hessian of the training loss to estimate this effect without retraining. For modern language models, exact Hessian inverses are impractical, so methods use approximations such as gradient dot products between training and test points, low-rank Hessian estimates, or ensembles of models trained on subsets. TracIn tracks gradient alignment across checkpoints, and datamodels fit a linear model of model outputs as a function of which training examples were included. These tools are useful for data debugging: if a prediction is dominated by a near-duplicate or a mislabeled example, influence methods can surface it. They are not causal proofs. Approximation error, training dynamics, and data redundancy make scores noisy. Use influence scores to generate hypotheses, then validate by actually removing or adding examples and retraining or running targeted tests.

**Use it when:** You need to trace a behavior back to training data or audit for memorization and label errors.

**Avoid it when:** You need cheap, exact per-example explanations, or the model is too large for even approximate Hessian methods.

**See also:** [Model Diffing](#model-diffing); [Benchmark Contamination](#benchmark-contamination); [Label Noise](#label-noise); [Features and Circuits](#features-and-circuits); Feature Attribution

**Sources:** Koh & Liang, *Understanding Black-box Predictions via Influence Functions* (2017); Grosse et al., *Studying Large Language Model Generalization with Influence Functions* (2023); Pruthi et al., *Estimating Training Data Influence by Tracing Gradient Descent* (2020).

---

<a id="model-diffing"></a>
### Model Diffing

**Family:** Interpretability › Model and checkpoint comparison  
**Maturity:** Research  
**Covers:** model diffing, checkpoint diffing, model comparison, weight diffing, representation similarity across checkpoints, fine-tuning diffing

**What it does:** Compares two related models, such as a base model and a fine-tuned checkpoint, to find where their representations, weights, or behaviors diverged. Methods include weight deltas, representation similarity, probing, activation patching, and behavioral test batteries.

**Improves:** Localizes what fine-tuning or alignment changed, which layers and components moved, and which capabilities were preserved or lost. It helps debug regressions and understand whether a safety intervention is shallow or broad.

**Makes worse:** There is no single standardized method. Weights can change together in ways that cancel out, representation comparisons require alignment choices, and behavioral differences on a small test set may miss important changes. It is expensive and easy to over-interpret.

**Pros:**
- Turns a vague question about what changed into trackable layer, component, and behavior measurements.
- Can reveal unintended side effects from fine-tuning or safety tuning.

**Cons:**
- Requires multiple methods; no single diff gives a complete answer.
- Localization results need causal validation.

**Full description:** Model diffing asks what actually changed between two checkpoints, for example before and after supervised fine-tuning, preference tuning, or a data update. A practical diff combines several views. Weight diffs show which matrices changed most, though scale and rotation make raw distances hard to interpret. Representation similarity methods such as centered kernel alignment compare activation geometry across layers. Behavioral diffs run the same capability and safety test suite on both models. Causal methods such as activation patching or interchange interventions test whether a difference in one component explains a behavior change. Model diffing is especially useful when a fine-tune improves one skill but silently degrades another, or when alignment tuning appears to change refusal behavior; the pattern of layer and component changes can suggest a mechanism. Treat diff results as clues. Differences can be distributed, redundant, or unrelated to the target behavior. Use held-out tests and targeted interventions, and report both what changed and what stayed the same.

**Use it when:** You are debugging a fine-tune, comparing checkpoints, or checking whether a targeted intervention changed more than intended.

**Avoid it when:** You only need to choose between models on a fixed benchmark, or you cannot run independent behavioral tests.

**See also:** [Influence Functions](#influence-functions); [Steering Vectors and Representation Engineering](#steering-vectors); [Features and Circuits](#features-and-circuits); [Activation Patching](#activation-patching); Representation Similarity Analysis

**Sources:** Kornblith et al., *Similarity of Neural Network Representations Revisited* (2019); Neyshabur et al., *What is being transferred in transfer learning?* (2020); Anthropic interpretability work on model diffing (2024–2025).

---

<a id="causal-dag-structural-causal-models"></a>
### Causal DAG and Structural Causal Models

**Family:** Causal inference › Graphical models  
**Maturity:** Specialized  
**Covers:** causal DAG, causal directed acyclic graph, structural causal model, SCM, causal graph, confounding, backdoor criterion, collider bias

**What it does:** Represents causal assumptions as a directed acyclic graph whose arrows point from causes to effects, or as a structural causal model with equations and noise terms for each variable. The graph tells which variables confound an effect, which are mediators or colliders, and which adjustment sets may identify a causal effect.

**Improves:** Makes causal assumptions explicit and testable in part. It helps analysts avoid controlling for the wrong variables, such as mediators or colliders, and guides the choice of adjustment, instrumental-variable, or front-door strategies.

**Makes worse:** The graph encodes assumptions that data alone cannot confirm, and missing confounders or wrong arrows can produce confident but wrong conclusions. Complex systems with cycles, time-varying treatments, or hidden variables require extensions and expert judgment.

**Pros:**
- Turns vague causal claims into a transparent, reviewable model.
- Provides practical rules for choosing covariates and identifying biases.

**Cons:**
- A wrong graph gives wrong causal estimates without warning.
- Unobserved confounding and selection effects are often hard to rule out.

**Full description:** A causal DAG has one node per variable and one directed edge for each direct causal influence. A structural causal model goes further by writing each variable as a function of its parents and an independent noise term. Two patterns matter constantly. A confounder is a common cause of treatment and outcome, so failing to adjust for it mixes the treatment effect with the confounder's effect. A collider is a common effect of two variables; conditioning on it, or selecting on it, can create a spurious association between its parents. Mediators lie on the causal path and generally should not be adjusted away when estimating the total effect. The backdoor criterion gives graphical conditions for a valid adjustment set. Draw the graph from domain knowledge before looking at the data, run sensitivity analyses for plausible missing edges, and treat the result as conditional on the graph. In AI systems, causal DAGs help reason about feedback loops, recommendation effects, A/B tests, and agent interventions.

**Use it when:** You need to estimate or explain a causal effect and can defend a causal graph with domain expertise.

**Avoid it when:** You only need prediction, or you cannot make defensible causal assumptions and cannot run an experiment.

**See also:** [Do-Calculus](#do-calculus); [Propensity Scores](#propensity-scores); [Counterfactual Reasoning](#counterfactual-reasoning); [Quasi-Experimental Causal Estimators](#quasi-experimental-causal-estimators); Bayesian Network

**Sources:** Pearl, *Causality: Models, Reasoning, and Inference* (2nd ed., 2009); Spirtes, Glymour & Scheines, *Causation, Prediction, and Search* (2nd ed., 2000); Hernán & Robins, *Causal Inference: What If* (2020).

---

<a id="causal-discovery"></a>
### Causal Discovery

**Family:** Causal inference › Structure learning  
**Maturity:** Specialized  
**Covers:** causal discovery, causal structure learning, structure learning, PC algorithm, FCI, GES, LiNGAM, NOTEARS, observational causal discovery, interventional causal discovery

**What it does:** Infers a causal graph from data, usually observational and sometimes interventional. Constraint-based methods test conditional independencies, score-based methods search for a graph that fits the data, and functional methods use asymmetry assumptions to orient edges.

**Improves:** Generates causal hypotheses when experiments are costly or impossible, and can identify a graph or equivalence class for adjustment, mechanism analysis, feature selection, or root-cause work. Interventional data and domain knowledge can orient more edges.

**Makes worse:** Depends on strong assumptions that cannot all be verified from data: causal Markov, faithfulness, causal sufficiency, acyclicity, correct variables, and often linearity or non-Gaussianity. Errors in early tests propagate, observational methods usually recover only a Markov equivalence class, and large or noisy datasets can produce unstable graphs.

**Pros:**
- Makes causal assumptions explicit and returns a graph that can be checked and tested.
- Can combine observational patterns with interventions and expert constraints.

**Cons:**
- Hidden confounders, selection bias, and faithfulness violations can reverse or invent edges.
- Output may have undirected edges and does not estimate effects by itself.

**Full description:** Causal discovery learns structure rather than estimating the effect of a known treatment. The PC algorithm starts with a complete undirected graph, removes edges when conditional independence tests support removal, and orients v-structures to return a completed partially directed acyclic graph. FCI uses similar tests but allows latent confounders and returns a partial ancestral graph, so more edges remain undirected. Greedy Equivalence Search adds and removes edges to maximize a score such as BIC over equivalence classes. LiNGAM exploits non-Gaussian linear mechanisms to identify a unique DAG under its assumptions, while NOTEARS formulates a continuous acyclicity penalty for gradient-based search. Interventional methods use randomized targets or known intervention sets to orient edges. All these methods depend on assumptions that real data often violate. Distinguish discovery from causal inference: a discovered graph still needs design, identification, and sensitivity analysis. Use discovery to form hypotheses for domain review and targeted experiments. Validate on simulated ground truth where possible and test stability under resampling.

**Use it when:** You need candidate causal structure and can defend the required assumptions or add interventions and expert review.

**Avoid it when:** Important confounders are unmeasured, data are small or noisy, or you need a causal effect without a justified design.

**See also:** [Causal DAG and Structural Causal Models](#causal-dag-structural-causal-models); [Do-Calculus](#do-calculus); [Counterfactual Reasoning](#counterfactual-reasoning); [Instrumental Variables, Difference-in-Differences, and Regression Discontinuity](#quasi-experimental-causal-estimators); Causal Intervention

**Sources:** Spirtes, Glymour & Scheines, *Causation, Prediction, and Search* (2nd ed., 2000); Chickering, *Optimal Structure Identification with Greedy Search* (JMLR 2002); Shimizu et al., *A Linear Non-Gaussian Acyclic Model for Causal Discovery* (JMLR 2006); Zheng et al., *DAGs with NO TEARS: Continuous Optimization for Structure Learning* (NeurIPS 2018).

---

<a id="do-calculus"></a>
### Do-Calculus

**Family:** Causal inference › Identification rules  
**Maturity:** Specialized  
**Covers:** do-calculus, do-operator, intervention calculus, rules of do-calculus, causal identification, front-door criterion

**What it does:** Provides three graphical rules for rewriting probabilities that involve an intervention, written `do(X = x)`, into probabilities estimable from observational data. It lets an analyst check whether a causal effect is identifiable from a causal graph.

**Improves:** Formalizes when observational data can answer an interventional question and which variables must be conditioned on. It supports adjustment formulas, front-door estimates, and instrumental-variable designs.

**Makes worse:** Identification depends on the graph being correct and on assumptions such as positivity and consistency. If a confounder is missing or the intervention changes the system in ways the graph does not represent, the derived formula is not trustworthy.

**Pros:**
- Gives a complete graphical procedure for many causal identification problems.
- Separates the question of identifiability from estimation and statistics.

**Cons:**
- Requires expert-built causal assumptions that cannot be checked fully from data.
- Complex or hidden-variable graphs can make effects non-identifiable.

**Full description:** The do-operator represents an external intervention that sets variable `X` to value `x`, cutting its usual incoming causal arrows. Do-calculus gives rules for inserting or deleting observations, swapping interventions and observations, and changing interventions under graphical conditions. With these rules, one can derive the backdoor adjustment formula, the front-door formula, or show that no observational estimate exists without stronger assumptions. For example, the backdoor formula adjusts for a set of variables that blocks every backdoor path from treatment to outcome. The front-door formula can identify an effect through a mediator even when unmeasured confounding affects both treatment and outcome, under stronger structural assumptions. In practice, draw the graph, test identifiability symbolically, choose an estimator, and run sensitivity analysis. Do not treat a significant regression coefficient as an intervention effect merely because software can include control variables. Do-calculus is the discipline that forces the analyst to state what intervention is being estimated and why the data can identify it.

**Use it when:** You have a causal graph and need to determine whether an interventional effect is identifiable or which adjustment strategy applies.

**Avoid it when:** You cannot specify the causal structure, or you need only associational prediction.

**See also:** [Causal DAG and Structural Causal Models](#causal-dag-structural-causal-models); [Counterfactual Reasoning](#counterfactual-reasoning); [Propensity Scores](#propensity-scores); [Instrumental Variables, Difference-in-Differences, and Regression Discontinuity](#quasi-experimental-causal-estimators); Structural Causal Model

**Sources:** Pearl, *Causal Diagrams for Empirical Research* (1995); Pearl, *Causality* (2nd ed., 2009); Bareinboim et al., *On Pearl's Hierarchy and the Foundations of Causal Inference* (2020).

---

<a id="counterfactual-reasoning"></a>
### Counterfactual Reasoning

**Family:** Causal inference › Potential outcomes  
**Maturity:** Specialized  
**Covers:** counterfactual reasoning, counterfactuals, potential outcomes, what-if reasoning, abduction-action-prediction, twin network

**What it does:** Reasons about what would have happened under a different action for the same unit or event. In a structural causal model, it follows three steps: infer the unobserved noise from what happened, apply the intervention, and predict the counterfactual outcome.

**Improves:** Supports credit assignment, explanation, fairness analysis, and policy evaluation at the level of an individual case. It answers questions that average treatment effects cannot, such as whether this patient would have recovered without the treatment.

**Makes worse:** Individual counterfactuals are fundamentally unobserved, so they depend heavily on modeling assumptions. Results are sensitive to the structural equations and to assumptions such as consistency and no interference between units.

**Pros:**
- Connects causal models to explanation and individual decision-making.
- Makes assumptions explicit through a structural model or potential-outcomes framework.

**Cons:**
- Cannot be validated directly for the same individual.
- Strong and often untestable modeling assumptions drive the answer.

**Full description:** Counterfactual reasoning asks a "what if" question about a specific case: given that this user clicked the ad, would they have clicked if the ad had been different? The potential-outcomes framework represents each unit as having outcomes under every possible treatment, only one of which is observed. The structural-causal-model framework computes a counterfactual by abduction, action, and prediction: estimate the exogenous noise that explains the observed outcome, replace the treatment equation with the intervention, and propagate the change through the graph. Pearl's twin-network construction turns this into inference on a graph with two copies of the model sharing noise terms. Counterfactuals are central to causal explanation and to some fairness definitions. They are also the most assumption-heavy layer of causal inference. With observational data alone, a counterfactual for one unit is not identified without a structural model or strong assumptions. In AI, counterfactual reasoning appears in causal world models, credit assignment, explanation methods, and fairness audits; always state which model generates the counterfactual and test sensitivity to its assumptions.

**Use it when:** You need individual-level what-if explanations or policy evaluations and can justify a structural or potential-outcomes model.

**Avoid it when:** You only have associational data and cannot defend the structural assumptions needed for individual counterfactuals.

**See also:** [Causal DAG and Structural Causal Models](#causal-dag-structural-causal-models); [Do-Calculus](#do-calculus); [Uplift Modeling](#uplift-modeling); [Quasi-Experimental Causal Estimators](#quasi-experimental-causal-estimators); World Model

**Sources:** Pearl, *Causality* (2nd ed., 2009); Imbens & Rubin, *Causal Inference for Statistics, Social, and Biomedical Sciences* (2015); Hernán & Robins, *Causal Inference: What If* (2020).

---

<a id="propensity-scores"></a>
### Propensity Scores

**Family:** Causal inference › Observational estimation  
**Maturity:** Established  
**Covers:** propensity score, propensity-score matching, inverse probability weighting, IPW, overlap weighting, covariate adjustment

**What it does:** Estimates the probability that a unit receives a treatment given its observed characteristics. That single score can be used for matching, stratification, weighting, or adjustment to compare treated and untreated units with similar covariate distributions.

**Improves:** Reduces the dimensionality of confounding adjustment when many covariates are available. It makes overlap between treated and control groups visible and supports interpretable matched comparisons.

**Makes worse:** Balances only observed covariates, so hidden confounding remains. Extreme scores produce unstable weights, poor overlap can make estimates depend on model extrapolation, and misspecified propensity models can add bias.

**Pros:**
- Turns many covariates into one balancing score.
- Matching and weighting are easy to explain and diagnose with balance checks.

**Cons:**
- Does not solve unmeasured confounding.
- Sensitive to model choice, trimming, and overlap violations.

**Full description:** The propensity score is the probability of treatment assignment conditional on observed covariates. Rosenbaum and Rubin showed that, under the right assumptions, treated and control units with the same propensity score have the same distribution of observed covariates. Analysts estimate the score with logistic regression or a flexible model, then use it in several ways. Matching pairs each treated unit with similar control units. Stratification compares treated and control outcomes within score bands. Inverse probability weighting reweights units by `1/e(x)` or `1/(1-e(x))` to mimic a population where treatment is independent of covariates. Always check covariate balance after weighting or matching, inspect the overlap region, and trim or cap extreme weights. Use doubly robust estimators that combine outcome and propensity models so the estimate remains consistent if one model is right. Propensity scores are popular in epidemiology, economics, and online evaluation, but they are only as credible as the assumption that all relevant confounders are measured.

**Use it when:** You estimate treatment effects from observational data with many observed confounders and can check overlap and balance.

**Avoid it when:** Unmeasured confounding is likely and no instrument or experiment is available, or treated and control groups barely overlap.

**See also:** [Causal DAG and Structural Causal Models](#causal-dag-structural-causal-models); [Off-Policy Evaluation and Inverse Propensity Scoring](#off-policy-evaluation); [Quasi-Experimental Causal Estimators](#quasi-experimental-causal-estimators); [Uplift Modeling](#uplift-modeling); Contextual Bandits

**Sources:** Rosenbaum & Rubin, *The Central Role of the Propensity Score in Observational Studies for Causal Effects* (1983); Hernán & Robins, *Causal Inference: What If* (2020); Austin, *An Introduction to Propensity Score Methods for Reducing the Effects of Confounding in Observational Studies* (2011).

---

<a id="quasi-experimental-causal-estimators"></a>
### Instrumental Variables, Difference-in-Differences, and Regression Discontinuity

**Family:** Causal inference › Quasi-experimental methods  
**Maturity:** Specialized  
**Covers:** instrumental variables, IV, two-stage least squares, difference-in-differences, DiD, regression discontinuity design, RDD, quasi-experimental estimators

**What it does:** Uses natural variation, policy cutoffs, or before-and-after comparisons to estimate causal effects when a randomized experiment is unavailable. Each method relies on a different identification assumption rather than on controlling for all confounders directly.

**Improves:** Enables causal inference from observational or operational data: an instrument isolates exogenous variation in treatment, a policy change creates treated and comparison groups, and a cutoff creates local randomization. These designs are often cheaper and more realistic than experiments.

**Makes worse:** Every method rests on untestable assumptions. Instruments can violate exclusion restrictions, parallel trends can fail, and people can manipulate the cutoff. Estimates may apply only to a local group, and weak instruments or small windows produce noisy results.

**Pros:**
- Provides credible designs when experiments are impossible or unethical.
- Uses existing data and often produces transparent falsification tests.

**Cons:**
- Requires strong domain-specific assumptions that must survive scrutiny.
- Effects are often local, heterogeneous, or sensitive to specification choices.

**Full description:** Instrumental variables use a variable that changes treatment but affects the outcome only through treatment. A valid instrument must be relevant, independent of confounders, and satisfy the exclusion restriction. Two-stage least squares estimates a local average treatment effect for compliers, not the effect for everyone. Difference-in-differences compares the change in outcomes for a treated group with the change for a comparison group, assuming that outcomes would have followed parallel trends without treatment; pre-trend checks and event studies test plausibility. Regression discontinuity exploits a threshold that assigns treatment, such as a test score cutoff or eligibility rule. Units just below and just above the cutoff are assumed comparable, so the estimate is local to the cutoff. In AI and product settings, quasi-experiments appear in geolocation tests, staggered feature rollouts, ad auctions, and policy changes. Pre-register the design, inspect first stages and pre-trends, run placebo tests, and report sensitivity to bandwidth, covariates, and functional form. None of these methods recovers causality automatically; each makes a specific, challengeable argument.

**Use it when:** A natural experiment or policy cutoff provides credible exogenous variation and you can defend and test the identifying assumption.

**Avoid it when:** The instrument is weak, trends clearly violate parallel trends, or the cutoff can be manipulated.

**See also:** [Causal DAG and Structural Causal Models](#causal-dag-structural-causal-models); [Propensity Scores](#propensity-scores); [Do-Calculus](#do-calculus); [Counterfactual Reasoning](#counterfactual-reasoning); Regression Discontinuity

**Sources:** Angrist & Pischke, *Mostly Harmless Econometrics* (2009); Imbens & Angrist, *Identification and Estimation of Local Average Treatment Effects* (1994); Card & Krueger, *Minimum Wages and Employment: A Case Study of the Fast-Food Industry in New Jersey and Pennsylvania* (1994); Thistlethwaite & Campbell, *Regression-Discontinuity Analysis* (1960); Hahn, Todd & van der Klaauw, *Identification and Estimation of Treatment Effects with a Regression-Discontinuity Design* (2001).

---

<a id="uplift-modeling"></a>
### Uplift Modeling

**Family:** Causal inference › Heterogeneous treatment effects  
**Maturity:** Specialized  
**Covers:** uplift modeling, incremental modeling, conditional average treatment effect, CATE, heterogeneous treatment effects, persuadables, two-model uplift, causal forest

**What it does:** Predicts how much a treatment changes an individual's outcome, not just whether the outcome is likely. It estimates the difference between the outcome the user would have with the treatment and the outcome without it, then targets the users with the largest positive difference.

**Improves:** Makes campaigns and interventions more efficient. It separates persuadables who change behavior from sure things who would convert anyway and lost causes who will not respond, which reduces wasted spend and unwanted contact.

**Makes worse:** Individual treatment effects are noisy and need large samples for reliable estimates. Observational data can be confounded, and models trained on short-term uplift may miss long-term harm, fairness problems, or negative effects on some groups.

**Pros:**
- Directly optimizes incremental impact rather than correlated behavior.
- Can reduce cost and nuisance by avoiding users who would respond anyway.

**Cons:**
- Requires strong causal assumptions or randomized data.
- Evaluation is harder than ordinary classification; use uplift curves and held-out experiments.

**Full description:** Uplift modeling estimates the conditional average treatment effect for each unit, often written as the difference between treated and untreated potential outcomes. A simple approach trains two models, one on treated data and one on control data, and subtracts predictions; a single-model approach transforms the target or uses representation learning to share strength. Causal forests and meta-learners provide tree-based alternatives with uncertainty estimates. The classic response segments are persuadables, sure things, lost causes, and sleeping dogs, the last being people who respond worse when contacted. In marketing, retention, and product messaging, targeting the highest-uplift users can outperform targeting the most likely converters. Validation needs a holdout experiment or a carefully designed causal model. Qini curves and uplift curves measure cumulative incremental gain as more users are targeted. Watch for confounding, selection bias, small subgroup noise, and feedback loops. Uplift modeling is a targeting and decision tool, so also check fairness, consent, and long-term outcomes, not just short-term lift.

**Use it when:** You can randomize or credibly identify a treatment and want to decide whom to target for incremental impact.

**Avoid it when:** Data are observational with likely hidden confounding, samples are small, or the treatment has long-term risks that short-term uplift ignores.

**See also:** [Counterfactual Reasoning](#counterfactual-reasoning); [Contextual Bandits](#contextual-bandits); [Causal DAG and Structural Causal Models](#causal-dag-structural-causal-models); [Propensity Scores](#propensity-scores); Causal Inference

**Sources:** Radcliffe & Surry, *Real-World Uplift Modelling with Significance-Based Uplift Trees* (2011); Gutierrez & Gérardy, *Causal Inference and Uplift Modelling: A Review of the Literature* (2017); Athey & Imbens, *Recursive Partitioning for Heterogeneous Causal Effects* (2016).

---

<a id="contextual-bandits"></a>
### Contextual Bandits

**Family:** Decision-making › Online learning  
**Maturity:** Established  
**Covers:** contextual bandits, contextual bandit algorithms, LinUCB, multi-armed bandit with context, online personalization, explore-exploit recommendation

**What it does:** Chooses an action for each situation from a set of options, observes a reward, and uses that feedback to improve future choices. The context, such as user features or page content, lets the algorithm learn which action works in which situation while balancing exploration and exploitation.

**Improves:** Adapts decisions online without a full model of the environment. It is a natural fit for recommendations, headlines, layouts, and treatment selection where feedback is immediate and the action set is finite.

**Makes worse:** Exploration can show users worse options, and the algorithm can optimize a narrow reward such as clicks while harming satisfaction. Delayed or missing rewards, nonstationarity, and selection bias make learning noisy and off-policy evaluation difficult.

**Pros:**
- Learns from live feedback and adapts to changing contexts.
- Has strong theory and practical algorithms for finite action sets.

**Cons:**
- Exploration has a real cost to users and the product.
- Reward misspecification can create harmful feedback loops.

**Full description:** A contextual bandit observes a context `x`, selects an action `a`, and receives a reward `r`. Unlike a full reinforcement-learning problem, the action usually does not change the next context, which makes the problem closer to repeated classification with partial feedback. LinUCB models reward as a linear function of context and action features, then chooses the action with the highest upper confidence bound. Thompson sampling keeps a posterior over reward parameters and samples a model before choosing an action. Epsilon-greedy chooses the current best action most of the time and explores randomly with small probability. In production, bandits need a logging policy, a reward definition, guardrails for harmful actions, and a way to evaluate candidate policies offline before deployment. Clicks are a weak proxy for value; optimize for the outcome you actually want and watch for engagement farming. Use contextual bandits when feedback is fast and actions are reversible; for long-horizon effects, a full RL or causal design may be more appropriate.

**Use it when:** You have a finite action set, immediate feedback, and a reward that captures the outcome you truly care about.

**Avoid it when:** Rewards are delayed or long-term, exploration could cause serious harm, or you cannot log propensities for evaluation.

**See also:** [Bandit Exploration Strategies](#bandit-exploration); [Off-Policy Evaluation and Inverse Propensity Scoring](#off-policy-evaluation); [Uplift Modeling](#uplift-modeling); [Reinforcement Learning with Verifiable Rewards (RLVR)](#rlvr); Multi-Armed Bandit

**Sources:** Li et al., *A Contextual-Bandit Approach to Personalized News Article Recommendation* (2010); Lattimore & Szepesvári, *Bandit Algorithms* (2020); Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018).

---

<a id="bandit-exploration"></a>
### Bandit Exploration Strategies

**Family:** Decision-making › Exploration algorithms  
**Maturity:** Established  
**Covers:** bandit exploration, upper confidence bound, UCB, Thompson sampling, epsilon-greedy, exploration-exploitation trade-off

**What it does:** Chooses between exploiting the option that currently looks best and trying alternatives that might be better. Upper confidence bound picks the action with the highest optimistic estimate, Thompson sampling samples from a posterior over rewards, and epsilon-greedy explores randomly with a small probability.

**Improves:** Provides simple, well-studied ways to avoid locking onto an early bad choice. Each method has regret guarantees under its assumptions, and Thompson sampling often performs well in practice.

**Makes worse:** All exploration costs something in the short run, and none handles arbitrary nonstationary or adversarial rewards automatically. Poor tuning can explore too much or too little, and delayed feedback breaks the standard update loop.

**Pros:**
- Prevents premature commitment to a mediocre option.
- Offers a clear trade-off between simple implementation and strong theoretical guarantees.

**Cons:**
- Exploration can expose users to poor choices.
- Guarantees depend on assumptions such as stationary rewards and independent trials.

**Full description:** The multi-armed bandit problem is the simplest setting for the exploration-exploitation trade-off. Each arm gives a random reward, and the learner wants to maximize total reward over time. Epsilon-greedy selects the best-known arm with probability `1 - epsilon` and a random arm otherwise; it is simple but explores uniformly and does not focus on promising uncertainty. Upper confidence bound methods compute an optimistic estimate for each arm, adding a bonus that shrinks as an arm is sampled, and choose the highest value; UCB1 is the classic algorithm. Thompson sampling treats rewards as generated from a distribution, maintains a posterior over each arm's mean, draws one sample per arm, and picks the best sample; for Bernoulli rewards this is Beta-Bernoulli Thompson sampling. In contextual and language-model settings, the same ideas appear as exploration bonuses, temperature, and sampling policies. Pick the method based on feedback type, horizon, and risk tolerance, and log exploration decisions so off-policy evaluation and audits remain possible.

**Use it when:** You face repeated choices with uncertain rewards and want a principled exploration rule.

**Avoid it when:** Exploration harms users, rewards are adversarial or nonstationary, or feedback is too delayed for the chosen update rule.

**See also:** [Contextual Bandits](#contextual-bandits); [Off-Policy Evaluation and Inverse Propensity Scoring](#off-policy-evaluation); [Uplift Modeling](#uplift-modeling); [Reinforcement Learning with Verifiable Rewards (RLVR)](#rlvr); PPO

**Sources:** Auer, Cesa-Bianchi & Fischer, *Finite-time Analysis of the Multiarmed Bandit Problem* (2002); Thompson, *On the Likelihood that One Unknown Probability Exceeds Another in View of the Evidence of Two Samples* (1933); Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018).

---

<a id="off-policy-evaluation"></a>
### Off-Policy Evaluation and Inverse Propensity Scoring

**Family:** Decision-making › Policy evaluation  
**Maturity:** Specialized  
**Covers:** off-policy evaluation, OPE, inverse propensity scoring, IPS, inverse probability weighting, doubly robust estimation, direct method, importance sampling

**What it does:** Estimates how a new policy would perform using logs collected by a different behavior policy, without deploying the new policy. Inverse propensity scoring reweights each logged reward by the ratio of the new policy's action probability to the logging policy's action probability.

**Improves:** Lets teams test recommendation, pricing, and agent policies offline and compare candidates before risking users. Doubly robust methods combine a reward model with importance weights and can be more stable than either alone.

**Makes worse:** Estimates are unreliable when the logging policy rarely takes actions the new policy prefers, because weights explode. The method inherits logging bias, needs accurate propensities, and high variance can make small samples misleading.

**Pros:**
- Evaluates counterfactual policies from existing data.
- Provides a principled check before online experiments.

**Cons:**
- Requires logged action probabilities and sufficient overlap.
- Sensitive to rare actions, reward noise, and model misspecification.

**Full description:** Suppose a news site logs which articles were shown and whether users clicked. A new policy would choose articles differently. Off-policy evaluation estimates the new policy's expected reward from the old logs. The direct method learns a reward model and averages its predictions under the new policy. Inverse propensity scoring instead weights each observed reward `r` by `pi_new(a|x) / pi_log(a|x)`; this makes the logged rewards look like samples from the new policy. IPS is unbiased when the logging policy has full support and propensities are correct, but variance can be enormous for small `pi_log`. Self-normalized IPS clips or normalizes weights, at the cost of bias. Doubly robust estimation combines a direct reward model with IPS correction, giving lower variance when the model is decent and remaining consistent if either the model or the propensities are correct. In language-model and agent systems, OPE is used for bandits, RLHF candidate policies, and tool-use policies. Always log propensities, clip extreme weights, inspect effective sample size, and validate offline estimates against a small online experiment when possible.

**Use it when:** You have logged actions, rewards, and behavior propensities and want to compare a new policy before an online test.

**Avoid it when:** Action probabilities were not logged, the new policy explores actions absent from the logs, or rewards are delayed and confounded.

**See also:** [Contextual Bandits](#contextual-bandits); [Bandit Exploration Strategies](#bandit-exploration); [Propensity Scores](#propensity-scores); [Uplift Modeling](#uplift-modeling); Offline RL

**Sources:** Precup, Sutton & Singh, *Eligibility Traces for Off-Policy Policy Evaluation* (2000); Horvitz & Thompson, *A Generalization of Sampling Without Replacement from a Finite Universe* (1952); Dudík, Langford & Li, *Doubly Robust Policy Evaluation and Learning* (2011); Swaminathan & Joachims, *Counterfactual Risk Minimization* (2015).

---

<a id="bias-variance-tradeoff"></a>
### Bias–Variance Trade-off

**Family:** Learning theory › Generalization  
**Maturity:** Established  
**Covers:** bias-variance trade-off, bias-variance decomposition, bias-variance dilemma, underfitting and overfitting

**What it does:** Decomposes expected prediction error into bias, variance, and irreducible noise. Bias is error from overly simple assumptions; variance is error from sensitivity to the particular training sample. Models move along this trade-off when capacity, regularization, or data size changes.

**Improves:** Gives a language for diagnosing underfitting versus overfitting and for choosing model capacity, regularization, ensembles, and training-set size. It explains why more flexible models can fit training data better yet generalize worse.

**Makes worse:** The decomposition is cleanest for squared loss and fixed model classes; for deep networks the classic U-shaped curve can fail, including double-descent behavior where very overparameterized models generalize well. It also ignores optimization error, distribution shift, and label noise.

**Pros:**
- A foundational diagnostic for model selection and regularization.
- Explains why ensembles and more data reduce variance.

**Cons:**
- Not directly measurable; only estimated empirically.
- Oversimplifies modern overparameterized networks and non-squared losses.

**Full description:** For a regression target and squared error, expected test error can be written as squared bias plus variance plus noise variance. Bias measures how far the average prediction is from the truth. Variance measures how much predictions fluctuate across training sets. A linear model may have high bias and low variance; a deep unregularized network may have low bias and high variance. Adding data reduces variance, regularization can trade a little bias for lower variance, and averaging models can reduce variance. This framework remains useful for sanity checks: if training and validation errors are both high, the model may be underfitting; if training error is low and validation error is high, it may be overfitting. Modern deep learning complicates the story. Overparameterized networks can fit random labels yet generalize on real data, and test error can fall again past the interpolation threshold, a phenomenon called double descent. Use the trade-off as a diagnostic lens, not as a complete theory of generalization.

**Use it when:** You are diagnosing underfitting or overfitting, choosing regularization, or explaining why a more flexible model may fail on new data.

**Avoid it when:** You treat it as a universal law for deep networks; also check data shift, label noise, optimization, and scaling behavior directly.

**See also:** [Empirical Risk Minimization](#empirical-risk-minimization); [Cross-Validation](#cross-validation); [Curse of Dimensionality](#curse-of-dimensionality); [Label Noise](#label-noise); L2 Regularization

**Sources:** Geman, Bienenstock & Doursat, *Neural Networks and the Bias/Variance Dilemma* (1992); Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2nd ed., 2009); Belkin et al., *Reconciling Modern Machine-learning Practice and the Classical Bias–Variance Trade-off* (2019).

---

<a id="empirical-risk-minimization"></a>
### Empirical Risk Minimization

**Family:** Learning theory › Training objective  
**Maturity:** Established  
**Covers:** empirical risk minimization, ERM, empirical loss, expected risk, structural risk minimization, training loss minimization

**What it does:** Chooses the model parameters that minimize the average loss on the training sample. Expected risk is the average loss over the true data distribution; empirical risk is its sample estimate, which is what training actually optimizes.

**Improves:** Provides a unified objective for supervised learning, from regression and classification to modern neural networks. It connects training losses to statistical learning theory and justifies mini-batch stochastic optimization.

**Makes worse:** Minimizing training loss can fit noise, memorize spurious patterns, and diverge from the real goal. ERM ignores the cost of different errors, distribution shift, and the gap between benchmark labels and what users want.

**Pros:**
- Simple, general, and compatible with gradient-based training.
- Makes the gap between training and true risk explicit.

**Cons:**
- The empirical objective is only a proxy for real-world performance.
- Can overfit when the hypothesis class is rich relative to data.

**Full description:** Empirical risk minimization is the formal statement of most supervised training. Given a loss function and a hypothesis class, ERM selects the hypothesis that minimizes the average loss over the observed sample. With a deep network, the hypothesis class is huge and optimization is nonconvex; stochastic gradient descent or Adam solves a practical approximation of ERM. Statistical learning theory asks when low empirical risk implies low expected risk, using notions such as capacity, VC dimension, Rademacher complexity, and margin. In modern practice, deep networks can drive empirical risk to zero even on random labels, so classical uniform-convergence bounds do not explain generalization completely. Regularization, data augmentation, early stopping, and validation help select among models that all have low empirical risk. The deeper lesson is that ERM optimizes what you measure. If the loss rewards the wrong behavior, a powerful model will learn that behavior very well; align the training objective and evaluation with the real goal whenever possible.

**Use it when:** You are defining a supervised training objective and want to connect the loss you optimize to the outcome you care about.

**Avoid it when:** The training label is a poor proxy for real value; ERM alone will optimize the proxy, so add constraints, causal thinking, or better evaluation.

**See also:** [Bias–Variance Trade-off](#bias-variance-tradeoff); [Maximum Likelihood Estimation](#maximum-likelihood-estimation); [Cross-Validation](#cross-validation); [Label Noise](#label-noise); Regularization

**Sources:** Vapnik, *The Nature of Statistical Learning Theory* (1995); Zhang et al., *Understanding Deep Learning Requires Rethinking Generalization* (2017); Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2nd ed., 2009).

---

<a id="cross-validation"></a>
### Cross-Validation

**Family:** Evaluation › Model selection  
**Maturity:** Established  
**Covers:** cross-validation, k-fold cross-validation, leave-one-out cross-validation, stratified cross-validation, grouped cross-validation, time-series split, nested cross-validation

**What it does:** Splits data into several folds, trains on all but one fold, evaluates on the held-out fold, and repeats so every example is used for validation once. The average score estimates generalization and supports model or hyperparameter selection.

**Improves:** Uses limited data more efficiently than a single train-validation split and gives a lower-variance estimate of performance. Variants handle class imbalance, grouped observations, and time order.

**Makes worse:** Standard random folds leak information when examples are related, such as duplicate documents, multiple records per user, or adjacent time points. Preprocessing outside the fold leaks test statistics, and repeated tuning on the same folds can overfit the validation scheme.

**Pros:**
- Efficient use of small or medium datasets.
- Flexible variants for classification, groups, and time series.

**Cons:**
- Costs multiple training runs.
- Random folds are invalid for dependent or temporal data unless designed carefully.

**Full description:** In k-fold cross-validation, the data are partitioned into k folds. The model is trained k times, each time holding out one fold, and the held-out scores are averaged. Stratified folds preserve class proportions. Grouped folds keep all records from one user, patient, or document in the same fold so the model is tested on unseen groups. Time-series splits always train on the past and validate on the future, often with a rolling origin. Nested cross-validation uses an inner loop for hyperparameter selection and an outer loop for performance estimation, preventing optimistic bias from tuning on the same folds. Leakage is the main danger: scaling, feature selection, target encoding, and deduplication must be fitted inside each training fold. With large neural models, full k-fold training is often too expensive; a single well-designed validation split plus a private test set is common. Cross-validation remains the default for small tabular data, classical models, and careful evaluation of preprocessing pipelines.

**Use it when:** You have a small or medium dataset and need a reliable model-selection estimate, with folds that respect dependencies.

**Avoid it when:** Examples are heavily duplicated, grouped, or temporal, unless you use grouped or time-series splitting; and do not use random folds for LLM benchmarks with overlapping questions.

**See also:** [Bias–Variance Trade-off](#bias-variance-tradeoff); [Empirical Risk Minimization](#empirical-risk-minimization); [Benchmark Contamination](#benchmark-contamination); Validation Set

**Sources:** Stone, *Cross-Validatory Choice and Assessment of Statistical Predictions* (1974); Kohavi, *A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection* (1995); Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2nd ed., 2009).

---

<a id="maximum-likelihood-estimation"></a>
### Maximum Likelihood Estimation

**Family:** Learning theory › Parameter estimation  
**Maturity:** Established  
**Covers:** maximum likelihood estimation, MLE, maximum likelihood, log-likelihood, negative log-likelihood training, maximum a posteriori estimation

**What it does:** Chooses the parameters that make the observed data most probable under a chosen probability model. Equivalently, it maximizes the log-likelihood or minimizes the negative log-likelihood.

**Improves:** Provides a principled way to turn a probabilistic model into a training loss. Common losses such as cross-entropy and mean squared error arise as negative log-likelihoods under suitable assumptions.

**Makes worse:** With small samples or flexible models, MLE can overfit. It is sensitive to outliers and model misspecification, and a maximum-likelihood estimate can be a poor guide to uncertainty or causal effect.

**Pros:**
- Unifies many standard losses under one statistical principle.
- Has strong asymptotic properties under regularity conditions.

**Cons:**
- Finite-sample overfitting and outlier sensitivity.
- Assumes the model class can represent the data-generating process reasonably well.

**Full description:** Given data `x` and a parametric model `p(x | theta)`, the likelihood treats the data as fixed and asks which parameter values make it most likely. Maximizing the product of probabilities is equivalent to maximizing the sum of log probabilities. In supervised learning, the negative log-likelihood of the target under the model's predicted distribution gives cross-entropy for classification and squared error for Gaussian regression with fixed variance. MLE is consistent and asymptotically efficient under regularity conditions, but those properties are large-sample results. With limited data, a flexible model can achieve high likelihood by memorizing noise. Bayesian methods add a prior and compute a posterior; maximum a posteriori estimation is MLE with a prior penalty, which connects to L2 regularization. In language modeling, next-token cross-entropy is maximum likelihood over token sequences. That objective rewards matching the training distribution, including its biases and uncertainties; it does not by itself produce calibrated, truthful, or aligned behavior. Know which probabilistic assumptions your loss encodes.

**Use it when:** You are choosing a loss for a probabilistic model or explaining why cross-entropy is the natural training objective.

**Avoid it when:** Samples are tiny, the model is misspecified, or outliers dominate; use regularization, priors, or robust losses instead.

**See also:** [Empirical Risk Minimization](#empirical-risk-minimization); [Label Noise](#label-noise); [Bias–Variance Trade-off](#bias-variance-tradeoff); Cross-Entropy and Negative Log-Likelihood; KL and Jensen–Shannon Divergence

**Sources:** Fisher, *On the Mathematical Foundations of Theoretical Statistics* (1922); Casella & Berger, *Statistical Inference* (2nd ed., 2002); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 5.

---

<a id="curse-of-dimensionality"></a>
### Curse of Dimensionality

**Family:** Learning theory › High-dimensional geometry  
**Maturity:** Established  
**Covers:** curse of dimensionality, high-dimensional data, distance concentration, sparse high-dimensional space, manifold hypothesis

**What it does:** Describes how the volume of space grows exponentially with dimension, so data become sparse, distances between points become less informative, and the number of samples needed to cover a region explodes.

**Improves:** Explains why nearest-neighbor and kernel methods struggle in high dimensions and motivates dimensionality reduction, feature selection, sparse priors, and architectures with useful inductive bias. The manifold hypothesis offers a way out when real data lie near a low-dimensional structure.

**Makes worse:** Naive distance metrics, grid search, and local averaging degrade dramatically as dimensions rise. Even large datasets can be sparse in a high-dimensional feature space, and adding irrelevant features can make every point look equally far away.

**Pros:**
- A core explanation for why classical nonparametric methods scale poorly with raw feature count.
- Motivates representation learning, which can map data to a more useful lower-dimensional geometry.

**Cons:**
- Raw feature dimension alone does not determine difficulty; intrinsic dimension and data geometry matter.
- Deep networks do not escape the problem automatically; they learn their own high-dimensional representations.

**Full description:** In one dimension, ten points can cover an interval fairly well. In a hundred dimensions, the same number of points leaves huge empty regions, and the volume near the boundary dominates the interior. Distances between random points concentrate: the farthest point and nearest point become almost equally far away. This breaks intuitions behind k-nearest neighbors, radial basis functions, and uniform grids. Bellman called this the curse of dimensionality in dynamic programming, and it became a central issue in statistics and machine learning. Real data often have many raw features but lie near a lower-dimensional manifold, which is why representation learning can help. Neural networks learn features that make prediction easier, while methods such as PCA, t-SNE, UMAP, and autoencoders produce explicit low-dimensional embeddings. Still, the curse returns in any code, table, or statistical model that relies on exhaustive enumeration or local averaging in a high-dimensional space. Evaluate methods on data geometry, sample size, and intrinsic dimension rather than only on the number of columns.

**Use it when:** You need to understand why a distance-based, kernel, or grid method degrades with many features and want to choose dimensionality reduction or representation learning.

**Avoid it when:** You assume fewer raw features always means easier learning; learned representations can be high-dimensional and still useful.

**See also:** [Bias–Variance Trade-off](#bias-variance-tradeoff); [No-Free-Lunch Theorem](#no-free-lunch-theorem); [Maximum Likelihood Estimation](#maximum-likelihood-estimation); Curse of Dimensionality; Radial Basis Function Network (RBFN)

**Sources:** Bellman, *Dynamic Programming* (1957); Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2nd ed., 2009); Bengio, Courville & Vincent, *Representation Learning: A Review and New Perspectives* (2013).

---

<a id="no-free-lunch-theorem"></a>
### No-Free-Lunch Theorem

**Family:** Learning theory › Inductive bias  
**Maturity:** Established  
**Covers:** no-free-lunch theorem, no free lunch, NFL theorem, inductive bias, prior assumptions in learning

**What it does:** States that, averaged over all possible target functions or optimization problems, no learning algorithm performs better than any other. Any advantage on one class of problems must be paid for by a disadvantage on another class.

**Improves:** Explains why domain knowledge, architecture choices, and data assumptions are essential. A model succeeds because its inductive bias matches the structure of real tasks, not because it is universally superior.

**Makes worse:** The theorem is often misused to claim that all models are equally good or that architecture research is pointless. Real-world tasks are not drawn uniformly from all possible functions, so matching bias to the actual data distribution is exactly what makes progress possible.

**Pros:**
- Clarifies that generalization depends on assumptions, not on a magic universal learner.
- Motivates testing models on the distributions and tasks that matter.

**Cons:**
- Easy to quote out of context; its averaging over all problems makes it weak as practical guidance.
- Does not tell you which inductive bias fits your domain.

**Full description:** Wolpert's no-free-lunch results consider all possible objective functions or target relations with equal weight. Under that uniform averaging, every learning or search algorithm has the same expected performance. The proof is a symmetry argument: if one algorithm did better on some problems, another would do better on the complementary problems. The theorem does not say that all models perform equally on images, language, or tabular data, because those distributions are highly structured and far from uniform. It says that no algorithm can be universally best without assumptions. Inductive bias is the set of assumptions built into a model or training procedure: convolution assumes local spatial structure, attention assumes useful token interactions, and regularization assumes simpler or smoother solutions are preferable. The practical lesson is to choose biases that match the domain and to evaluate on a representative distribution. When someone claims a method is universally better, ask on which distribution, with which assumptions, and at what cost.

**Use it when:** You need to explain why architecture, priors, and domain data matter, or why a single benchmark winner is not universally best.

**Avoid it when:** You are choosing a model for a concrete task; use task-specific validation instead of appealing to a universal theorem.

**See also:** [Bias–Variance Trade-off](#bias-variance-tradeoff); [Curse of Dimensionality](#curse-of-dimensionality); [Empirical Risk Minimization](#empirical-risk-minimization); [Benchmark Contamination](#benchmark-contamination); Inductive Bias

**Sources:** Wolpert & Macready, *No Free Lunch Theorems for Optimization* (1997); Wolpert, *The Lack of A Priori Distinctions Between Learning Algorithms* (1996); Mitchell, *Machine Learning* (1997), on inductive bias.

---

<a id="model-collapse"></a>
### Model Collapse

**Family:** Training › Synthetic-data failure  
**Maturity:** Research  
**Covers:** model collapse, generative model collapse, recursive training collapse, synthetic data contamination, self-consuming training loop, data recursion

**What it does:** Describes degradation when a generative model is trained on data generated by earlier models instead of fresh data from the real distribution. Errors and missing tail events accumulate across generations, and the model's outputs become narrower, more repetitive, or systematically distorted.

**Improves:** Recognizing collapse motivates careful data provenance, mixing synthetic data with real data, and evaluation on fresh samples. Keeping real or accumulated data can reduce the risk in some settings.

**Makes worse:** Model collapse can erase rare cases, flatten diversity, amplify early biases, and make later evaluations unreliable if test data are also synthetic. It is easy to miss because generated data look fluent and clean.

**Pros:**
- A necessary warning against careless recursive training loops.
- Motivates data versioning, lineage tracking, and real-data anchors.

**Cons:**
- The exact conditions and severity are still debated and depend on data mixture and model type.
- Synthetic data can be useful when curated and mixed; the term does not mean all synthetic data are harmful.

**Full description:** Suppose a language or image model is trained on its own outputs, and the new model is trained on the next round of outputs, with real data gradually replaced. Rare events and low-probability details are underrepresented in the generated data; errors also get amplified. Over generations, the model can forget the tails of the original distribution, converge to a narrower set of patterns, and degrade on tasks that need diversity. The phenomenon is often called model collapse or the curse of recursion. Research has shown that replacing real data with recursively generated data can cause collapse, while accumulating synthetic data alongside a fixed real dataset can avoid it under certain conditions. The practical lesson is not "never use synthetic data." It is to track provenance, keep a real-data anchor, filter synthetic samples for quality and diversity, mix carefully, and evaluate on fresh real data. Watch for declining tail coverage and diversity, not only average benchmark scores.

**Use it when:** You train on synthetic or self-generated data and need to guard against recursive degradation.

**Avoid it when:** You treat all synthetic data as unusable, or you train recursively without provenance and a real-data evaluation set.

**See also:** [Data Flywheel](#data-flywheel); [Label Noise](#label-noise); [Benchmark Contamination](#benchmark-contamination); [Cross-Validation](#cross-validation); Synthetic Data Generation

**Sources:** Shumailov et al., *The Curse of Recursion: Training on Generated Data Makes Models Forget* (2023); Shumailov et al., *AI Models Collapse When Trained on Recursively Generated Data* (Nature, 2024); Gerstgrasser et al., *Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data* (2024).

---

<a id="data-flywheel"></a>
### Data Flywheel

**Family:** Production ML › Feedback loop  
**Maturity:** Specialized  
**Covers:** data flywheel, AI flywheel, feedback loop, product usage data loop, continuous data loop, self-reinforcing improvement loop

**What it does:** Turns product usage into data that improves the model, which improves the product, which attracts more usage. The loop can include implicit feedback, corrections, human ratings, logs, and targeted data collection.

**Improves:** Creates a compounding source of fresh, domain-specific data and surfaces real failure cases. It can drive continuous improvement without relying only on one-time datasets, and it aligns data collection with actual user tasks.

**Makes worse:** Feedback is biased toward current users and current behavior, so the model can reinforce popularity loops, filter bubbles, and existing errors. Privacy, consent, and data rights may be violated if logs are collected carelessly, and optimizing engagement can make the product worse for users.

**Pros:**
- Supplies a steady stream of real-world examples and failure cases.
- Can shorten the loop from deployment to measurable improvement.

**Cons:**
- Feedback loops amplify bias and drift without independent data.
- Requires governance, consent, labeling, and quality controls to avoid garbage-in loops.

**Full description:** A data flywheel is a feedback system: users interact with a product, the interactions create data, the data improve the model or ranking, and the improved system attracts more users and interactions. In AI products, signals can be explicit, such as thumbs up or corrections, or implicit, such as clicks, dwell time, acceptance of suggestions, or edits to generated code. The strongest flywheels add targeted evaluation and human review, not just raw logs. The risk is that the loop optimizes what it can measure. If clicks drive ranking, the system may promote clickbait; if users only see current recommendations, training data lacks counterfactuals and the model cannot learn about unseen options. A healthy flywheel keeps an exploration stream, a random or human-audited sample, real-data benchmarks, and privacy-preserving processes. Treat data collection as a product and governance decision: what is collected, who consents, how long it is kept, and how it is used. A flywheel accelerates learning in a direction; make sure that direction is the one you want.

**Use it when:** Your product generates useful, consent-based feedback and failure cases, and you can keep independent evaluation data outside the loop.

**Avoid it when:** Feedback is biased or sparse, privacy consent is unclear, or the metric you can log rewards engagement rather than user value.

**See also:** [Model Collapse](#model-collapse); [Label Noise](#label-noise); [Benchmark Contamination](#benchmark-contamination); [Contextual Bandits](#contextual-bandits); Data Ingestion

**Sources:** Collins, *Good to Great* (2001), for the flywheel concept; Sculley et al., *Hidden Technical Debt in Machine Learning Systems* (2015); industry engineering reports on AI data flywheels (2023–2025).

---

<a id="label-noise"></a>
### Label Noise

**Family:** Data and learning › Supervision quality  
**Maturity:** Established  
**Covers:** label noise, noisy labels, annotation noise, label errors, symmetric noise, asymmetric noise, noisy-label learning, confident learning

**What it does:** Describes incorrect or inconsistent target labels in training or evaluation data. Noise can be random, class-dependent, instance-dependent, or systematic from a biased annotation rule.

**Improves:** Measuring and reducing label noise improves training accuracy, calibration, fairness, and benchmark validity. Robust losses, relabeling, and confident-learning methods can reduce harm when noise cannot be removed.

**Makes worse:** A powerful model can memorize noisy labels and report high training accuracy while learning the wrong rule. Noise in evaluation sets distorts rankings, and systematic noise can encode annotator bias or historical discrimination.

**Pros:**
- Auditing labels often yields large quality gains that model changes cannot match.
- Noise-robust methods provide backup when relabeling is too expensive.

**Cons:**
- Noise is hard to identify without clean data or strong assumptions.
- Some robust losses are slow to train or hurt accuracy when noise is not present.

**Full description:** Label noise is any discrepancy between the recorded target and the intended target. Random noise flips labels unpredictably; asymmetric noise confuses specific classes, such as negative sentiment being labeled neutral; instance-dependent noise depends on the example; systematic noise comes from a flawed rubric, biased annotator, or proxy metric. Deep networks can fit even random labels, so noise does not simply average out during training. It can distort decision boundaries, inflate apparent capacity, and hurt calibration and minority groups disproportionately. The first response should be data work: sample and re-annotate, normalize rubrics, measure inter-annotator agreement, and use confident learning or influence methods to flag likely errors. When noisy labels must be used, robust losses, noise-transition models, co-teaching, and iterative relabeling can help. Always validate on a cleaner held-out set; if the test set shares the same noise, it will hide the problem. Label noise is not only a data-cleaning issue; it is a measurement issue that affects every downstream claim about model capability.

**Use it when:** You build supervised datasets or rely on proxy labels and need to check whether annotation quality limits performance.

**Avoid it when:** You assume cleaner data alone solves the problem; also fix the rubric and review process that produced the labels.

**See also:** [Model Collapse](#model-collapse); [Influence Functions](#influence-functions); [Cross-Validation](#cross-validation); [Maximum Likelihood Estimation](#maximum-likelihood-estimation); [Data Flywheel](#data-flywheel); Data Cleaning

**Sources:** Natarajan et al., *Learning with Noisy Labels* (2013); Song et al., *Learning from Noisy Labels with Deep Neural Networks: A Survey* (2022); Northcutt et al., *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks* (2021).

---
