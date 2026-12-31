# Training: Learning Rules, Optimizers, Schedules, and Losses

This file explains how a model's parameters actually change during training. It covers five layers of the training stack: how gradients are computed and passed backward, how those gradients are turned into parameter updates, how the learning rate changes over time, how training progress is controlled, and what objective function tells the model what "better" means. The final group covers preference and reinforcement-learning objectives because they have become a core part of language-model training.

A useful rule for reading this section: an optimizer does not decide what the model should learn, and a loss does not decide how fast it learns. Most training failures come from the interaction between those choices, the data, and the learning-rate schedule. Measure the loss curve, gradient norms, update norms, and held-out behavior together rather than treating any one component as a silver bullet.

<a id="backpropagation"></a>
### Backpropagation

**Family:** Training › Gradient computation  
**Maturity:** Established  
**Covers:** backpropagation, backprop, backpropagation algorithm, reverse-mode chain rule for neural networks

**What it does:** Computes how the loss changes with respect to every parameter by applying the chain rule backward through the network's computation graph, reusing intermediate derivatives.

**Improves:** Makes training deep networks practical because one forward pass and one backward pass produce gradients for millions or billions of parameters at roughly the cost of a few forward passes.

**Makes worse:** Requires storing activations or recomputing them, uses substantial memory, and can produce unstable or vanishing gradients in very deep or recurrent networks without normalization and careful initialization.

**Pros:**
- Computes all parameter gradients in one reverse sweep.
- Works on any differentiable computation expressible as a graph.

**Cons:**
- Memory use grows with the number of saved activations.
- Gives no direct safety guarantee: exact gradients can still point toward bad behavior.

**Full description:** During the forward pass, each operation records the values needed for its derivative. The backward pass starts from the scalar loss and propagates "adjoint" values toward the inputs. For a function `y = f(x)`, the local derivative is multiplied by the derivative coming from downstream, so the same chain-rule computation works across linear layers, activations, attention, and normalization. Frameworks such as PyTorch and JAX build a computation graph automatically. The practical limits are memory, numerical precision, and non-differentiable operations. Backpropagation is exact for the implemented graph, not for the world: it faithfully optimizes whatever objective and data you supplied, including their flaws.

**Use it when:** You train any differentiable neural model with gradient-based optimization.

**Avoid it when:** You cannot store or recompute activations, or when the objective is non-differentiable in a way that cannot be relaxed; use gradient-free or policy-gradient methods only with a clear reason.

**See also:** [Backpropagation Through Time](#backpropagation-through-time), [Automatic Differentiation](#automatic-differentiation)

**Sources:** Rumelhart, Hinton & Williams, *Learning Representations by Back-Propagating Errors* (1986); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 6.

<a id="backpropagation-through-time"></a>
### Backpropagation Through Time

**Family:** Training › Gradient computation  
**Maturity:** Established  
**Covers:** backpropagation through time, BPTT, truncated BPTT, truncated backpropagation through time

**What it does:** Unrolls a recurrent network across time steps and applies backpropagation to the resulting graph, carrying gradients from later steps back through earlier hidden states.

**Improves:** Lets recurrent models, sequence policies, and some state-space models learn dependencies across time or tokens using the same gradient machinery as feed-forward networks.

**Makes worse:** Memory and compute grow with the number of unrolled steps, and long chains make gradients vanish or explode; truncation reduces cost but drops long-range credit.

**Pros:**
- Trains recurrent state end to end without hand-written update rules.
- Truncated BPTT makes long or streaming sequences affordable.

**Cons:**
- Full BPTT becomes expensive on very long sequences.
- Truncating the history biases learning toward short-range dependencies.

**Full description:** For a sequence `x_1 ... x_T`, the recurrent state is `h_t = f(h_{t-1}, x_t)`, and the loss may depend on many states. BPTT treats the unrolled chain as an ordinary computational graph, so gradients flow from the loss at time `t` through `h_t` into `h_{t-1}` and so on. Full BPTT keeps every intermediate state until the backward pass finishes. Truncated BPTT splits the sequence into windows and stops gradient flow at a chosen horizon; this bounds memory but means an event can only influence parameters through the window it sees. In modern language modeling, Transformers avoid recurrence but still use truncated or blockwise backward passes when memory is tight.

**Use it when:** You train an RNN, recurrent policy, or sequence model where temporal credit assignment matters.

**Avoid it when:** Sequence lengths and memory make the unrolled graph too large; prefer truncated BPTT, chunked training, or an architecture with cheaper credit paths.

**See also:** [Backpropagation](#backpropagation), [Gradient Checkpointing](#gradient-checkpointing)

**Sources:** Werbos, *Backpropagation Through Time: What It Does and How to Do It* (1990); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 10.

<a id="automatic-differentiation"></a>
### Automatic Differentiation

**Family:** Training › Gradient computation  
**Maturity:** Established  
**Covers:** automatic differentiation, autodiff, forward-mode differentiation, reverse-mode automatic differentiation, forward-mode automatic differentiation

**What it does:** Applies mechanical differentiation rules to a program's elementary operations so a computer can compute exact derivatives of the implemented function, either forward from inputs or backward from outputs.

**Improves:** Removes hand-derived gradient code, supports rapid experimentation with new layers, and makes gradients cheap for functions with many inputs and one scalar loss.

**Makes worse:** Requires a traceable graph, adds memory and dispatch overhead, and can hide derivative bugs in custom kernels or non-smooth operations; forward mode becomes expensive when there are many parameters.

**Pros:**
- Exact derivatives with little per-layer manual work.
- Reverse mode scales to billions of parameters for a scalar loss.

**Cons:**
- Saved intermediates and graph metadata consume memory.
- Custom operators need explicit derivative rules and tests.

**Full description:** Forward-mode automatic differentiation carries a tangent value alongside each primal value; it is efficient when a function has few inputs and many outputs. Reverse-mode automatic differentiation records a tape or graph during the forward pass and then applies vector-Jacobian products backward; it is efficient when a scalar objective depends on many parameters, which is the standard training case. Backpropagation is reverse-mode autodiff specialized to neural networks. Modern frameworks use operator overloading or tracing and may compile the graph. Automatic differentiation differentiates the code you wrote, not the mathematical ideal: numerically unstable code, detached tensors, in-place mutation, and approximate kernels all produce gradients for that implementation.

**Use it when:** You need gradients for a differentiable model or want to prototype new compositions of operations.

**Avoid it when:** The function is discontinuous or simulated in a way that has no useful derivative; use score-function estimators, straight-through estimators, or derivative-free methods instead.

**See also:** [Backpropagation](#backpropagation), [Gradient Checkpointing](#gradient-checkpointing)

**Sources:** Baydin, Pearlmutter, Radul & Siskind, *Automatic Differentiation in Machine Learning: A Survey* (2018); Griewank & Walther, *Evaluating Derivatives* (2008).

<a id="gradient-accumulation"></a>
### Gradient Accumulation

**Family:** Training › Gradient computation  
**Maturity:** Established  
**Covers:** gradient accumulation, micro-batching, accumulated gradients, effective batch size

**What it does:** Runs several small forward and backward passes, sums or averages their gradients, and applies one optimizer update afterward, simulating a larger batch than fits in memory.

**Improves:** Lets a small-memory accelerator train with a large effective batch size, which can improve stability and throughput when per-device batches are tiny.

**Makes worse:** Increases wall-clock time per update proportionally to the number of micro-batches, keeps optimizer state unchanged, and interacts with normalization or dropout, so the result is not always identical to a true large batch.

**Pros:**
- Raises effective batch size without raising peak activation memory.
- Simple to add and compatible with most training loops.

**Cons:**
- More steps per update means slower iteration and delayed learning-rate decay assumptions.
- Batch-normalization statistics and stochastic layers can differ from real large-batch training.

**Full description:** Suppose one device can hold only four examples but you want the gradient of thirty-two. Gradient accumulation runs eight micro-batches, computes each loss divided by the accumulation count, and adds the parameter gradients. After the last micro-batch, the optimizer steps and zeros the gradients. If the model has batch normalization, each micro-batch computes its own statistics, so the accumulated gradient does not match a single thirty-two-example batch; use gradient accumulation with LayerNorm or adjust normalization. Gradient clipping should usually be applied to the accumulated gradient, not to each micro-batch. The method is standard for fine-tuning and pretraining on limited hardware, but it does not reduce optimizer-state memory.

**Use it when:** The desired batch size or stable gradient estimate does not fit in accelerator memory.

**Avoid it when:** The model relies on exact batch statistics, or when the extra micro-batches make training too slow; use real batch parallelism if available.

**See also:** [Stochastic Gradient Descent (SGD)](#stochastic-gradient-descent), [Adam](#adam)

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 8; PyTorch documentation on gradient accumulation.

<a id="gradient-checkpointing"></a>
### Gradient Checkpointing

**Family:** Training › Gradient computation  
**Maturity:** Established  
**Covers:** gradient checkpointing, activation checkpointing, activation recomputation, rematerialization

**What it does:** Saves only selected activations during the forward pass and recomputes the missing ones during the backward pass, trading extra compute for lower activation memory.

**Improves:** Makes it possible to train much deeper models or use longer sequences on the same device by cutting the memory held for intermediate tensors.

**Makes worse:** Adds roughly one extra forward pass over the recomputed regions, slows training, and complicates custom kernels, in-place operations, and random state handling.

**Pros:**
- Large reduction in activation memory without changing the model architecture.
- Can be applied per block or segment, so memory and compute can be tuned.

**Cons:**
- Training throughput drops because recomputation repeats work.
- Randomness and side effects must be handled carefully to reproduce the same forward pass.

**Full description:** In ordinary backpropagation every intermediate activation needed by a derivative stays alive until the backward pass reaches it. Checkpointing stores the input to a section and discards the internal activations; during backward, it reruns the section to recover the missing values. This is equivalent to "rematerialization" in automatic differentiation. The common implementation checkpoints every Transformer block or every few layers. Memory falls substantially, while compute rises by the cost of the recomputed parts. The method is especially useful for long-context fine-tuning and large-batch training when the optimizer state and weights dominate less than activations. Always compare step time and maximum memory before and after, and test that dropout or other random operations produce the intended result.

**Use it when:** Activation memory limits the sequence length or model size you can train, and extra compute is available.

**Avoid it when:** Training is already compute-bound and memory is sufficient, or when the model contains operations that cannot be safely recomputed.

**See also:** [Backpropagation](#backpropagation), [Backpropagation Through Time](#backpropagation-through-time)

**Sources:** Chen, Xu, Zhang & Guestrin, *Training Deep Nets with Sublinear Memory Cost* (2016); Griewank & Walther, *Evaluating Derivatives* (2008).

<a id="hebbian-learning"></a>
### Hebbian Learning and STDP

**Family:** Training › Local learning rules  
**Maturity:** Specialized  
**Covers:** Hebbian learning, Hebb's rule, spike-timing-dependent plasticity, STDP

**What it does:** Updates connection strengths from the local timing or co-activation of connected neurons, without a global error signal; STDP strengthens or weakens a synapse according to the order and interval of pre- and post-synaptic spikes.

**Improves:** Gives a biologically plausible, online, and local mechanism for learning associations and temporal structure, and is inexpensive to compute in spiking or neuromorphic systems.

**Makes worse:** Lacks a clear path to minimize an arbitrary task loss, can be unstable without normalization or inhibitory control, and often trains more slowly or less accurately than backpropagation on supervised tasks.

**Pros:**
- Purely local updates suit online and event-driven hardware.
- Naturally learns timing-sensitive associations such as causal sequences.

**Cons:**
- Rarely competitive with gradient training on large supervised benchmarks.
- Requires careful stability rules to prevent runaway weights.

**Full description:** Hebbian learning is often summarized as "neurons that fire together, wire together": when input and output activity coincide, the weight between them grows. STDP makes the rule direction-sensitive. If a pre-synaptic spike arrives shortly before a post-synaptic spike, the synapse is strengthened; if the order is reversed, it is weakened. The size of the change depends on the time gap, usually through an exponential window. These rules can learn receptive fields, associations, and temporal sequences in unsupervised or spiking networks. They do not use the gradient of a global loss, so credit assignment across many layers is weak. In modern practice they appear in neuromorphic research, reservoir readouts, and hybrid models, not as a drop-in replacement for backpropagation.

**Use it when:** You model spiking or event-driven systems, need online local learning, or study biological learning dynamics.

**Avoid it when:** The task demands large-scale supervised accuracy and a global objective; use gradient-based training instead.

**See also:** [Perceptron Learning Rule](#perceptron-learning-rule), [Local Learning and Feedback Alignment](#local-learning-and-feedback-alignment)

**Sources:** Hebb, *The Organization of Behavior* (1949); Caporale & Dan, *Spike Timing-Dependent Plasticity: A Hebbian Learning Rule* (2008).

<a id="perceptron-learning-rule"></a>
### Perceptron Learning Rule and Delta Rule

**Family:** Training › Local learning rules  
**Maturity:** Established  
**Covers:** perceptron learning rule, delta rule, LMS rule, least mean squares, Widrow-Hoff learning

**What it does:** Adjusts each weight in proportion to the difference between the target and the model's output, multiplied by the corresponding input; the perceptron rule uses a thresholded error, while the delta rule uses a continuous linear error.

**Improves:** Provides a simple online update for linear classifiers and the conceptual ancestor of gradient descent, making it easy to see how error drives learning.

**Makes worse:** Applies directly only to linear or single-layer models and cannot solve non-linearly separable problems such as XOR; thresholded updates also discard confidence information.

**Pros:**
- Very cheap to compute and easy to analyze.
- Builds intuition for gradient-based learning and online updates.

**Cons:**
- Does not train multilayer networks by itself.
- Behavior depends strongly on learning rate and feature scaling.

**Full description:** For an input vector `x`, a linear unit predicts `y_hat = w·x + b`. The delta rule updates `w` by adding `learning_rate * (y - y_hat) * x`, which is exactly the gradient of squared error for a linear unit. The classic perceptron rule only updates when a class is misclassified and moves the weight toward the correct class. The delta rule, also called the Widrow-Hoff or LMS rule, minimizes mean squared error and is the ancestor of modern stochastic gradient methods. Both are limited to linear decision boundaries. Multilayer perceptron training needs backpropagation or another way to assign credit to hidden units. These rules remain useful for teaching, online linear models, and simple adaptive filters.

**Use it when:** You train a linear classifier, an adaptive filter, or need an interpretable online baseline.

**Avoid it when:** The task needs nonlinear features or deep representation learning; use backpropagation with a suitable network.

**See also:** [Hebbian Learning and STDP](#hebbian-learning), [Stochastic Gradient Descent (SGD)](#stochastic-gradient-descent)

**Sources:** Rosenblatt, *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain* (1958); Widrow & Hoff, *Adaptive Switching Circuits* (1960); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="local-learning-and-feedback-alignment"></a>
### Local Learning and Feedback Alignment

**Family:** Training › Gradient computation  
**Maturity:** Research  
**Covers:** local learning rule, feedback alignment, direct feedback alignment, synthetic gradients, decoupled neural interfaces

**What it does:** Replaces part of backpropagation with local update signals, fixed random feedback projections, or learned predictions of future gradients, so layers can learn without waiting for an exact backward chain.

**Improves:** Can reduce synchronization and weight-transport constraints in specialized hardware and offers a path toward asynchronous, online, or biologically plausible learning.

**Makes worse:** Usually produces noisier or weaker gradients than exact backpropagation, and accuracy often falls on large or difficult tasks; most variants remain research prototypes.

**Pros:**
- Allows asynchronous or local updates that can overlap across layers or devices.
- Fixed feedback weights avoid storing a separate backward weight matrix in some designs.

**Cons:**
- Hard to match backpropagation's efficiency and final accuracy at scale.
- Extra approximations add hyperparameters and make debugging harder.

**Full description:** Feedback alignment sends the output error backward through fixed random matrices instead of the transpose of the forward weights. Surprisingly, a network can sometimes align its forward weights so that the random feedback still points in a useful direction. Direct feedback alignment sends the error from the output layer to each hidden layer through its own fixed projection, removing the need to pass signals layer by layer. Synthetic gradients train a small model to predict the gradient that a layer will receive later, so the layer can update immediately. These ideas matter for analog hardware, neuromorphic chips, and asynchronous distributed systems. In mainstream GPU training, exact reverse-mode gradients are so efficient that local rules are rarely worth the accuracy loss.

**Use it when:** You work on hardware or learning systems where exact backward synchronization is the bottleneck and some accuracy loss is acceptable.

**Avoid it when:** You need reliable state-of-the-art accuracy on a large task or standard hardware where backpropagation is well optimized.

**See also:** [Backpropagation](#backpropagation), [Automatic Differentiation](#automatic-differentiation)

**Sources:** Lillicrap, Cownden, Tweed & Akerman, *Random Feedback Weights Support Learning in Deep Neural Networks* (2016); Nøkland, *Direct Feedback Alignment Provides Learning in Deep Neural Networks* (2016); Jaderberg et al., *Decoupled Neural Interfaces Using Synthetic Gradients* (2017).

<a id="eligibility-traces"></a>
### Eligibility Traces

**Family:** Training › Credit assignment  
**Maturity:** Specialized  
**Covers:** eligibility traces, TD(lambda), trace decay

**What it does:** Keeps a decaying record of which connections or states were recently active, so a later reward can update them according to how recently and strongly they participated in the behavior.

**Improves:** Bridges the gap between one-step temporal-difference updates and full Monte Carlo returns, speeding credit assignment in delayed-reward and online settings.

**Makes worse:** Adds per-parameter state and a decay hyperparameter, increases memory and computation, and becomes expensive when applied to every weight of a large network.

**Pros:**
- Propagates delayed rewards to recent actions with lower variance than Monte Carlo returns.
- Supports online updating without waiting for an episode to finish.

**Cons:**
- The trace state can be as large as the parameter set.
- Decay settings need tuning and change the bias-variance balance.

**Full description:** In temporal-difference learning, an update normally uses only the one-step reward plus the estimated value of the next state. That is biased but low variance. Monte Carlo methods use the full return, which is unbiased but high variance. Eligibility traces interpolate between them: each time a state or weight participates, its trace rises, then decays over time. When a reward or TD error arrives, parameters are updated in proportion to their current trace. `TD(lambda)` controls how far credit travels; `lambda = 0` gives one-step updates and `lambda = 1` approaches Monte Carlo. In deep reinforcement learning, traces are often applied to action preferences rather than all weights because of memory cost.

**Use it when:** Rewards are delayed and an online learner needs faster credit assignment with controllable variance.

**Avoid it when:** The parameter count is enormous and per-parameter traces are too expensive; use n-step returns or advantage estimation instead.

**See also:** [Policy Gradient Objective](#policy-gradient-objective), [Value Loss and Entropy Bonus](#value-entropy-loss)

**Sources:** Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018), chapters 12–13.

<a id="test-time-adaptation"></a>
### Test-Time Adaptation

**Family:** Training › Adaptation  
**Maturity:** Research  
**Covers:** test-time adaptation, test-time training, TTA, test-time learning updates

**What it does:** Adjusts model parameters, normalization statistics, or a small internal memory using only the inputs seen at inference, aiming to recover performance when test data differs from training data.

**Improves:** Can improve accuracy under distribution shift, sensor changes, or personalized streaming data without a new labeled training run.

**Makes worse:** Adds inference latency and risk: an incorrect update can corrupt predictions, accumulate error, or let untrusted inputs poison the model. Evaluation becomes harder because the model changes over time.

**Pros:**
- Adapts to shifts that were not anticipated during training.
- Can operate without labels for the target domain.

**Cons:**
- Per-input updates can be unstable and hard to audit.
- Online adaptation can leak information or drift into a bad state.

**Full description:** Test-time adaptation can be as simple as recomputing normalization statistics on test batches or as complex as one gradient step on a self-supervised objective for each new input. Test-time training trains the model before deployment to solve an auxiliary self-supervised task, then adapts on that task at inference. The risk is that there is no validation signal in the real world: a confident wrong update can reinforce itself. Effective systems constrain what changes (for example, only normalization parameters), keep a copy of the original model, limit the number or size of updates, and monitor drift. The idea is distinct from a test-time training layer such as TTT, which uses an internal learner as part of the architecture.

**Use it when:** The deployment distribution shifts over time and you can bound the update, monitor drift, and evaluate the adapted model.

**Avoid it when:** Predictions must be perfectly reproducible, inputs are untrusted, or the shift is better handled with retrieval or a new training round.

**See also:** [Online Learning](#online-learning), [Meta-Learning](#meta-learning)

**Sources:** Sun, Wang, Liu, Miller, Efros & Hardt, *Test-Time Training with Self-Supervision for Generalization under Distribution Shifts* (2020); Wang et al., *Tent: Fully Test-Time Adaptation by Entropy Minimization* (2021).

<a id="online-learning"></a>
### Online Learning

**Family:** Training › Adaptation  
**Maturity:** Established  
**Covers:** online learning, incremental updates from a stream, streaming learning

**What it does:** Updates the model continuously as new examples arrive, instead of separating data collection, training, and deployment into fixed phases.

**Improves:** Lets a system respond to fresh data, personalization, or non-stationary environments without a full retraining cycle.

**Makes worse:** A single noisy or adversarial example can change behavior; error accumulates, reproducibility is harder, and catastrophic forgetting becomes a live risk.

**Pros:**
- Keeps the model current with low latency.
- Spreads computation across time rather than requiring a large batch job.

**Cons:**
- Requires careful learning rates, validation, and rollback.
- Data poisoning and feedback loops are easier to trigger.

**Full description:** Online learning treats the model as a state that evolves with each observation. A simple linear model can use stochastic gradient updates; a large neural model may use only the final layers, adapters, or memory. Online systems need a policy for learning rate, data quality, and drift. They also need "shadow" evaluation, because checking accuracy after every update is not enough if the model keeps changing the data it sees. Recommendation systems and ad rankers often use online learning, and it is related to continual learning and bandit algorithms. For foundation models, the practical version is usually retrieval or memory updates rather than changing weights after every request.

**Use it when:** Data arrives continuously, the environment changes, and rollback plus monitoring are in place.

**Avoid it when:** The data stream can be adversarial, labels are unreliable, or audits require a fixed model version.

**See also:** [Continual Learning](#continual-learning), [Test-Time Adaptation](#test-time-adaptation)

**Sources:** Bottou, *Online Learning and Stochastic Approximations* (1998); Shalev-Shwartz, *Online Learning and Online Convex Optimization* (2012).

<a id="continual-learning"></a>
### Continual Learning

**Family:** Training › Adaptation  
**Maturity:** Specialized  
**Covers:** continual learning, lifelong learning, incremental learning, catastrophic forgetting

**What it does:** Trains a model on a sequence of tasks or data distributions while trying to keep useful performance on earlier tasks, instead of assuming all data is available at once.

**Improves:** Supports models that must keep learning over time without retraining from scratch on all past data and preserves capabilities across changing tasks.

**Makes worse:** Introduces a stability-plasticity trade-off: too much plasticity causes catastrophic forgetting, while too much stability prevents learning new things; evaluation and storage also become complicated.

**Pros:**
- Avoids reusing or storing all historical data in some settings.
- Fits personalized, edge, and long-lived systems.

**Cons:**
- No general method prevents forgetting across very different tasks.
- Old and new task data may raise privacy or licensing problems.

**Full description:** When a network is trained on task B after task A, gradient updates for B can overwrite the weights that encoded A, causing a sharp drop in A performance. Continual learning studies ways to prevent this: replaying old examples, regularizing weights that mattered for old tasks, isolating parameters through adapters or masks, or adding new capacity. Every method trades off memory, compute, privacy, and plasticity. The field often reports results on benchmarks that revisit tasks in sequence; real deployment adds non-stationary data, unknown task boundaries, and feedback from the model's own actions. Continual learning overlaps with online learning but focuses more on retaining prior skills.

**Use it when:** The model must serve a sequence of tasks or domains and you can manage replay, adapters, or evaluation per task.

**Avoid it when:** Full retraining on a curated dataset is possible and gives a stronger guarantee, or when old data cannot legally be retained.

**See also:** [Online Learning](#online-learning), [Meta-Learning](#meta-learning)

**Sources:** McCloskey & Cohen, *Catastrophic Interference in Connectionist Networks* (1989); Kirkpatrick et al., *Overcoming Catastrophic Forgetting in Neural Networks* (2017); Parisi et al., *Continual Lifelong Learning with Neural Networks: A Review* (2019).

<a id="meta-learning"></a>
### Meta-Learning

**Family:** Training › Adaptation  
**Maturity:** Specialized  
**Covers:** meta-learning, learning to learn, few-shot adaptation, MAML, model-agnostic meta-learning, nested learning as a related multi-timescale view

**What it does:** Trains a learning procedure — such as an initialization, optimizer, or adaptation rule — across many related tasks so that the model can learn a new task from only a few examples or updates.

**Improves:** Enables fast adaptation, few-shot learning, and hyperparameter or optimizer discovery when many related tasks share structure.

**Makes worse:** Adds an outer optimization loop that is expensive and unstable, can overfit to the training task distribution, and often fails when test tasks differ in kind from the meta-training tasks.

**Pros:**
- Learns an initialization or update rule that adapts quickly.
- Can discover training algorithms that outperform hand-designed ones on a task family.

**Cons:**
- Bi-level optimization is costly and sensitive to task sampling.
- Few-shot gains may not transfer to genuinely new task types.

**Full description:** In first-order MAML-style meta-learning, the inner loop takes a few gradient steps on a sampled task, and the outer loop evaluates the resulting model on that task's query set and updates the shared initialization. The learned starting point is easy to fine-tune for similar tasks. Other variants learn an optimizer, a memory mechanism, or a hypernetwork. The core assumption is task relatedness: meta-learning exploits structure shared across many tasks. If the task distribution is narrow or test tasks are out of distribution, fast adaptation can be brittle. Meta-learning is also used for hyperparameter optimization and architecture search, not only few-shot classification. Nested Learning is a related multi-timescale framework: it treats a model as nested optimization processes that adapt at different rates, rather than as one outer loop over one inner task.

**Use it when:** You have many related tasks and need fast adaptation to new ones with limited data.

**Avoid it when:** You have one target task, test tasks are unrelated to the meta-training set, or the outer loop's compute is not justified.

**See also:** [Online Learning](#online-learning), [Continual Learning](#continual-learning); Nested Learning is covered in the architecture-alternatives file.

**Sources:** Schmidhuber, *Evolutionary Principles in Self-Referential Learning* (1987); Finn, Abbeel & Levine, *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks* (2017); Hospedales et al., *Meta-Learning in Neural Networks: A Survey* (2022).

<a id="stochastic-gradient-descent"></a>
### Stochastic Gradient Descent (SGD)

**Family:** Training › Optimizers  
**Maturity:** Established  
**Covers:** stochastic gradient descent, SGD, mini-batch SGD, vanilla SGD

**What it does:** Estimates the gradient on a small random batch of examples and moves each parameter a small step opposite that gradient.

**Improves:** Makes large-scale training affordable because one batch gives a useful noisy gradient at a fraction of the cost of the full dataset; it also generalizes well on many vision and speech tasks.

**Makes worse:** Progress depends heavily on the learning rate and batch size, can be slow in ravines or ill-conditioned directions, and needs many tuning steps compared with adaptive methods.

**Pros:**
- Low memory cost: it stores no per-parameter moment estimates.
- Simple, well understood, and often gives strong final generalization.

**Cons:**
- Sensitive to learning-rate choice and input scaling.
- Can be much slower than adaptive optimizers on sparse or poorly conditioned problems.

**Full description:** The true training objective is an average over the dataset. Computing its gradient every step is wasteful, so mini-batch SGD samples a batch, computes the average gradient on that batch, and applies `w = w - learning_rate * gradient`. The noise in the estimate can help escape sharp minima, but it also makes the loss curve jumpy. Learning-rate schedules, momentum, weight decay, and normalization are usually needed to get good results. For huge language models, plain SGD is less common because different parameter types need different effective step sizes, but SGD with momentum remains a strong baseline and is still used in some vision and reinforcement-learning systems.

**Use it when:** You want a simple, memory-light baseline or a low-memory fine-tuning setup where adaptive state is too large.

**Avoid it when:** Gradients are sparse, parameter scales vary widely, or the optimizer state fits comfortably and faster convergence matters.

**See also:** [SGD with Momentum](#sgd-with-momentum), [Adam](#adam)

**Sources:** Robbins & Monro, *A Stochastic Approximation Method* (1951); Bottou, *Large-Scale Machine Learning with Stochastic Gradient Descent* (2010).

<a id="sgd-with-momentum"></a>
### SGD with Momentum

**Family:** Training › Optimizers  
**Maturity:** Established  
**Covers:** SGD with momentum, momentum, heavy-ball method, Nesterov momentum, Nesterov accelerated gradient

**What it does:** Adds a decaying running average of past gradients to the current update, so consistent directions build speed while oscillating directions cancel out.

**Improves:** Accelerates travel along shallow valleys, reduces zig-zagging on ill-conditioned problems, and often reaches lower error than plain SGD in fewer steps.

**Makes worse:** Adds one momentum buffer per parameter, introduces another hyperparameter, and can overshoot or oscillate if the momentum and learning rate are too high.

**Pros:**
- Large speedup on many convex and deep-learning problems.
- Nesterov-style look-ahead can improve convergence and stability.

**Cons:**
- Momentum state increases memory and optimizer bookkeeping.
- A bad momentum setting makes divergence or oscillation more likely.

**Full description:** The heavy-ball update keeps a velocity vector `v = beta * v + gradient` and steps along `v` instead of the raw gradient. The coefficient `beta` controls how much history is carried forward. In a long narrow valley, gradients alternate across the narrow direction and cancel in the average, while the consistent direction accumulates. Nesterov momentum evaluates the gradient at a point slightly ahead of the current parameters, which can correct overshoot earlier. Both forms are widely used in computer vision and reinforcement learning. They are not adaptive per parameter: a single learning rate still sets the scale, so feature scales and gradient magnitudes still matter.

**Use it when:** You train with a well-tuned learning-rate schedule and want strong convergence with low optimizer memory.

**Avoid it when:** Gradient scales differ by orders of magnitude across parameters and you cannot tune per-group rates.

**See also:** [Stochastic Gradient Descent (SGD)](#stochastic-gradient-descent), [AdamW](#adamw)

**Sources:** Polyak, *Some Methods of Speeding Up the Convergence of Iteration Methods* (1964); Nesterov, *A Method of Solving a Convex Programming Problem with Convergence Rate O(1/k^2)* (1983); Sutskever, Martens, Dahl & Hinton, *On the Importance of Initialization and Momentum in Deep Learning* (2013).

<a id="adagrad-adadelta-rmsprop"></a>
### Adagrad, Adadelta, and RMSProp

**Family:** Training › Optimizers  
**Maturity:** Established  
**Covers:** Adagrad, Adadelta, RMSProp, adaptive gradient, root mean square propagation

**What it does:** Scales each parameter's update by a running measure of its recent squared gradients, so parameters with consistently small gradients take larger steps and frequently large gradients take smaller steps.

**Improves:** Speeds up learning on sparse features such as rare words or one-hot categories and reduces the need to hand-tune one global learning rate.

**Makes worse:** Adagrad's cumulative denominator can grow until learning nearly stops; RMSProp and Adadelta replace it with a moving average but add hyperparameters and can react noisily to sudden gradient changes.

**Pros:**
- Different effective step sizes for different coordinates.
- Well suited to sparse and non-stationary objectives.

**Cons:**
- Adagrad can decay the learning rate too aggressively.
- Extra state and smoothing constants need tuning.

**Full description:** Adagrad accumulates the sum of squared gradients for each parameter and divides the learning rate by the square root of that sum. It works well when many features appear rarely, but the denominator only grows, so training can stall. RMSProp replaces the sum with an exponential moving average of squared gradients, allowing the effective rate to recover when gradient magnitudes change. Adadelta goes further and uses a moving average of squared updates to set the step size, which removes the global learning rate in its original formulation. These methods were stepping stones toward Adam, which adds momentum to the moving-average idea. They are still useful when optimizer state memory must stay small or when a simple adaptive baseline is enough.

**Use it when:** Gradients are sparse or vary widely in scale, and you want an adaptive method simpler than Adam.

**Avoid it when:** You need the strongest known convergence on a large Transformer; AdamW is the usual default.

**See also:** [Adam](#adam), [Adafactor](#adafactor)

**Sources:** Duchi, Hazan & Singer, *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization* (2011); Zeiler, *ADADELTA: An Adaptive Learning Rate Method* (2012); Tieleman & Hinton, *Lecture 6.5 — RMSProp* (2012).

<a id="adam"></a>
### Adam

**Family:** Training › Optimizers  
**Maturity:** Established  
**Covers:** Adam, adaptive moment estimation, Adam optimizer

**What it does:** Keeps an exponential moving average of each parameter's gradient (first moment) and squared gradient (second moment), then steps by a bias-corrected ratio of the two.

**Improves:** Converges quickly across a wide range of architectures with little per-parameter tuning, handles sparse and noisy gradients well, and became the default optimizer for Transformers.

**Makes worse:** Stores two extra values per parameter, increasing optimizer memory sharply; can generalize slightly worse than well-tuned SGD with momentum on some vision tasks; and weight decay must be decoupled to behave correctly.

**Pros:**
- Fast, robust convergence with sensible defaults.
- Works well for sparse gradients and heterogeneous parameter scales.

**Cons:**
- Roughly triples parameter memory compared with plain SGD.
- Learning-rate and epsilon choices still matter, and coupled weight decay is not true decay.

**Full description:** At step `t`, Adam updates `m = beta1 * m + (1 - beta1) * g` and `v = beta2 * v + (1 - beta2) * g^2`. Because both estimators start at zero, it applies bias corrections `m / (1 - beta1^t)` and `v / (1 - beta2^t)`. The parameter step is proportional to the corrected first moment divided by the square root of the corrected second moment plus a small epsilon. The first moment smooths noise; the second adapts the step size per coordinate. Typical values are `beta1 = 0.9`, `beta2 = 0.999`, and `epsilon = 1e-8`. For modern Transformers, use AdamW with a tuned learning rate and warmup.

**Use it when:** You train a Transformer, a sparse model, or a new architecture and want a strong default with minimal tuning.

**Avoid it when:** Optimizer memory is the binding constraint or you have time to tune SGD for a small vision model.

**See also:** [AdamW](#adamw), [Adam Variants (Adamax, NAdam, AMSGrad)](#adam-variants)

**Sources:** Kingma & Ba, *Adam: A Method for Stochastic Optimization* (2015); Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (2019).

<a id="adamw"></a>
### AdamW

**Family:** Training › Optimizers  
**Maturity:** Established  
**Covers:** AdamW, Adam with decoupled weight decay, decoupled weight decay

**What it does:** Applies weight decay directly to the parameters instead of adding it to the gradient before Adam's adaptive scaling, so decay affects every parameter at the rate set by the weight-decay coefficient.

**Improves:** Makes regularization predictable, improves generalization on many tasks, and is the standard optimizer for pretraining and fine-tuning modern Transformers.

**Makes worse:** Still carries Adam's two moment buffers, and decoupled decay must be swept with the learning rate; decaying normalization and bias parameters is often harmful.

**Pros:**
- Weight decay is no longer distorted by Adam's adaptive denominator.
- Strong, well-understood default for large language models.

**Cons:**
- High optimizer-state memory compared with plain SGD.
- No single decay value works for every parameter group and model size.

**Full description:** In classic L2 regularization, a penalty term is added to the loss, which adds `lambda * w` to the gradient. Adam then divides that gradient by its adaptive second moment, so parameters with small gradients can receive weaker decay than intended. AdamW removes the penalty from the gradient and instead multiplies the parameter by `(1 - learning_rate * weight_decay)` at each step. The gradient update and the decay are decoupled. The paper showed better generalization than Adam with L2 regularization on several benchmarks. In practice, apply weight decay to weight matrices and usually not to biases or normalization scales, and tune it alongside the learning rate.

**Use it when:** You train or fine-tune a Transformer or another model with Adam-style updates.

**Avoid it when:** You cannot afford Adam's state memory; consider Adafactor, Shampoo-style methods with sharded state, or SGD.

**See also:** [Adam](#adam), [Schedule-Free Optimizer](#schedule-free-optimizer)

**Sources:** Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (2019); Kingma & Ba, *Adam: A Method for Stochastic Optimization* (2015).

<a id="adam-variants"></a>
### Adam Variants (Adamax, NAdam, AMSGrad)

**Family:** Training › Optimizers  
**Maturity:** Specialized  
**Covers:** Adamax, NAdam, AMSGrad, infinity-norm Adam, Nesterov Adam, adaptive moment estimation variants

**What it does:** Modifies one piece of Adam: Adamax replaces the second-moment estimate with a decaying infinity norm, NAdam adds Nesterov-style momentum, and AMSGrad uses a non-decreasing maximum of past second moments in the denominator.

**Improves:** Each variant targets a weakness of standard Adam: Adamax can be more stable with very large gradients, NAdam can converge faster on some problems, and AMSGrad addresses a theoretical convergence concern with Adam's moving average.

**Makes worse:** All keep Adam-like memory costs and add extra hyperparameters or state; reported gains are task-dependent, and AMSGrad can be slower or worse in practice.

**Pros:**
- Useful alternatives when standard Adam is unstable or converges poorly.
- Small code changes from an Adam implementation.

**Cons:**
- No variant is a universal improvement over Adam.
- Extra state and tuning make comparisons harder.

**Full description:** Adamax replaces the root-mean-square denominator with `u = max(beta2 * u, |g|)`, which corresponds to an infinity norm and avoids division by a rapidly shrinking average. NAdam modifies the momentum term so the update resembles Nesterov accelerated gradient, using the current gradient to adjust the direction before applying the adaptive scale. AMSGrad keeps `v_max = max(v_max, v)` so the denominator never decreases, which fixes a constructed non-convergent case for Adam but can make the effective learning rate decay too far. Modern language-model training mostly uses AdamW, but these variants remain available in major libraries and can help when the default is unstable.

**Use it when:** Standard Adam or AdamW misbehaves and you have a small controlled benchmark to compare alternatives.

**Avoid it when:** You need a proven default; prefer well-tuned AdamW unless you have evidence for a specific variant.

**See also:** [Adam](#adam), [AdamW](#adamw)

**Sources:** Kingma & Ba, *Adam: A Method for Stochastic Optimization* (2015); Dozat, *Incorporating Nesterov Momentum into Adam* (2016); Reddi, Kale & Kumar, *On the Convergence of Adam and Beyond* (2018).

<a id="adafactor"></a>
### Adafactor

**Family:** Training › Optimizers  
**Maturity:** Established  
**Covers:** Adafactor, factorized adaptive optimizer, memory-efficient Adam

**What it does:** Approximates Adam's per-parameter second moment with a factored representation for matrix-shaped weights, cutting optimizer-state memory from one value per weight to row and column statistics.

**Improves:** Makes large-model training and fine-tuning possible with much less state memory, while keeping an adaptive learning rate and optional relative step sizes.

**Makes worse:** The factorization is an approximation, so optimization can differ from Adam; update clipping and relative learning rates need care, and convergence may be less predictable on small or unusual layers.

**Pros:**
- Much smaller optimizer state for large weight matrices.
- Proven in large-scale language-model pretraining.

**Cons:**
- Approximate second moments may lose per-coordinate detail.
- Hyperparameters are less familiar than Adam's defaults.

**Full description:** For a weight matrix of shape `m x n`, full Adam stores `m * n` second-moment values. Adafactor stores row sums and column sums and reconstructs an approximate second moment by combining them. For vectors, it uses a single running statistic. It also avoids storing the first moment in its original form and uses update clipping to control step sizes. The result is a large memory reduction on billion-parameter models. In practice, Adafactor was used for T5 and other large models, and it remains a good option when optimizer memory limits model size. Compare it with AdamW on loss stability and memory before choosing.

**Use it when:** Optimizer state is a major part of your memory budget, especially for huge embedding or projection matrices.

**Avoid it when:** You need exact Adam behavior or the model is small enough that full moment state is cheap.

**See also:** [Adam](#adam), [Shampoo and K-FAC](#shampoo-kfac)

**Sources:** Shazeer & Stern, *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost* (2018); Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (2020).

<a id="lamb-lars"></a>
### LAMB and LARS

**Family:** Training › Optimizers  
**Maturity:** Established  
**Covers:** LAMB, Layer-wise Adaptive Moments optimizer for Batch training, LARS, Layer-wise Adaptive Rate Scaling

**What it does:** Adapts a per-layer trust ratio from the ratio of the parameter norm to the update or gradient norm, allowing much larger batches without making every layer take equally large relative steps.

**Improves:** Enables very large batch training for models such as BERT and ResNet, and can greatly reduce the number of training steps on suitable hardware.

**Makes worse:** Adds per-layer norm calculations and hyperparameters; large-batch training can hurt generalization if the learning rate and batch size are pushed too far, and results are sensitive to weight decay.

**Pros:**
- Makes extreme batch sizes more stable across layers.
- Demonstrated at scales that plain SGD could not handle.

**Cons:**
- Requires large batches and distributed infrastructure to pay off.
- Trust-ratio clipping and weight decay need tuning.

**Full description:** LARS computes a trust ratio per layer from the norm of the weights divided by the norm of the gradient plus weight decay, then multiplies the layer's learning rate by that ratio. Layers with large weights relative to their gradients move more cautiously. LAMB combines the same layer-wise scaling with Adam's adaptive moment estimates. Both were important for pushing ImageNet and BERT training to very large batch sizes. The benefit is mostly throughput: bigger batches use more accelerators efficiently. However, very large batches can reduce final accuracy or require longer training and careful tuning. Layer-wise scaling also adds a dependency on how parameters are grouped.

**Use it when:** You can train with very large global batches on many accelerators and want to keep per-layer step sizes stable.

**Avoid it when:** The batch size is modest or compute is limited; standard AdamW or SGD is simpler and often as good.

**See also:** [SGD with Momentum](#sgd-with-momentum), [Adafactor](#adafactor)

**Sources:** You, Gitman & Ginsburg, *Large Batch Training of Convolutional Networks* (2017); You et al., *Large Batch Optimization for Deep Learning: Training BERT in 76 Minutes* (2020).

<a id="lion"></a>
### Lion

**Family:** Training › Optimizers  
**Maturity:** Research  
**Covers:** Lion, EvoLved Sign Momentum, sign momentum optimizer

**What it does:** Updates each parameter by a fixed-size step in the direction of the sign of a momentum-like combination of the current gradient and a tracked momentum, instead of scaling by gradient magnitude.

**Improves:** Uses less optimizer state than Adam (one momentum buffer rather than two), can be faster in wall-clock time, and was discovered by symbolic program search rather than hand design.

**Makes worse:** The sign step is sensitive to learning rate and weight decay, may converge less smoothly than AdamW, and its harder exploration can hurt fine-tuning or small-batch training.

**Pros:**
- Lower optimizer memory and simpler updates than AdamW.
- Competitive pretraining results with a smaller learning rate and larger weight decay.

**Cons:**
- Requires a new learning-rate and weight-decay sweep.
- Less mature tooling and fewer established recipes than AdamW.

**Full description:** Lion maintains one momentum vector `m`. At each step it forms an update direction from `sign(beta1 * m + (1 - beta1) * g)` and separately applies weight decay. It then updates the momentum with `m = beta2 * m + (1 - beta2) * g`. Because the parameter step depends only on direction, not on gradient magnitude, every coordinate moves by roughly the same distance per step; the learning rate must usually be about three to ten times smaller than AdamW's. Symbolic search found the update rule, and experiments reported competitive results on vision and language tasks. Treat it as a promising alternative when optimizer memory and update cost matter, not as an automatic replacement.

**Use it when:** You want to reduce optimizer memory or test a sign-based update and can afford a fresh hyperparameter sweep.

**Avoid it when:** You need a mature, widely tested recipe or you cannot retune learning rate and weight decay.

**See also:** [AdamW](#adamw), [Muon](#muon)

**Sources:** Chen et al., *Symbolic Discovery of Optimization Algorithms* (2023); Google Research blog on Lion.

<a id="muon"></a>
### Muon

**Family:** Training › Optimizers  
**Maturity:** Research  
**Covers:** Muon, Muon optimizer, Momentum Orthogonalized by Newton-Schulz

**What it does:** Applies momentum to 2D weight matrices and orthogonalizes the update with a Newton-Schulz iteration, so the update has more balanced singular values instead of following raw gradient magnitudes.

**Improves:** Can converge faster than AdamW on hidden-layer matrix weights in language-model training, with strong results reported at billion-parameter scale when paired with a separate AdamW path for embeddings and output layers.

**Makes worse:** Matrix orthogonalization costs extra compute per step, requires a mixed optimizer setup, and does not directly apply to 1D parameters or embeddings; scaling and hyperparameter choices are still an active research area.

**Pros:**
- Better-conditioned matrix updates and faster training in several reported runs.
- Uses momentum state instead of two Adam moments for the matrices it covers.

**Cons:**
- Requires a separate AdamW setup for embeddings, heads, and other parameters.
- Extra Newton-Schulz steps add complexity and compute.

**Full description:** A linear layer's gradient is a matrix. Muon treats that matrix update as a direction to orthogonalize: it computes a momentum buffer, then runs several Newton-Schulz iterations to approximate the nearest orthogonal matrix. Orthogonalized updates spread learning across singular directions, which can reduce interference between features and speed optimization. Muon is usually used only for hidden 2D matrices; embeddings, output heads, and layer norms go to AdamW. Reports of faster pretraining are encouraging, but the method is newer than AdamW and implementations vary. Benchmark it against a well-tuned AdamW baseline on your model shape and batch size.

**Use it when:** You train large Transformers and want to test a faster optimizer for hidden matrices with a team able to tune and maintain it.

**Avoid it when:** You need a single optimizer for all parameters or a stable, off-the-shelf training recipe.

**See also:** [Lion](#lion), [AdamW](#adamw)

**Sources:** Jordan, *Muon: An Optimizer for Hidden Layers in Neural Networks* (2024), Keller Jordan blog; Liu et al., *Muon is Scalable for LLM Training* (2025).

<a id="shampoo-kfac"></a>
### Shampoo and K-FAC

**Family:** Training › Optimizers  
**Maturity:** Research  
**Covers:** Shampoo, K-FAC, Kronecker-factored approximate curvature, preconditioned stochastic gradient, second-order optimizers

**What it does:** Uses matrix or tensor statistics to precondition gradients, effectively rescaling directions according to curvature or covariance so that poorly conditioned problems take more informed steps.

**Improves:** Can converge in fewer iterations than first-order methods on some architectures by accounting for interactions between parameters.

**Makes worse:** Second-order statistics are expensive to store and invert; approximations add complexity, and the wall-clock gain can disappear on hardware where matrix inversions or preconditioning are not efficiently implemented.

**Pros:**
- Uses curvature information that Adam-style diagonal scaling ignores.
- Can greatly reduce iterations on ill-conditioned problems.

**Cons:**
- High memory and computation per step.
- Implementation and distributed-training support are complex.

**Full description:** Shampoo maintains preconditioner matrices for the rows and columns of a weight matrix and applies them to the gradient, approximating a full-matrix adaptive update. K-FAC approximates the Fisher information matrix as a Kronecker product of layer-wise factors and uses an inverse to precondition the gradient. Both are second-order or quasi-second-order methods: they try to account for how changing one parameter affects the loss along other directions. On small or medium models they can converge much faster per step, but each step costs more and storing the preconditioners can be large. Recent work such as SOAP combines Shampoo-style preconditioning with Adam's eigenbasis to make second-order ideas more practical at language-model scale.

**Use it when:** You have a compute setting where fewer, better-conditioned iterations matter and engineering support for the preconditioner is available.

**Avoid it when:** Memory and step time are tight, or a well-tuned AdamW already trains reliably; do not assume fewer steps means lower total cost.

**See also:** [Sophia and SOAP](#sophia-soap), [Adafactor](#adafactor)

**Sources:** Gupta, Koren & Singer, *Shampoo: Preconditioned Stochastic Tensor Optimization* (2018); Martens & Grosse, *Optimizing Neural Networks with Kronecker-factored Approximate Curvature* (2015).

<a id="sophia-soap"></a>
### Sophia and SOAP

**Family:** Training › Optimizers  
**Maturity:** Research  
**Covers:** Sophia, second-order clipped stochastic optimization, SOAP, Shampoo with Adam in eigenbasis

**What it does:** Sophia estimates a diagonal curvature quantity to clip and scale each coordinate's update; SOAP runs Adam in the eigenbasis produced by a Shampoo-style preconditioner, combining adaptive moments with matrix-aware scaling.

**Improves:** Both aim to reach the convergence of second-order methods with more practical memory and compute, and reported experiments show faster language-model pretraining than strong AdamW baselines.

**Makes worse:** Both need extra estimators or preconditioner computation, are newer and less widely validated, and can be sensitive to clipping or update-scale choices; reported speedups depend on hardware and implementation.

**Pros:**
- Bring curvature-aware ideas closer to practical large-model training.
- SOAP can build on existing Shampoo infrastructure and often improves stability.

**Cons:**
- More complexity than AdamW and less production experience.
- Step-time overhead can erase theoretical iteration gains.

**Full description:** Sophia uses a lightweight estimate of the Hessian diagonal, updated with a Gauss-Newton-style expression, and clips each parameter's update to prevent a few coordinates with unreliable curvature estimates from dominating. Its update has a fixed-scale sign-like form after clipping. SOAP observes that Shampoo's gradient preconditioning can be viewed as running Adam in a rotated basis: it maintains a Shampoo preconditioner, rotates gradients into its eigenbasis, runs Adam there, and rotates updates back. This gives SOAP the benefits of matrix preconditioning while keeping Adam's familiar moment scaling. Both are active research directions; compare training loss, wall-clock time, memory, and final model quality on your own workload.

**Use it when:** You train large models with a strong engineering team and want to test whether curvature-aware updates reduce total pretraining cost.

**Avoid it when:** You need a simple, stable default or your hardware cannot exploit the extra matrix work.

**See also:** [Shampoo and K-FAC](#shampoo-kfac), [Adam](#adam)

**Sources:** Liu, Li, Hall, Liang & Ma, *Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training* (2023); Vyas, Morwani, Zhao, Shapira, Brandt & Boaz, *SOAP: Improving and Stabilizing Shampoo using Adam* (2024).

<a id="schedule-free-optimizer"></a>
### Schedule-Free Optimizer

**Family:** Training › Optimizers  
**Maturity:** Research  
**Covers:** schedule-free optimizer, schedule-free AdamW, schedule-free learning

**What it does:** Changes the optimizer state update so that a separate learning-rate warmup and decay schedule is not needed; the iterates are averaged by the optimizer in a way designed to give both fast early progress and good final convergence.

**Improves:** Removes a large hyperparameter search over when to decay the learning rate and can match tuned schedules on some workloads.

**Makes worse:** The method changes evaluation semantics because the evaluated weights are not the same as the raw optimization iterates, and it is newer and less tested at extreme scale; per-step overhead and tuning of the averaging rule remain.

**Pros:**
- Removes schedule tuning from training runs.
- Reported to remain competitive across different training lengths.

**Cons:**
- Adds subtle state logic and evaluation requirements.
- Limited independent evidence at the largest scales.

**Full description:** Standard training uses a learning-rate schedule that warms up, holds, and decays, and the best decay timing depends on the total training horizon. Schedule-free methods fold this behavior into an interpolation between a gradient-descent iterate and an averaged sequence. The optimizer maintains an additional point and evaluates the averaged sequence, which is designed to preserve early progress while converging well later. In practice, you must use the optimizer's evaluation weights for validation and checkpointing, not the raw update buffer. The approach is promising because it reduces tuning burden, but it changes the familiar training recipe and needs careful comparison with a tuned cosine or WSD schedule.

**Use it when:** You want to avoid tuning the decay horizon and can adopt the optimizer's evaluation and checkpointing rules.

**Avoid it when:** Your infrastructure assumes standard optimizer state and schedules, or you need a thoroughly established default.

**See also:** [SGD with Momentum](#sgd-with-momentum), [Cosine Decay and Cosine Restarts](#cosine-decay-restarts)

**Sources:** Defazio, Cutkosky, Mehta & Mishchenko, *The Road Less Scheduled* (2024); PyTorch documentation on schedule-free optimizers.

<a id="ftrl"></a>
### FTRL

**Family:** Training › Optimizers  
**Maturity:** Established  
**Covers:** FTRL, Follow-the-Regularized-Leader, follow the regularized leader, FTRL-Proximal

**What it does:** Chooses the next parameters by minimizing the cumulative loss over all past gradients plus a regularization term, rather than simply moving opposite the latest mini-batch gradient.

**Improves:** Works very well for very large sparse linear models, such as click prediction and recommendation, where each feature appears rarely and per-feature adaptive scaling is useful.

**Makes worse:** The original form can accumulate enormous state, so practical variants use history truncation; it is rarely used for dense deep networks where Adam-style optimizers dominate.

**Pros:**
- Strong theoretical grounding and excellent results on sparse logistic models.
- Handles rare features with adaptive per-coordinate behavior.

**Cons:**
- State can grow with the number of past gradients unless truncated.
- Not a natural fit for dense Transformer training.

**Full description:** FTRL is an online convex optimization algorithm. At each round it selects the parameter vector that would have performed best on all past rounds with a regularizer, which can be solved efficiently for sparse linear models through accumulated gradient statistics. FTRL-Proximal adds lazy-style updates so that only features present in a batch need work. With L1 regularization it produces sparse models, and with L2 it behaves like an adaptive online learner. It was used at industrial scale in ad click prediction. The core idea is that retaining enough past-gradient information lets the optimizer make better per-coordinate decisions than a single step; for dense networks, AdamW and similar methods capture some of this with less special-case engineering.

**Use it when:** You train a very sparse linear model, factorization machine, or online ranking system with high-dimensional categorical features.

**Avoid it when:** You train a dense neural network; use AdamW, SGD with momentum, or a modern adaptive optimizer.

**See also:** [Adagrad, Adadelta, and RMSProp](#adagrad-adadelta-rmsprop), [Stochastic Gradient Descent (SGD)](#stochastic-gradient-descent)

**Sources:** McMahan et al., *Ad Click Prediction: A View from the Trenches* (2013); Shalev-Shwartz & Singer, *Online Learning: A Comprehensive Introduction* (2011).

<a id="multi-optimizer-training"></a>
### Multi-Optimizer Training

**Family:** Training › Optimizers  
**Maturity:** Specialized  
**Covers:** multi-optimizer training, parameter-group optimizers, mixed optimizers

**What it does:** Uses different optimizers, learning rates, weight decays, or update rules for different groups of parameters, such as embeddings, hidden matrices, normalization scales, and output heads.

**Improves:** Lets each parameter type get an appropriate step size and memory trade-off; for example, Muon on hidden matrices with AdamW on embeddings and heads, or no weight decay on normalization weights.

**Makes worse:** Adds configuration and tuning complexity, can hide interactions between groups, and requires careful checkpointing and distributed synchronization because state differs across groups.

**Pros:**
- Matches update rules to parameter geometry.
- Can reduce memory or improve convergence compared with one rule for everything.

**Cons:**
- More hyperparameters and code paths to test.
- Harder to reproduce and debug across training frameworks.

**Full description:** A model is not one uniform tensor. Embedding tables are sparse and huge, layer-normalization scales are one-dimensional, attention and MLP weights are matrices, and the output head may be tied to the embedding. Using one learning rate and one optimizer for all of them can be suboptimal. Frameworks therefore allow parameter groups with separate hyperparameters, and research optimizers such as Muon assign specific optimizers to specific shapes. Multi-optimizer training can also mean running two optimizers on disjoint parameter sets, not two optimizers on the same weights. The risk is that an improvement on one group can be masked by a regression on another; log per-group update norms and ablate group assignments.

**Use it when:** You have a model with qualitatively different parameter types or an optimizer known to work best on one tensor shape.

**Avoid it when:** A single tuned optimizer already trains reliably and you cannot evaluate each group's effect.

**See also:** [Muon](#muon), [AdamW](#adamw)

**Sources:** PyTorch documentation on per-parameter optimizer options; Jordan, *Muon: An Optimizer for Hidden Layers in Neural Networks* (2024).

<a id="constant-learning-rate"></a>
### Constant Learning Rate

**Family:** Training › Schedules  
**Maturity:** Established  
**Covers:** constant learning rate, fixed learning rate, constant step size

**What it does:** Keeps the optimizer's step size fixed for the whole training run, with no warmup, decay, or restart.

**Improves:** Makes training simple to reason about and is a useful baseline when debugging a new optimizer, dataset, or architecture.

**Makes worse:** Usually gives worse final quality than a warmup-and-decay schedule because large steps late in training keep the model bouncing around a good region instead of settling into it.

**Pros:**
- No schedule hyperparameters or timing logic.
- Easy to compare runs and diagnose optimizer bugs.

**Cons:**
- Late-training noise and instability are common.
- Large initial steps may diverge without warmup.

**Full description:** A constant learning rate is the simplest schedule: every optimizer step uses the same `eta`. It can work when the model is small, training is short, or the optimizer has its own internal step-size adaptation. For large models, however, the optimal rate early in training is usually different from the optimal rate late. A rate large enough to learn quickly can cause the loss to oscillate near the end, while a small rate makes early progress painfully slow. Constant rates are common in research ablations and when fine-tuning a small adapter, but most large pretraining runs use warmup followed by decay. Always test a constant-rate baseline before crediting a more complex schedule for an improvement.

**Use it when:** You debug a new training setup or run a short, small-scale experiment where schedule shape is not the variable under study.

**Avoid it when:** You train a large model for many steps and care about final quality; use warmup and decay.

**See also:** [Linear Warmup](#linear-warmup), [Decay Schedules: Linear, Exponential, Polynomial, and Step](#decay-schedules)

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 8; Loshchilov & Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts* (2017).

<a id="linear-warmup"></a>
### Linear Warmup

**Family:** Training › Schedules  
**Maturity:** Established  
**Covers:** linear warmup, learning-rate warmup, gradual warmup, warmup steps

**What it does:** Starts the learning rate near zero and increases it linearly over a set number of steps until it reaches the peak value.

**Improves:** Stabilizes early training when gradients are large or poorly estimated, especially with large batches and adaptive optimizers, and prevents the first few noisy updates from wrecking initialization.

**Makes worse:** Spends early steps learning slowly and adds a schedule hyperparameter; warmup that is too long wastes compute, and warmup cannot fix a fundamentally bad architecture or data pipeline.

**Pros:**
- Prevents early divergence in large-batch and Transformer training.
- Easy to implement and broadly compatible.

**Cons:**
- Needs tuning; the right length depends on model, batch size, and optimizer.
- Too much warmup leaves the model undertrained for short runs.

**Full description:** Early in training, activation statistics and adaptive optimizer moments are not yet stable. A large learning rate at that moment can push weights into a poor region or cause loss spikes. Linear warmup sets `eta_t = eta_max * t / T_warmup` for the first `T_warmup` steps. After warmup, a decay phase takes over. The technique became standard with large-batch ResNet training and is nearly universal for Transformers. Warmup length often scales with batch size or total training steps; some modern recipes use only a small number of warmup steps, while others use thousands. Monitor gradient norms and loss spikes to choose it, rather than copying a value from another model.

**Use it when:** You begin a run with a large peak learning rate, a large batch, or a Transformer that is unstable in the first steps.

**Avoid it when:** You use a very short run or a tiny learning rate where early stability is not a problem; warmup would only slow progress.

**See also:** [Cosine Decay and Cosine Restarts](#cosine-decay-restarts), [Warmup-Stable-Decay (WSD)](#warmup-stable-decay)

**Sources:** Goyal et al., *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour* (2017); Loshchilov & Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts* (2017).

<a id="decay-schedules"></a>
### Decay Schedules: Linear, Exponential, Polynomial, and Step

**Family:** Training › Schedules  
**Maturity:** Established  
**Covers:** linear decay, exponential decay, polynomial decay, step decay, learning-rate decay, learning-rate annealing

**What it does:** Reduces the learning rate over training according to a chosen rule: a straight line, a geometric factor, a polynomial curve, or sudden drops at fixed milestones.

**Improves:** Lowers late-training noise, helps the model settle into a better minimum, and can improve final quality when the early rate is tuned for fast progress.

**Makes worse:** Adds schedule hyperparameters and can decay too early or too late; step decay creates jumps that may destabilize training, and exponential decay may shrink the rate so far that learning stops.

**Pros:**
- Simple ways to balance fast early learning with careful late updates.
- Step decay is easy to schedule at known training milestones.

**Cons:**
- Performance depends on the decay shape and timing.
- Fixed schedules cannot adapt to the actual optimization trajectory.

**Full description:** Learning-rate decay is one of the oldest training controls. Linear decay subtracts a fixed amount per step until a minimum rate. Exponential decay multiplies the rate by a factor at each interval. Polynomial decay follows a power curve, often with a chosen exponent and final floor. Step decay holds the rate constant and drops it by a factor at set epochs. These schedules assume that early steps need exploration and late steps need fine adjustment. In modern large-model training, cosine decay and warmup-stable-decay are more common, but linear and step schedules remain useful for small models and fine-tuning. Plot the actual rate against the loss; a close match between loss plateaus and schedule drops can indicate that the schedule is controlling progress.

**Use it when:** You have a known training horizon and want a simple decay rule, especially for smaller models or fine-tuning.

**Avoid it when:** Training length is unknown or changes often; use a schedule designed for flexible horizons such as WSD or a schedule-free method.

**See also:** [Linear Warmup](#linear-warmup), [Cosine Decay and Cosine Restarts](#cosine-decay-restarts)

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 8; He, Zhang, Ren & Sun, *Deep Residual Learning for Image Recognition* (2016); Loshchilov & Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts* (2017).

<a id="cosine-decay-restarts"></a>
### Cosine Decay and Cosine Restarts

**Family:** Training › Schedules  
**Maturity:** Established  
**Covers:** cosine decay, cosine annealing, cosine learning-rate schedule, cosine restarts, SGDR, stochastic gradient descent with warm restarts, cosine annealing with warm restarts

**What it does:** Decays the learning rate along a cosine curve from a high value to near zero; cosine restarts periodically reset it to a higher value and begin a new cycle.

**Improves:** Gives smooth annealing that often improves final accuracy, and restarts can escape sharp minima and explore new regions without restarting the whole training run.

**Makes worse:** The decay horizon must be chosen in advance for a single cosine cycle; restarts can cause temporary loss spikes, and the cycle length adds another hyperparameter.

**Pros:**
- Smooth, well-tested schedule for Transformers and vision models.
- Restarts can improve ensembling and exploration in some settings.

**Cons:**
- A single cycle assumes you know when training will end.
- Restart timing is sensitive and can waste late training budget.

**Full description:** In cosine decay, the learning rate follows `eta_t = eta_min + 0.5 * (eta_max - eta_min) * (1 + cos(pi * t / T))`, optionally after linear warmup. It stays high early, falls quickly in the middle, and flattens near zero at the end. Restarts, introduced in SGDR, divide training into cycles: each cycle decays from a peak rate, then jumps back to a peak and decays again, often with a longer cycle each time. Snapshot ensembling can use the models saved at cycle minima. The schedule is standard for language-model pretraining and fine-tuning. If the total token budget is uncertain or you may extend training, warmup-stable-decay or schedule-free optimizers may fit better.

**Use it when:** You know the training horizon and want a strong, widely used schedule for a Transformer or vision model.

**Avoid it when:** You expect to extend training repeatedly, since a completed cosine cycle leaves little room for new progress without a restart or schedule change.

**See also:** [Decay Schedules: Linear, Exponential, Polynomial, and Step](#decay-schedules), [Warmup-Stable-Decay (WSD)](#warmup-stable-decay)

**Sources:** Loshchilov & Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts* (2017); Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (2019).

<a id="one-cycle-policy"></a>
### One-Cycle Policy

**Family:** Training › Schedules  
**Maturity:** Specialized  
**Covers:** one-cycle policy, 1cycle policy, one-cycle learning rate schedule, super-convergence

**What it does:** Runs a single cycle in which the learning rate rises from a low value to a high peak and then decays, while momentum usually moves in the opposite direction, all within one training run.

**Improves:** Can train some networks much faster than a conventional constant schedule and reach good accuracy in fewer epochs, especially with large maximum learning rates.

**Makes worse:** The high peak can cause divergence or poor final quality if the model, batch size, or optimizer is not suited to it; it assumes a known total epoch budget and is less common for huge language models.

**Pros:**
- Can deliver large speedups on suitable vision and small-model tasks.
- Simple closed-form schedule with a clear exploration-to-annealing arc.

**Cons:**
- Sensitive to the chosen peak rate.
- Not well studied for modern large-scale Transformer pretraining.

**Full description:** Popularized by Leslie Smith, the one-cycle policy typically starts below the final learning rate, increases to a high peak around the middle of training, then decays to a low value. Momentum often varies inversely, falling as the learning rate rises. The high peak acts as exploration, while the long decay fine-tunes. In the original experiments, this allowed some networks to train in far fewer epochs, a result called super-convergence. The risk is that an aggressive peak destabilizes models that are not batch-normalized or have not been tuned. Good practice is to run a learning-rate sweep to find the maximum stable rate, then compare wall-clock time and final accuracy against a standard schedule.

**Use it when:** You train a small or medium model with a fixed epoch budget and want to test faster convergence.

**Avoid it when:** You pretrain a large language model, cannot risk a spike, or need a schedule that extends easily.

**See also:** [Cyclical Learning Rate](#cyclical-learning-rate), [Cosine Decay and Cosine Restarts](#cosine-decay-restarts)

**Sources:** Smith, *A Disciplined Approach to Neural Network Hyper-Parameters: Part 1* (2018); Smith & Topin, *Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates* (2019).

<a id="cyclical-learning-rate"></a>
### Cyclical Learning Rate

**Family:** Training › Schedules  
**Maturity:** Specialized  
**Covers:** cyclical learning rate, CLR, triangular learning rate, cyclical learning rate policy

**What it does:** Moves the learning rate up and down between a lower and upper bound on a fixed cycle, often in a triangular or sinusoidal pattern, instead of only decaying it.

**Improves:** Lets the optimizer repeatedly explore at higher rates and refine at lower rates; can reduce the need to tune an exact decay schedule and sometimes improves accuracy on small datasets.

**Makes worse:** Recurrent increases can cause loss spikes, the bounds and cycle length must be tuned, and the idea is less established for billion-parameter pretraining.

**Pros:**
- Periodically escapes sharp or poor regions.
- Can perform well without a carefully timed decay horizon.

**Cons:**
- Adds three hyperparameters: minimum rate, maximum rate, and cycle length.
- Spikes make training less predictable.

**Full description:** A cyclical schedule moves the learning rate between `base_lr` and `max_lr` for a set number of steps per cycle. A triangular cycle rises linearly then falls; other variants use cosine or exponential shapes. The idea is that a high rate explores and a low rate exploits, and repeating this cycle can find better minima. Smith's work also showed that the method can reduce the need for a finely tuned constant rate. Like one-cycle training, it is most common in vision and smaller models. In modern large-language-model training, a stable decay or WSD schedule is usually preferred because cycles can destabilize long runs.

**Use it when:** You train a small or medium model and want a simple schedule that explores while still annealing within each cycle.

**Avoid it when:** You cannot tolerate periodic loss spikes or you train a large model with a well-established decay recipe.

**See also:** [One-Cycle Policy](#one-cycle-policy), [Constant Learning Rate](#constant-learning-rate)

**Sources:** Smith, *Cyclical Learning Rates for Training Neural Networks* (2017); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="warmup-stable-decay"></a>
### Warmup-Stable-Decay (WSD)

**Family:** Training › Schedules  
**Maturity:** Established  
**Covers:** Warmup-Stable-Decay, WSD schedule, warmup-stable-decay learning rate, trapezoidal schedule, cooldown phase

**What it does:** Warms the learning rate up to a plateau, holds it constant for most of training, then decays it over a relatively short cooldown at the end.

**Improves:** Keeps early and middle training flexible, supports extending a run or branching from a checkpoint, and can match cosine schedules while requiring less knowledge of the final training horizon.

**Makes worse:** Needs a deliberate cooldown phase for best final quality; if training is extended without a new cooldown, final metrics may lag. The stable phase can produce checkpoints that are not yet annealed, so evaluation requires a decay branch.

**Pros:**
- Easier to extend or reuse a long stable-pretraining run.
- Can produce multiple decayed models from one branch for comparison.

**Cons:**
- Final cooldown must be scheduled and tuned.
- Unannealed checkpoints are not directly comparable to fully decayed ones.

**Full description:** WSD divides training into three phases: a short linear warmup, a long stable plateau at or near the peak rate, and a final decay or cooldown. The plateau keeps learning fast and makes the total horizon less rigid: you can keep training, branch from the plateau, or decay for different numbers of steps. The cooldown can use linear, cosine, or another decay shape. Recent work on compute-optimal and extendable training has made WSD popular for large language models. If your evaluation uses a plateau checkpoint without cooldown, its loss may be higher than a cosine run at the same token count; always report which phase produced the model.

**Use it when:** You may extend training, want to branch multiple runs from one checkpoint, or need a schedule that separates fast pretraining from final annealing.

**Avoid it when:** You have a fixed training budget and no need to branch, in which case a cosine decay may be simpler.

**See also:** [Cosine Decay and Cosine Restarts](#cosine-decay-restarts), [Linear Warmup](#linear-warmup)

**Sources:** Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* (2024); Hu et al., *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies* (2024).

<a id="gradient-noise-injection"></a>
### Gradient Noise Injection

**Family:** Training › Optimization dynamics  
**Maturity:** Specialized  
**Covers:** gradient noise injection, noisy gradients, annealed gradient noise, gradient Gaussian noise

**What it does:** Adds random noise, often Gaussian and annealed over time, to gradients or updates during training.

**Improves:** Can help optimization escape sharp minima or saddle regions, acting as a regularizer and sometimes improving generalization on small or medium models.

**Makes worse:** Too much noise slows convergence or destabilizes training, adds another hyperparameter, and large-batch training already has different noise properties; benefit is inconsistent across model sizes.

**Pros:**
- Cheap and compatible with any gradient-based optimizer.
- Noise magnitude can be decayed as training progresses.

**Cons:**
- Gains are task-dependent and can vanish at scale.
- Interacts with batch size and clipping, making tuning harder.

**Full description:** Gradient noise injection adds `N(0, sigma_t^2)` to the gradient or parameter update, with `sigma_t` usually decreasing over training. The idea is related to stochastic gradient Langevin dynamics and to the observation that noise in small-batch SGD can help generalization. Early in training, noise may help explore; late in training, it should shrink so the model can settle. Neelakantan et al. reported that adding annealed Gaussian noise helped very deep networks train better on several tasks. In modern practice, if a model is unstable, check data quality, normalization, and learning rate first; noise injection is a secondary tuning knob, not a fix for a broken objective.

**Use it when:** You train a small model, suspect sharp-minimum overfitting, and have the budget to test noise magnitude and decay.

**Avoid it when:** Training is already noisy from small batches or the model is unstable; extra noise may make optimization worse.

**See also:** [SGD with Momentum](#sgd-with-momentum), [Stochastic Gradient Descent (SGD)](#stochastic-gradient-descent)

**Sources:** Neelakantan, Vilnis, Le, Sutskever, Kaiser & Kurach, *Adding Gradient Noise Improves Learning for Very Deep Networks* (2015); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="weight-averaging"></a>
### Exponential Moving Average and SWA Weights

**Family:** Training › Weight averaging  
**Maturity:** Established  
**Covers:** exponential moving average weights, EMA weights, stochastic weight averaging, SWA, weight averaging

**What it does:** Maintains or computes a smoothed version of model weights: EMA keeps a running decayed average of parameters across steps, while SWA averages weights from several later checkpoints.

**Improves:** Reduces variance in predictions, often improves generalization and calibration, and costs no extra inference time because the averaged weights form one normal model.

**Makes worse:** EMA adds a second copy of the weights; SWA needs a suitable learning-rate schedule and checkpoint collection; averaging weights from very different models or modes can produce a worse model than any component.

**Pros:**
- Smooths noisy training and can improve final accuracy for free at inference.
- EMA is simple to add and often stabilizes evaluation metrics.

**Cons:**
- Extra memory or storage is required.
- The averaging weights and timing must be tuned.

**Full description:** EMA updates `theta_ema = decay * theta_ema + (1 - decay) * theta` after each step, so it tracks a slow-moving version of the parameters. It is common in diffusion models and self-supervised learning. SWA instead averages parameters from multiple checkpoints near the end of training, often with a cyclical or constant learning rate. Averaging works best when the weights lie in the same basin and can be connected by a low-loss path; averaging across different basins can fail. Both methods produce a single model, unlike an ensemble, so they add no inference cost. Use them when weight noise is hurting evaluation or when you want a simple robustness boost.

**Use it when:** Your validation metric is noisy or you want better generalization without changing the architecture or paying for an ensemble.

**Avoid it when:** Weights from different runs or training phases may sit in different basins; average only when you can verify connectivity and performance.

**See also:** [Stochastic Gradient Descent (SGD)](#stochastic-gradient-descent), [Early Stopping](#early-stopping)

**Sources:** Polyak & Juditsky, *Acceleration of Stochastic Approximation by Averaging* (1992); Izmailov, Podoprikhin, Garipov, Vetrov & Wilson, *Averaging Weights Leads to Wider Optima and Better Generalization* (2018).

<a id="early-stopping"></a>
### Early Stopping

**Family:** Training › Training control  
**Maturity:** Established  
**Covers:** early stopping, patience-based stopping, validation-based stopping, stop when validation stops improving

**What it does:** Monitors a validation metric during training and stops when it has not improved for a chosen number of checks, then typically restores the best checkpoint.

**Improves:** Prevents overfitting, saves compute on runs that have plateaued, and gives a simple model-selection rule without changing the loss function.

**Makes worse:** Needs a trustworthy validation set that matches deployment, makes training length data-dependent, and can stop too early on noisy metrics or too late on large models where gains appear after apparent plateaus.

**Pros:**
- Simple and effective regularization for small and medium models.
- Saves compute and selects a checkpoint automatically.

**Cons:**
- Validation noise and patience settings can cause premature stopping.
- Large-model loss curves may improve long after a short patience window would stop.

**Full description:** Early stopping divides data into training and validation sets, evaluates the model every `N` steps, and tracks the best value of a chosen metric such as validation loss or accuracy. If the metric fails to improve for `patience` evaluations, training stops and the best weights are restored. This limits overfitting because the model stops before it memorizes training noise. The method assumes the validation set represents the target distribution and is large enough to reduce noise. With large language models pretraining, validation loss often follows a smooth power law, and early stopping based on small validation slices can be misleading; train for a planned budget and use separate evals. For fine-tuning, early stopping is a standard guard against overfitting.

**Use it when:** You fine-tune a model, have a representative validation set, and want a simple overfitting guard.

**Avoid it when:** Validation data is tiny, noisy, or leaked into training, or when training follows a long predictable scaling curve that needs the full budget.

**See also:** [Weight Averaging](#weight-averaging), [Curriculum Learning](#curriculum-learning)

**Sources:** Prechelt, *Early Stopping — But When?* (1998); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 7.

<a id="curriculum-learning"></a>
### Curriculum Learning

**Family:** Training › Data ordering  
**Maturity:** Established  
**Covers:** curriculum learning, data curriculum, self-paced learning, easy-to-hard training, curriculum ordering

**What it does:** Controls the order or mixture of training examples, starting with easier, shorter, or more general data and introducing harder or more specialized data later; self-paced variants let the learner choose examples based on current loss.

**Improves:** Can speed early learning, stabilize training, and improve final performance when the task has a meaningful difficulty order or when data domains need a deliberate schedule.

**Makes worse:** Introduces another schedule to tune; a bad ordering can bias the model, hide hard cases until late, or make results depend on a subjective definition of difficulty.

**Pros:**
- Uses early compute on examples that produce useful gradients.
- Data-curriculum control is valuable when mixing domains, lengths, or quality levels.

**Cons:**
- Difficulty is hard to define and may change during training.
- Early easy-only training can create biases that are hard to undo.

**Full description:** Curriculum learning borrows from education: teach simpler examples first, then harder ones. In practice, "easy" may mean shorter sequences, lower loss, cleaner labels, or earlier data. Self-paced learning adds a difficulty threshold or per-example weight that adapts to the learner's current loss, so examples enter training when the model is ready. A data curriculum controls domain mixtures over pretraining, for example increasing code and math data later or moving from short to long contexts. Curriculum ordering can speed convergence, but it can also skew the training distribution and make evaluation harder to compare across runs. If you use one, define difficulty explicitly, preserve enough broad data throughout, and compare against a shuffled baseline with the same compute.

**Use it when:** Data has a clear difficulty or length structure, or you need a deliberate schedule for mixing domains and context lengths.

**Avoid it when:** You cannot define difficulty reliably or the shuffled baseline is equally good; do not use a curriculum to hide hard examples.

**See also:** [Early Stopping](#early-stopping), [Online Learning](#online-learning)

**Sources:** Bengio, Louradour, Collobert & Weston, *Curriculum Learning* (2009); Kumar, Packer & Koller, *Self-Paced Learning for Latent Variable Models* (2010); Soviany et al., *Curriculum Learning: A Survey* (2021).

<a id="mean-squared-error"></a>
### Mean Squared Error (MSE)

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** mean squared error, MSE, L2 loss, squared error loss

**What it does:** Penalizes the average squared difference between each prediction and its target, producing a smooth loss that grows quickly for large errors.

**Improves:** Gives a simple, differentiable objective for regression, encourages the model to predict the conditional mean under standard assumptions, and is easy to optimize with gradient descent.

**Makes worse:** Large errors dominate the gradient, so outliers can pull predictions too far; squaring also punishes large deviations heavily when the target contains noisy extreme values.

**Pros:**
- Smooth gradients and a clear probabilistic interpretation under Gaussian noise.
- Closed-form solutions exist for linear models.

**Cons:**
- Sensitive to outliers and label noise.
- Predicts the mean, which may not be the best point estimate for skewed or asymmetric costs.

**Full description:** For a prediction `y_hat` and target `y`, squared error is `(y_hat - y)^2`, and MSE averages this over examples or output dimensions. Minimizing MSE estimates the conditional mean when the model is flexible enough. The gradient with respect to the prediction is proportional to the error, so large mistakes receive large updates. This is helpful when large errors are genuinely important, but harmful when outliers are noise. Alternatives include mean absolute error for a conditional median, Huber loss for a robust compromise, and quantile losses when the cost is asymmetric. MSE remains the default regression loss in many scientific, vision, and audio reconstruction tasks.

**Use it when:** Targets are continuous, noise is roughly symmetric, and large errors should dominate the penalty.

**Avoid it when:** Targets have heavy-tailed outliers or you need a median or interval forecast; use MAE, Huber, or quantile loss.

**See also:** [Mean Absolute Error (MAE)](#mean-absolute-error), [Huber Loss](#huber-loss)

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 6; Bishop, *Pattern Recognition and Machine Learning* (2006), chapter 3.

<a id="mean-absolute-error"></a>
### Mean Absolute Error (MAE)

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** mean absolute error, MAE, L1 loss, absolute error loss

**What it does:** Penalizes the average absolute difference between each prediction and its target, growing linearly with the error size.

**Improves:** Is more robust to outliers than squared error, estimates the conditional median under suitable assumptions, and keeps gradients bounded away from zero.

**Makes worse:** Has a non-smooth point at zero, which complicates some optimizers and can make convergence slower near the optimum; for large errors, its constant-magnitude gradient may be too weak.

**Pros:**
- Less distorted by outliers and noisy extreme targets.
- Naturally targets a median prediction.

**Cons:**
- Gradient discontinuity at zero requires subgradients or smoothing.
- Can underweight large but real errors compared with MSE.

**Full description:** Absolute error is `|y_hat - y|`. Averaged over examples it gives MAE, also called L1 loss. Its gradient with respect to the prediction is plus or minus one depending on the sign of the error, so every non-zero error gets the same gradient magnitude. This makes it robust when some targets are outliers, because those outliers cannot dominate as strongly as under squared error. The downside is that the gradient does not shrink smoothly to zero, and at a perfect prediction the derivative is undefined, so implementations use a subgradient. In practice, MAE can train more slowly than MSE; Huber loss is often used to combine quadratic behavior near zero with linear behavior for large errors.

**Use it when:** The target has outliers or heavy tails, or the business cost is proportional to absolute error.

**Avoid it when:** You need smooth gradients near zero or large errors must receive stronger penalties; use MSE or Huber.

**See also:** [Mean Squared Error (MSE)](#mean-squared-error), [Huber Loss](#huber-loss)

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016); Bishop, *Pattern Recognition and Machine Learning* (2006).

<a id="huber-loss"></a>
### Huber Loss

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** Huber loss, smooth L1 loss, robust regression loss, Huber loss function

**What it does:** Acts like squared error for small errors and like absolute error for large errors, using a threshold `delta` to switch between the two regimes.

**Improves:** Combines smooth, strong gradients near the optimum with robustness to outliers and label noise far from the target.

**Makes worse:** Adds a threshold hyperparameter, is less sensitive than MSE to genuinely large errors that should be corrected, and its scale depends on how `delta` is set relative to target units.

**Pros:**
- Robust to outliers without giving up smooth gradients near zero.
- Widely available as `SmoothL1Loss` or `HuberLoss` in major libraries.

**Cons:**
- `delta` must be tuned or scaled to the target.
- Not ideal when very large errors are the most important failures.

**Full description:** Huber loss is quadratic when `|error| <= delta` and linear when `|error| > delta`: `0.5 * e^2` inside the threshold and `delta * (|e| - 0.5 * delta)` outside. Its gradient is continuous at the boundary, so optimization is smoother than MAE. The threshold sets where the loss stops growing quadratically. In object detection, the related smooth L1 loss is common for bounding-box regression. In noisy regression tasks, Huber is a safe default when a few bad targets could otherwise distort the model. Choose `delta` from the noise scale you expect: too small makes the loss mostly linear, too large makes it essentially MSE.

**Use it when:** You want a robust regression loss but still need smooth gradients near the target.

**Avoid it when:** Outliers are real signals that must dominate the fit, or when you can clean labels instead of tuning a robustness threshold.

**See also:** [Mean Squared Error (MSE)](#mean-squared-error), [Mean Absolute Error (MAE)](#mean-absolute-error)

**Sources:** Huber, *Robust Estimation of a Location Parameter* (1964); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="cross-entropy-loss"></a>
### Cross-Entropy and Negative Log-Likelihood

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** cross-entropy loss, categorical cross-entropy, negative log-likelihood, NLL, log loss, softmax cross-entropy

**What it does:** Measures how much probability a model assigns to the correct class or next token by taking the negative log of that probability, often after a softmax over logits.

**Improves:** Gives a proper scoring rule that strongly penalizes confident wrong predictions, produces gradients proportional to prediction error, and is the standard objective for classification and language modeling.

**Makes worse:** Unbounded loss for confident mistakes makes it sensitive to label noise and outliers; class imbalance can let frequent classes dominate; and the standard softmax couples all class probabilities.

**Pros:**
- The default, well-understood objective for classification and next-token prediction.
- Optimizes calibrated class probabilities when the model is well specified.

**Cons:**
- Noisy labels can produce enormous gradients.
- Imbalanced data often needs weighting, resampling, or a different loss.

**Full description:** For a target class `c`, categorical cross-entropy is `-log p(c)`, where `p` comes from a softmax over logits. Averaged over examples, it equals the negative log-likelihood of the observed labels. In language modeling, each next token is a class, so the loss averages `-log p(token_t | context)`. The gradient with respect to logits is simply `p - one_hot(c)`, which makes it convenient and numerically stable when combined with log-softmax. Cross-entropy is a proper scoring rule: it rewards honest probability estimates, not just correct argmax predictions. Label smoothing, class weights, focal loss, and robust losses are common modifications when the plain objective is too sensitive to noise or imbalance.

**Use it when:** You train a classifier, language model, or any model that outputs a probability distribution over alternatives.

**Avoid it when:** Labels are extremely noisy and confident errors are dangerous; consider label smoothing, robust losses, or cleaning the labels.

**See also:** [Binary Cross-Entropy](#binary-cross-entropy), [KL and Jensen–Shannon Divergence](#kl-js-divergence)

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 6; Bishop, *Pattern Recognition and Machine Learning* (2006), chapter 4.

<a id="binary-cross-entropy"></a>
### Binary Cross-Entropy

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** binary cross-entropy, BCE, binary log loss, sigmoid cross-entropy

**What it does:** Applies a sigmoid to each output score to get an independent probability, then penalizes the negative log-likelihood of the binary label for each output.

**Improves:** Handles multi-label classification and independent yes/no decisions cleanly, gives well-behaved gradients, and is the standard objective for binary detectors and many retrieval or safety classifiers.

**Makes worse:** Treats labels as independent and noise-free; with severe class imbalance, easy negative examples can dominate the average, and confident errors cause very large losses.

**Pros:**
- Natural fit for multi-label tasks where several classes can be true at once.
- Outputs probabilities that can be thresholded per use case.

**Cons:**
- Class imbalance often needs positive weighting or focal loss.
- Cannot model mutually exclusive classes as a single choice unless applied carefully.

**Full description:** For each output `z_i`, the model computes `p_i = sigmoid(z_i)`. The loss for label `y_i` in `{0, 1}` is `-[y_i log p_i + (1 - y_i) log(1 - p_i)]`. If multiple outputs are mutually exclusive, use categorical cross-entropy with a softmax instead, because BCE would let several classes have high probability at once. Positive weighting (`pos_weight`) is common for rare positive events. Focal loss modifies BCE to downweight easy examples. In retrieval and contrastive learning, a variant called binary cross-entropy over contrastive logits is used for two-tower matching. Monitor per-class loss and calibration, not only the average, because dominant negatives can make the average look excellent while the rare positive class is poorly learned.

**Use it when:** Each output is an independent binary decision or a multi-label classification target.

**Avoid it when:** Classes are mutually exclusive and you want one probability distribution; use softmax cross-entropy.

**See also:** [Cross-Entropy and Negative Log-Likelihood](#cross-entropy-loss), [Focal Loss](#focal-loss)

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 6; Bishop, *Pattern Recognition and Machine Learning* (2006).

<a id="kl-js-divergence"></a>
### KL and Jensen–Shannon Divergence

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** Kullback–Leibler divergence, KL divergence, relative entropy, Jensen–Shannon divergence, JS divergence

**What it does:** KL measures the extra expected code length or log-loss when one distribution is used in place of another; Jensen–Shannon symmetrizes KL by comparing both distributions to their average.

**Improves:** Provides a principled way to regularize a model toward a prior or teacher, measure distribution shift, and compare probability distributions that need not share a parametric form.

**Makes worse:** KL is asymmetric and can be infinite when one distribution puts zero probability where the other has mass; JS is bounded and symmetric but still costs more to compute and can saturate, giving weak gradients when distributions are far apart.

**Pros:**
- KL is the core term in variational inference, distillation, and policy regularization.
- JS is symmetric and bounded, making it safer for some comparisons and GAN objectives.

**Cons:**
- Zero-probability mismatches and support differences can cause undefined or huge values.
- Neither is a direct measure of task quality or truth.

**Full description:** KL divergence from `P` to `Q` is `sum P(x) log(P(x) / Q(x))`. In machine learning, `Q` is often the model and `P` a target, teacher, or posterior approximation. Minimizing reverse KL (`Q` in front) tends to make `Q` cover a single mode; minimizing forward KL (`P` in front) tends to cover all modes, which is why generative modeling choices matter. The Jensen–Shannon divergence uses the midpoint `M = (P + Q)/2` and averages `KL(P || M)` and `KL(Q || M)`, giving a symmetric, bounded value between 0 and `log 2` (or 1 bit). JS is used in GAN losses and distribution comparisons. In evaluation, always report which direction of KL is used and the base of the logarithm.

**Use it when:** You need a differentiable distribution-matching or regularization term, such as distillation, variational inference, or policy constraints.

**Avoid it when:** Distributions have disjoint support or zero-probability entries; add smoothing or use Wasserstein or maximum-mean-discrepancy alternatives.

**See also:** [Cross-Entropy and Negative Log-Likelihood](#cross-entropy-loss), [Contrastive Loss and InfoNCE](#contrastive-loss-infonce)

**Sources:** Kullback & Leibler, *On Information and Sufficiency* (1951); Lin, *Divergence Measures Based on the Shannon Entropy* (1991); Cover & Thomas, *Elements of Information Theory* (2006).

<a id="hinge-loss"></a>
### Hinge Loss

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** hinge loss, max-margin loss, SVM loss, squared hinge loss

**What it does:** Penalizes a prediction only when a class score is on the wrong side of a required margin, producing zero loss for examples that are already correctly classified with enough confidence.

**Improves:** Encourages a margin between classes, focuses updates on near-boundary and misclassified examples, and gives the objective behind support vector machines.

**Makes worse:** Produces zero gradient for confidently correct examples, which can slow training for probabilistic outputs; it is not a proper probability loss and is sensitive to label noise near the boundary.

**Pros:**
- Directly targets margin violations and support vectors.
- Works well for linear classifiers and some ranking or metric tasks.

**Cons:**
- No calibrated probabilities without an extra step.
- Hard margin variants can be sensitive to outliers and label noise.

**Full description:** For a binary label `y` in `{-1, +1}` and score `s`, hinge loss is `max(0, 1 - y*s)`. If the example is correctly classified with score at least 1, the loss and gradient are zero. Otherwise the model is pushed toward the margin. Summing over a batch gives the SVM objective with an L2 regularizer. Multiclass variants compare the correct class score with incorrect class scores plus a margin. Squared hinge uses the square of the violation and penalizes large violations more strongly. Hinge is less common for deep classifiers, which usually optimize cross-entropy, but it remains useful in ranking, structured prediction, and when only margin errors are relevant. If you need probabilities, calibrate the scores afterward with Platt scaling or isotonic regression.

**Use it when:** You care about a decision margin rather than calibrated probabilities, or you train a linear or kernel SVM.

**Avoid it when:** You need reliable probability estimates or nearly all examples are easy and you want a useful gradient from them.

**See also:** [Focal Loss](#focal-loss), [Triplet Loss](#triplet-loss)

**Sources:** Cortes & Vapnik, *Support-Vector Networks* (1995); Bishop, *Pattern Recognition and Machine Learning* (2006).

<a id="triplet-loss"></a>
### Triplet Loss

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** triplet loss, triplet margin loss, anchor-positive-negative loss

**What it does:** For an anchor example, pulls its embedding toward a similar positive example and pushes it away from a dissimilar negative example by at least a margin.

**Improves:** Learns embeddings where same-identity or same-concept examples cluster and different ones separate, which is useful for face recognition, retrieval, and verification.

**Makes worse:** Performance depends heavily on how triplets are selected; random triplets are often too easy, while hard-negative mining can destabilize training. It also scales with the number of triplets and can collapse embeddings without careful sampling.

**Pros:**
- Directly optimizes the relative geometry needed for retrieval and verification.
- Does not require a classifier over a fixed set of identities.

**Cons:**
- Triplet mining is expensive and strongly affects results.
- Hard negatives can cause collapse or overfit to labeling noise.

**Full description:** The loss is `max(0, d(a, p) - d(a, n) + margin)`, where `d` is usually Euclidean distance or cosine distance and the margin keeps positives closer than negatives by a gap. If the negative is already farther than the positive by the margin, the loss is zero. Training requires informative triplets, so systems often use batch-hard or semi-hard mining: within a batch, choose the hardest positive and a negative that is not too hard. Too-hard negatives can produce noisy gradients; too-easy ones produce little learning. Contrastive and InfoNCE objectives are alternatives that use many negatives per anchor more efficiently. Triplet loss is still common in face embeddings and metric learning, where the goal is a useful distance space rather than class probabilities.

**Use it when:** You need an embedding space for retrieval, verification, or clustering and can design a reliable positive/negative sampling strategy.

**Avoid it when:** You cannot obtain meaningful pairs or triplets, or a classification or contrastive objective already works better.

**See also:** [Contrastive Loss and InfoNCE](#contrastive-loss-infonce), [Focal Loss](#focal-loss)

**Sources:** Weinberger & Saul, *Distance Metric Learning for Large Margin Nearest Neighbor Classification* (2009); Schroff, Kalenichenko & Philbin, *FaceNet: A Unified Embedding for Face Recognition and Clustering* (2015).

<a id="contrastive-loss-infonce"></a>
### Contrastive Loss and InfoNCE

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** contrastive loss, pairwise contrastive loss, InfoNCE, InfoNCE loss, noise-contrastive estimation objective

**What it does:** Learns representations by treating a positive pair as a classification target among one or more negatives, or by pushing matched pairs together and unmatched pairs apart with a margin.

**Improves:** Produces strong embedding spaces without manual labels, underpins CLIP-style vision-language training and self-supervised learning, and uses many negatives efficiently in the softmax form.

**Makes worse:** Needs large batches or memory queues for enough negatives; false negatives can push semantically identical examples apart; and temperature strongly affects the embedding geometry and training stability.

**Pros:**
- Learns transferable representations from paired or augmented data.
- InfoNCE has a clear mutual-information interpretation.

**Cons:**
- Batch size and negative quality strongly affect results.
- Poor positives or hidden false negatives corrupt the objective.

**Full description:** The classic pairwise contrastive loss uses `y * d^2 + (1 - y) * max(0, margin - d)^2`, where `y` says whether the pair is a match. InfoNCE generalizes this idea: for an anchor and a positive, it computes similarity scores against `K` negatives and applies a softmax cross-entropy that selects the positive. With temperature `tau`, similarities are divided by `tau` before the softmax. A lower temperature sharpens the distribution and focuses on hard negatives. InfoNCE is a lower bound on mutual information and is the standard objective for CLIP, SimCLR, and many sentence embedding models. The main pitfalls are small negative pools, false negatives that are actually related, and representation collapse. Monitor retrieval recall and nearest-neighbor examples, not only the loss.

**Use it when:** You train a dual encoder, self-supervised representation learner, or embedding model with positive pairs and enough negatives.

**Avoid it when:** Positives are noisy, the negative pool is too small, or the task needs calibrated class probabilities rather than similarity.

**See also:** [Triplet Loss](#triplet-loss), [KL and Jensen–Shannon Divergence](#kl-js-divergence)

**Sources:** Hadsell, Chopra & LeCun, *Dimensionality Reduction by Learning an Invariant Mapping* (2006); van den Oord, Li & Vinyals, *Representation Learning with Contrastive Predictive Coding* (2018); Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (2021).

<a id="focal-loss"></a>
### Focal Loss

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** focal loss, class-balanced focal loss, hard-example focusing loss

**What it does:** Multiplies cross-entropy by a factor that shrinks for easy, confidently classified examples, so training focuses on hard or misclassified examples.

**Improves:** Handles severe foreground-background or class imbalance in dense detection and similar tasks without as much resampling, and improves performance on rare hard examples.

**Makes worse:** Adds focusing and balancing hyperparameters; can over-focus on noisy hard examples or outliers, ignore useful easy examples, and interact badly with label noise.

**Pros:**
- Strong results on dense object detection with extreme class imbalance.
- Simple modification of cross-entropy with clear intuition.

**Cons:**
- Two extra hyperparameters to tune.
- Noisy labels become more damaging when hard examples dominate.

**Full description:** Focal loss for binary classification is `-alpha * (1 - p_t)^gamma * log(p_t)`, where `p_t` is the probability assigned to the correct class. When an example is easy and `p_t` is near 1, `(1 - p_t)^gamma` is near zero, so its contribution shrinks. For a hard example, the factor stays near 1. The original paper used `gamma = 2` with a class-balancing `alpha` for one-stage object detectors, where most candidate locations are easy background. Focal loss is less necessary for balanced classification but can help in long-tailed settings. Check calibration and per-class recall; downweighting easy examples may hurt majority-class quality or hide systematic errors in frequent classes.

**Use it when:** Classes or candidate regions are highly imbalanced and easy negatives dominate the loss.

**Avoid it when:** Labels are noisy or the dataset is balanced; plain cross-entropy is easier to calibrate and tune.

**See also:** [Binary Cross-Entropy](#binary-cross-entropy), [Dice and IoU Loss](#dice-iou-loss)

**Sources:** Lin, Goyal, Girshick, He & Dollár, *Focal Loss for Dense Object Detection* (2017).

<a id="dice-iou-loss"></a>
### Dice and IoU Loss

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** Dice loss, Sørensen–Dice loss, soft Dice, intersection-over-union loss, IoU loss, Jaccard loss, segmentation overlap loss

**What it does:** Computes a differentiable overlap score between predicted and true regions, such as `2|A ∩ B| / (|A| + |B|)` for Dice or `|A ∩ B| / |A ∪ B|` for IoU, and minimizes `1 - overlap`.

**Improves:** Directly optimizes region overlap for segmentation, handles foreground-background imbalance better than pixel-wise cross-entropy in many medical and small-object tasks, and works with soft probability maps.

**Makes worse:** When the foreground is absent or very small, both numerator and denominator can be unstable; gradients are noisy for tiny masks, and the loss can trade away pixel-level calibration for overlap.

**Pros:**
- Directly matches the metric often used to evaluate segmentation.
- Less dominated by large background regions than plain cross-entropy.

**Cons:**
- Unstable when predictions or targets are nearly empty.
- Often needs a smoothing constant or combination with cross-entropy.

**Full description:** For binary masks, soft Dice uses predicted probabilities `p_i` and targets `y_i`: `1 - (2 * sum(p_i y_i) + eps) / (sum(p_i) + sum(y_i) + eps)`. Soft IoU replaces the factor 2 and denominator with the union. Both are differentiable if computed on probabilities rather than thresholded masks. They are popular in medical imaging, where foreground structures are small. They can be combined with cross-entropy to keep pixel-wise supervision. For multiclass segmentation, compute overlap per class and average. The smoothing constant `eps` matters when a mask is empty. Always report both overlap metrics and boundary or pixel accuracy, because a model can improve Dice while producing blurrier or less calibrated masks.

**Use it when:** You train a segmentation or region-prediction model and the evaluation metric is overlap-based.

**Avoid it when:** Masks may be empty and you have no safe smoothing strategy, or you need well-calibrated per-pixel probabilities; combine with cross-entropy.

**See also:** [Focal Loss](#focal-loss), [Reconstruction Loss](#reconstruction-loss)

**Sources:** Milletari, Navab & Ahmadi, *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation* (2016); Rahman & Wang, *Optimizing Intersection-Over-Union in Deep Neural Networks for Image Segmentation* (2016); Jaccard, *The Distribution of the Flora in the Alpine Zone* (1912).

<a id="ctc-loss"></a>
### CTC Loss

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** CTC loss, connectionist temporal classification loss, CTC objective, blank-token sequence loss

**What it does:** Sums the probabilities of every alignment between an input sequence and a shorter target sequence, using a special blank symbol and allowing repeated output labels, so the model can learn without knowing exact frame-by-label timing.

**Improves:** Enables end-to-end training of speech recognizers, handwriting recognizers, and other sequence models when input and output lengths differ and alignment is unknown.

**Makes worse:** Assumes outputs are conditionally independent given the input, which can limit language modeling within the acoustic model; blank labels dominate long inputs, and decoding is more complex than argmax per frame.

**Pros:**
- Trains without frame-level alignments.
- Handles variable-length inputs and outputs in one differentiable objective.

**Cons:**
- Independence assumption limits sequence modeling.
- Long silences or inputs create many blank predictions and optimization challenges.

**Full description:** CTC adds a blank token to the vocabulary. A path of length `T` maps to a target of length `L <= T` by merging consecutive identical tokens and then removing blanks. For example, `a a _ a` maps to `aa`. The CTC loss sums the probabilities of all paths that map to the correct target and maximizes the total probability, computed efficiently with forward-backward dynamic programming. This removes the need for hand-aligned labels. Decoding options include greedy collapse, beam search with an external language model, and prefix beam search. Because CTC's output probabilities are independent per frame, pure CTC models often underuse context; hybrid systems combine CTC with attention or a transducer. Modern speech systems also use RNN-T, which is not frame-independent in the same way.

**Use it when:** You have sequence-to-sequence data with unknown alignment, such as speech-to-text or handwritten text recognition, and input length is at least output length.

**Avoid it when:** Output tokens strongly depend on each other and an attention or transducer model is available, or input is shorter than the target.

**See also:** [Cross-Entropy and Negative Log-Likelihood](#cross-entropy-loss), [Reconstruction Loss](#reconstruction-loss)

**Sources:** Graves, Fernández, Gomez & Schmidhuber, *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks* (2006).

<a id="reconstruction-loss"></a>
### Reconstruction Loss

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** reconstruction loss, autoencoder reconstruction objective, input reconstruction error

**What it does:** Penalizes the difference between an input and the model's reconstruction of it, usually through mean squared error, cross-entropy, or a perceptual loss.

**Improves:** Trains autoencoders, VAEs, denoising models, and compression systems by forcing the latent representation to preserve information needed to recreate the input.

**Makes worse:** Pixel-wise reconstruction can focus on low-level noise and blur fine details; the choice of reconstruction metric strongly shapes what the representation preserves, and a too-powerful decoder can memorize inputs.

**Pros:**
- Self-supervised: no external labels are needed.
- Flexible choice of loss and input representation.

**Cons:**
- Pixel MSE often produces blurry outputs.
- May preserve irrelevant details while missing task-relevant semantics.

**Full description:** An autoencoder maps input `x` to a latent code `z` and back to `x_hat`. Reconstruction loss compares `x` and `x_hat`, commonly with MSE for continuous signals or cross-entropy for normalized or categorical data. In a VAE, the reconstruction term is paired with a KL penalty that regularizes the latent distribution. In masked modeling, the loss is computed only on masked positions. Pure pixel loss tends to average over uncertainty and produce blur, which motivated perceptual and adversarial losses. Reconstruction is also a useful auxiliary objective in world models and representation learning, but the metric should reflect the information you care about. Inspect reconstructions qualitatively and test downstream tasks, not only the reconstruction number.

**Use it when:** You train an autoencoder, masked model, denoiser, or any model where recreating the input is a useful learning signal.

**Avoid it when:** Pixel-level details are irrelevant or the decoder can trivially copy the input; use masked, predictive, or task-specific objectives.

**See also:** [Perceptual, Adversarial, and Feature Matching Loss](#perceptual-adversarial-loss), [Mean Squared Error (MSE)](#mean-squared-error)

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 14; Kingma & Welling, *Auto-Encoding Variational Bayes* (2014); Vincent et al., *Extracting and Composing Robust Features with Denoising Autoencoders* (2008).

<a id="perceptual-adversarial-loss"></a>
### Perceptual, Adversarial, and Feature Matching Loss

**Family:** Training › Loss functions  
**Maturity:** Established  
**Covers:** perceptual loss, feature loss, adversarial loss, GAN loss, feature matching loss, discriminator feature matching

**What it does:** Compares images or signals in a pretrained network's feature space (perceptual loss), trains a generator to fool a discriminator (adversarial loss), and matches intermediate discriminator features (feature matching loss).

**Improves:** Produces sharper and more realistic outputs than pixel loss alone, captures texture and structure, and can train generators without a simple one-to-one target.

**Makes worse:** Perceptual and adversarial losses can distort content, introduce artifacts, or reward fooling the discriminator rather than truth; adversarial training is unstable, and feature matching adds more networks and hyperparameters.

**Pros:**
- Greatly improves visual sharpness and realism.
- Perceptual loss is simple to add using a pretrained feature extractor.

**Cons:**
- Adversarial training needs careful balancing and can diverge.
- Metrics can be gamed; perceptual quality does not guarantee factual or spatial correctness.

**Full description:** Perceptual loss feeds both the output and target through a fixed pretrained network, such as VGG, and compares intermediate activations. Feature matching loss does something similar inside a GAN discriminator: it asks the generator's output to have similar discriminator features to real images, which stabilizes adversarial training. Adversarial loss pits a generator against a discriminator that tries to distinguish real from generated samples; the generator learns to produce samples the discriminator cannot reject. These losses are common in image synthesis, super-resolution, style transfer, and diffusion distillation. They trade pixel fidelity for realism and can introduce high-frequency artifacts. Evaluate with human review, task metrics, and artifact checks; do not choose a checkpoint by the adversarial loss alone.

**Use it when:** You generate images, audio, or video where sharpness and realism matter beyond pixel error.

**Avoid it when:** You need exact reconstruction, calibrated uncertainty, or stable simple training; adversarial objectives are a poor default for those goals.

**See also:** [Reconstruction Loss](#reconstruction-loss), [Mean Squared Error (MSE)](#mean-squared-error)

**Sources:** Johnson, Alahi & Fei-Fei, *Perceptual Losses for Real-Time Style Transfer and Super-Resolution* (2016); Goodfellow et al., *Generative Adversarial Nets* (2014); Salimans et al., *Improved Techniques for Training GANs* (2016).

<a id="reward-ranking-loss"></a>
### Reward Modeling and Pairwise Ranking Loss

**Family:** Training › Preference and ranking objectives  
**Maturity:** Established  
**Covers:** reward model loss, reward modeling objective, pairwise ranking loss, Bradley–Terry loss, preference ranking loss

**What it does:** Trains a scoring model so that a preferred answer, item, or action receives a higher score than a rejected one, typically with a logistic loss on the score difference.

**Improves:** Turns pairwise human or AI preferences into a reusable scalar signal for reinforcement learning, reranking, and evaluation; it does not need absolute quality labels.

**Makes worse:** Only learns relative preferences in the data distribution, is vulnerable to length and style biases, and can be gamed during optimization; if pairs are noisy or annotators disagree, the reward model learns the noise.

**Pros:**
- Pairwise comparisons are often easier and more reliable than absolute ratings.
- Produces a compact signal that can score many candidate outputs.

**Cons:**
- Reward-model overoptimization: policies exploit scoring errors.
- Pairwise data may encode annotator or formatting bias.

**Full description:** For a prompt `x`, a chosen response `y_w`, and a rejected response `y_l`, a reward model `r` is trained with `-log sigmoid(r(x, y_w) - r(x, y_l))`. This is the Bradley–Terry likelihood for a pair. The model can share a backbone with the policy and add a scalar head. Pairwise ranking losses appear outside RLHF too: in search and recommendation, labeled orderings train ranking models, and in metric learning, positive pairs should score above negatives. In RLHF, the reward model is only an approximation of human judgment; the policy will find inputs where that approximation is wrong. Keep a held-out preference set, measure agreement with humans, and constrain optimization (for example with a KL penalty or early stopping) to limit reward hacking.

**Use it when:** You have reliable pairwise preferences and need a scoring model for RLHF, reranking, or candidate selection.

**Avoid it when:** Preference labels are sparse or biased toward surface features, or when you can directly optimize the true task outcome instead.

**See also:** [DPO Loss](#dpo-loss), [PPO Clipped Objective](#ppo-clipped-objective)

**Sources:** Bradley & Terry, *Rank Analysis of Incomplete Block Designs* (1952); Christiano et al., *Deep Reinforcement Learning from Human Preferences* (2017); Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (2022).

<a id="policy-gradient-objective"></a>
### Policy Gradient Objective

**Family:** Training › Reinforcement-learning objectives  
**Maturity:** Established  
**Covers:** policy gradient objective, REINFORCE objective, score-function estimator, likelihood-ratio gradient

**What it does:** Estimates the gradient of expected reward by sampling actions from the policy and increasing the log-probability of actions that led to better-than-expected outcomes.

**Improves:** Enables direct optimization of non-differentiable rewards, such as discrete actions, pass/fail test results, or human judgments, without a differentiable model of the environment.

**Makes worse:** Has high variance, especially for long sequences with sparse rewards; needs baselines or critics, and can collapse to repetitive or reward-hacking behavior if the reward is imperfect.

**Pros:**
- Works with any reward that can be sampled, even a black-box verifier.
- Forms the basis for REINFORCE, actor-critic methods, PPO, GRPO, and RLHF.

**Cons:**
- High-variance gradients require large sample counts or variance reduction.
- Reward misspecification is optimized directly and can produce bad behavior.

**Full description:** The policy gradient theorem says the gradient of expected return is the expectation of `advantage * gradient of log policy(action | state)`. REINFORCE estimates it by sampling a trajectory, computing the return, and using it as the weight; subtracting a baseline such as the average return reduces variance without changing the expected gradient. In language models, a "trajectory" is a sampled response, and the advantage might come from a reward model, a verifier, or another sample. The policy gradient only uses the scalar score—it does not need to differentiate through the reward. That flexibility is why it trains models on test pass rates and preference scores. The cost is variance and sample inefficiency; modern variants add clipping, group baselines, or critic models.

**Use it when:** You optimize a non-differentiable or black-box reward and can sample enough trajectories to control variance.

**Avoid it when:** A differentiable supervised objective or preference loss already captures the goal; policy gradients add variance and infrastructure.

**See also:** [Value Loss and Entropy Bonus](#value-entropy-loss), [PPO Clipped Objective](#ppo-clipped-objective)

**Sources:** Williams, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning* (1992); Sutton, McAllester, Singh & Mansour, *Policy Gradient Methods for Reinforcement Learning with Function Approximation* (2000).

<a id="value-entropy-loss"></a>
### Value Loss and Entropy Bonus

**Family:** Training › Reinforcement-learning objectives  
**Maturity:** Established  
**Covers:** value loss, critic loss, value function regression loss, entropy bonus, entropy regularization

**What it does:** The value loss trains a critic to predict expected return from a state, and the entropy bonus adds a reward for keeping the policy distribution uncertain so it continues to explore.

**Improves:** Value predictions provide low-variance advantages for policy updates, while the entropy bonus prevents premature convergence to deterministic behavior and helps exploration.

**Makes worse:** An inaccurate critic biases policy gradients; an overly strong entropy bonus keeps the policy random and hurts final quality, while too little entropy causes collapse to a narrow set of actions.

**Pros:**
- Critic baselines reduce the variance of policy-gradient estimates.
- Entropy regularization is simple and effective for exploration.

**Cons:**
- The value loss and policy loss must be weighted and balanced.
- Entropy targets and schedules are extra hyperparameters.

**Full description:** In actor-critic methods, a value network `V(s)` estimates the return from a state. It is trained by regressing toward a target such as a bootstrapped return or a Monte Carlo return, usually with squared error or Huber loss. That value, compared with the observed return, gives an advantage estimate that can be much less noisy than the raw return. The entropy bonus adds `beta * entropy(policy)` to the objective, which is equivalent to subtracting an entropy penalty from the loss. Higher entropy means a more uniform action distribution. It is often annealed down during training. In LLM RL, value models can be expensive; group-relative methods like GRPO avoid a critic by comparing samples within a group. In classic RL, value loss and entropy bonus remain standard components of PPO and SAC.

**Use it when:** You use an actor-critic method or need exploration control in a stochastic policy.

**Avoid it when:** A critic is too expensive or group-relative baselines are available and simpler; avoid a large entropy bonus late in training.

**See also:** [Policy Gradient Objective](#policy-gradient-objective), [RLOO](#rloo)

**Sources:** Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018); Schulman, Moritz, Levine, Jordan & Abbeel, *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (2016).

<a id="dpo-loss"></a>
### DPO Loss

**Family:** Training › Preference optimization  
**Maturity:** Established  
**Covers:** DPO loss, Direct Preference Optimization objective, direct preference optimization loss

**What it does:** Trains a policy directly on chosen/rejected response pairs by increasing the likelihood of the chosen response relative to a frozen reference model and decreasing the likelihood of the rejected response.

**Improves:** Removes the need to train a separate reward model and run an online reinforcement-learning loop, which makes preference optimization simpler, cheaper, and more stable than classic RLHF.

**Makes worse:** Relies on a fixed offline preference dataset, can overfit to annotation patterns, and can reduce output diversity or push probabilities outside the support of the reference model; the reference-model KL constraint limits how far the policy can move.

**Pros:**
- Simple supervised-style training loop using preference pairs.
- No separate reward model or live rollout loop is required.

**Cons:**
- Offline data cannot correct mistakes discovered during policy optimization.
- Sensitive to beta, reference model, and preference-data quality.

**Full description:** DPO rewrites the RLHF objective that maximizes reward minus a KL penalty to the reference policy. For each pair, it computes the policy's log-probability ratio to the reference model for both chosen and rejected responses, and minimizes a binary logistic loss on the difference. The reference model acts as an anchor: the policy is rewarded for shifting probability toward chosen answers, but the KL term keeps it near the original model. A larger beta means a stronger anchor. DPO typically needs a policy model, a frozen reference (or an adapter-off copy), and preference pairs. It is widely used for instruction following and safety tuning. Common failure modes include length bias, verbosity, reward hacking of the preference data, and degraded calibration or reasoning. Compare against the reference model on held-out prompts, not just the preference loss.

**Use it when:** You have a clean offline preference dataset and want a simple, reproducible alignment step without a reward model or online RL loop.

**Avoid it when:** You need to learn from fresh online feedback, rewards are verifiable programmatically, or preference data is small and biased.

**See also:** [IPO Loss](#ipo-loss), [PPO Clipped Objective](#ppo-clipped-objective)

**Sources:** Rafailov, Sharma, Mitchell, Ermon, Manning & Finn, *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (2023); Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (2022).

<a id="ipo-loss"></a>
### IPO Loss

**Family:** Training › Preference optimization  
**Maturity:** Research  
**Covers:** IPO loss, Identity Preference Optimization, identity preference optimization objective

**What it does:** Replaces DPO's logistic preference loss with a squared-loss objective on the margin between chosen and rejected log-probability ratios, regularizing the policy toward the reference model more directly.

**Improves:** Aims to fix DPO's tendency to overfit when preferences are deterministic or noisy, and gives a clearer identity-preference interpretation with a target margin.

**Makes worse:** Introduces a margin hyperparameter and still needs an offline preference dataset and reference model; results depend on the data coverage, and it is less widely deployed than DPO.

**Pros:**
- More direct control over how far the policy moves from the reference.
- Can be more stable than DPO on some synthetic or noisy preference sets.

**Cons:**
- Extra hyperparameter for the target margin.
- Less tooling and fewer established recipes than DPO.

**Full description:** IPO starts from the observation that DPO can fit deterministic preferences too aggressively and drift far from the reference model. It defines a preference objective using the squared difference between the policy-reference log-ratio gap and a target term. A regularization parameter controls how strongly the policy is anchored. In the original paper, IPO is derived from a general preference-learning framework and is presented as a way to avoid some of DPO's overfitting behavior. Treat it as a variant in the same family: it still needs good pairs, a reference model, and careful evaluation for length and style bias. Test it against DPO on the same data and compute budget before switching.

**Use it when:** DPO overfits or moves too far from the reference on your preference data, and you can tune the margin.

**Avoid it when:** DPO already works well and you need mature tooling; the extra hyperparameter is not justified without evidence.

**See also:** [DPO Loss](#dpo-loss), [KTO Loss](#kto-loss)

**Sources:** Azar, Rowland, Piot, Guo, Calandriello, Valko & Munos, *A General Theoretical Paradigm to Understand Learning from Human Preferences* (2023).

<a id="kto-loss"></a>
### KTO Loss

**Family:** Training › Preference optimization  
**Maturity:** Research  
**Covers:** KTO loss, Kahneman–Tversky Optimization, prospect-theoretic preference optimization

**What it does:** Trains on individual examples labeled as desirable or undesirable, using an asymmetric prospect-theoretic utility that treats gains and losses differently instead of requiring chosen/rejected pairs.

**Improves:** Makes use of unpaired thumbs-up/thumbs-down feedback, which is often cheaper and more abundant than pairwise preferences, and can learn from uneven numbers of good and bad examples.

**Makes worse:** Unpaired labels give less information about relative quality, the loss has additional hyperparameters, and the assumed utility shape may not match every task; it is less mature than DPO.

**Pros:**
- Uses binary desirability labels without pair construction.
- Asymmetric loss reflects the fact that bad outputs may be more costly than good ones.

**Cons:**
- Less informative than direct comparisons.
- Hyperparameters and theoretical assumptions need validation.

**Full description:** KTO is inspired by prospect theory, which models how people weigh gains and losses. It defines a reference-anchored utility from the policy's log-probability relative to the reference model, then applies different weighting to desirable and undesirable examples. A desirable output is pushed above a target utility; an undesirable output is pushed below another target. Because each example stands alone, datasets of likes and dislikes can be used without forming pairs. This is attractive for products that collect simple feedback. The cost is weaker learning signal per example and sensitivity to the utility targets and loss weights. Evaluate against DPO on the same prompts, and check whether unpaired data actually improves the behavior you care about.

**Use it when:** You have abundant binary desirability feedback and cannot form reliable pairs, or you want to use both kinds of feedback together.

**Avoid it when:** High-quality pairwise preferences exist and a simpler DPO baseline is stronger.

**See also:** [DPO Loss](#dpo-loss), [IPO Loss](#ipo-loss)

**Sources:** Ethayarajh, Xu, Muennighoff, Jurafsky & Kiela, *KTO: Model Alignment as Prospect Theoretic Optimization* (2024).

<a id="orpo-loss"></a>
### ORPO Loss

**Family:** Training › Preference optimization  
**Maturity:** Research  
**Covers:** ORPO loss, Odds-Ratio Preference Optimization, monolithic preference optimization, reference-free preference optimization

**What it does:** Combines supervised fine-tuning likelihood on the chosen response with an odds-ratio penalty that makes the chosen response more likely than the rejected one, in a single reference-free training stage.

**Improves:** Removes the need for a separate reference model or a separate SFT-then-preference pipeline, simplifies memory use, and can align and fine-tune at the same time.

**Makes worse:** Without a reference anchor, it can move further from the base model and may overfit the preference data; reported results depend on data quality, and it is newer and less tested at very large scale.

**Pros:**
- One-stage, reference-free training saves memory and complexity.
- Starts from a base model rather than requiring an already instruction-tuned model.

**Cons:**
- No explicit KL anchor to limit drift.
- Less mature than DPO with fewer independent reproductions.

**Full description:** ORPO's loss adds two terms: a negative log-likelihood term on the chosen response, and an odds-ratio term. The odds ratio compares the odds of the chosen response under the policy with its odds under the reference; multiplied by an odds-ratio weight `lambda`, it penalizes the rejected response relative to the chosen one. Because it starts from a base model and does not keep a reference model in memory, ORPO is attractive when GPU memory is tight. The lack of a reference anchor means behavior can drift more freely, so evaluate off-target behavior and general capabilities carefully. Some experiments report strong results with a single training stage; treat the method as a promising alternative to DPO, not a guaranteed replacement.

**Use it when:** You want one-stage preference tuning from a base model and memory savings matter more than a reference anchor.

**Avoid it when:** You already have a tuned model and strong reference-based setup, or you need extensive production evidence.

**See also:** [DPO Loss](#dpo-loss), [SimPO Loss](#simpo-loss)

**Sources:** Hong, Lee & Thorne, *ORPO: Monolithic Preference Optimization without Reference Model* (2024).

<a id="simpo-loss"></a>
### SimPO Loss

**Family:** Training › Preference optimization  
**Maturity:** Research  
**Covers:** SimPO loss, Simple Preference Optimization, reference-free preference optimization with length-normalized reward

**What it does:** Uses the average log-probability of a response as an implicit reward, with a target margin, so no reference model is needed and longer responses are not automatically favored by summed log-probability.

**Improves:** Simplifies training and reduces memory by removing the reference model, while length normalization addresses a common length bias in preference optimization.

**Makes worse:** Without a reference model, the policy can drift from the base model; length normalization can penalize genuinely longer correct answers, and it is newer with fewer deployments than DPO.

**Pros:**
- Reference-free and simple to implement.
- Targets the length bias that plagues many preference objectives.

**Cons:**
- No KL anchor to preserve general capabilities.
- Margin and length-normalization choices need tuning.

**Full description:** SimPO defines a reward for a response as its average per-token log-probability under the policy, then applies a Bradley–Terry-style preference loss with a margin `gamma` between the chosen and rejected rewards. Because the reward is length-normalized, it does not grow simply by making the response longer. It uses no reference model, so memory use is lower than DPO's. The loss is simple and has shown strong results in the original paper. The trade-off is fewer explicit constraints on drift: the policy might improve the preference metric while losing general capabilities or becoming unnatural. Compare on a broad held-out suite, not only the preference pairs, and watch answer length and refusal behavior.

**Use it when:** You want a simple reference-free preference objective and are worried about length bias in your data.

**Avoid it when:** You need a KL anchor to the base model or have no broad evaluation suite to detect drift.

**See also:** [DPO Loss](#dpo-loss), [ORPO Loss](#orpo-loss)

**Sources:** Meng, Xia & Chen, *SimPO: Simple Preference Optimization with a Reference-Free Reward* (2024).

<a id="grpo-objective"></a>
### GRPO Objective

**Family:** Training › Reinforcement-learning objectives  
**Maturity:** Established  
**Covers:** GRPO objective, Group Relative Policy Optimization, group relative policy optimization, GRPO loss

**What it does:** Samples a group of responses for each prompt and estimates each response's advantage from its reward relative to the group's average and spread, removing the need for a separate value network.

**Improves:** Cuts memory and complexity compared with actor-critic PPO, works well with verifiable rewards or reward models, and is a core method behind modern reasoning-model training.

**Makes worse:** Needs multiple samples per prompt, which raises generation cost; group-relative advantages carry no signal when all samples receive the same reward, and the method can overfit to reward-model biases or collapse output diversity.

**Pros:**
- No critic network to train or store.
- Group baselines reduce variance and are easy to combine with clipping.

**Cons:**
- Requires many rollouts per prompt, increasing sampling cost.
- Weak learning signal for very easy or very hard prompts where all rewards match.

**Full description:** For each prompt `q`, GRPO samples `G` responses from the old policy, scores each with a reward, and computes an advantage for each response as `(r_i - mean(r)) / std(r)` (or a similar normalization). It then applies a PPO-style clipped ratio objective using those advantages, plus an optional KL penalty to a reference policy. Because the group average replaces a learned value baseline, GRPO saves the memory of a critic, which is significant for large language models. It became widely used for reinforcement learning from verifiable rewards, where a checker produces a binary or scalar score. The main practical issues are sample cost, reward noise, and degenerate groups where every reward is identical. Techniques such as dynamic sampling, KL control, and length normalization often matter more than the exact loss.

**Use it when:** You have a reward or verifier that can score sampled responses and want critic-free RL fine-tuning.

**Avoid it when:** You can only afford one sample per prompt, rewards are extremely noisy, or most prompts produce identical scores across samples.

**See also:** [PPO Clipped Objective](#ppo-clipped-objective), [RLOO](#rloo)

**Sources:** Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024); DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (2025).

<a id="rloo"></a>
### RLOO

**Family:** Training › Reinforcement-learning objectives  
**Maturity:** Research  
**Covers:** RLOO, REINFORCE Leave-One-Out, Reinforce Leave-One-Out, leave-one-out baseline

**What it does:** Samples a group of responses per prompt and uses the average reward of the other responses as a leave-one-out baseline for each response, instead of training a value network or dividing by the group standard deviation.

**Improves:** Gives an unbiased, low-variance REINFORCE-style gradient without a critic and without GRPO's standard-deviation normalization, which can behave better when reward scales are uneven or groups are small.

**Makes worse:** Still requires multiple samples per prompt; with very few samples the baseline is noisy, and without careful advantage scaling and KL control the policy can drift or become too deterministic.

**Pros:**
- Simple and critic-free, with a clear leave-one-out variance reduction argument.
- Avoids division by group standard deviation, which can be unstable for small groups.

**Cons:**
- Rollout cost grows with the group size.
- Less widely adopted than GRPO in some reasoning pipelines.

**Full description:** RLOO is a return to the basic policy-gradient idea with a better baseline. For each prompt, sample `K` responses and score them. The advantage for response `i` is its reward minus the average reward of the other `K - 1` responses. Summing these leave-one-out advantages over a group yields an unbiased estimate of the policy gradient when the baseline depends on the other samples but not on the current one. Compared with GRPO, RLOO does not normalize by the group's standard deviation; some analyses argue that this makes it more robust to reward-scale differences and less prone to over-crediting lucky groups. In language-model post-training, RLOO is often paired with a KL penalty or ratio clipping. Use the same rollout budget when comparing it with GRPO.

**Use it when:** You want a simple critic-free RL objective and can generate several responses per prompt.

**Avoid it when:** Rollout budget is tiny or you need best results from a heavily tuned GRPO pipeline.

**See also:** [GRPO Objective](#grpo-objective), [Policy Gradient Objective](#policy-gradient-objective)

**Sources:** Ahmadian, Cremer, Gallé, Fadaee, Kreutzer, Pietquin, Üstün & Hooker, *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs* (2024); Kool, van Hoof & Welling, *Buy 4 REINFORCE Samples, Get a Baseline for Free!* (2019).

<a id="ppo-clipped-objective"></a>
### PPO Clipped Objective

**Family:** Training › Reinforcement-learning objectives  
**Maturity:** Established  
**Covers:** PPO clipped objective, Proximal Policy Optimization objective, PPO-Clip, clipped surrogate objective

**What it does:** Optimizes a policy by using the ratio between the new and old policy probabilities, clipped so that a single update cannot move the policy too far in either direction.

**Improves:** Stabilizes policy optimization compared with unconstrained policy gradients, works with multiple epochs over collected rollouts, and is simple to implement relative to trust-region methods.

**Makes worse:** Clipping is a heuristic, not a guarantee: the policy can still move too far over many updates, and the method needs a value function or group baseline plus careful handling of ratios, KL, and reward scaling.

**Pros:**
- Much simpler than TRPO while retaining practical stability.
- Compatible with actor-critic and critic-free group-baseline variants.

**Cons:**
- Sensitive to clip range, advantage normalization, and learning rate.
- Can still collapse or reward-hack when the reward is imperfect.

**Full description:** PPO collects trajectories with the current policy, then updates with the surrogate `L = E[min(r * A, clip(r, 1 - eps, 1 + eps) * A)]`, where `r = pi_new(a|s) / pi_old(a|s)` and `A` is the advantage. When an advantage is positive, the objective stops rewarding increases in probability after the ratio reaches `1 + eps`; when negative, it stops rewarding decreases after `1 - eps`. This removes the incentive to make very large policy changes from one batch. PPO usually runs several epochs of minibatch updates on the collected batch. In LLM post-training, PPO is often used with a reward model or verifier, a value head or group baseline, and a KL penalty to a reference model. The clipped objective is stable but not magic; many failures come from bad rewards, not the clip math.

**Use it when:** You need a stable, widely used online policy-optimization objective with a reliable advantage estimator.

**Avoid it when:** You have an offline preference dataset (DPO-style methods are simpler) or cannot afford online rollouts and a critic; consider GRPO or RLOO if you can use groups.

**See also:** [GRPO Objective](#grpo-objective), [DPO Loss](#dpo-loss)

**Sources:** Schulman, Wolski, Dhariwal, Radford & Klimov, *Proximal Policy Optimization Algorithms* (2017); Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (2022).

<a id="scaling-laws"></a>
### Scaling Laws

**Family:** Training › Scaling and compute allocation  
**Maturity:** Established  
**Covers:** scaling laws, neural scaling laws, Kaplan scaling laws, power-law scaling, compute-optimal scaling, loss scaling laws

**What it does:** Describes empirical power-law patterns that predict how training loss falls as compute, model parameters, and training data grow. Teams fit these curves on smaller runs and use them to forecast larger runs and divide a compute budget.

**Improves:** Gives a quantitative basis for planning training runs, comparing data and parameter allocation, and setting realistic loss targets before spending on a large job.

**Makes worse:** A power law that fits one regime may miss a later phase change. Architecture, optimizer, data quality, and repetition change the exponents, and lower loss does not map directly to better downstream task performance.

**Pros:**
- Turns a few small experiments into a reusable forecast for larger runs.
- Makes compute, data, and parameter trade-offs explicit instead of relying on intuition.

**Cons:**
- Extrapolation can fail when data repeats, quality varies, or the architecture changes.
- Fitted loss curves do not measure reasoning, safety, or other task-level abilities.

**Full description:** Scaling studies plot loss against compute, parameters, or tokens on log-log axes and fit power laws such as `L = a * N^(-alpha) + b` for parameters `N` or similar forms for data and compute. The fitted slope predicts how much loss should fall when a resource increases. Kaplan and colleagues found smooth scaling for language models; later work changed the recommended balance between parameters and tokens. Fit constants on several small scales, hold out a larger scale to test extrapolation, and record data mix, tokenizer, and optimizer settings. Watch for saturation when high-quality data runs out and for changes in the loss floor. Use scaling laws to plan budgets and ablations; do not use them as proof that a specific capability will appear.

**Use it when:** You are planning a large training run and can afford small-scale experiments across at least two resource axes.

**Avoid it when:** Your data, architecture, or objective differs sharply from the runs used to fit the curve, or you need task-level guarantees.

**See also:** [Compute-Optimal Training (Chinchilla)](#compute-optimal-training-chinchilla), [Grokking](#grokking), [Curriculum Learning](#curriculum-learning)

**Sources:** Kaplan et al., *Scaling Laws for Neural Language Models* (2020); Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022); Muennighoff et al., *Scaling Data-Constrained Language Models* (2023).

<a id="compute-optimal-training-chinchilla"></a>
### Compute-Optimal Training (Chinchilla)

**Family:** Training › Scaling and compute allocation  
**Maturity:** Established  
**Covers:** compute-optimal training, Chinchilla scaling, Chinchilla-optimal, parameter-token allocation, overtrained models, undertrained models, data-constrained scaling

**What it does:** Chooses model size and training token count jointly to minimize training loss for a fixed compute budget, instead of fixing one axis and scaling the other. The Chinchilla result showed that many earlier large models had too many parameters for the number of tokens they saw.

**Improves:** Finds a better loss for the same training compute by allocating more tokens to a smaller model; makes the parameter-versus-token trade-off explicit in training plans.

**Makes worse:** Training cost is not the only cost. Serving a model for billions of requests favors smaller models trained beyond the training-optimal point, and high-quality tokens are finite, so repeated data gives diminishing returns.

**Pros:**
- Gives a principled starting point for model size and token budget.
- Showed that token count deserves as much attention as parameter count.

**Cons:**
- The fitted ratio is not a universal rule across data and architectures.
- Ignores inference cost, which can dominate total cost for deployed models.

**Full description:** For a fixed training compute budget, Chinchilla-style analysis varies model parameters `N` and training tokens `D`, fits a loss surface, and selects the pair that minimizes loss. Hoffmann and colleagues found that models were generally undertrained and that parameters and tokens should grow in a more balanced way than earlier scaling work suggested. The practical lesson is to compare several `(N, D)` pairs at small scale rather than assume a fixed tokens-per-parameter ratio. Deployment changes the optimum: a model trained longer than the training-optimal point may be cheaper to serve, while a model trained shorter may suit low-volume use. Check data uniqueness, repeated-token decay, and evaluation loss at the target scale.

**Use it when:** You are setting the size and token budget for a new pretraining run and can run small-scale allocation experiments.

**Avoid it when:** High-quality data is the binding limit, inference cost dominates, or your architecture differs strongly from the fitted models.

**See also:** [Scaling Laws](#scaling-laws), [Grokking](#grokking)

**Sources:** Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022); Sardana & Frankle, *Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws* (2024).

<a id="grokking"></a>
### Grokking

**Family:** Training › Learning dynamics  
**Maturity:** Research  
**Covers:** grokking, delayed generalization, post-overfitting generalization, grokking phenomenon, circuit formation

**What it does:** Describes a training pattern where a model first memorizes a small training set, with low training loss and poor validation accuracy, then much later in training suddenly generalizes to held-out examples.

**Improves:** Gives researchers a controlled setting to study how regularization, data size, and optimization time shape generalization. It also shows that early stopping on validation accuracy can miss a later generalizing solution.

**Makes worse:** Grokking is mostly observed on small algorithmic tasks and can require long, carefully tuned runs. It is not a reliable behavior to expect on messy real-world data, and tuning a run to trigger it can waste compute.

**Pros:**
- Provides a clear test bed for linking training dynamics to internal circuits.
- Demonstrates that training loss alone can hide delayed generalization.

**Cons:**
- Evidence is concentrated on synthetic tasks and small models.
- Results are sensitive to weight decay, data fraction, and optimization settings.

**Full description:** In grokking experiments, a network trained on a small fraction of an algorithmic task, such as modular arithmetic, reaches near-zero training loss quickly but validation accuracy stays low. After many more steps, validation accuracy rises sharply while training loss remains low. Studies link the transition to weight decay shrinking memorizing weights and to the gradual formation of structured circuits. The delay can depend strongly on the amount of training data, regularization strength, and learning rate. Use grokking experiments to study generalization mechanisms and the effect of regularization. Do not claim that a production model will grok, or keep an expensive run alive solely because validation accuracy might jump later. Track train and validation curves together and inspect internal mechanisms when possible.

**Use it when:** You are studying generalization, regularization, or circuit formation on a small controlled task.

**Avoid it when:** You are managing a production training run where clear validation progress and cost limits should decide when to stop.

**See also:** [Scaling Laws](#scaling-laws), [Curriculum Learning](#curriculum-learning), [Meta-Learning](#meta-learning)

**Sources:** Power et al., *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets* (2022); Nanda et al., *Progress Measures for Grokking via Mechanistic Interpretability* (2023).

