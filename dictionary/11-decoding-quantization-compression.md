# Decoding, Quantization, and Compression Internals

This file covers how a trained model turns probabilities into tokens, how numbers are stored at lower precision, and how parameters or computation are removed to make models smaller and faster. Each entry names the mechanism, its benefit, its real cost, and the trade-off that decides whether to use it.

The entries are grouped into decoding and output generation, reduced-precision formats and quantization, and pruning/sparsity/compression. Variants that share a mechanism are merged under one canonical entry.

<a id="greedy-decoding"></a>
### Greedy Decoding

**Family:** Inference › Decoding  
**Maturity:** Established  
**Covers:** greedy decoding, argmax decoding, maximum-probability decoding

**What it does:** Selects the single highest-probability next token at every generation step and feeds that token back into the model for the next step.

**Improves:** Makes generation deterministic, cheap, and easy to reproduce because it needs no sampling randomness and no beam bookkeeping.

**Makes worse:** Often produces repetitive, dull, or locally short-sighted text. A locally likely token can lead to a worse full sequence than a slightly less likely alternative.

**Pros:**
- Lowest decoding overhead and simple to implement on any model.
- Output is stable across runs for a fixed prompt and model version.

**Cons:**
- Cannot explore alternative continuations or express uncertainty through variation.
- Repetition loops are common on open-ended tasks.

**Full description:** At each step, the model produces a score for every token in the vocabulary. Greedy decoding applies a softmax and takes the token with the largest score, then appends it and repeats. Because the choice depends only on the current prefix, the method is myopic: it never compares complete sequences. It works well for short, constrained answers, classification-style prompts, and deterministic tool calls where the most likely continuation is usually correct. It is a poor default for creative writing, dialogue, and long reasoning chains where diversity or global consistency matters. Ties and small numerical differences can also change the output. Use it when reproducibility and latency matter most, and switch to sampling or search when you observe loops, blandness, or missed valid alternatives.

**Use it when:** You need a fast deterministic baseline, or the task has one clearly favored short answer.

**Avoid it when:** Open-ended generation collapses into repetition, or when exploring several candidate answers would improve reliability.

**See also:** [Beam Search](#beam-search); [Temperature Sampling](#temperature-sampling)

**Sources:** Sutskever, Vinyals & Le, *Sequence to Sequence Learning with Neural Networks* (2014); Holtzman et al., *The Curious Case of Neural Text Degeneration* (2019); Jurafsky & Martin, *Speech and Language Processing*, 3rd edition draft.

<a id="temperature-sampling"></a>
### Temperature Sampling

**Family:** Inference › Decoding  
**Maturity:** Established  
**Covers:** temperature sampling, decoding temperature, logit temperature, softmax temperature, temperature scaling for generation

**What it does:** Divides the model's logits by a temperature value before applying softmax, then samples a token from the resulting distribution.

**Improves:** Gives direct control over the trade-off between focus and diversity. Lower temperatures make the distribution sharper; higher temperatures flatten it and admit more varied tokens.

**Makes worse:** High temperatures raise the chance of incoherent or factually wrong tokens, while very low temperatures approach greedy decoding and lose diversity.

**Pros:**
- One simple knob works with almost every sampling method and model.
- Lets one model serve both careful extraction and creative drafting.

**Cons:**
- The best value depends on the model, task, and other truncation settings.
- It changes probabilities globally and can amplify noise in poorly calibrated tails.

**Full description:** Softmax turns logits `z_i` into probabilities proportional to `exp(z_i / T)`. At `T = 1`, the model's original distribution is used. As `T` approaches zero, the largest logit dominates and sampling becomes greedy. Above one, the distribution spreads out. Temperature is usually combined with top-k, top-p, or min-p truncation so that flattening does not expose every low-probability token. It is not a truthfulness control: a higher temperature does not add knowledge, and a lower temperature does not guarantee correctness. Tune it with the actual prompt set and evaluation metric, and keep it fixed when comparing outputs. For tasks with a single correct short answer, low temperature or greedy decoding is usually better; for brainstorming, a moderately higher temperature with truncation can help.

**Use it when:** You want a simple control over output variety while keeping the same model and prompt format.

**Avoid it when:** The task needs exact reproducibility, or truncation settings already make the candidate set very narrow.

**See also:** [Top-k, Top-p, and Min-p Sampling](#top-k-top-p-and-min-p-sampling); [Typical and Tail-Free Sampling](#typical-and-tail-free-sampling)

**Sources:** Radford et al., *Language Models are Unsupervised Multitask Learners* (2019); Holtzman et al., *The Curious Case of Neural Text Degeneration* (2019); Jurafsky & Martin, *Speech and Language Processing*, 3rd edition draft.

<a id="top-k-top-p-and-min-p-sampling"></a>
### Top-k, Top-p, and Min-p Sampling

**Family:** Inference › Truncation sampling  
**Maturity:** Established  
**Covers:** top-k sampling, top-p sampling, nucleus sampling, min-p sampling

**What it does:** Restricts sampling to a smaller set of candidate tokens: top-k keeps a fixed number, top-p keeps the smallest set whose cumulative probability passes a threshold, and min-p keeps tokens above a fraction of the top token's probability.

**Improves:** Removes implausible tail tokens while preserving some variety. Top-p and min-p adapt the size of the candidate set to how sharp or flat the current distribution is.

**Makes worse:** Bad thresholds can remove valid rare words, damage code or multilingual output, or make generation nearly deterministic. Top-k behaves inconsistently when distributions change shape.

**Pros:**
- Simple filters that are available in every major generation library.
- Top-p and min-p adapt to context instead of using one fixed candidate count.

**Cons:**
- Thresholds need per-model and per-task tuning.
- Truncation can hide uncertainty and suppress legitimate long-tail answers.

**Full description:** Top-k sorts probabilities and keeps the `k` best tokens. Top-p, or nucleus sampling, sorts tokens and keeps the shortest prefix whose cumulative probability exceeds `p`; the set can be tiny for a confident step and large for an uncertain one. Min-p keeps tokens whose probability is at least a fraction of the most likely token's probability. Min-p is often less sensitive to temperature because the cutoff scales with the top probability. These methods are commonly combined: for example, temperature first flattens or sharpens the distribution, then top-p or min-p trims the tail. None of them adds facts or fixes a bad model; they only shape which existing probabilities are sampled. Evaluate them against repetition, factuality, format compliance, and diversity rather than assuming a lower or higher cutoff is better.

**Use it when:** You need a safe, widely supported way to sample text while excluding clearly bad tail tokens.

**Avoid it when:** The task depends on rare valid tokens, or when the model's distribution is so miscalibrated that truncation hides errors.

**See also:** [Temperature Sampling](#temperature-sampling); [Typical and Tail-Free Sampling](#typical-and-tail-free-sampling); [Rejection Sampling](#rejection-sampling)

**Sources:** Fan, Lewis & Dauphin, *Hierarchical Neural Story Generation* (2018); Holtzman et al., *The Curious Case of Neural Text Degeneration* (2019); Nguyen et al., *Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs* (2024); Hugging Face Transformers generation documentation.

<a id="typical-and-tail-free-sampling"></a>
### Typical and Tail-Free Sampling

**Family:** Inference › Truncation sampling  
**Maturity:** Specialized  
**Covers:** typical sampling, typical decoding, tail-free sampling, TFS

**What it does:** Uses distribution-shape statistics instead of a fixed count or cumulative mass: typical sampling keeps tokens whose surprisal is near the expected surprisal, and tail-free sampling cuts the tail where the sorted probability curve bends.

**Improves:** Can preserve coherence while allowing more variety than aggressive top-p settings. The cutoff responds to the shape of the current next-token distribution.

**Makes worse:** The extra statistical rules are harder to tune and less consistently supported than top-p or min-p. They can still produce repetition or incoherence when the model's probabilities are poorly shaped.

**Pros:**
- Adapts truncation to whether a distribution is peaked or spread out.
- Offers an alternative when top-p either cuts too much or too little across prompts.

**Cons:**
- Fewer implementations and fewer public benchmarks than standard nucleus sampling.
- Sensitive to temperature and to noisy probability estimates.

**Full description:** Typical sampling measures each token's information content, minus the log probability, and compares it with the entropy, or average information content, of the distribution. Tokens close to that typical surprisal are kept. The method aims to avoid both overly obvious tokens and improbable tail tokens. Tail-free sampling sorts probabilities and looks for the point where the curve's second derivative indicates the start of a long tail; it removes tokens after that point. Both methods are heuristics: they do not guarantee better text, and their hyperparameters interact with temperature. They are useful experiments when standard truncation gives repetitive output at conservative settings and chaotic output at loose settings. Compare them on the same prompts and report the sampling settings, because differences can come from the threshold rather than from the method's core idea.

**Use it when:** Standard top-p tuning leaves you stuck between repetition and incoherence, and you can evaluate the alternative carefully.

**Avoid it when:** Your runtime lacks a reliable implementation, or you need predictable, widely supported decoding behavior.

**See also:** [Top-k, Top-p, and Min-p Sampling](#top-k-top-p-and-min-p-sampling); [Temperature Sampling](#temperature-sampling)

**Sources:** Meister, Pimentel, Wiher & Cotterell, *Typical Decoding for Natural Language Generation* (2022); Hugging Face Transformers documentation on Tail-Free Sampling.

<a id="beam-search"></a>
### Beam Search

**Family:** Inference › Search decoding  
**Maturity:** Established  
**Covers:** beam search, diverse beam search, beam width, length normalization

**What it does:** Keeps several of the highest-scoring partial sequences, called beams, at each step, expands each beam, and returns a complete sequence chosen by a score such as log probability normalized by length.

**Improves:** Explores multiple continuations and can find a higher-scoring sequence than greedy decoding on short, well-defined generation tasks.

**Makes worse:** Costs roughly proportional extra computation and memory for the beam width. On open-ended text it often produces generic, repetitive output and can miss diverse valid answers.

**Pros:**
- Effective for short outputs with a clear target, such as translation, speech transcripts, and structured labels.
- Can be combined with length normalization and diversity penalties to control the search.

**Cons:**
- High-probability text is not always better text, especially for creative or reasoning tasks.
- Larger beams increase latency and can collapse onto similar hypotheses.

**Full description:** A beam search keeps `B` candidate prefixes, expands each with the top next tokens, scores the new prefixes, and prunes back to `B`. The score is commonly the sum of token log probabilities divided by a length penalty so that long sequences are not unfairly penalized. Diverse beam search adds a penalty when beams choose similar tokens, which spreads the search across different continuations. Beam search works best when the target is short and the model's sequence probability correlates with quality. It is weaker for long-form generation because maximizing sequence likelihood favors safe, common phrasing and ignores many dimensions of usefulness. If you use it, tune beam width, length penalty, and diversity strength on held-out examples, and compare against sampling rather than assuming search is better.

**Use it when:** Outputs are short and reference-like, and you can afford several times the decoding cost.

**Avoid it when:** You need creative variety, low latency, or long reasoning traces where probability maximization favors bland output.

**See also:** [Greedy Decoding](#greedy-decoding); [Contrastive Search](#contrastive-search); [Constrained Decoding](#constrained-decoding)

**Sources:** Sutskever, Vinyals & Le, *Sequence to Sequence Learning with Neural Networks* (2014); Vijayakumar et al., *Diverse Beam Search: Decoding Diverse Solutions from Neural Sequence Models* (2018); Holtzman et al., *The Curious Case of Neural Text Degeneration* (2019).

<a id="contrastive-search"></a>
### Contrastive Search

**Family:** Inference › Search decoding  
**Maturity:** Specialized  
**Covers:** contrastive search, contrastive decoding search, confidence-penalty decoding

**What it does:** Picks the next token by combining the model's confidence with a penalty for being too similar to the representations of tokens already in the context, and repeats this with a small lookahead.

**Improves:** Reduces repetition and representation degeneration in open-ended generation while remaining deterministic and usually more coherent than a high-temperature sample.

**Makes worse:** Adds per-step similarity computation and needs access to hidden representations. Its penalty strength and lookahead window are task-sensitive and can suppress useful repeated terms.

**Pros:**
- Gives a deterministic decoding option that still avoids dull greedy loops.
- Does not require retraining or a second model.

**Cons:**
- Extra computation lowers throughput compared with plain greedy or sampling.
- The penalty can hurt tasks where repeating names, code tokens, or legal phrases is correct.

**Full description:** Contrastive search starts from the most plausible candidates and computes a score that subtracts a margin times the maximum cosine similarity between the candidate's hidden representation and the context's representations. The similarity penalty discourages the model from repeating states that lead to loops. A lookahead step checks how the candidate affects several future tokens before the final choice. The result is closer to a search procedure than to random sampling. It is useful for single deterministic generations when greedy output is repetitive and beam output is bland. It is not ideal for high-throughput serving or for tasks that require copying recurring terms. Measure both repetition and task accuracy, because a penalty that improves prose can hurt structured or technical output.

**Use it when:** You need one coherent deterministic generation and greedy decoding loops on your prompts.

**Avoid it when:** Throughput is critical, or the task relies on faithful repetition of terms and identifiers.

**See also:** [Greedy Decoding](#greedy-decoding); [Beam Search](#beam-search); [Temperature Sampling](#temperature-sampling)

**Sources:** Su et al., *A Contrastive Framework for Neural Text Generation* (2022); Su & Collier, *Contrastive Search Is What You Need For Neural Text Generation* (2022).

<a id="constrained-decoding"></a>
### Constrained Decoding

**Family:** Inference › Structured generation  
**Maturity:** Established  
**Covers:** constrained decoding, grammar decoding, trie decoding, finite-state constrained generation, schema-constrained decoding

**What it does:** Masks the model's next-token distribution so that only tokens that keep the output valid under a grammar, schema, finite-state machine, trie, or allowed set can be selected.

**Improves:** Guarantees format validity for outputs such as JSON, SQL, regular expressions, labels, and names from a fixed list, which removes many parse failures and retries.

**Makes worse:** Can reduce answer quality when strict syntax forces awkward token choices, and adds parser and token-masking overhead. Tokenizers that split a grammar symbol across tokens make masking harder to implement correctly.

**Pros:**
- Produces structurally valid output without relying only on instructions or retries.
- Makes tool calls and structured data pipelines more reliable.

**Cons:**
- Each grammar or schema must be compiled and maintained, and edge cases can reject valid text.
- A valid format does not guarantee correct content, so semantic verification is still needed.

**Full description:** A constraint engine turns a schema or grammar into a state machine, pushdown automaton, or token trie. At each decoding step it computes which vocabulary tokens are valid from the current state and sets all other logits to negative infinity. Grammar decoding does this for formal grammars; trie decoding does it for a fixed set of candidate strings. The hard part is aligning character-level rules with subword tokenization: a token may contain several grammar symbols or end in the middle of one. This is why implementations cache token masks and sometimes use token healing. Constrained decoding is strongest for syntax and membership constraints, not for semantic rules such as “cite a real source.” It should be paired with validation and, when correctness matters, a verifier. It can also make reasoning worse if the grammar is so tight that the model cannot express the right intermediate reasoning.

**Use it when:** The output must match a machine-readable schema, grammar, or closed candidate list.

**Avoid it when:** The constraint is only a stylistic preference, or when no reliable tokenizer-aware constraint engine is available.

**See also:** [Stop-Sequence Detection](#stop-sequence-detection); [Best-of-N and Verifier-Guided Sampling](#best-of-n-and-verifier-guided-sampling); [Greedy Decoding](#greedy-decoding)

**Sources:** Willard & Louf, *Efficient Guided Generation for Large Language Models* (2023); Geng et al., *Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning* (2023); Shin et al., *Constrained Language Models Yield Few-Shot Semantic Parsers* (2021); vLLM structured-output documentation.

<a id="speculative-decoding"></a>
### Speculative Decoding

**Family:** Inference › Acceleration  
**Maturity:** Established  
**Covers:** speculative decoding, draft-target decoding, speculative sampling, draft model verification

**What it does:** Uses a faster draft process to propose several future tokens, then lets the target model score those tokens in parallel and accept or reject them with a correction rule.

**Improves:** Lowers per-token latency when autoregressive decoding is memory-bound and the draft proposals are often accepted, without changing the target distribution under the standard rejection-sampling algorithm.

**Makes worse:** Adds draft compute, extra memory, and verification complexity. Speedups disappear or reverse when the draft disagrees often, when batches are large, or when the target model is already compute-bound.

**Pros:**
- Can speed up single-stream generation without changing the target model's output distribution when implemented exactly.
- Works with many draft sources, including small models, n-gram lookups, and specialized heads.

**Cons:**
- Needs a compatible draft and careful kernel support for multi-token verification.
- Tuning the draft length and managing rejection logic adds operational complexity.

**Full description:** The draft process proposes a block of tokens. The target model computes the probabilities of all proposed tokens in one forward pass. Standard speculative sampling accepts a proposed token with probability `min(1, p_target / p_draft)` and otherwise samples from a corrected residual distribution, which preserves the target model's distribution. Faster variants use greedy verification or heuristic acceptance with a small quality risk. The key metric is accepted tokens per target verification, multiplied by the time saved minus draft and verification overhead. A small draft model helps when it is much cheaper than the target, but a weak draft lowers acceptance. Speculative decoding helps latency-sensitive single streams more than high-throughput batched serving, where extra draft work can reduce overall throughput. Always benchmark on real prompts, output lengths, and batch sizes, and check that the implementation preserves the output contract you need.

**Use it when:** Single-request latency matters and a cheap draft has a high acceptance rate on your workload.

**Avoid it when:** Batched throughput is the main goal, or no good draft process is available.

**See also:** [Self-Speculative Decoding](#self-speculative-decoding); [Medusa](#medusa); [EAGLE](#eagle); [Rejection Sampling](#rejection-sampling)

**Sources:** Leviathan, Kalman & Matias, *Fast Inference from Transformers via Speculative Decoding* (2022); Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling* (2023).

<a id="self-speculative-decoding"></a>
### Self-Speculative Decoding

**Family:** Inference › Acceleration  
**Maturity:** Research  
**Covers:** self-speculative decoding, draft-and-verify, early-exit drafting, LayerSkip

**What it does:** Uses the same model to propose draft tokens, usually by skipping some layers or exiting early, and then verifies the draft with the full model.

**Improves:** Avoids storing and running a second draft model, which is attractive when memory is tight. Exact verification can preserve the full model's output behavior while still reducing latency.

**Makes worse:** Draft quality depends on how well early layers or skipped paths predict the full model. It may require special training, extra exit heads, or careful layer-selection heuristics that can add complexity.

**Pros:**
- Keeps one set of weights and one deployment artifact.
- Can reuse existing model layers instead of training a separate small model.

**Cons:**
- Naive layer skipping often gives poor acceptance and little or no speedup.
- Training-time changes such as layer dropout or early-exit losses add engineering cost.

**Full description:** Self-speculative decoding treats a reduced version of the target model as the draft. In draft-and-verify methods, a subset of layers or an early-exit head generates candidate tokens, and a full forward pass checks them. LayerSkip trains a model with layer dropout and an early-exit loss so intermediate layers can act as useful drafters; verification then recovers the full-model behavior. The approach is appealing for memory-constrained deployment and for models that will be served many times. However, the speedup is not automatic: if early layers disagree with the full model, the verifier rejects many candidates and extra work dominates. Profile the actual layer-skip policy and acceptance rate on your workload. Also distinguish verification that preserves the target distribution from heuristic accept rules that trade some output fidelity for speed.

**Use it when:** You can adapt the model for early exit and want speculative speedups without a separate draft model.

**Avoid it when:** You cannot retrain or modify the model, or initial tests show low draft acceptance.

**See also:** [Speculative Decoding](#speculative-decoding); [EAGLE](#eagle); [Medusa](#medusa)

**Sources:** Zhang et al., *Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding* (2023); Elhoushi et al., *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding* (2024).

<a id="n-gram-speculation"></a>
### N-gram Speculation

**Family:** Inference › Acceleration  
**Maturity:** Specialized  
**Covers:** n-gram speculation, n-gram drafting, prompt lookup decoding, lookup decoding, token-copy speculation

**What it does:** Finds a matching suffix in the prompt or a cache and copies the tokens that followed a previous occurrence as draft tokens for the target model to verify.

**Improves:** Provides draft tokens with almost no neural draft model cost, and works particularly well when the answer repeats material from the prompt or an earlier document.

**Makes worse:** Acceptance is highly task-dependent. On novel text the method proposes few useful tokens, and maintaining lookup structures adds memory and bookkeeping.

**Pros:**
- Very cheap to add to an existing serving stack because no draft model is trained.
- Strong acceleration on copying, rewriting, code editing, and retrieval-heavy tasks.

**Cons:**
- Gives little or no benefit on open-ended generation that does not reuse input spans.
- Draft lengths and matching rules need tuning to avoid wasted verification passes.

**Full description:** Prompt lookup decoding searches the input for the current suffix and takes the continuation after a match as a draft. N-gram speculation generalizes this idea with cached token sequences or tables. The target model verifies the proposed continuation in one parallel pass, so output correctness is controlled by the verification step rather than by the lookup accuracy. The method is appealing because it adds no draft neural network and no training step. Its weakness is coverage: if the output does not copy any input or recent text, there is nothing useful to propose. It is a good fit for summarization, quoting, document editing, and code that repeats identifiers. Measure acceptance per task and cap draft length. Be careful with caches shared across users, because cached n-grams can contain data from another request.

**Use it when:** Outputs frequently reuse phrases, identifiers, or spans from the prompt and latency matters.

**Avoid it when:** Generation is mostly novel, or shared lookup caches would create a privacy risk.

**See also:** [Speculative Decoding](#speculative-decoding); [Self-Speculative Decoding](#self-speculative-decoding); [Constrained Decoding](#constrained-decoding)

**Sources:** Saxena, *Prompt Lookup Decoding* (2023, open-source implementation); Yang et al., *Inference with Reference: Lossless Acceleration of Large Language Models* (2023).

<a id="medusa"></a>
### Medusa

**Family:** Inference › Acceleration  
**Maturity:** Specialized  
**Covers:** Medusa, Medusa heads, multiple decoding heads, Medusa tree decoding

**What it does:** Adds several lightweight prediction heads on top of a frozen model so they can propose tokens at future offsets, then builds candidate paths and verifies them with the base model in one pass.

**Improves:** Enables self-contained speculative decoding without a separate draft model. The extra heads are small compared with the base model and can be trained while the base weights stay frozen.

**Makes worse:** Adds training cost, head parameters, and tree-verification work. The default typical-acceptance rule is a heuristic and does not guarantee the exact base-model distribution.

**Pros:**
- Avoids hosting a second full model for drafting.
- Can be added to an existing frozen checkpoint with a relatively small training job.

**Cons:**
- Needs task and model retraining when the base model or domain changes.
- Speedup varies with acceptance and batch size, and heuristic acceptance can shift output quality.

**Full description:** Medusa adds multiple decoding heads that read the base model's last hidden state and predict tokens at positions two, three, and later offsets. At inference, the heads propose a tree of candidate continuations. The base model scores all candidates in one forward pass, and a policy chooses how many tokens to accept. This is similar in spirit to speculative decoding, but the draft comes from heads attached to the target model instead of a separate draft network. The framework can also use the heads in a simpler multi-token mode. Because the heads are trained separately, their predictions can drift on out-of-domain prompts. The acceptance policy is another trade-off: strict rejection sampling is more faithful to the base model, while heuristics can improve speed at some quality risk. Profile acceptance rate, output quality, and latency together.

**Use it when:** You control the model and can fine-tune extra heads, and you want speculative speedups without a second model.

**Avoid it when:** You cannot train the model, or your contract requires exact target-model sampling.

**See also:** [Speculative Decoding](#speculative-decoding); [EAGLE](#eagle); [Tree-Based Speculation](#tree-based-speculation); [Rejection Sampling](#rejection-sampling)

**Sources:** Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* (2024).

<a id="eagle"></a>
### EAGLE

**Family:** Inference › Acceleration  
**Maturity:** Specialized  
**Covers:** EAGLE, EAGLE-2, feature-level speculative decoding, feature prediction drafting

**What it does:** Trains a lightweight autoregressive draft head on the target model's hidden features, then uses it to propose a tree of candidate tokens that the target verifies.

**Improves:** Feature-level drafting is often more accurate than token-level drafting, so acceptance can be higher and latency lower than simpler draft heads.

**Makes worse:** Requires training a draft module and integrating tree verification into the serving engine. The extra machinery adds memory, tuning choices, and possible output-contract differences when heuristic acceptance is used.

**Pros:**
- Uses the target model's rich internal features rather than only generated token IDs.
- Can deliver large latency gains in single-stream generation when acceptance is high.

**Cons:**
- Draft training and tree verification are more complex than adding a small draft model.
- Speedup depends on task, batch size, and draft-tree policy, and must be measured.

**Full description:** EAGLE keeps the target model frozen and trains a small draft network that predicts the next feature and token from the target's feature sequence. Draft tokens come from this feature-level model, and EAGLE-2 adds a dynamic draft tree that expands more promising branches. The target model verifies candidate paths in parallel. This design aims to reduce the mismatch between a separate draft model's distribution and the target model's distribution. It is not free: the serving stack must support tree attention or multi-token verification, and the draft head must be trained for the target checkpoint. Some acceleration modes use heuristic acceptance rather than exact rejection sampling, which can slightly change outputs. Treat it as a serving optimization that needs end-to-end measurement on real traffic, not as a model improvement.

**Use it when:** You serve a fixed model at low-to-moderate batch sizes and can add a trained feature-level draft head.

**Avoid it when:** Your engine cannot verify candidate trees efficiently, or high-throughput batching already saturates the accelerators.

**See also:** [Speculative Decoding](#speculative-decoding); [Medusa](#medusa); [Tree-Based Speculation](#tree-based-speculation); [Self-Speculative Decoding](#self-speculative-decoding)

**Sources:** Li et al., *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty* (2024); Li et al., *EAGLE-2: Faster and Better LLM Generation with Dynamic Draft Trees* (2024).

<a id="tree-based-speculation"></a>
### Tree-Based Speculation

**Family:** Inference › Acceleration  
**Maturity:** Specialized  
**Covers:** tree-based speculation, tree speculative decoding, tree attention verification, branch verification

**What it does:** Builds a tree of candidate continuations from one or more draft sources and verifies many branches together in a single target-model pass using a tree-aware attention mask.

**Improves:** Tests more continuations per target pass than a single linear draft, which can raise the chance that at least one branch is accepted. Shared prefixes avoid recomputing work for every branch.

**Makes worse:** Verification cost and working memory grow with tree size. Serving engines need tree-aware attention kernels and careful scheduling, and large trees can waste more work than they save.

**Pros:**
- Supports multiple draft paths, multiple draft models, or several candidate heads at once.
- Keeps shared prefixes compact while exploring different continuations.

**Cons:**
- Tree construction and verification are substantially more complex than linear drafting.
- The optimal tree shape depends on acceptance patterns and hardware, so it needs tuning.

**Full description:** A linear speculative decoder proposes one path. Tree-based speculation instead proposes several paths that share prefixes, then flattens the tree into a sequence layout with a custom attention mask. Each node can attend only to its ancestors, so one target forward pass scores every branch as if it had been decoded separately. The verifier chooses the longest accepted path or a valid branch according to the acceptance rule. This idea underpins several acceleration systems and combines naturally with multiple decoding heads. The benefit depends on tree size, depth, and acceptance. A tree that is too broad spends target compute on branches that will be rejected; a tree that is too narrow gives little extra coverage. Measure accepted tokens per target pass, memory use, and latency at your real batch sizes. If acceptance is heuristic rather than exact rejection sampling, recheck output quality.

**Use it when:** You have a serving engine with tree verification and several plausible continuations benefit from parallel checking.

**Avoid it when:** Your engine supports only linear verification, or the tree would usually waste more target compute than it saves.

**See also:** [Speculative Decoding](#speculative-decoding); [Medusa](#medusa); [EAGLE](#eagle)

**Sources:** Miao et al., *SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification* (2023); Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* (2024).

<a id="multi-token-prediction"></a>
### Multi-Token Prediction

**Family:** Inference and training › Multi-step prediction  
**Maturity:** Specialized  
**Covers:** multi-token prediction, MTP, multi-step prediction heads, future-token prediction heads

**What it does:** Trains the model or extra heads to predict several future tokens from each position instead of only the immediate next token, and can reuse those predictions as draft candidates during decoding.

**Improves:** Provides a denser training signal and encourages representations that plan further ahead. At inference, the extra heads can propose draft tokens without a separate draft model.

**Makes worse:** Adds parameters, loss terms, and memory during training. At decoding time the extra predictions need verification, and independent heads can disagree or produce low-quality drafts.

**Pros:**
- Can improve both representation quality and speculative-decoding readiness in one training change.
- Provides a natural source of draft tokens for self-contained acceleration.

**Cons:**
- Not every model or scale benefits, and training cost rises.
- Draft heads alone do not guarantee faster decoding; acceptance and serving support decide the gain.

**Full description:** A standard causal language model predicts token `t+1` from position `t`. Multi-token prediction adds heads or a sequential module that predicts tokens `t+2`, `t+3`, and beyond. At training time each head receives a loss, which gives the shared trunk more supervision about future structure. At inference time the extra heads can generate candidate tokens that a verifier accepts or rejects, similar to speculative decoding. DeepSeek-V3, for example, uses a multi-token prediction module as an auxiliary training and inference component. The design has two main choices: parallel heads are simpler but make independent assumptions about later tokens, while sequential heads capture dependence but add compute. Treat the quality effect and the speed effect separately. Measure task accuracy, acceptance rate, and end-to-end latency; do not assume that adding heads automatically accelerates production serving.

**Use it when:** You are pretraining a model and want an auxiliary objective that can also support drafting later.

**Avoid it when:** You are adapting an existing checkpoint without retraining, or you already have a better draft mechanism.

**See also:** [Speculative Decoding](#speculative-decoding); [Medusa](#medusa); [EAGLE](#eagle)

**Sources:** Gloeckle et al., *Better & Faster Large Language Models via Multi-token Prediction* (2024); DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024).

<a id="lookahead-decoding"></a>
### Lookahead Decoding

**Family:** Inference › Acceleration  
**Maturity:** Research  
**Covers:** lookahead decoding, lookahead window, n-gram pool, parallel lookahead

**What it does:** Runs parallel lookahead branches that generate candidate n-grams while the main decoding stream advances, stores those candidates in a pool, and uses matching n-grams to verify several tokens at once without a draft model.

**Improves:** Can break some of the sequential dependency of autoregressive decoding without training or hosting a second model. It exploits spare parallel compute on the accelerator.

**Makes worse:** Adds window state, a candidate pool, and complex kernel coordination. Gains fall when the pool rarely matches, when memory is tight, or when the serving batch already uses the accelerator efficiently.

**Pros:**
- Requires no separate draft network and no model retraining.
- Can expose useful parallelism on workloads with spare accelerator capacity.

**Cons:**
- Implementation complexity is high, and support is limited compared with standard speculative decoding.
- Extra computation can be wasted on candidates that are never used.

**Full description:** Lookahead decoding views greedy autoregressive generation as solving a system of nonlinear equations. It keeps a fixed-size lookahead window where several positions are updated in parallel from different starting points. The resulting n-grams are stored in a pool, and when the current context matches a pooled n-gram, the decoder can verify multiple upcoming tokens at once. This can reduce the number of sequential target passes even without a draft model. The cost is extra parallel computation and state management, so the method is most relevant when the hardware has idle parallel capacity during decode. It is not a universal replacement for speculative decoding, and its output contract needs careful testing. Evaluate it on real prompt and output lengths, with the batch sizes you actually serve; a speedup on a single-stream demo may vanish in a busy batched server.

**Use it when:** You can integrate a specialized decoder and want draft-free parallelism on latency-sensitive workloads.

**Avoid it when:** You need a mature, widely supported serving path, or your accelerator is already saturated by batching.

**See also:** [Speculative Decoding](#speculative-decoding); [Jacobi and Blockwise Parallel Decoding](#jacobi-and-blockwise-parallel-decoding); [N-gram Speculation](#n-gram-speculation)

**Sources:** Fu et al., *Break the Sequential Dependency of LLM Inference Using Lookahead Decoding* (2024).

<a id="jacobi-and-blockwise-parallel-decoding"></a>
### Jacobi and Blockwise Parallel Decoding

**Family:** Inference › Acceleration  
**Maturity:** Research  
**Covers:** Jacobi decoding, Jacobi iteration decoding, blockwise parallel decoding, block parallel decoding, speculative block decoding

**What it does:** Guesses several future tokens at once and updates them in parallel: Jacobi decoding iterates the guesses until they agree with the sequential greedy result, while blockwise parallel decoding uses trained auxiliary heads to propose a block that is then verified.

**Improves:** Both methods aim to produce several tokens per model pass without a separate full draft model, using idle parallel compute or lightweight prediction heads.

**Makes worse:** Jacobi decoding needs several iterations and can converge slowly; blockwise decoding needs trained heads and a verifier. Neither guarantees speedup on every workload, and the extra logic complicates serving.

**Pros:**
- Exploits parallel hardware that is underused during ordinary token-by-token decoding.
- Offers a path to multi-token generation with modest extra model parameters.

**Cons:**
- Convergence or acceptance varies by prompt, and wasted computation can outweigh savings.
- Sampling-based generation requires additional correction logic to preserve the distribution.

**Full description:** Jacobi decoding starts with arbitrary tokens for future positions and applies the model repeatedly to all positions in parallel. Under suitable conditions the guesses converge to the same tokens that left-to-right greedy decoding would produce, but the number of rounds depends on the input. Blockwise parallel decoding takes a different route: small auxiliary heads predict a block of future tokens, and the main model verifies the block. Both methods trade sequential latency for parallel work. They are most useful when a single stream leaves compute idle and when an engine can verify blocks cheaply. They require careful testing for exactness, because different stopping rules, floating-point details, or acceptance heuristics can change outputs. Benchmark convergence steps, accepted block length, and end-to-end latency rather than counting only the theoretical tokens per pass.

**Use it when:** You have spare parallel compute and can integrate an experimental decoder with exact verification.

**Avoid it when:** You need guaranteed low tail latency, or the serving stack cannot support block verification.

**See also:** [Lookahead Decoding](#lookahead-decoding); [Speculative Decoding](#speculative-decoding); [Rejection Sampling](#rejection-sampling)

**Sources:** Santilli et al., *Accelerating Transformer Inference for Translation via Parallel Decoding* (2023); Stern, Shazeer & Uszkoreit, *Blockwise Parallel Decoding for Deep Autoregressive Models* (2018).

<a id="diffusion-decoding"></a>
### Diffusion Decoding

**Family:** Inference › Non-autoregressive decoding  
**Maturity:** Research  
**Covers:** diffusion decoding, masked diffusion decoding, parallel token refinement, iterative denoising decoding

**What it does:** Starts from masked or noisy token positions and repeatedly refines or denoises a block of tokens in parallel instead of committing to one token at a time from left to right.

**Improves:** Generates and edits multiple positions together, supports bidirectional context and infilling more naturally, and can produce a block in fewer sequential model calls on some workloads.

**Makes worse:** Needs multiple denoising steps and a commit or remasking policy. Early token choices can be hard to undo, and serving tooling for diffusion language models is less mature than for autoregressive models.

**Pros:**
- Parallel refinement can exploit hardware better than strict token-by-token generation.
- Naturally handles fill-in-the-middle and revision of already drafted spans.

**Cons:**
- Quality depends on step count, confidence ranking, and remasking strategy.
- KV caching, batching, and deterministic output control are more complex than in standard decoders.

**Full description:** Diffusion language models define a corruption process that masks or noises tokens, then learn to reverse it. Masked diffusion models are a common discrete form: a block starts with mask tokens, the model predicts candidates for every masked position, and a schedule commits the most confident tokens while leaving uncertain positions masked for later rounds. Diffusion decoding is the inference procedure that chooses the number of steps, which positions to reveal, and how to handle conflicts between rounds. Unlike autoregressive decoding, later context can influence earlier tokens, which helps infilling and constrained editing. The risk is that an early wrong commitment steers the rest of the block. Some decoders allow remasking or use a final verifier to mitigate this. Treat the method as a different generation paradigm, not a drop-in flag on a standard causal model, and measure quality, number of model calls, and latency per task.

**Use it when:** You use a diffusion language model, or you need parallel block refinement and bidirectional editing.

**Avoid it when:** You rely on standard autoregressive serving features, or your task needs cheap exact left-to-right continuation.

**See also:** [Blockwise Parallel Decoding](#jacobi-and-blockwise-parallel-decoding); [Constrained Decoding](#constrained-decoding); [Rejection Sampling](#rejection-sampling)

**Sources:** Li et al., *Diffusion-LM Improves Controllable Text Generation* (2022); Nie et al., *Scaling up Masked Diffusion Models on Text* (2024); Sahoo et al., *Simple and Effective Masked Diffusion Language Models* (2024).

<a id="rejection-sampling"></a>
### Rejection Sampling

**Family:** Inference › Sampling  
**Maturity:** Established  
**Covers:** rejection sampling, accept-reject sampling, speculative rejection sampling, target-distribution correction

**What it does:** Draws proposals from a cheaper distribution and accepts or rejects them using a correction rule so the accepted samples follow the desired target distribution.

**Improves:** Lets a fast draft or proposal process stand in for an expensive target distribution without introducing sampling bias when the algorithm and bounds are correct.

**Makes worse:** Low acceptance wastes proposal work, and the correction needs a tractable bound or exact target probabilities. Bookkeeping increases as vocabulary and candidate count grow.

**Pros:**
- Preserves the target distribution exactly under the standard algorithm.
- Separates cheap proposal generation from expensive evaluation, which is useful in speculative decoding.

**Cons:**
- Bad proposals cause many rejected samples and make the method slower than direct sampling.
- Incorrect bounds or approximate acceptance rules can silently change the output distribution.

**Full description:** In speculative decoding, the draft model proposes a token with probability `q`, and the target model supplies `p`. The token is accepted with probability `min(1, p/q)`, and rejected proposals are replaced by a sample from the normalized positive difference between `p` and `q`. This is the reason correctly implemented speculative decoding is called lossless: it samples from the target model's distribution while using cheap proposals most of the time. Outside speculative decoding, rejection sampling is a general Monte Carlo technique for sampling from a target distribution when direct sampling is hard. Its efficiency depends on how closely the proposal covers the target. For language models, the important engineering questions are whether proposal probabilities are available, whether acceptance is exact, and whether rejection overhead overwhelms the saved target passes. Do not label a heuristic accept rule as exact rejection sampling without checking the math.

**Use it when:** You have a cheap proposal distribution and need exact samples from an expensive target distribution.

**Avoid it when:** Proposal quality is low, or the implementation cannot compute the correction accurately.

**See also:** [Speculative Decoding](#speculative-decoding); [Top-k, Top-p, and Min-p Sampling](#top-k-top-p-and-min-p-sampling); [Best-of-N and Verifier-Guided Sampling](#best-of-n-and-verifier-guided-sampling)

**Sources:** Robert & Casella, *Monte Carlo Statistical Methods* (2004); Leviathan, Kalman & Matias, *Fast Inference from Transformers via Speculative Decoding* (2022); Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling* (2023).

<a id="best-of-n-and-verifier-guided-sampling"></a>
### Best-of-N and Verifier-Guided Sampling

**Family:** Inference › Candidate selection  
**Maturity:** Established  
**Covers:** best-of-N sampling, best-of-n, verifier-guided sampling, verifier-guided decoding, rerank sampling

**What it does:** Generates several candidate outputs, scores or checks each one with a reward model, verifier, unit test, or other grader, and returns the best-scoring candidate.

**Improves:** Raises task success when the verifier correlates with correctness, because the system can spend more inference compute to find a better candidate without changing the base model.

**Makes worse:** Costs roughly N times as much generation, and a flawed verifier can select confident wrong answers or reward style over truth. Selection also narrows output diversity.

**Pros:**
- Simple to add around an existing model and easy to scale compute up or down.
- Works especially well when an automatic checker, such as a test suite or proof checker, is available.

**Cons:**
- Quality is capped by the verifier, so verifier errors become system errors.
- High N increases latency, energy use, and cost, and may over-optimize the verifier's weaknesses.

**Full description:** Best-of-N draws `N` samples from the policy and chooses the candidate with the highest verifier score. Verifier-guided decoding can apply the verifier earlier, filtering partial candidates or expanding promising branches, but the central idea is the same: trade generation compute for selection quality. The method is only as good as the verifier and the candidate coverage. If none of the N samples is correct, selection cannot recover; if the verifier rewards a plausible but wrong explanation, larger N can make the system worse by giving the verifier more chances to be fooled. This is related to reward overoptimization. Prefer verifiers grounded in execution, formal checks, or retrieval-backed facts when possible, and calibrate learned verifiers on held-out tasks. Compare best-of-N with self-consistency and with simply fine-tuning on more data. Report the compute budget, because a win at N equals 64 is not comparable to a single sample.

**Use it when:** A trusted automatic verifier exists and you can afford several candidate generations.

**Avoid it when:** The only grader is a weak learned model, or latency and compute budgets forbid multiple samples.

**See also:** [Self-Consistency Decoding](#self-consistency-decoding); [Rejection Sampling](#rejection-sampling); [Speculative Decoding](#speculative-decoding)

**Sources:** Cobbe et al., *Training Verifiers to Solve Math Word Problems* (2021); Gao, Schulman & Hilton, *Scaling Laws for Reward Model Overoptimization* (2023); Lightman et al., *Let's Verify Step by Step* (2023).

<a id="self-consistency-decoding"></a>
### Self-Consistency Decoding

**Family:** Inference › Candidate aggregation  
**Maturity:** Established  
**Covers:** self-consistency, self-consistency decoding, self-consistency sampling, majority-vote decoding

**What it does:** Samples several diverse reasoning paths for the same prompt and returns the final answer that appears most consistently across those paths.

**Improves:** Improves accuracy on reasoning tasks with discrete, comparable answers by averaging out individual reasoning mistakes. It needs no verifier and no model retraining.

**Makes worse:** Multiplies generation cost by the number of samples, requires answer extraction and equivalence matching, and can amplify a shared wrong belief when errors are correlated.

**Pros:**
- Simple to implement around any sampling API and broadly effective on math and logic benchmarks.
- Provides a natural confidence signal from agreement across samples.

**Cons:**
- Gives little benefit on open-ended tasks where outputs cannot be compared by majority vote.
- Correlated model errors can produce a confident but wrong consensus.

**Full description:** Self-consistency replaces greedy chain-of-thought decoding with multiple sampled reasoning paths, usually at a non-zero temperature. Each path ends in an answer; the system extracts and normalizes those answers, clusters equivalent ones, and selects the largest cluster. Unlike best-of-N, it does not need a learned reward model, but it does need a reliable way to tell when two answers mean the same thing. The method works best when the problem has a checkable final answer and the model's different paths make partly independent errors. It weakens when all samples repeat the same faulty assumption, when answer extraction fails, or when sampling settings produce near-identical paths. It is also not a substitute for truthful reasoning: a majority can be wrong. Use several samples only when the accuracy gain is worth the added cost, and measure both coverage and consistency.

**Use it when:** The task has a comparable final answer and you can afford several sampled reasoning paths.

**Avoid it when:** Outputs are open-ended, answer extraction is unreliable, or errors are likely to be highly correlated.

**See also:** [Best-of-N and Verifier-Guided Sampling](#best-of-n-and-verifier-guided-sampling); [Temperature Sampling](#temperature-sampling); Self-Consistency for Reasoning

**Sources:** Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models* (2022); Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* (2022).

<a id="stop-sequence-detection"></a>
### Stop-Sequence Detection

**Family:** Inference › Generation control  
**Maturity:** Established  
**Covers:** stop-sequence detection, stop strings, stop tokens, end-of-sequence detection, end-of-turn detection

**What it does:** Watches generated tokens or decoded text and ends generation when a configured stop string, stop token, end-of-sequence token, or end-of-turn marker appears.

**Improves:** Bounds output length and cost, enforces chat or tool-call boundaries, and prevents a model from continuing past the intended answer.

**Makes worse:** A stop string that can occur in legitimate content may cut off a correct answer. String matching across token boundaries and partial matches adds subtle bugs if the implementation is careless.

**Pros:**
- Cheap and effective control over turn boundaries, output budgets, and simple formats.
- Supported by nearly every inference API and serving engine.

**Cons:**
- Text-level stops can collide with content, while token-level stops require model-specific IDs.
- Stop sequences alone do not guarantee a maximum budget unless a separate token limit is enforced.

**Full description:** Generation loops usually stop when the model emits an end-of-sequence token, when a configured stop token ID appears, or when a decoded string matches a stop sequence. Serving engines may trim the matched string from the returned text, and chat templates use special tokens to mark turn boundaries. The tricky cases are multi-token stop strings, overlapping prefixes, and models that emit whitespace or invisible characters around a marker. A stop string such as “Answer:” can occur in ordinary prose, and a missing stop token can let a model ramble until the hard token limit. Use explicit stop token IDs where the tokenizer supports them, keep a separate maximum token budget, and test edge cases such as a stop sequence split across tokens. Stop detection is a control mechanism, not a safety mechanism; it should not be the only guard on a tool call or action.

**Use it when:** You need to enforce turn boundaries, output limits, or a simple protocol ending.

**Avoid it when:** The stop text is likely to appear in valid content, or you need semantic safety enforcement.

**See also:** [Constrained Decoding](#constrained-decoding); [Greedy Decoding](#greedy-decoding); [Temperature Sampling](#temperature-sampling)

**Sources:** Hugging Face Transformers documentation on generation stopping criteria; vLLM documentation on stop strings and stop token IDs; OpenAI API documentation on stop sequences.

<a id="fp32"></a>
### FP32

**Family:** Numerical formats › Floating point  
**Maturity:** Established  
**Covers:** FP32, single precision, 32-bit floating point, float32

**What it does:** Stores each number in the IEEE 754 32-bit single-precision format, with one sign bit, eight exponent bits, and a 23-bit fraction field.

**Improves:** Gives a familiar high-precision baseline with enough range for most training and inference workloads, and avoids many rounding and overflow problems seen at lower precision.

**Makes worse:** Uses four bytes per value and more memory bandwidth than 16-bit or 8-bit formats. It leaves accelerator throughput unused when hardware has faster low-precision matrix units.

**Pros:**
- Broad software support and a stable reference for checking lower-precision results.
- Enough precision and range for sensitive reductions and master weights.

**Cons:**
- Stores twice as much data as FP16 or BF16 for the same parameter count.
- Can be much slower than supported low-precision tensor operations.

**Full description:** FP32 allocates eight exponent bits for dynamic range and 23 explicit fraction bits for precision. It is a common default for training baselines, and many mixed-precision training recipes still keep an FP32 copy of the weights plus FP32 accumulation for sensitive operations. For inference, FP32 is usually unnecessary when a model runs well in BF16 or FP16, and on memory-bound models it can double the cost of reading weights for every token. Reducing storage to a lower precision therefore often helps more than adding arithmetic units. Keep FP32 available for numerical debugging, small sensitive layers, and checks that a quantized or half-precision model has not drifted.

**Use it when:** You need a precise baseline, are debugging numerical instability, or your hardware and model are small enough that memory traffic is not a bottleneck.

**Avoid it when:** Memory capacity or memory bandwidth limits serving and the model tolerates lower precision.

**See also:** [TF32, FP16, and BF16](#tf32-fp16-and-bf16); [FP8](#fp8); [Quantization-Aware Training](#quantization-aware-training)

**Sources:** IEEE, *IEEE Standard for Floating-Point Arithmetic, IEEE 754-2019*; Micikevicius et al., *Mixed Precision Training* (2017); NVIDIA CUDA C++ Programming Guide.

<a id="tf32-fp16-and-bf16"></a>
### TF32, FP16, and BF16

**Family:** Numerical formats › Reduced-precision floating point  
**Maturity:** Hardware-dependent  
**Covers:** TF32, TensorFloat-32, FP16, half precision, BF16, bfloat16

**What it does:** Uses compact floating-point encodings with fewer bits than FP32: TF32 has an 8-bit exponent and 10-bit fraction, FP16 has a 5-bit exponent and 10-bit fraction, and BF16 has an 8-bit exponent and 7-bit fraction.

**Improves:** Cuts memory use and raises matrix-multiply throughput on supported accelerators. BF16 keeps most of FP32's dynamic range, while FP16 gives more fraction precision at the cost of a narrower range.

**Makes worse:** Lower precision can cause rounding, overflow, or underflow, especially in gradients and accumulations. FP16 often needs loss scaling, and TF32 is tied to specific NVIDIA matrix paths rather than being a universal storage format.

**Pros:**
- BF16 is often stable enough for large-model training without complex loss scaling.
- TF32 can accelerate FP32-style workflows with relatively little code change on supported GPUs.
- FP16 is widely supported and offers good precision for many inference workloads.

**Cons:**
- The best choice depends on accelerator generation, kernel support, and layer sensitivity.
- Reduced mantissa bits can shift model behavior, so accuracy must be rechecked.

**Full description:** These formats allocate bits differently. FP16 and BF16 both occupy 16 bits; BF16 spends bits on the exponent, so it represents very large and very small values like FP32, but with coarser steps between values. FP16 has finer steps but overflows more easily, which is why mixed-precision training often uses loss scaling and keeps FP32 master weights. TF32 is a 19-bit internal compute format on NVIDIA tensor cores: inputs are rounded to a 10-bit fraction, while accumulation is typically FP32. It is commonly enabled for matrix multiplications without changing how tensors are stored. The practical rule is to test the whole workload, not only the loss curve: compare task accuracy, numerical stability, throughput, and memory. Some operations, such as normalization, softmax, and optimizer updates, are often safer in higher precision.

**Use it when:** Your accelerator supports the format, and you want a standard memory and throughput reduction with moderate numerical risk.

**Avoid it when:** A sensitive layer overflows in FP16, or your hardware lacks efficient support for the chosen format.

**See also:** [FP32](#fp32); [FP8](#fp8); [Post-Training Quantization](#post-training-quantization)

**Sources:** Micikevicius et al., *Mixed Precision Training* (2017); Kalamkar et al., *A Study of BFLOAT16 for Deep Learning Training* (2019); IEEE 754-2019; NVIDIA TensorFloat-32 documentation.

<a id="fp8"></a>
### FP8

**Family:** Numerical formats › Reduced-precision floating point  
**Maturity:** Hardware-dependent  
**Covers:** FP8, 8-bit floating point, E4M3, E5M2, FP8 formats

**What it does:** Uses 8-bit floating-point encodings, commonly E4M3 with four exponent bits and three fraction bits for weights and activations, and E5M2 with five exponent bits and two fraction bits for values that need more range.

**Improves:** Halves the storage and bandwidth of 16-bit values and unlocks faster matrix paths on accelerators with native FP8 support. With good scaling, it can accelerate both inference and some training workloads.

**Makes worse:** The small dynamic range and low precision require per-tensor or block scaling, mixed-precision fallbacks, and careful kernel support. Sensitive layers can lose accuracy, and not every accelerator generation can execute FP8 efficiently.

**Pros:**
- Can substantially reduce serving cost on supported hardware compared with BF16.
- Two encodings let engineers trade precision for range within the same 8-bit family.

**Cons:**
- Needs scaling, calibration, or training adjustments to avoid overflow and underflow.
- Framework and kernel support varies, so a format that works on one GPU may not run on another.

**Full description:** FP8 packs a floating-point value into one byte. E4M3 keeps more fraction bits for fine resolution, while E5M2 looks more like FP16 and gives a wider exponent range. Because 8 bits cannot cover both wide range and fine precision, production systems usually attach a scale to each tensor, channel group, or block. Weights, activations, and gradients have different distributions and may use different encodings. FP8 inference can use pre-computed weight scales and calibrated activation scales; FP8 training needs scaling updates and higher-precision accumulation. DeepSeek-V3's technical report describes large-scale FP8 training with these kinds of safeguards. The gains are real only when the hardware has native FP8 tensor operations and the model tolerates the precision loss. Validate on long-context, reasoning, and rare-language cases, because average benchmark scores can hide localized damage.

**Use it when:** You serve or train on FP8-capable hardware and can validate scaled quantization end to end.

**Avoid it when:** Your hardware lacks fast FP8 kernels, or your task is highly sensitive to small numerical changes.

**See also:** [TF32, FP16, and BF16](#tf32-fp16-and-bf16); [INT8 and INT4 Quantization](#int8-and-int4-quantization); [Quantization Calibration and Dequantization](#quantization-calibration-and-dequantization)

**Sources:** Micikevicius et al., *FP8 Formats for Deep Learning* (2022); DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024); NVIDIA Transformer Engine documentation.

<a id="int8-and-int4-quantization"></a>
### INT8 and INT4 Quantization

**Family:** Quantization › Integer formats  
**Maturity:** Established  
**Covers:** INT8, INT4, 8-bit integer quantization, 4-bit integer quantization, integer quantization

**What it does:** Maps floating-point weights or activations to signed or unsigned integers with a scale and optional zero point, so matrices can be stored and often computed with 8-bit or 4-bit values.

**Improves:** Reduces model memory and memory traffic. INT8 is a mature way to speed up inference with W8A8 or W8A16 kernels, while INT4 enables much larger models to fit on smaller devices.

**Makes worse:** Integer rounding removes precision, and activation outliers can cause large errors. INT4 weight-only methods often hurt reasoning or rare-token quality unless weights are grouped and salient channels are protected.

**Pros:**
- Broad hardware and library support, especially for INT8.
- INT4 gives large memory savings and is well suited to memory-bound single-stream inference.

**Cons:**
- Needs calibration or careful algorithm design to preserve accuracy.
- Mixed INT4 compute paths are less universally supported and may require dequantization before matrix work.

**Full description:** Affine integer quantization stores `q = round(x / s) + z`, where `s` is a scale and `z` is a zero point, and reconstructs an approximation by reversing the formula. Weights are usually quantized per channel or per group, which gives each block its own scale and limits the damage from outliers. INT8 commonly quantizes both weights and activations for integer matrix multiplication; INT4 is frequently used for weights only, leaving activations in 16-bit because they are more sensitive. The memory savings are easy to state, but speedups depend on kernel support: if every INT4 weight must be unpacked and multiplied in 16-bit, the model may be smaller without being much faster. Compare both memory and latency, and test with generation tasks that expose reasoning and long-context errors, not only a small classification set.

**Use it when:** You need a well-supported memory reduction and can choose a quantization recipe validated for your model and hardware.

**Avoid it when:** Low-bit errors concentrate in sensitive layers, or no fast kernel exists for the precision combination you want.

**See also:** [Sub-4-Bit Quantization](#sub-4-bit-quantization); [GPTQ](#gptq); [AWQ](#awq); [NF4](#nf4)

**Sources:** Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (2018); Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (2022); Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (2022); Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* (2023).

<a id="sub-4-bit-quantization"></a>
### Sub-4-Bit Quantization

**Family:** Quantization › Extreme low-bit formats  
**Maturity:** Research  
**Covers:** INT3, 3-bit quantization, INT2, 2-bit quantization, very-low-bit quantization

**What it does:** Stores weights or activations in three bits or fewer per value, usually combining tiny integer codes with group scales, codebooks, or fine-tuning so that important information survives.

**Improves:** Delivers the largest memory and bandwidth reductions, potentially fitting very large models onto consumer devices or reducing serving cost when memory is the hard limit.

**Makes worse:** Quality drops faster than at 4 bits, especially for reasoning, code, and rare facts. Kernels are less mature, dequantization overhead grows, and different models or layers may need different treatments.

**Pros:**
- Can shrink models to a small fraction of their 16-bit size.
- Creates headroom for longer context or larger batches on memory-limited hardware.

**Cons:**
- High risk of localized accuracy collapse that average scores may not reveal.
- Often requires calibration, mixed-precision exceptions, or retraining, plus specialized kernels.

**Full description:** Below four bits, there are too few codes to represent a typical weight distribution accurately with a single scale. Methods therefore group weights into small blocks, learn codebooks, keep outlier channels or layers at higher precision, or train the model to adapt to quantization. GPTQ-style second-order correction and other post-training recipes can make 3-bit and even 2-bit compression usable on some large models, but the error is larger and less predictable than at 4 bits. The practical trade-off is not just average perplexity: small models lose more quality, and tasks that depend on exact recall or multi-step reasoning are often the first to fail. Evaluate with task-specific tests and compare against a higher-bit baseline at the same memory budget. If the model only runs faster because it fits in cache or avoids swapping, state that clearly rather than claiming the format itself is faster.

**Use it when:** Memory capacity is the hard constraint and you can test a carefully calibrated model plus fallback options.

**Avoid it when:** You need dependable reasoning quality, broad hardware support, or simple maintenance.

**See also:** [INT8 and INT4 Quantization](#int8-and-int4-quantization); [GPTQ](#gptq); [HQQ](#hqq)

**Sources:** Gholami et al., *A Survey of Quantization Methods for Efficient Neural Network Inference* (2021); Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (2022); Dettmers & Zettlemoyer, *The Case for 4-bit Precision: k-bit Inference Scaling Laws* (2023).

<a id="nf4"></a>
### NF4

**Family:** Quantization › Floating-point codebooks  
**Maturity:** Specialized  
**Covers:** NF4, NormalFloat4, 4-bit NormalFloat, QLoRA NF4

**What it does:** Quantizes weights to one of 16 levels placed at quantiles of a normal distribution, with blockwise scaling, rather than using equally spaced integer levels.

**Improves:** Fits zero-centered, roughly normal weight distributions better than uniform 4-bit integers, which improves accuracy at the same storage size. It is the base weight format used by QLoRA.

**Makes worse:** Assumes weights are approximately normal, so layers with strong outliers or non-normal distributions lose more accuracy. Dequantization and block scales add runtime overhead, and the method is aimed mainly at frozen weights.

**Pros:**
- Better accuracy than naive 4-bit integer quantization for many Transformer weights.
- Enables fine-tuning large frozen models on smaller GPUs when combined with LoRA.

**Cons:**
- Not a good fit for activations or highly non-normal tensors without extra safeguards.
- Requires paging, block scales, and higher-precision compute, so actual speedup depends on the stack.

**Full description:** NF4 maps each weight to a 4-bit index whose codebook values are chosen so that each level receives roughly equal probability under a standard normal distribution. This is a form of quantile quantization. Each block of weights shares an absolute-maximum scale, and QLoRA can additionally quantize those scales to save a little more memory. The method was introduced with QLoRA, where the base model stays frozen in NF4 while small low-rank adapters are trained in higher precision. It works well because pretrained weight matrices are often approximately zero-mean and normal-like, and because training adapters can compensate for some quantization error. It is not a universal replacement for calibrated 4-bit methods: check the layer distribution, the dequantization overhead, and task quality. For pure inference, a well-tuned INT4 weight-only method may be faster; for fine-tuning on a small GPU, NF4 is a practical default.

**Use it when:** You want to fine-tune or run a frozen model at roughly 4-bit weight storage, especially with LoRA.

**Avoid it when:** You need high-throughput quantized compute or your weights contain strong outliers that break the normal assumption.

**See also:** [INT8 and INT4 Quantization](#int8-and-int4-quantization); [Quantization Calibration and Dequantization](#quantization-calibration-and-dequantization); [GGUF Quantization](#gguf-quantization)

**Sources:** Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023); Dettmers & Zettlemoyer, *The Case for 4-bit Precision: k-bit Inference Scaling Laws* (2023).

<a id="mxfp"></a>
### MXFP

**Family:** Numerical formats › Microscaling floating point  
**Maturity:** Hardware-dependent  
**Covers:** MXFP, microscaling formats, MXFP4, MXFP6, MXFP8, MXINT8, OCP MX formats

**What it does:** Packs several low-precision values into a block that shares one scale, such as 32 elements with a shared exponent and individual FP8, FP6, FP4, or INT8 elements.

**Improves:** Gives 4-bit to 8-bit values more effective dynamic range without storing a full exponent per value. One shared scale also makes conversion and tensor-core execution hardware-friendly.

**Makes worse:** A single outlier in a block can consume the shared scale and reduce precision for every other element. Hardware and kernel support is still uneven, and software must choose block shapes and conversion rules carefully.

**Pros:**
- Several element formats let engineers trade precision and range within one family.
- Shared block scales reduce metadata compared with per-value floating-point formats.

**Cons:**
- Accuracy depends on block size, outlier handling, and the chosen element format.
- Requires accelerators and libraries that explicitly support the format; generic software falls back to conversion.

**Full description:** Microscaling formats group values into blocks, typically 32 elements, and store one shared scale plus one low-bit element per value. The Open Compute Project specification defines variants such as MXFP8, MXFP6, MXFP4, and MXINT8. Compared with a full floating-point exponent on every weight, the shared scale saves bits; compared with plain integer quantization, the floating element encodings can represent a wider range within each block. The trade-off is block-level error: if one value is much larger than its neighbors, the shared scale compresses the smaller values. Model converters therefore need to choose block layouts, handle outliers, and validate accuracy. The format is most relevant on accelerators designed for microscaled operations. On other hardware it may only reduce storage while requiring conversion before compute. Measure accuracy, conversion cost, and actual kernel throughput.

**Use it when:** Your deployment hardware supports MX formats and you need a standardized low-bit block format for weights or activations.

**Avoid it when:** The software stack only converts MX data back to a standard format, or blocks contain severe outliers.

**See also:** [FP8](#fp8); [NVFP4](#nvfp4); [INT8 and INT4 Quantization](#int8-and-int4-quantization)

**Sources:** Rouhani et al., *Microscaling Data Formats for Deep Learning* (2023); Open Compute Project, *Microscaling Formats (MX) Specification v1.0* (2023).

<a id="nvfp4"></a>
### NVFP4

**Family:** Numerical formats › 4-bit floating point  
**Maturity:** Hardware-dependent  
**Covers:** NVFP4, NVIDIA FP4, NVFP4 format

**What it does:** Encodes each value in a 4-bit E2M1 floating-point element and uses two levels of scaling: small blocks share an FP8 scale, and the full tensor has a higher-precision scale.

**Improves:** Provides much lower storage and higher matrix throughput than 8-bit or 16-bit formats on supported NVIDIA hardware, while two-level scaling helps preserve accuracy for 4-bit values.

**Makes worse:** The format is tied to specific accelerator generations and optimized kernels. Four-bit precision remains sensitive to outliers and distribution shift, so layers may need calibration, selective higher precision, or accuracy recovery.

**Pros:**
- Substantial memory and compute savings when the hardware has native FP4 tensor support.
- Fine-grained block scales make 4-bit floating point more usable than a single per-tensor scale.

**Cons:**
- Limited portability across vendors and GPU generations.
- Needs a careful conversion and validation pipeline; not every layer is safe to quantize this way.

**Full description:** NVFP4 uses E2M1 elements: one sign bit, two exponent bits, and one mantissa bit. It applies a shared scale to each small block, commonly 16 values, and a second scale for the tensor. This two-level scheme lets the hardware use very small elements without giving up all dynamic range. NVIDIA introduced the format for its Blackwell-generation accelerators and supports it in inference and training optimization tooling. The main promise is efficient FP4 matrix multiplication, not just compressed storage. That promise depends on kernels and model conversion. Test end-to-end quality on your own tasks, especially layers with large activation outliers, and compare against FP8 or INT4 alternatives. Also check whether your inference stack actually runs FP4 compute or simply dequantizes weights to a higher precision.

**Use it when:** You run on supported NVIDIA hardware and need the lowest-precision high-throughput path that your model can tolerate.

**Avoid it when:** You need hardware portability, or your validation shows unacceptable quality loss at four bits.

**See also:** [MXFP](#mxfp); [FP8](#fp8); [Quantization Calibration and Dequantization](#quantization-calibration-and-dequantization)

**Sources:** NVIDIA, *NVFP4 Format* and TensorRT Model Optimizer documentation; NVIDIA, *Blackwell Architecture Technical Brief* (2024).

<a id="post-training-quantization"></a>
### Post-Training Quantization

**Family:** Quantization › Workflow  
**Maturity:** Established  
**Covers:** post-training quantization, PTQ, offline quantization

**What it does:** Converts an already trained model to lower precision by estimating scales and rounding weights or activations, optionally using calibration data and layerwise reconstruction, without training the full model from scratch.

**Improves:** Makes deployment cheaper and faster because teams can compress an existing checkpoint without a full pretraining run. Many PTQ methods recover most of the quality at 8-bit and often at 4-bit weight-only precision.

**Makes worse:** Accuracy falls as bit width drops, and the damage depends on calibration data, layer sensitivity, and outliers. A recipe tuned on one domain may fail on another.

**Pros:**
- Fast relative to retraining and can be applied to third-party checkpoints.
- A large ecosystem of methods and file formats makes it practical for many deployments.

**Cons:**
- Quality is not guaranteed and must be measured with task-specific evaluations.
- Calibration sets that are too small, too narrow, or contaminated can mislead the result.

**Full description:** A PTQ pipeline chooses a target format, collects a small representative calibration set, estimates weight and activation ranges, and converts tensors. Simple methods use min-max or percentile ranges; stronger methods use layerwise reconstruction, second-order error compensation, or activation-aware scaling. The model is not fully retrained, although some recipes do light fine-tuning to recover quality. Important choices include bit width, group size, which layers stay at higher precision, and whether activations are quantized. The evaluation set should cover not only average perplexity but reasoning, code, multilingual behavior, and safety refusals if those matter. Keep a higher-precision baseline and compare at matched memory and latency. PTQ is the default when a checkpoint must be compressed quickly; QAT is the alternative when the model must be trained to tolerate very low precision.

**Use it when:** You need to shrink or speed up an existing checkpoint without a full training run.

**Avoid it when:** Very low bit widths are required and PTQ quality is inadequate, or you cannot obtain representative calibration data.

**See also:** [Quantization-Aware Training](#quantization-aware-training); [Quantization Calibration and Dequantization](#quantization-calibration-and-dequantization); [GPTQ](#gptq); [AWQ](#awq)

**Sources:** Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (2018); Nagel et al., *A White Paper on Neural Network Quantization* (2021); Gholami et al., *A Survey of Quantization Methods for Efficient Neural Network Inference* (2021).

<a id="quantization-aware-training"></a>
### Quantization-Aware Training

**Family:** Quantization › Workflow  
**Maturity:** Specialized  
**Covers:** quantization-aware training, QAT, fake quantization, straight-through estimator

**What it does:** Simulates low-precision rounding and clipping during training, usually through fake-quantization operations and a straight-through gradient estimate, so the model learns weights that tolerate the target format.

**Improves:** Usually gives better accuracy at low bit widths than post-training quantization, because the model can adapt its weights and sometimes its scales to quantization noise.

**Makes worse:** Requires a training or fine-tuning pipeline, labeled data, and compute. The straight-through estimator is an approximation, and quantization parameters can overfit the training distribution if not validated.

**Pros:**
- Strongest option for aggressive low-bit formats and small models where PTQ loses too much quality.
- Can learn quantization ranges and per-channel scales jointly with model weights.

**Cons:**
- Expensive compared with PTQ and harder to run on very large models.
- Still needs target-hardware kernels; simulated quantization does not guarantee real speedups.

**Full description:** In QAT, each forward pass inserts fake-quantization nodes that round and clamp values to the levels the target format can represent. Because rounding has zero gradient almost everywhere, training uses a straight-through estimator: gradients pass through the rounding operation as if it were the identity. The model therefore sees quantization error during training and adjusts its parameters. QAT can be applied from scratch or as fine-tuning after a short warm-up at higher precision. It is common for integer 8-bit and lower vision models, and increasingly relevant for low-bit language models. The main engineering cost is the training loop and the mismatch between simulation and real kernels. Some operations are kept at higher precision, and the simulated scale distribution may differ from the deployed one. Treat QAT as a way to earn accuracy at a chosen format, then verify both quality and latency on the real accelerator.

**Use it when:** You control training and need better accuracy at low precision than PTQ can provide.

**Avoid it when:** You only have an off-the-shelf checkpoint, or you can meet quality with cheaper PTQ.

**See also:** [Post-Training Quantization](#post-training-quantization); [FP8](#fp8); [Activation Quantization](#weight-only-weight-and-activation-and-activation-quantization)

**Sources:** Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (2018); Krishnamoorthi, *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper* (2018); Nagel et al., *A White Paper on Neural Network Quantization* (2021).

<a id="dynamic-and-static-quantization"></a>
### Dynamic and Static Quantization

**Family:** Quantization › Scale timing  
**Maturity:** Established  
**Covers:** dynamic quantization, static quantization, runtime quantization, calibrated quantization

**What it does:** Decides when activation scales are computed: dynamic quantization calculates them at runtime for each input, while static quantization fixes them ahead of time using calibration data.

**Improves:** Dynamic quantization avoids a calibration dataset and adapts to each input. Static quantization removes runtime scale estimation and enables optimized integer kernels and lower latency.

**Makes worse:** Dynamic mode adds runtime overhead and can block the fastest static kernels. Static mode can clip unusual inputs when deployment data differs from the calibration set.

**Pros:**
- Dynamic quantization is easy to start with and robust to changing input ranges.
- Static quantization offers predictable performance and efficient integer execution.

**Cons:**
- Dynamic scaling costs extra work on every batch and may not speed up compute-heavy layers.
- Static scales can be brittle under domain shift or rare activation patterns.

**Full description:** Weights are usually quantized once and stored. Activations are produced during each forward pass, so their ranges are not known in advance. Dynamic quantization computes a scale from the current activation tensor before quantizing it. This avoids calibration and adapts to inputs, but adds a reduction and conversion step at runtime. Static quantization runs a calibration pass over representative data, records activation ranges, and stores fixed scales. It can fold those scales into kernels and use faster integer matrix paths. Static methods need enough calibration examples to cover the deployment distribution, but too much data and a contaminated set can bake in the wrong ranges. In practice, test dynamic and static variants on the same model, hardware, and batch shapes. Compare accuracy, memory, and latency; static is often faster when supported, while dynamic is a simpler first step for research or variable workloads.

**Use it when:** You are choosing an activation-quantization workflow for an existing model and can compare both on real inputs.

**Avoid it when:** Inputs vary so widely that fixed scales clip badly, or dynamic overhead cancels the benefit.

**See also:** [Post-Training Quantization](#post-training-quantization); [Quantization Calibration and Dequantization](#quantization-calibration-and-dequantization); [INT8 and INT4 Quantization](#int8-and-int4-quantization)

**Sources:** Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (2018); PyTorch quantization documentation; Nagel et al., *A White Paper on Neural Network Quantization* (2021).

<a id="weight-only-weight-and-activation-and-activation-quantization"></a>
### Weight-Only, Weight-and-Activation, and Activation Quantization

**Family:** Quantization › What gets quantized  
**Maturity:** Established  
**Covers:** weight-only quantization, weight-and-activation quantization, activation quantization, W4A16, W8A8, W8A16

**What it does:** Decides which tensors use low precision: weight-only quantizes stored weights while activations stay higher precision; weight-and-activation quantizes both; activation quantization compresses intermediate activations at runtime.

**Improves:** Weight-only savings target memory capacity and bandwidth, which dominate single-stream decoding. Quantizing activations as well can reduce activation memory and enable faster low-bit matrix multiplication when kernels support it.

**Makes worse:** Weight-only methods often pay dequantization overhead and do not unlock the fastest low-bit tensor paths. Weight-and-activation methods are more sensitive to activation outliers and need better calibration.

**Pros:**
- Weight-only quantization is simple, effective for memory-bound serving, and usually easier to keep accurate.
- Weight-and-activation quantization can deliver the largest throughput gains on supported integer or FP8 hardware.

**Cons:**
- Activation outliers can dominate quantization error and require outlier-aware techniques.
- The label on a file format does not tell you whether compute is actually faster; inspect the kernels.

**Full description:** A model's weights are fixed, so they can be quantized offline with per-channel or per-group scales. Activations depend on the input and are harder to compress. Weight-only formats such as W4A16 store four-bit weights but convert them to 16-bit for multiplication; this cuts memory traffic, which is often the bottleneck during token-by-token decoding, but the matrix unit still runs a higher-precision operation. Weight-and-activation formats such as W8A8 quantize both operands so the hardware can use faster low-bit matrix instructions. This is more efficient when supported, but activation outliers can cause large errors, which methods such as SmoothQuant address by moving quantization difficulty between weights and activations. Choose based on where your bottleneck is: memory bandwidth for small-batch decode, or compute and activation capacity for large batches and prefill.

**Use it when:** You know whether memory or compute is the bottleneck and have kernels that support your chosen precision combination.

**Avoid it when:** No fast kernel exists for the format, or activation outliers make full weight-and-activation quantization unreliable.

**See also:** [INT8 and INT4 Quantization](#int8-and-int4-quantization); [SmoothQuant](#smoothquant); [Outlier-Aware, Mixed-Precision, and Adaptive Quantization](#outlier-aware-mixed-precision-and-adaptive-quantization)

**Sources:** Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (2022); Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (2022); Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* (2023); Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* (2022).

<a id="quantization-granularity-and-symmetry"></a>
### Quantization Granularity and Symmetry

**Family:** Quantization › Scale layout  
**Maturity:** Established  
**Covers:** group-wise quantization, channel-wise quantization, block-wise quantization, symmetric quantization, asymmetric quantization, zero-point quantization

**What it does:** Sets which values share a scale and whether the zero point can move: channel, group, or block granularity controls the sharing scope, while symmetric and asymmetric schemes control how zero is represented.

**Improves:** Finer granularity reduces error when values have different ranges, and asymmetric scales fit ranges that are not centered on zero, such as many post-activation tensors.

**Makes worse:** Smaller groups add scale metadata and conversion overhead, which can make kernels less efficient. Symmetric quantization wastes range on skewed distributions, while asymmetric quantization adds zero-point arithmetic and kernel complexity.

**Pros:**
- Group and block scales are a simple way to protect accuracy at 4-bit and lower precision.
- Symmetric schemes keep kernels simpler and avoid zero-point corrections.

**Cons:**
- Granularity must match the hardware's fast path; tiny groups may be slower despite better accuracy.
- One global choice rarely fits weights and activations; they often need different settings.

**Full description:** Per-tensor quantization uses one scale for an entire tensor, which is cheap but easily distorted by outliers. Per-channel or per-column quantization gives each output channel its own scale. Group-wise and block-wise quantization go further, assigning a scale to a small group of weights, often 32, 64, or 128 values. Symmetric quantization maps zero to the integer zero and uses a signed range around it; asymmetric quantization adds a zero point so the represented range can shift, which is useful when all activations are positive. For weights, symmetric per-group scales are common; activations often benefit from asymmetric calibrated scales. The choice interacts with the algorithm and the kernel: GPTQ and AWQ both expose group sizes, and speed can change sharply when a group size stops aligning with a hardware tile. Evaluate accuracy and latency together.

**Use it when:** You tune a quantization recipe and need to reduce rounding error without changing the storage format.

**Avoid it when:** Scale metadata or zero-point handling would erase the speed advantage on your hardware.

**See also:** [INT8 and INT4 Quantization](#int8-and-int4-quantization); [Quantization Calibration and Dequantization](#quantization-calibration-and-dequantization); [GPTQ](#gptq); [AWQ](#awq)

**Sources:** Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (2018); Nagel et al., *A White Paper on Neural Network Quantization* (2021); Gholami et al., *A Survey of Quantization Methods for Efficient Neural Network Inference* (2021).

<a id="outlier-aware-mixed-precision-and-adaptive-quantization"></a>
### Outlier-Aware, Mixed-Precision, and Adaptive Quantization

**Family:** Quantization › Error mitigation  
**Maturity:** Specialized  
**Covers:** outlier-aware quantization, mixed-precision quantization, adaptive precision, per-layer mixed precision, outlier channels

**What it does:** Keeps unusually large values or sensitive layers at higher precision, or chooses different bit widths for different tensors and inputs instead of using one uniform low-bit recipe.

**Improves:** Recovers accuracy when a few outlier channels or sensitive layers dominate quantization error, while still compressing most of the model. It focuses bits where they matter most.

**Makes worse:** Mixed formats complicate kernels, memory layout, calibration, and serving. Sensitivity estimates are approximate and data-dependent, so a saved high-precision layer list may not transfer to another domain.

**Pros:**
- Often the difference between usable and broken 4-bit or lower quantization.
- Can target embedding, output, or early layers that are known to be sensitive.

**Cons:**
- Adds engineering complexity and can prevent the use of a single optimized kernel.
- Requires evaluation across tasks because errors may appear only in rare inputs or long contexts.

**Full description:** Large language models often have a small number of activation channels with magnitudes far above the rest. Uniform quantization lets those outliers set the scale and crushes the precision of ordinary values. Outlier-aware methods isolate or rescale those channels; LLM.int8(), for example, decomposes outlier feature dimensions into higher-precision multiplication. Mixed-precision quantization assigns different bit widths to different layers or tensors, guided by sensitivity analysis such as Hessian-based metrics, calibration error, or profiling. Adaptive precision can go further and change the budget per input or workload, though that is harder to serve efficiently. The practical approach is to start with a uniform recipe, find the layers or channels that fail, and keep only those at higher precision. Then measure real kernel speed, because a mixed-precision graph can be slower than a slightly larger uniform one.

**Use it when:** A uniform low-bit recipe fails on a few sensitive layers or outlier channels, and you can validate a targeted exception list.

**Avoid it when:** The added kernel fragmentation outweighs the memory savings, or you cannot test rare failure cases.

**See also:** [SmoothQuant](#smoothquant); [Weight-Only, Weight-and-Activation, and Activation Quantization](#weight-only-weight-and-activation-and-activation-quantization); [Quantization Calibration and Dequantization](#quantization-calibration-and-dequantization)

**Sources:** Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (2022); Dong et al., *HAWQ: Hessian AWare Quantization of Neural Networks With Mixed-Precision* (2019); Nagel et al., *A White Paper on Neural Network Quantization* (2021).

<a id="kv-cache-quantization"></a>
### KV Cache Quantization

**Family:** Quantization › Inference cache  
**Maturity:** Specialized  
**Covers:** KV quantization, KV cache quantization, quantized KV cache, low-bit KV cache

**What it does:** Stores attention keys and values in a lower-precision format, often with per-channel or per-token scales, so the key-value cache uses less memory and bandwidth during generation.

**Improves:** Allows longer contexts or larger batches inside the same accelerator memory and reduces the cost of reading the cache at every decode step.

**Makes worse:** Attention scores are sensitive to errors in keys, and quantization noise can accumulate across long contexts. Poor scaling or too few bits can cause factual and long-context failures that short prompts do not reveal.

**Pros:**
- Targets a component that grows with context length and often dominates long-context serving memory.
- Can be combined with weight quantization for additional capacity savings.

**Cons:**
- Quality loss depends on model, attention pattern, context length, and bit width.
- Requires serving-engine support and careful treatment of recent tokens, sinks, or outlier channels.

**Full description:** During autoregressive generation, every layer stores keys and values for all previous positions. The cache grows with layer count, KV-head count, head dimension, batch size, and sequence length, and it is read repeatedly for each new token. KV cache quantization stores those tensors at lower precision, often 8-bit or 4-bit, with scales computed per channel or per token group. Keys and values can need different settings because they affect attention differently. Some systems keep recent tokens or attention sinks at higher precision, and FlexGen-style offloading systems compress cache to fit larger workloads on limited hardware. Because cache errors affect every later attention step, evaluate long-context recall, retrieval, and reasoning, not only short chat prompts. Compare memory saved, throughput gained, and task quality at the context lengths you actually serve.

**Use it when:** Long-context or high-batch serving is limited by KV cache memory and the serving engine supports scaled cache quantization.

**Avoid it when:** Your workload depends on precise long-range recall and you cannot validate the quality loss, or no optimized cache kernel exists.

**See also:** [Weight-Only, Weight-and-Activation, and Activation Quantization](#weight-only-weight-and-activation-and-activation-quantization); [Quantization Calibration and Dequantization](#quantization-calibration-and-dequantization); [FP8](#fp8)

**Sources:** Hooper et al., *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization* (2024); Sheng et al., *FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU* (2023); Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023).

<a id="quantization-calibration-and-dequantization"></a>
### Quantization Calibration and Dequantization

**Family:** Quantization › Conversion  
**Maturity:** Established  
**Covers:** quantization calibration, calibration data, range estimation, clipping thresholds, dequantization, unpacking

**What it does:** Calibration uses representative examples to estimate weight and activation ranges, scales, clipping thresholds, or layer sensitivity; dequantization converts stored low-bit codes back into floating-point values using those scales and codebooks.

**Improves:** Good calibration reduces clipping and rounding error and is required for static activation quantization. Dequantization makes compressed weights usable by ordinary matrix kernels when native low-bit compute is unavailable.

**Makes worse:** A calibration set that does not match deployment data can produce scales that clip real inputs. Dequantization adds runtime work and memory traffic, and repeated conversions can accumulate error.

**Pros:**
- Calibration is usually cheap compared with training and can be repeated for a target domain.
- Dequantization lets one compressed checkpoint run on many software stacks.

**Cons:**
- Calibration data can leak distribution assumptions or evaluation examples if not curated carefully.
- Unpacking overhead can cancel memory savings, especially when compute is not native low-bit.

**Full description:** Calibration collects activation statistics by running representative inputs through the model. From those statistics, a quantizer chooses scales, zero points, and clipping thresholds. Percentile clipping is common for activations because a few extreme values can otherwise dominate a per-tensor range. More advanced methods calibrate layer by layer and use reconstruction error to tune weight rounding. Dequantization is the reverse mapping: an integer or codebook index is multiplied by a scale and shifted by a zero point, or looked up in a floating table. The cost is easy to underestimate. A four-bit weight file may be half the size of an eight-bit file but slower if every matrix multiply must first unpack weights and convert them to BF16. Measure both calibration quality and deployment-time unpacking. Also keep calibration data separate from evaluation data so reported accuracy is not inflated by leakage.

**Use it when:** You deploy static quantization or a compressed file format that needs conversion back to compute precision.

**Avoid it when:** Calibration data cannot represent the real input distribution, or dequantization overhead dominates the latency budget.

**See also:** [Post-Training Quantization](#post-training-quantization); [Quantization Granularity and Symmetry](#quantization-granularity-and-symmetry); [GGUF Quantization](#gguf-quantization)

**Sources:** Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (2018); Nagel et al., *A White Paper on Neural Network Quantization* (2021); Gholami et al., *A Survey of Quantization Methods for Efficient Neural Network Inference* (2021); PyTorch quantization documentation.

<a id="gptq"></a>
### GPTQ

**Family:** Quantization › Post-training algorithm  
**Maturity:** Established  
**Covers:** GPTQ, Generative Pre-trained Transformer Quantization, second-order weight quantization, layerwise quantization

**What it does:** Quantizes a trained language model layer by layer, choosing low-bit weights while using approximate second-order information from calibration activations to update the remaining weights and compensate for error.

**Improves:** Achieves strong accuracy at 4-bit weight-only precision on large models without retraining, and can produce usable checkpoints in hours rather than a full training run.

**Makes worse:** Needs calibration data and substantial memory or compute for the reconstruction step. It primarily targets weights, so weight-only GPTQ does not automatically make compute faster without optimized kernels, and accuracy can drop below four bits or under domain shift.

**Pros:**
- A well-tested one-shot method for 3-bit and 4-bit weight quantization of large language models.
- Widely supported by inference stacks, which makes checkpoints portable across tools.

**Cons:**
- Quantization error accumulates across layers, and sensitive models may need group tuning or mixed precision.
- Calibration cost and memory can be significant for very large checkpoints.

**Full description:** GPTQ processes a model one layer at a time. For each layer, it uses calibration inputs to build an approximate Hessian of the reconstruction error, then rounds weights one by one and updates the not-yet-quantized weights to offset the error introduced so far. Group-wise quantization limits the influence of outliers, and optional ordering tricks change which columns are quantized first. The result is usually a 4-bit or 3-bit weight file that can run with 16-bit activations. GPTQ is a post-training method, so it does not retrain the model on new data, but it still depends on the calibration set matching deployment. Check both task quality and actual latency: if the runtime dequantizes weights but uses the same float matrix path, memory falls while token speed may improve only modestly. Compare GPTQ with AWQ, HQQ, and lower-bit alternatives at the same memory budget.

**Use it when:** You need accurate 3-bit or 4-bit weight-only compression of a large checkpoint with a straightforward calibration pipeline.

**Avoid it when:** You require very low-bit formats with strong outlier protection, or you cannot afford calibration memory and time.

**See also:** [AWQ](#awq); [Post-Training Quantization](#post-training-quantization); [INT8 and INT4 Quantization](#int8-and-int4-quantization); [Quantization Calibration and Dequantization](#quantization-calibration-and-dequantization)

**Sources:** Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (2022); Dettmers & Zettlemoyer, *The Case for 4-bit Precision: k-bit Inference Scaling Laws* (2023).

<a id="awq"></a>
### AWQ

**Family:** Quantization › Post-training algorithm  
**Maturity:** Established  
**Covers:** AWQ, Activation-aware Weight Quantization, activation-aware quantization

**What it does:** Finds weight channels that are most important for a layer's output by looking at activation magnitudes on calibration data, then scales and rounds weights to protect those channels at low bit width.

**Improves:** Keeps accuracy high at 4-bit weight-only precision while avoiding the heavier reconstruction step used by some other methods. Quantization is fast and fits well with edge and GPU deployment.

**Makes worse:** Weight-only quantization does not guarantee faster compute. Accuracy depends on calibration data, and the protected channels may differ in a new domain or language.

**Pros:**
- Strong accuracy at 4-bit weights with a relatively simple and fast calibration pipeline.
- Widely supported by optimized serving kernels and local inference tools.

**Cons:**
- Needs runtime support for activation-aware scaling and fast dequantization.
- Does not address activation quantization or extreme outliers outside the calibration distribution.

**Full description:** AWQ starts from the observation that a small set of weight channels can matter much more than others because the corresponding activations are large. Instead of treating all channels equally, it searches for per-channel scaling factors that reduce quantization error on the most salient channels. It uses calibration inputs to measure activation magnitudes and selects a clipping and scaling configuration, but it does not rely on gradient-based retraining. The protected channels stay more accurate at 4 bits. The name is sometimes confused with activation quantization, but classic AWQ is mainly a weight-only method with 16-bit activations. Check your deployment kernel: AWQ needs to apply per-channel scales efficiently, and portability across serving engines varies. Compare with GPTQ at the same group size and bit width, and include generation quality tests, because small perplexity differences can hide task failures.

**Use it when:** You want accurate 4-bit weight-only checkpoints with a fast, calibration-based quantization process.

**Avoid it when:** You need fast low-bit activation compute, or your deployment data differs sharply from the calibration set.

**See also:** [GPTQ](#gptq); [SmoothQuant](#smoothquant); [INT8 and INT4 Quantization](#int8-and-int4-quantization)

**Sources:** Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* (2023); Dettmers & Zettlemoyer, *The Case for 4-bit Precision: k-bit Inference Scaling Laws* (2023).

<a id="smoothquant"></a>
### SmoothQuant

**Family:** Quantization › Outlier mitigation  
**Maturity:** Established  
**Covers:** SmoothQuant, channel scaling, outlier migration, W8A8 quantization

**What it does:** Applies a mathematically equivalent per-channel scaling transform that reduces large activation outliers and moves the quantization difficulty onto weights, making 8-bit weight-and-activation quantization easier.

**Improves:** Enables accurate W8A8 INT8 quantization for large language models that are otherwise hard to quantize because of activation outliers, unlocking faster integer kernels on supported hardware.

**Makes worse:** The smoothing factor must be tuned and calibrated, and the transform must be folded into weights before deployment. It helps with 8-bit activations but does not make extreme 4-bit activation quantization easy.

**Pros:**
- Training-free and relatively cheap, with strong results for W8A8 inference.
- Makes quantization difficulty more balanced between weights and activations.

**Cons:**
- Needs a calibration pass and careful mapping of folded scales into the inference graph.
- Requires optimized INT8 kernels; without them, the method adds complexity without speed.

**Full description:** Activation outliers make uniform activation quantization inaccurate. SmoothQuant uses an invertible linear transform: the input activations are divided by a per-channel scale, and the following weight matrix is multiplied by the same scale. Mathematically the layer computes the same function, but the two tensors now have different dynamic ranges. A smoothing exponent controls how much difficulty moves from activations to weights, chosen so both remain quantizable. The scales are calibrated offline and fused into weights. This is a post-training method, so it does not retrain the model. Its natural target is W8A8 inference on integer tensor cores: both operands are 8-bit, so throughput can be much higher than weight-only 4-bit with 16-bit activations. Test the actual fused graph in your serving engine and check both accuracy and speed. SmoothQuant is often paired with other weight quantization or outlier handling at lower bit widths.

**Use it when:** You want W8A8 integer inference and activation outliers are preventing accurate quantization.

**Avoid it when:** Your engine lacks fused W8A8 kernels, or you need 4-bit activation precision that smoothing alone cannot protect.

**See also:** [Outlier-Aware, Mixed-Precision, and Adaptive Quantization](#outlier-aware-mixed-precision-and-adaptive-quantization); [Weight-Only, Weight-and-Activation, and Activation Quantization](#weight-only-weight-and-activation-and-activation-quantization); [INT8 and INT4 Quantization](#int8-and-int4-quantization)

**Sources:** Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* (2022); Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (2022).

<a id="hqq"></a>
### HQQ

**Family:** Quantization › Post-training algorithm  
**Maturity:** Specialized  
**Covers:** HQQ, Half-Quadratic Quantization, half-quadratic optimization, calibration-free quantization

**What it does:** Directly optimizes low-bit quantization parameters layer by layer with a half-quadratic proximal method, without requiring a calibration dataset or end-to-end fine-tuning.

**Improves:** Quantizes large models quickly and is useful when representative calibration data is unavailable or expensive to run through the model. It supports low-bit weight quantization with competitive accuracy.

**Makes worse:** It mainly compresses weights, so throughput still depends on dequantization kernels. At very low bit widths, accuracy can fall on sensitive layers and needs validation.

**Pros:**
- Calibration-free workflow simplifies deployment and avoids calibration-data leakage.
- Fast per-layer optimization scales to very large checkpoints.

**Cons:**
- Fewer production-grade optimized kernels than the most established methods.
- Does not by itself solve activation quantization or provide native low-bit compute.

**Full description:** HQQ treats quantization as an optimization problem over scale and zero-point parameters. For each layer, it minimizes reconstruction error between the original weights and the dequantized approximation using a half-quadratic solver, alternating between updating the quantization parameters and the reconstructed weights. The key selling point is that it does not need activation calibration data; only the weights are needed. That makes it attractive for compressing a released checkpoint quickly or for domains where collecting representative inputs is difficult. The method can produce 4-bit, 3-bit, 2-bit, and even 1-bit weight representations, though quality falls at the lowest settings. As with all weight-only methods, test end-to-end task quality and actual serving latency. If your engine must dequantize every weight into BF16 before a matrix multiply, memory drops but speed may rise only modestly.

**Use it when:** You need fast, calibration-free weight compression for a checkpoint and can validate low-bit quality.

**Avoid it when:** You need native low-bit compute or have a calibration pipeline that makes GPTQ or AWQ more accurate and better supported.

**See also:** [GPTQ](#gptq); [AWQ](#awq); [Sub-4-Bit Quantization](#sub-4-bit-quantization)

**Sources:** Badri & Shaji, *Half-Quadratic Quantization of Large Machine Learning Models* (2023); HQQ documentation.

<a id="exl2"></a>
### EXL2

**Family:** Quantization › Mixed-bit runtime format  
**Maturity:** Specialized  
**Covers:** EXL2, ExLlamaV2 quantization, mixed-bit EXL2, measured bits-per-weight quantization

**What it does:** Stores a model in the EXL2 format for the ExLlamaV2 runtime, choosing different quantization levels for different layers so the average bits per weight can be tuned more finely than whole-bit choices.

**Improves:** Lets users trade memory and quality in small steps, often fitting a model into a specific GPU memory budget. The runtime includes fused kernels tuned for local inference.

**Makes worse:** The format is tied to the ExLlamaV2 ecosystem and supported GPU workflows. Converting and calibration take time, and mixed bit layouts are harder to port to other serving engines.

**Pros:**
- Fine-grained average-bit control makes better use of a fixed memory budget.
- Strong optimized local inference path for compatible NVIDIA GPUs.

**Cons:**
- Ecosystem lock-in and limited portability compared with GGUF or standard formats.
- Quality at a given average bit rate varies by model and calibration, so it must be measured per checkpoint.

**Full description:** EXL2 is both a quantized checkpoint format and a set of conventions used by ExLlamaV2. During conversion, it measures how sensitive each layer is and assigns quantization parameters that mix bit widths, targeting a requested average number of bits per weight. The runtime uses custom kernels to unpack and compute efficiently on consumer NVIDIA GPUs. This produces a smoother memory-quality curve than choosing only between, say, 4-bit and 8-bit whole-model files. The cost is portability and complexity. A model converted for EXL2 may not load in vLLM, llama.cpp, or another engine, and each conversion is tied to the runtime version. If you deploy on a fixed local hardware profile, measure tokens per second and task quality at several average-bit settings. If you need CPU execution, broad accelerator support, or server-side batching, a more portable format is usually a better fit.

**Use it when:** You run models locally on supported NVIDIA GPUs and need fine control over the memory-quality trade-off.

**Avoid it when:** You need cross-platform portability, CPU inference, or a standard server serving stack.

**See also:** [GGUF Quantization](#gguf-quantization); [Quantization Granularity and Symmetry](#quantization-granularity-and-symmetry); [Post-Training Quantization](#post-training-quantization)

**Sources:** ExLlamaV2 and EXL2 documentation; turboderp, *ExLlamaV2* (open-source project).

<a id="gguf-quantization"></a>
### GGUF Quantization

**Family:** Quantization › File format and ecosystem  
**Maturity:** Established  
**Covers:** GGUF, GGUF quantization, llama.cpp quantization, Q4_K_M, K-quants, I-quants

**What it does:** Packages model tensors, tokenizer data, and metadata in the GGUF file format, usually with block-quantized weights whose types can differ from tensor to tensor so the file fits a chosen size and quality target.

**Improves:** Provides a portable single-file model for llama.cpp-compatible runtimes, with memory-mapped loading, CPU and Apple Silicon support, partial GPU offload, and many quant levels to choose from.

**Makes worse:** Quant type names are not comparable across models, and very small files can lose quality. CPU or partial-offload inference is usually slower than an optimized GPU serving stack, and not every runtime supports every quant type.

**Pros:**
- Broad local-inference support across CPUs, GPUs, and edge devices.
- Many quant levels let users trade file size and quality without reformatting the model.

**Cons:**
- A quant label such as Q4_K_M describes a recipe, not a guaranteed accuracy or speed.
- Some metadata, tokenizer, and kernel choices are specific to the ecosystem.

**Full description:** GGUF replaced earlier GGML file formats as the container used by llama.cpp and compatible tools. It stores tensors, tokenizer vocabulary, architecture metadata, and optional chat-template information. Quantized GGUF files group weights into blocks and use a chosen element type, such as 4-bit or 8-bit integers with scales, and modern K-quant and I-quant recipes mix formats across tensors. A label such as Q4_K_M says that the recipe uses roughly 4-bit K-quant blocks with a medium mix, not that every weight is exactly four bits. The format is optimized for local inference, memory mapping, and mixed CPU/GPU execution. It is a poor fit for high-throughput multi-tenant serving on data-center GPUs, where vLLM or TensorRT-LLM style kernels may be stronger. When comparing GGUF files, report the exact quant type, model, runtime version, context length, and hardware, because file size alone does not predict quality or tokens per second.

**Use it when:** You distribute a model for local or edge inference and need broad runtime support with flexible quant sizes.

**Avoid it when:** You need maximum data-center serving throughput, tensor parallelism, or standardized cross-vendor GPU kernels.

**See also:** [EXL2](#exl2); [Quantization Calibration and Dequantization](#quantization-calibration-and-dequantization); [BitsAndBytes](#bitsandbytes)

**Sources:** llama.cpp documentation and GGUF specification; Gerganov et al., *llama.cpp* (open-source project); Hugging Face Hub GGUF format documentation.

<a id="bitsandbytes"></a>
### BitsAndBytes

**Family:** Quantization › Software library  
**Maturity:** Established  
**Covers:** BitsAndBytes, bitsandbytes, LLM.int8(), 8-bit optimizers, QLoRA integration, 4-bit loading

**What it does:** Provides low-precision loading, quantization, optimizer, and matrix-multiplication functions used by libraries such as Transformers and PEFT, including 8-bit LLM.int8() inference, 4-bit NF4 or FP4 loading, and 8-bit optimizers.

**Improves:** Makes low-memory inference and fine-tuning easy to enable in existing training code, and underpins QLoRA workflows that fit large models on small GPUs.

**Makes worse:** Behavior depends heavily on GPU generation, driver, and library version. Outlier decomposition adds overhead, some operations fall back to slower paths, and multi-GPU or distributed training can require extra configuration.

**Pros:**
- Low friction: a few configuration flags enable quantized loading and optimizers.
- Broad integration with fine-tuning and inference ecosystems.

**Cons:**
- Kernel coverage is uneven across hardware and operations, leading to fallbacks or errors.
- A model that loads in 4-bit does not automatically run fast or preserve full accuracy.

**Full description:** BitsAndBytes is a library rather than a single algorithm. LLM.int8() splits matrix multiplication into a normal 8-bit path and a higher-precision path for outlier feature dimensions, which made large-model 8-bit inference practical. Its 4-bit module supports NF4 and FP4 storage with blockwise scales, and its 8-bit optimizers keep optimizer state in lower precision to save memory during training. Hugging Face Transformers and PEFT expose these through flags such as 8-bit or 4-bit loading and quantization configuration. The convenience is real, but so is the abstraction cost: you may not know which matmuls use custom kernels, which fall back, or how much memory is saved after workspace overhead. Before adopting it, test the exact model, GPU, batch size, and training mode. For simple local inference, GGUF or a native serving quantizer may be better; for quick QLoRA fine-tuning, BitsAndBytes is often the practical default.

**Use it when:** You want quick low-memory loading, QLoRA fine-tuning, or 8-bit optimizer support with familiar training tools.

**Avoid it when:** You need maximum optimized serving throughput, strict cross-hardware portability, or predictable kernel behavior.

**See also:** [NF4](#nf4); [Post-Training Quantization](#post-training-quantization); [GGUF Quantization](#gguf-quantization)

**Sources:** Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (2022); Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023); bitsandbytes documentation.

<a id="pruning"></a>
### Pruning

**Family:** Compression › Pruning  
**Maturity:** Established  
**Covers:** pruning, unstructured pruning, weight pruning, sparsity pruning

**What it does:** Removes selected weights from a trained model by setting them to zero or dropping them entirely, typically using a score that estimates each weight's importance.

**Improves:** Reduces the number of stored parameters and can lower computation if the hardware and kernels exploit sparsity. Pruning can also expose redundancy and produce smaller models when combined with fine-tuning or distillation.

**Makes worse:** Unstructured sparsity rarely speeds up ordinary dense hardware because zeros are still stored or multiplied unless a sparse format and kernel are used. Accuracy falls as sparsity rises, and recovery fine-tuning adds cost.

**Pros:**
- Simple to apply as a one-shot compression step on an existing checkpoint.
- Can be combined with quantization and distillation for larger total savings.

**Cons:**
- Parameter sparsity, file size, and actual latency are three different things.
- High sparsity can damage rare capabilities that average evaluations do not catch.

**Full description:** The simplest pruning approach scores weights by absolute magnitude, removes the smallest fraction, and optionally fine-tunes the survivor network. Unstructured pruning removes individual weights, which gives fine-grained control but produces irregular sparse matrices. Structured pruning removes whole channels, heads, or layers, which costs more accuracy per parameter removed but maps cleanly onto dense hardware. Later methods such as SparseGPT and Wanda use activation information to decide which weights matter, improving quality at high sparsity. The decision hinges on the deployment target. If your runtime uses dense matrix multiplication, unstructured zeros may save storage only. If it has sparse kernels or N:M support, a compatible pattern can turn zeros into real speed. Always report the sparsity pattern, sparsity ratio, recovery procedure, and measured latency alongside any quality result.

**Use it when:** You need to shrink a model and your deployment stack can exploit the resulting sparsity pattern.

**Avoid it when:** Dense kernels would keep the zeros, or quality cannot be recovered after aggressive pruning.

**See also:** [Structured Pruning](#structured-pruning); [Magnitude and Movement Pruning](#magnitude-and-movement-pruning); [SparseGPT](#sparsegpt); [N:M and 2:4 Structured Sparsity](#n-m-and-2-4-structured-sparsity)

**Sources:** LeCun, Denker & Solla, *Optimal Brain Damage* (1990); Han, Pool, Tran & Dally, *Learning both Weights and Connections for Efficient Neural Networks* (2015); Gale, Elsen & Hooker, *The State of Sparsity in Deep Neural Networks* (2019).

<a id="structured-pruning"></a>
### Structured Pruning

**Family:** Compression › Structured sparsity  
**Maturity:** Established  
**Covers:** structured pruning, neuron pruning, head pruning, layer pruning, expert pruning, channel pruning, filter pruning

**What it does:** Removes complete groups of parameters, such as channels, attention heads, neurons, layers, or experts, so the remaining model stays dense and its matrices become smaller.

**Improves:** Produces real reductions in stored parameters and dense compute, unlike unstructured pruning that dense hardware cannot exploit. It is easier to deploy on standard accelerators.

**Makes worse:** Each removed group costs more accuracy than a single weight, so quality often drops faster at the same parameter reduction. Importance criteria can be noisy, and special capabilities may disappear when a head, layer, or expert is removed.

**Pros:**
- Directly shrinks matrix dimensions and can reduce latency on ordinary dense hardware.
- Supports targeted budgets such as removing a fixed fraction of attention heads or depth.

**Cons:**
- Needs careful importance scoring and often recovery fine-tuning.
- Layer-wise or head-wise removal can be uneven across tasks and languages.

**Full description:** Structured pruning groups weights and removes an entire dimension. Channel pruning shrinks convolutional filters; neuron pruning removes hidden units; head pruning drops attention heads; layer pruning reduces depth; expert pruning removes MoE experts. Importance can come from weight norms, activation statistics, gradient information, architectural sensitivity, or reconstruction error. Some methods score groups and solve a constrained selection problem; others fine-tune masks or gates. Because the resulting tensors remain dense, the removals translate to smaller matrix multiplies on standard hardware. The challenge is accuracy: removing one group is a coarse intervention. A head that looks unimportant on average may matter for a specific reasoning step, and pruning one layer can shift the input distribution for the next. Use held-out evaluations across your real tasks, and consider a light fine-tune after pruning. For MoE models, also watch router load and expert coverage.

**Use it when:** You need measurable speedups on dense hardware and can validate a careful group-selection recipe.

**Avoid it when:** The model is already near its capacity limit, or you cannot recover lost quality with available data.

**See also:** [Pruning](#pruning); [Magnitude and Movement Pruning](#magnitude-and-movement-pruning); [Knowledge Distillation for Compression](#knowledge-distillation-for-compression)

**Sources:** Li et al., *Pruning Filters for Efficient ConvNets* (2016); Michel, Levy & Neubig, *Are Sixteen Heads Really Better than One?* (2019); Ma, Fang & Wang, *LLM-Pruner: On the Structural Pruning of Large Language Models* (2023).

<a id="magnitude-and-movement-pruning"></a>
### Magnitude and Movement Pruning

**Family:** Compression › Importance scoring  
**Maturity:** Established  
**Covers:** magnitude pruning, weight magnitude pruning, movement pruning, adaptive sparsity by fine-tuning

**What it does:** Magnitude pruning removes weights with the smallest absolute values; movement pruning scores weights by how their magnitudes change during fine-tuning and tends to remove weights that move toward zero.

**Improves:** Magnitude pruning is a fast, simple baseline, while movement pruning adapts the sparsity decision to the fine-tuning task and often preserves accuracy better at high sparsity.

**Makes worse:** Magnitude ignores activations and task-specific importance, so it can drop small weights that matter. Movement pruning requires a fine-tuning run and can overfit the training task or be sensitive to learning-rate choices.

**Pros:**
- Magnitude is cheap, widely available, and easy to combine with iterative pruning.
- Movement adapts to the target task instead of relying only on pretrained weight sizes.

**Cons:**
- Neither method alone guarantees real latency gains on dense hardware.
- Both need quality evaluation at the chosen sparsity, and movement adds training cost.

**Full description:** Magnitude pruning ranks weights by `|w|`, removes the lowest fraction, and often repeats the cycle with fine-tuning between rounds. It is the default baseline because it needs no data and no gradients. Its weakness is that weight size is not the same as functional importance: a small weight multiplied by a large activation can matter, and a large weight can be redundant. Movement pruning starts from a pretrained model and fine-tunes while tracking whether each weight's magnitude grows or shrinks. Weights moving toward zero are pruned more aggressively, so the mask adapts to the downstream task. Both methods produce unstructured sparsity unless combined with group or N:M patterns. If you need wall-clock speed, check whether your serving stack supports the sparsity pattern. If you only need a smaller checkpoint, combine pruning with a storage format that compresses zeros and verify that task accuracy survives.

**Use it when:** You need a simple pruning baseline or you are fine-tuning a model and want task-adaptive sparsity.

**Avoid it when:** You can use activation-aware methods, can afford reconstruction, or need structured speedups.

**See also:** [Wanda](#wanda); [SparseGPT](#sparsegpt); [Pruning](#pruning)

**Sources:** Han, Pool, Tran & Dally, *Learning both Weights and Connections for Efficient Neural Networks* (2015); Sanh, Wolf & Rush, *Movement Pruning: Adaptive Sparsity by Fine-Tuning* (2020).

<a id="wanda"></a>
### Wanda

**Family:** Compression › One-shot LLM pruning  
**Maturity:** Specialized  
**Covers:** Wanda, Prune-by-Weight-and-Activation, weight times activation norm pruning

**What it does:** Scores each weight by its absolute value multiplied by the magnitude of the corresponding input activation, computed from a small calibration set, and prunes low-scoring weights layer by layer without updating the remaining weights.

**Improves:** Gives strong one-shot pruning accuracy on large language models with a simple procedure. It needs no weight reconstruction and can be applied in unstructured or N:M patterns.

**Makes worse:** Still requires calibration inputs and activation statistics. At high sparsity, quality falls, and unstructured pruned matrices need sparse kernels or formats to become faster.

**Pros:**
- Much simpler than second-order reconstruction methods such as SparseGPT.
- Uses activation information to avoid pruning weights that look small but carry large signals.

**Cons:**
- No weight update step means it can lag more expensive methods at extreme sparsity on some models.
- Calibration distribution shift and kernel support are practical risks.

**Full description:** Wanda stands for pruning by weight and activation. For a linear layer, the method computes activation norms from calibration inputs and multiplies them by the absolute weight magnitudes. It then compares weights within each output row and keeps the top fraction, producing a sparsity mask. Unlike SparseGPT, it does not solve a layerwise reconstruction problem or modify the surviving weights. The method is appealing because it is fast, needs only a small calibration set, and often matches or beats magnitude pruning by a wide margin. It also composes with semi-structured N:M patterns that hardware can accelerate. The main caveats are standard for one-shot pruning: the calibration set matters, evaluation should cover reasoning and rare tasks, and sparsity alone does not guarantee speed. Use Wanda when you want a strong, cheap baseline before investing in heavier pruning or fine-tuning.

**Use it when:** You need a fast one-shot pruning recipe for an LLM and can supply representative calibration inputs.

**Avoid it when:** You need very high sparsity with recovery, or your runtime cannot exploit the resulting pattern.

**See also:** [SparseGPT](#sparsegpt); [Magnitude and Movement Pruning](#magnitude-and-movement-pruning); [Pruning](#pruning)

**Sources:** Sun et al., *A Simple and Effective Pruning Approach for Large Language Models* (2023); Frantar & Alistarh, *SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot* (2023).

<a id="sparsegpt"></a>
### SparseGPT

**Family:** Compression › One-shot LLM pruning  
**Maturity:** Specialized  
**Covers:** SparseGPT, one-shot pruning, approximate second-order pruning, layerwise pruning reconstruction

**What it does:** Prunes large language models in one shot by processing each layer with an approximate Hessian from calibration activations and solving a sparse reconstruction problem that updates the remaining weights to compensate for removed ones.

**Improves:** Can prune very large models to high unstructured sparsity without retraining, and supports semi-structured patterns. It recovers much more accuracy than simple magnitude pruning at similar sparsity.

**Makes worse:** Needs calibration data and a costly reconstruction step per layer. Unstructured sparsity may not translate into faster dense execution, and high sparsity still degrades sensitive tasks.

**Pros:**
- One-shot workflow avoids expensive retraining for large checkpoints.
- Layerwise reconstruction preserves outputs better than independent weight removal.

**Cons:**
- Calibration and linear-algebra overhead can be substantial for large models.
- Fast execution requires sparse kernels or a hardware-supported pattern.

**Full description:** SparseGPT adapts ideas from post-training weight quantization to pruning. For each layer, it uses calibration inputs to estimate an approximate Hessian of the reconstruction error. It then selects weights to keep and solves for updates to the surviving weights, layer by layer, so that the layer's output stays close to the original. The result is a sparse checkpoint that can be produced without fine-tuning. The method is often compared with Wanda, which is simpler but does not update weights. SparseGPT can achieve high unstructured sparsity and N:M patterns, yet the deployment trade-off remains: unstructured zeros are irregular and dense hardware does not automatically speed up. In practice, use SparseGPT when checkpoint size or sparse-kernel throughput matters and you can run calibration. Validate at the sparsity you will actually deploy, because the curve differs by model and pruning pattern.

**Use it when:** You need high-quality one-shot pruning of a large checkpoint and have calibration data and compute.

**Avoid it when:** Your deployment stack only uses dense kernels, or you cannot afford the layerwise reconstruction cost.

**See also:** [Wanda](#wanda); [Pruning](#pruning); [N:M and 2:4 Structured Sparsity](#n-m-and-2-4-structured-sparsity); [GPTQ](#gptq)

**Sources:** Frantar & Alistarh, *SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot* (2023); Sun et al., *A Simple and Effective Pruning Approach for Large Language Models* (2023).

<a id="n-m-and-2-4-structured-sparsity"></a>
### N:M and 2:4 Structured Sparsity

**Family:** Compression › Hardware-supported sparsity  
**Maturity:** Hardware-dependent  
**Covers:** N:M sparsity, 2:4 structured sparsity, fine-grained structured sparsity, semi-structured sparsity

**What it does:** Enforces a fixed sparsity pattern in which at most N values in every group of M consecutive weights are nonzero; the common 2:4 pattern keeps two values in every group of four.

**Improves:** Gives hardware a regular pattern it can compress and skip, enabling real memory and compute savings on supported sparse tensor cores and kernels.

**Makes worse:** The pattern constraint reduces freedom compared with unstructured pruning, so accuracy can fall faster at the same sparsity. 2:4 caps sparsity at 50 percent and requires every layer and kernel involved to support the format.

**Pros:**
- Turns sparsity into measurable speed on hardware with native N:M support.
- Needs much less index metadata than irregular unstructured sparsity.

**Cons:**
- Not portable to accelerators or kernels without N:M support.
- Layer-wise sparsity may need to vary, which complicates a uniform deployment path.

**Full description:** Unstructured pruning can remove any weight, but the irregular zero pattern is difficult to accelerate on dense matrix units. N:M sparsity adds a regular constraint: within every consecutive group of `M` weights along an input dimension, keep at most `N` nonzeros. The 2:4 pattern is the best-known case: two nonzeros in every four, which halves the effective weight count and matches sparse matrix-multiply instructions on some NVIDIA GPUs. A mask and the nonzero values are stored, and the kernel reconstructs or skips the zeros. Models can be pruned to the pattern after training or trained with the constraint from the start. Expect accuracy loss relative to the unconstrained model, especially at 50 percent sparsity, and fine-tune when possible. Check that your runtime actually invokes sparse kernels; a checkpoint with 2:4 masks can still run on a dense fallback path if the engine or layer shape is unsupported.

**Use it when:** Your accelerator has native N:M sparse kernels and a 50 percent sparsity budget is useful.

**Avoid it when:** You need maximum accuracy at high sparsity, or your runtime would fall back to dense execution.

**See also:** [SparseGPT](#sparsegpt); [Wanda](#wanda); [Block Sparsity](#block-sparsity); [Pruning](#pruning)

**Sources:** Mishra et al., *Accelerating Sparse Deep Neural Networks* (2021); Zhou et al., *Learning N:M Fine-grained Structured Sparse Neural Networks From Scratch* (2021); NVIDIA Ampere architecture sparse tensor-core documentation.

<a id="block-sparsity"></a>
### Block Sparsity

**Family:** Compression › Structured sparsity  
**Maturity:** Specialized  
**Covers:** block sparsity, block-sparse weights, block-structured sparsity

**What it does:** Removes whole rectangular blocks of a weight matrix, such as 16 by 16 tiles, so whole matrix sub-blocks are zero instead of individual weights.

**Improves:** Produces a regular sparse structure that block-sparse kernels can skip, giving real compute and memory savings with less metadata than unstructured sparsity.

**Makes worse:** The coarse granularity can remove important weights along with unimportant ones, so accuracy often drops more at the same sparsity. Block shapes must align with hardware and software support.

**Pros:**
- Easier to accelerate than element-level sparsity when block-sparse kernels are available.
- Can be combined with structured pruning and some sparse training methods.

**Cons:**
- Fewer usable sparsity levels and less flexibility than N:M or unstructured patterns.
- Library support is narrower, and dense fallback can erase the speed gain.

**Full description:** A block-sparse matrix divides weights into tiles and stores only tiles that contain useful weights. Empty tiles cost no multiply-adds in a suitable kernel, and metadata is proportional to the number of tiles rather than individual weights. The approach sits between N:M sparsity and unstructured pruning: it is coarser than element-wise patterns but more flexible than removing whole layers. Accuracy depends on the block size and how the model was trained; small blocks preserve more quality but are harder to accelerate efficiently. Block sparsity is common in exploratory training recipes and some accelerator libraries, but it is not as uniform across inference engines as dense execution or N:M sparsity. Measure whether your engine has a real block-sparse path for your shapes. If the model simply expands zero blocks into a dense tensor, the checkpoint may be smaller while latency stays the same or worsens.

**Use it when:** A block-sparse kernel is available and tile-aligned pruning preserves acceptable quality.

**Avoid it when:** You need fine-grained accuracy retention, or your serving stack lacks block-sparse support.

**See also:** [N:M and 2:4 Structured Sparsity](#n-m-and-2-4-structured-sparsity); [Structured Pruning](#structured-pruning); [Pruning](#pruning)

**Sources:** Gray, Radford & Kingma, *GPU Kernels for Block-Sparse Weights* (2017); Gale, Elsen & Hooker, *The State of Sparsity in Deep Neural Networks* (2019).

<a id="token-pruning"></a>
### Token Pruning

**Family:** Compression › Sequence-level pruning  
**Maturity:** Specialized  
**Covers:** token pruning, token dropping, sequence token pruning, input token pruning

**What it does:** Removes less informative tokens from an input sequence or intermediate layer, using attention scores, feature norms, learned selectors, or redundancy measures, so later layers process a shorter sequence.

**Improves:** Reduces attention cost and activation memory, which can speed up vision encoders, multimodal models, and long sequence encoders where many tokens are redundant.

**Makes worse:** Dropped tokens cannot contribute later, so small objects, rare facts, exact quotes, or fine details can disappear. Dynamic token counts also complicate batching and kernel efficiency.

**Pros:**
- Can cut compute substantially when inputs contain many redundant tokens, such as image patches or repeated text.
- Learned selectors can be trained end to end with the main model.

**Cons:**
- High risk on dense tasks such as OCR, segmentation, and precise retrieval.
- Requires an importance estimator and careful validation; gains depend on sparsity and sequence length.

**Full description:** Token pruning assigns a score to each token and removes low-scoring ones either once at the input or progressively between layers. Text models can drop stop words or redundant spans; vision Transformers can drop background patches; multimodal models can drop visual tokens that the question does not need. Scoring methods include attention mass, normalized feature norms, learned gating, and redundancy with other tokens. Unlike KV cache eviction, which discards cached history during generation, token pruning changes what the model processes in the first place. That makes it powerful but risky: a token that looks unimportant early can become essential after later context arrives. Evaluate on tasks that stress exact details, long documents, and small visual regions. Also measure actual speed, because dynamic sequence lengths can hurt batching and may require specialized kernels to beat a dense baseline.

**Use it when:** Your inputs contain many provably redundant tokens and your workload tolerates some loss of fine detail.

**Avoid it when:** Every token may carry a critical fact, or your runtime cannot exploit shorter dynamic sequences.

**See also:** [Token Merging](#token-merging); [Pruning](#pruning); [Structured Pruning](#structured-pruning)

**Sources:** Goyal et al., *PoWER-BERT: Accelerating BERT Inference via Progressive Word-vector Elimination* (2020); Rao et al., *DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification* (2021).

<a id="token-merging"></a>
### Token Merging

**Family:** Compression › Sequence-level compression  
**Maturity:** Specialized  
**Covers:** token merging, ToMe, token fusion, similarity-based token merging

**What it does:** Combines similar tokens into a smaller set by matching tokens and replacing each pair or group with a weighted average, then continues processing the merged sequence.

**Improves:** Reduces sequence length and attention cost while keeping some information from merged tokens, which is often better than simply dropping them. It can be applied to pretrained vision Transformers without retraining.

**Makes worse:** Averaging blurs fine details and can merge tokens that only look similar early in the network. Benefits vary by task, and custom matching adds overhead that can erase savings at small sizes.

**Pros:**
- Works as a training-free acceleration on many pretrained ViTs and multimodal encoders.
- Preserves aggregate information better than pruning hard token removal.

**Cons:**
- Risky for dense prediction, OCR, counting, and small-object tasks.
- Merged tokens cannot be unmerged, and compatibility depends on the implementation.

**Full description:** Token Merging, often called ToMe, computes similarity between tokens, usually within blocks, and merges the most similar pairs by averaging their features and combining their size weights. A bipartite matching step keeps the operation parallel and avoids unstable greedy merges. Because a merged token carries a weighted average, some information survives, unlike token pruning. The method can be inserted into a pretrained ViT or multimodal encoder and controlled by a target reduction ratio per layer. It is most attractive when inputs have many visually or semantically redundant tokens and the task does not depend on tiny regions. As with all token reduction, test fine-grained accuracy and actual latency. A 50 percent token reduction does not always produce a large speedup if matching, scatter, or attention kernels become less efficient at the smaller, irregular sequence length.

**Use it when:** You want a simple training-free way to shorten redundant token sequences with modest quality loss.

**Avoid it when:** Fine detail is critical, or your acceleration target depends on text reasoning rather than vision-token redundancy.

**See also:** [Token Pruning](#token-pruning); [Low-Rank Factorization](#low-rank-factorization); [Pruning](#pruning)

**Sources:** Bolya et al., *Token Merging: Your ViT But Faster* (2022); Rao et al., *DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification* (2021).

<a id="low-rank-factorization"></a>
### Low-Rank Factorization

**Family:** Compression › Matrix approximation  
**Maturity:** Established  
**Covers:** low-rank factorization, low-rank decomposition, SVD compression, matrix factorization for compression

**What it does:** Replaces a large weight matrix with two or more smaller matrices whose product approximates it, for example factoring an `m` by `n` matrix through a rank `r` much smaller than either dimension.

**Improves:** Reduces stored parameters and multiply-adds when the rank is much smaller than the original dimensions. It can compress overparameterized layers while keeping their main structure.

**Makes worse:** Too-low rank loses information and hurts accuracy. The two smaller matrix multiplies may have overhead, and not every weight matrix is well approximated by a low-rank product.

**Pros:**
- Mature linear-algebra tools such as SVD and learned factorizations are widely available.
- Can be applied per layer, choosing a different rank for each matrix.

**Cons:**
- Decomposition and fine-tuning add engineering work, and speed depends on kernels for factored shapes.
- Often less effective on modern Transformer layers than quantization or structured pruning.

**Full description:** Given a weight matrix `W`, low-rank factorization finds matrices `A` and `B` such that `W ≈ A B`, with inner dimension `r`. Truncated SVD is the classic way to choose the best rank-`r` approximation of a trained matrix; other methods learn the factors directly or combine them with fine-tuning. For a linear layer, the original operation `x W` becomes `(x A) B`, reducing parameters when `r(m + n) < mn`. This can be attractive for large embeddings and some projection or feed-forward matrices. The inference cost is not automatically lower: two smaller matrix multiplies may be less efficient than one large one, especially in memory-bound generation. Modern language models often respond better to activation-aware quantization or structured head pruning. Low-rank ideas do reappear in parameter-efficient adaptation, where LoRA learns a low-rank update instead of factoring the frozen weight. Evaluate rank sensitivity per layer and measure real latency.

**Use it when:** You have a layer known to be approximately low-rank and want a mathematically direct way to shrink it.

**Avoid it when:** The layer's spectrum is flat, or factored shapes would run slower than the original matrix.

**See also:** [Tensor Decomposition](#tensor-decomposition); [Structured Pruning](#structured-pruning); [Token Merging](#token-merging)

**Sources:** Jaderberg et al., *Speeding up Convolutional Neural Networks with Low Rank Expansions* (2014); Denton et al., *Exploiting Linear Structure Within Convolutional Networks for Efficient Evaluation* (2014); Sainath et al., *Low-rank Matrix Factorization for Deep Neural Network Training with High-dimensional Output Targets* (2013).

<a id="tensor-decomposition"></a>
### Tensor Decomposition

**Family:** Compression › Multi-way factorization  
**Maturity:** Specialized  
**Covers:** tensor decomposition, Tucker decomposition, CP decomposition, tensor train, tensorizing neural networks

**What it does:** Factorizes a high-dimensional weight tensor into smaller core tensors using decompositions such as CP, Tucker, or tensor train, instead of treating the weights as one large matrix.

**Improves:** Exploits multi-way structure in convolutional kernels, embeddings, and other higher-order tensors, sometimes giving better compression than matrix low-rank factorization at the same parameter budget.

**Makes worse:** Rank selection and decomposition are expensive, and reconstruction error can hurt accuracy. Runtime support is limited, and many Transformer weights are already two-dimensional matrices where simpler methods are easier to deploy.

**Pros:**
- Captures interactions across several tensor modes rather than flattening them first.
- Can compress convolutional and embedding layers that have natural multi-way shape.

**Cons:**
- Few serving engines have optimized kernels for decomposed tensors, so speedups may not materialize.
- Often requires fine-tuning to recover accuracy after approximation.

**Full description:** A tensor generalizes a matrix to more dimensions. For example, a convolution kernel has separate axes for output channels, input channels, and spatial positions. CP decomposition expresses a tensor as a sum of rank-one outer products; Tucker decomposition uses a smaller core tensor multiplied by factor matrices; tensor-train represents the tensor as a chain of smaller cores. These forms can dramatically reduce parameter counts when the weight tensor has structure. The cost is optimization: choosing ranks, computing the decomposition, and folding it back into a network are nontrivial. Modern large language models mostly use two-dimensional weight matrices, where low-rank factorization, structured pruning, and quantization are simpler and better supported. Tensor decomposition remains most relevant for vision models, embeddings, and research on compact architectures. Measure end-to-end speed, not just parameter reduction.

**Use it when:** You have a naturally multi-way weight tensor and tools that can execute the decomposed form efficiently.

**Avoid it when:** You need broad runtime support, or the weight tensor has no low-rank structure across modes.

**See also:** [Low-Rank Factorization](#low-rank-factorization); [Structured Pruning](#structured-pruning); [Knowledge Distillation for Compression](#knowledge-distillation-for-compression)

**Sources:** Kolda & Bader, *Tensor Decompositions and Applications* (2009); Novikov et al., *Tensorizing Neural Networks* (2015); Lebedev et al., *Speeding-up Convolutional Neural Networks Using Fine-tuned CP-Decomposition* (2015).

<a id="weight-sharing-and-parameter-tying"></a>
### Weight Sharing and Parameter Tying

**Family:** Compression › Parameter reuse  
**Maturity:** Established  
**Covers:** weight sharing, parameter tying, tied embeddings, shared layers, cross-layer parameter sharing, ALBERT-style sharing

**What it does:** Makes multiple model components use the same parameter tensor, such as tying input token embeddings to the output projection or sharing a Transformer layer across several depths.

**Improves:** Cuts parameter count and storage without needing a separate compression pass, can regularize training, and sometimes improves generalization by forcing shared structure.

**Makes worse:** Reduces model capacity because different components can no longer learn independent transformations. Tied input and output embeddings can fit worse when input and output spaces need different geometry, and deep layer sharing adds recurrence that changes optimization and inference behavior.

**Pros:**
- Saves parameters at training time with no calibration or pruning pipeline.
- Shared weights act as a strong structural prior and can improve data efficiency.

**Cons:**
- Not a post-training optimization for most models; the architecture usually has to be trained with tying from the start.
- Shared layers still perform the computation repeatedly, so activation cost and latency may not drop.

**Full description:** Weight sharing can take several forms. Tied embeddings reuse the input embedding matrix as the output softmax matrix, a common trick in language models. Layer tying applies the same Transformer block repeatedly, as in ALBERT and Universal Transformer designs. Other variants share attention projections across heads or reuse filters across channels. Tying reduces the number of unique parameters, which lowers checkpoint size and can improve generalization, especially in data-limited settings. It also constrains the function class: each tied component cannot specialize freely. For input-output tying, the input and output token distributions may prefer different geometries, which can cause a small quality loss. For layer tying, the repeated block increases the effective depth without more weights, but inference still runs every application, so it saves memory rather than arithmetic. Use tying when memory is constrained and the architecture can be trained for it; compare against an untied baseline rather than assuming sharing is free.

**Use it when:** You design a model from scratch and want fewer unique parameters without a separate compression step.

**Avoid it when:** Layers need distinct roles, or you need faster compute rather than only smaller checkpoints.

**See also:** [Low-Rank Factorization](#low-rank-factorization); [Tensor Decomposition](#tensor-decomposition); [Knowledge Distillation for Compression](#knowledge-distillation-for-compression)

**Sources:** Inan, Khosravi & Socher, *Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling* (2016); Press & Wolf, *Using the Output Embedding to Improve Language Models* (2016); Lan et al., *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations* (2019).

<a id="knowledge-distillation-for-compression"></a>
### Knowledge Distillation for Compression

**Family:** Compression › Teacher-student training  
**Maturity:** Established  
**Covers:** knowledge distillation, teacher-student compression, distillation for compression, logit distillation, feature distillation, sequence-level distillation

**What it does:** Trains a smaller or cheaper student model to imitate a larger teacher, matching its soft output probabilities, intermediate features, or generated behavior rather than relying only on hard labels.

**Improves:** Produces a compact model that often beats training the same small architecture from scratch, because soft targets and features carry information about similarities among classes and examples.

**Makes worse:** Requires a teacher, training data, and a full student training run. Student capacity limits how much can transfer, teacher errors are inherited, and soft-target training can hurt calibration or output diversity.

**Pros:**
- Flexible: the student can be smaller, faster, or more hardware-friendly than the teacher.
- Transfers useful knowledge beyond labels, which is especially helpful when labeled data is limited.

**Cons:**
- Expensive to train and tune compared with post-training pruning or quantization.
- A smaller student does not automatically mean faster inference unless its architecture fits the target hardware.

**Full description:** In logit distillation, the teacher's output distribution is softened with a temperature and the student is trained to match it alongside the true label loss. Feature distillation matches hidden activations or attention maps; sequence-level distillation trains a student on teacher-generated outputs. Distillation can compress an ensemble into one model, turn a large foundation model into a smaller task model, or produce a draft model for speculative decoding. The key trade-off is that training a student is a full training problem, not a one-hour conversion. Quality depends on teacher quality, the student architecture, data coverage, and the loss weighting. Distillation may also reduce diversity or alter refusal behavior, so evaluate beyond top-line accuracy. Use it when you need a smaller operational model and can afford a training pipeline; pair it with quantization when both size and precision matter.

**Use it when:** You need a smaller production model and can train a well-chosen student with teacher supervision.

**Avoid it when:** You need a quick conversion of an existing checkpoint, or no representative training data is available.

**See also:** [Structured Pruning](#structured-pruning); [Low-Rank Factorization](#low-rank-factorization); [Progressive Shrinking](#progressive-shrinking)

**Sources:** Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network* (2015); Kim & Rush, *Sequence-Level Knowledge Distillation* (2016); Sanh et al., *DistilBERT, a distilled version of BERT* (2019).

<a id="progressive-shrinking"></a>
### Progressive Shrinking

**Family:** Compression › Training-time compression  
**Maturity:** Research  
**Covers:** progressive shrinking, progressive compression, progressive pruning and distillation, elastic model shrinking

**What it does:** Starts from a larger model or supernet and gradually reduces width, depth, kernel size, resolution, or other dimensions during training, while adapting the remaining weights to the smaller shape.

**Improves:** Lets the model adjust while compression happens, which can preserve more accuracy than cutting a finished model once. It can also produce several subnetworks at different budgets from one training process.

**Makes worse:** Adds a complex training schedule and significant compute. Early shrinking decisions can remove capacity the model later needs, and deploying many elastic subnetworks complicates validation and kernel support.

**Pros:**
- Couples shrinking with adaptation, giving weights a chance to recover from removals.
- Supports a family of deployment sizes when trained as an elastic supernet.

**Cons:**
- Hard to tune and reproduce, with many schedule and architecture choices.
- Less mature for large language models than post-training quantization or pruning.

**Full description:** Progressive shrinking schedules a gradual reduction of model dimensions instead of applying one hard cut. In Once-for-All style training, a supernet supports multiple kernel sizes, depths, widths, and input resolutions; training progressively shrinks these dimensions so every subnetwork shares useful weights. The approach can be combined with knowledge distillation from a larger teacher. For a single deployment target, the appeal is that the network adapts during compression, which may preserve accuracy better than pruning a finished checkpoint. The cost is a long, complicated training pipeline and a large search space. It also complicates serving if you want to use multiple subnetworks, since each shape needs separate validation and kernels. On modern LLM compression, post-training quantization and one-shot pruning are usually cheaper first options. Progressive shrinking is more suitable when you control training and need an elastic family of vision or edge models.

**Use it when:** You can invest in a multi-stage training pipeline and want compact models tuned to several hardware budgets.

**Avoid it when:** You need quick single-model compression, or you cannot support the training and validation complexity.

**See also:** [Knowledge Distillation for Compression](#knowledge-distillation-for-compression); [Structured Pruning](#structured-pruning); [Lottery Ticket Hypothesis](#lottery-ticket-hypothesis)

**Sources:** Cai et al., *Once-for-All: Train One Network and Specialize it for Efficient Deployment* (2020); Frankle & Carbin, *The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks* (2019).

<a id="lottery-ticket-hypothesis"></a>
### Lottery Ticket Hypothesis

**Family:** Compression › Sparsity research  
**Maturity:** Research  
**Covers:** lottery ticket hypothesis, winning tickets, sparse subnetworks, iterative magnitude pruning with rewinding

**What it does:** Proposes that a dense network contains sparse subnetworks, called winning tickets, that can match the dense network's accuracy when trained from their original initialization with the same training budget.

**Improves:** Reframes overparameterization and initialization: dense training may be finding a useful sparse subnetwork rather than needing every weight. It motivates sparse training and pruning-at-initialization research.

**Makes worse:** Finding a winning ticket usually requires repeated train, prune, and rewind cycles, which is expensive. Results vary by model and dataset, and unstructured tickets rarely give real speedups on dense hardware.

**Pros:**
- Provides a crisp experimental test of whether sparse subnetworks can train well from scratch.
- Inspires methods that search for efficient architectures and masks.

**Cons:**
- The search cost is high and does not scale cheaply to very large models.
- Evidence at large scale is mixed, and practical deployment still depends on structured sparsity and kernels.

**Full description:** The original lottery ticket experiments use iterative magnitude pruning. They train a dense network, remove the smallest-magnitude weights, rewind the surviving weights to their initial values, and retrain. A sparse subnetwork that reaches similar accuracy at similar training speed is called a winning ticket. Later work adds weight rewinding to earlier training checkpoints and studies how initialization and learning-rate schedules affect the result. The hypothesis is scientifically important because it separates the value of the architecture and initialization from the value of the final dense weights. It is weaker as a compression recipe: the iterative search is costly, and most tickets are unstructured, so serving engines do not automatically run faster. Treat it as a research idea about trainability and sparsity, not as a quick way to compress a production model.

**Use it when:** You are studying sparse training, initialization, or pruning at small-to-medium scale.

**Avoid it when:** You need a quick production compression method or a guaranteed inference speedup.

**See also:** [Pruning](#pruning); [Magnitude and Movement Pruning](#magnitude-and-movement-pruning); [Progressive Shrinking](#progressive-shrinking)

**Sources:** Frankle & Carbin, *The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks* (2019); Frankle et al., *Linear Mode Connectivity and the Lottery Ticket Hypothesis* (2020); Gale, Elsen & Hooker, *The State of Sparsity in Deep Neural Networks* (2019).


