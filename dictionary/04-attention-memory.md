# Attention and Memory

Attention decides which parts of a representation a model reads at each step. Memory decides what the model can keep, find, and reuse later. This file covers both sides of that loop: core attention forms, sparse and efficient attention, KV-cache methods, internal memory structures, and the external stores and retrieval tools that surround modern AI systems.

<a id="scaled-dot-product-attention"></a>
### Scaled Dot-Product Attention

**Family:** Attention › Core mechanism  
**Maturity:** Established  
**Covers:** scaled dot-product attention, dot-product attention, softmax attention

**What it does:** Computes a score for each query–key pair, scales the scores, applies softmax, and uses the resulting weights to mix the value vectors.

**Improves:** Gives every position a direct, content-dependent path to every other allowed position. It also maps cleanly onto fast matrix multiplication on accelerators.

**Makes worse:** Pairwise scoring grows quadratically with sequence length and produces a dense matrix that costs memory and bandwidth. Sharp softmax scores can concentrate almost all weight on a few tokens.

**Pros:**
- Simple, parallel, and well supported by optimized kernels.
- Content-based routing works across long distances without a recurrent bottleneck.

**Cons:**
- Full attention over long contexts is expensive in compute and KV-cache memory.
- Large logits make training and low-precision inference more sensitive to scaling.

**Full description:** For queries `Q`, keys `K`, and values `V`, the standard operation is `softmax(QKᵀ / sqrt(d_k)) V`. Each query compares itself with every permitted key, and the softmax turns the scaled scores into a probability distribution over positions. The square-root factor keeps the variance of dot products from growing with the head dimension. For decoder-only language models, a causal mask hides future keys so that token `t` sees only positions up to `t`. The operation is the main building block behind self-attention and cross-attention. Its main cost is the `n × n` score matrix: even if the matrix is never materialized, the work still scales quadratically with context length. Use it as the default for moderate context lengths, then consider kernel fusion, sparse patterns, latent KV compression, or recurrent alternatives as sequences grow.

**Use it when:** You need a strong, well-supported default for sequence mixing at moderate context lengths.

**Avoid it when:** Sequences are very long and memory or latency dominates; use a compatible efficient kernel or a subquadratic variant instead.

**See also:** [Self-Attention](#self-attention); [Multi-Head Attention](#multi-head-attention); [FlashAttention](#flashattention)

**Sources:** Vaswani et al., *Attention Is All You Need* (2017); Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* (2015); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="self-attention"></a>
### Self-Attention

**Family:** Attention › Scope  
**Maturity:** Established  
**Covers:** self-attention, intra-attention, causal self-attention

**What it does:** Lets positions within one sequence attend to other positions in that same sequence, so each representation is built from the whole permitted context.

**Improves:** Captures relationships between tokens regardless of distance and avoids compressing a sequence into one fixed recurrent state.

**Makes worse:** Every layer mixes information globally, so unrelated or misleading tokens can interfere. Cost grows with sequence length, and the order of tokens must be supplied by position signals.

**Pros:**
- Directly models long-range dependencies inside a sequence.
- Trains in parallel over sequence positions on modern hardware.

**Cons:**
- Quadratic attention cost limits very long inputs.
- Learned attention weights are not a faithful explanation of why an output was produced.

**Full description:** In self-attention, the same hidden-state sequence supplies the queries, keys, and values through separate learned projections. A token's new representation is a weighted sum of the value vectors of positions it is allowed to read. Encoders usually let every position see every other position, while causal decoders apply a triangular mask so token `t` cannot read future tokens. This design replaced the sequential bottleneck of recurrent networks and became the core of Transformer encoders and decoders. Because the operation is permutation-invariant without extra signals, position embeddings or rotary encodings must inject order. The weights show where the model reads in one layer, but they are not a complete causal explanation; multiple heads and later layers interact. Use self-attention when direct token-to-token interaction matters, and measure latency and KV-cache memory before extending context length.

**Use it when:** You are building a Transformer and need direct contextual mixing across positions.

**Avoid it when:** Inputs are extremely long or streaming and a bounded-state recurrent or sparse method meets quality needs more cheaply.

**See also:** [Cross-Attention](#cross-attention); [Scaled Dot-Product Attention](#scaled-dot-product-attention); [Multi-Head Attention](#multi-head-attention)

**Sources:** Vaswani et al., *Attention Is All You Need* (2017); Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (2019); Zhang et al., *Attention Is Not Explanation* (2019).

<a id="cross-attention"></a>
### Cross-Attention

**Family:** Attention › Scope  
**Maturity:** Established  
**Covers:** cross-attention, encoder–decoder attention, source–target attention

**What it does:** Lets a decoder or query sequence read keys and values produced by a separate source sequence or modality.

**Improves:** Connects an output to a long input without forcing the encoder to compress all source information into one vector, which helps translation, speech, and multimodal tasks.

**Makes worse:** Adds a second input path and its own KV tensors, so serving must manage source-side cache state. If the source representation changes, cached cross-attention keys and values can become stale.

**Pros:**
- Separates what is read from what is generated, which is useful for structured tasks.
- Supports conditioning on images, audio, retrieved text, or an encoded source sentence.

**Cons:**
- Source sequence length still creates a large attention matrix.
- Cross-attention caches complicate serving when many outputs share or mutate one source.

**Full description:** Cross-attention uses queries from the target or decoder and keys and values from a separate context, such as encoder states, image features, or a compressed memory bank. The decoder can therefore select relevant source content at each generation step. It was central to pre-Transformer encoder–decoder translation systems and remains common in speech, vision-language connectors, and encoder–decoder models. In a multimodal model, gated cross-attention lets an LLM read a fixed set of visual tokens without mixing image patches into its own token stream. The main design questions are where the source comes from, how it is compressed, and how its keys and values are cached. Evaluate both attention-map quality and downstream task quality, and check memory growth when the source is long or many requests share the same source.

**Use it when:** A generator must consult a separate source representation at several decoding steps.

**Avoid it when:** The source can be concatenated cheaply into one self-attention stream and the extra module adds no measurable benefit.

**See also:** [Self-Attention](#self-attention); [Multi-Head Attention](#multi-head-attention); [Multi-Head Latent Attention](#multi-head-latent-attention)

**Sources:** Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* (2015); Vaswani et al., *Attention Is All You Need* (2017); Jaegle et al., *Perceiver: General Perception with Iterative Attention* (2021).

<a id="multi-head-attention"></a>
### Multi-Head Attention

**Family:** Attention › Head structure  
**Maturity:** Established  
**Covers:** multi-head attention, MHA, multiple attention heads, talking-heads attention, cross-head mixing

**What it does:** Runs several scaled dot-product attention operations in parallel with separate learned projections, then concatenates and mixes their outputs.

**Improves:** Lets one layer learn several relation patterns at once, such as local syntax, long-distance links, and different feature subspaces.

**Makes worse:** Every head adds parameters, activations, and key–value cache memory. Larger head counts increase bandwidth pressure and can make heads redundant.

**Pros:**
- Captures multiple types of relationships in one layer.
- Parallelizes well across accelerators and has mature kernel support.

**Cons:**
- The KV cache grows linearly with the number of key–value heads.
- Extra heads can be pruned or shared in practice, so full MHA is not always cost-effective.

**Full description:** MHA projects each token's hidden vector into `h` query, key, and value spaces, applies attention independently in each head, concatenates the per-head outputs, and projects the result back to the model width. Each head has dimension roughly `d_model / h`, so the total parameter count stays comparable to a single wide attention operation while the representation is split into multiple views. In the original Transformer, MHA appears in self-attention, encoder–decoder cross-attention, and decoder self-attention. At inference, the key and value tensors for every head must be cached for each past token, which makes MHA the most memory-hungry common layout. Grouped-query and multi-query attention reduce that cache by sharing key/value projections. Talking-heads attention is a related variant that mixes logits or values across heads, letting heads coordinate at extra projection cost. When tuning, compare quality against KV memory and decode speed rather than assuming that more heads are always better.

**Use it when:** You need the standard high-quality attention block and can afford its cache and compute.

**Avoid it when:** Long-context inference is memory-bound and grouping or compressing KV heads preserves task quality.

**See also:** [Multi-Query Attention](#multi-query-attention); [Grouped-Query Attention](#grouped-query-attention); [Head Pruning](#head-pruning)

**Sources:** Vaswani et al., *Attention Is All You Need* (2017); Michel, Levy & Neubig, *Are Sixteen Heads Really Better than One?* (2019).

<a id="additive-attention"></a>
### Additive Attention

**Family:** Attention › Scoring function  
**Maturity:** Established  
**Covers:** additive attention, Bahdanau attention, concatenative attention

**What it does:** Scores a query–key pair with a small learned feed-forward network instead of a direct dot product, then normalizes the scores with softmax.

**Improves:** Handles query and key dimensions that differ and can learn nonlinear compatibility patterns, which helped early neural machine translation.

**Makes worse:** The scoring network adds parameters and an extra operation for every pair, making it slower than dot-product attention on modern matrix hardware.

**Pros:**
- Flexible scoring for heterogeneous query and key representations.
- Stable when query and key widths differ or dot products are badly scaled.

**Cons:**
- Pairwise scoring requires materializing more intermediate work than a GEMM.
- Much slower than dot-product variants on GPUs and TPUs.

**Full description:** Additive attention computes a score such as `vᵀ tanh(W_q q + W_k k)`, adds a bias if needed, and normalizes the vector of scores for each query. Bahdanau's translation model used this form so a decoder could look back at every encoder state. It handles arbitrary query and key dimensions and can represent nonlinear matches that a plain inner product cannot. The cost is that the score network runs across all query–key pairs and does not reduce to one large matrix multiply as cleanly as scaled dot-product attention. It is therefore uncommon in new large language models, though related additive or bilinear scoring still appears in specialized retrieval, structured prediction, and small sequence tasks. Use it when dimensions differ or a small compatibility network helps; otherwise prefer dot-product attention with proper scaling.

**Use it when:** Query and key widths differ, or a small nonlinear compatibility model clearly improves quality.

**Avoid it when:** Throughput matters and your dimensions are compatible with scaled dot-product attention.

**See also:** [Scaled Dot-Product Attention](#scaled-dot-product-attention); [Bilinear Attention](#bilinear-attention)

**Sources:** Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* (2015); Luong, Pham & Manning, *Effective Approaches to Attention-based Neural Machine Translation* (2015).

<a id="bilinear-attention"></a>
### Bilinear Attention

**Family:** Attention › Scoring function  
**Maturity:** Established  
**Covers:** multiplicative attention, bilinear attention, multiplicative / bilinear attention, general attention

**What it does:** Computes query–key compatibility with a dot product, optionally transformed by a learned bilinear matrix.

**Improves:** Uses fast matrix multiplication and learns interactions between query and key dimensions without a deep scoring network.

**Makes worse:** Adds a quadratic parameter matrix when full bilinear scoring is used, and the score scale depends on dimension and initialization.

**Pros:**
- Fast on accelerators because scoring is a linear-algebra operation.
- The learned bilinear form can capture feature interactions that plain dot products miss.

**Cons:**
- A full bilinear matrix costs `d_q × d_k` parameters per head or scorer.
- Unscaled scores can saturate softmax and make training unstable.

**Full description:** Multiplicative attention scores a query `q` and key `k` as `qᵀk` or `qᵀWk`. The first is the scaled dot-product used by Transformers; the second adds a learned matrix `W` that rotates or weights key features before the dot product. General or bilinear attention was explored in early neural translation and remains useful in tasks where query and key spaces differ, such as some retrieval and multimodal scorers. Because the operation is built from matrix multiplies, it is much friendlier to GPUs than an additive score network. The main risks are parameter growth and poorly scaled logits. Normalization, temperature scaling, and low-rank factorizations of `W` are common mitigations. For most Transformer attention, a plain scaled dot product per head is enough; use a learned bilinear form when you have evidence that cross-feature interactions matter.

**Use it when:** You need a fast learned compatibility score between two different feature spaces.

**Avoid it when:** A shared-width dot product with scaling already works and parameter budget is tight.

**See also:** [Scaled Dot-Product Attention](#scaled-dot-product-attention); [Additive Attention](#additive-attention); [Subquadratic Attention Approximations](#subquadratic-attention-approximations)

**Sources:** Luong, Pham & Manning, *Effective Approaches to Attention-based Neural Machine Translation* (2015); Kim, Denton, Hoang & Rush, *Structured Attention Networks* (2017).

<a id="location-based-attention"></a>
### Location-Based Attention

**Family:** Attention › Scoring function  
**Maturity:** Specialized  
**Covers:** location-based attention, location attention, monotonic attention, positional attention

**What it does:** Uses the previous alignment position or nearby positions to bias which keys receive attention, rather than relying only on content similarity.

**Improves:** Encourages smooth, ordered alignments in tasks such as speech recognition and text-to-speech, where adjacent outputs usually map to nearby inputs.

**Makes worse:** Adds a locality assumption that can block correct long jumps or non-monotonic alignments. Tracking alignment state also complicates parallel training.

**Pros:**
- Produces cleaner, more monotonic alignments on sequential transduction tasks.
- Reduces repeated or skipped inputs when the data is mostly ordered.

**Cons:**
- Hard to tune when the true alignment is non-monotonic or many-to-many.
- Sequential alignment logic can limit parallel execution.

**Full description:** Content-based attention asks which key best matches the current query. Location-based attention adds information about where the previous read happened. A common form adds a convolution over the previous attention weights to the query before scoring keys, so nearby positions receive a bias. Monotonic variants go further and constrain the read pointer to stay at or move forward from the last position. These ideas were important in attention-based speech recognition and synthesis, where audio frames and output tokens have a rough left-to-right order. The trade-off is a strong structural prior: it helps on ordered data but can hurt translation with reordering or any task with sudden jumps. In modern LLM systems, relative position encodings and sliding windows provide weaker locality cues; explicit location-based alignment is mainly a specialized transducer technique.

**Use it when:** Outputs align roughly in order with inputs, as in speech recognition or synthesis.

**Avoid it when:** Alignments are highly non-monotonic or the extra alignment state cannot be trained reliably.

**See also:** [Additive Attention](#additive-attention); [Sliding-Window Attention](#sliding-window-attention); [Cross-Attention](#cross-attention)

**Sources:** Chorowski et al., *Attention-Based Models for Speech Recognition* (2015); Graves, *Generating Sequences With Recurrent Neural Networks* (2013); Raffel et al., *Online and Linear-Time Attention by Enforcing Monotonic Alignments* (2017).

<a id="multi-query-attention"></a>
### Multi-Query Attention

**Family:** Attention › KV sharing  
**Maturity:** Established  
**Covers:** multi-query attention, MQA, one write-head attention

**What it does:** Keeps many query heads but shares one key projection and one value projection across all heads, shrinking the cached key–value state.

**Improves:** Greatly reduces KV-cache size and memory traffic during decoding, which raises batch size and throughput for long generations.

**Makes worse:** Sharing one key–value subspace can reduce model quality and training stability compared with full multi-head attention, especially for some tasks.

**Pros:**
- Much smaller KV cache than MHA, with faster incremental decoding.
- Simple architectural change that needs no changes to the attention output layout.

**Cons:**
- Quality can drop on tasks that need diverse per-head key/value features.
- Less expressive than MHA and GQA; many models use GQA as a safer middle ground.

**Full description:** In MHA, every query head has its own key and value head. MQA projects all queries into many heads but produces only one key head and one value head, which are broadcast to every query head. The attention computation still has many query views, but the cached history per token is `h` times smaller than MHA when there are `h` heads. This is especially valuable in autoregressive decoding, where each generated token must reread the entire KV cache and memory bandwidth is often the bottleneck. The original motivation was fast incremental decoding, and MQA has been used in several production LLMs. The risk is representational loss: one key/value space must serve every query head. Grouped-query attention sits between MHA and MQA by sharing keys and values inside groups. Measure task quality, not only speed, and consider up-training an MHA checkpoint into MQA when starting from an existing model.

**Use it when:** Decode throughput and KV-cache memory dominate, and small quality loss is acceptable.

**Avoid it when:** Quality is sensitive to head diversity or you can afford grouped-query attention instead.

**See also:** [Grouped-Query Attention](#grouped-query-attention); [Multi-Head Attention](#multi-head-attention); [Multi-Head Latent Attention](#multi-head-latent-attention)

**Sources:** Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (2019); Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (2023).

<a id="grouped-query-attention"></a>
### Grouped-Query Attention

**Family:** Attention › KV sharing  
**Maturity:** Established  
**Covers:** grouped-query attention, GQA, head grouping / sharing, KV head groups

**What it does:** Divides query heads into groups and gives each group one shared key head and one shared value head, between MHA and MQA.

**Improves:** Cuts KV-cache size and decode bandwidth while retaining more head diversity than multi-query attention.

**Makes worse:** Uses more cache than MQA and adds another group-size choice to tune. Too few KV groups can still degrade quality; too many give little savings.

**Pros:**
- Strong practical balance between MHA quality and MQA memory cost.
- Widely supported by inference stacks and often easy to convert from an MHA checkpoint.

**Cons:**
- Group count is an architecture decision that affects both quality and serving cost.
- Not as memory-efficient as MQA or latent KV compression at extreme context lengths.

**Full description:** GQA splits `H` query heads into `G` groups. Each group shares one key head and one value head, so the KV cache is `G` heads wide instead of `H`. When `G = H`, the model is MHA; when `G = 1`, it is MQA. The design lets different query groups specialize while avoiding a separate key/value head for every query. GQA gained attention because existing MHA models can be converted by mean-pooling key and value projections within groups and then continuing training for a modest amount. It is now common in open-weight language models. The main serving trade-off is straightforward: fewer KV groups reduce memory and increase the number of concurrent sequences, but quality may fall if groups are too coarse. Prefix-cache and paged-attention systems still work with GQA; they simply store fewer KV vectors per token.

**Use it when:** You want most of MHA's quality with a substantially smaller decode cache.

**Avoid it when:** You need the smallest possible cache and can accept MQA's or latent compression's quality trade-offs.

**See also:** [Multi-Query Attention](#multi-query-attention); [Multi-Head Attention](#multi-head-attention); [KV Cache](#kv-cache)

**Sources:** Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (2023); Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (2019).

<a id="multi-head-latent-attention"></a>
### Multi-Head Latent Attention

**Family:** Attention › KV compression  
**Maturity:** Specialized  
**Covers:** multi-head latent attention, MLA, latent attention, multi-latent attention, low-rank KV compression

**What it does:** Compresses keys and values into a shared low-dimensional latent vector and reconstructs per-head keys and values from it during attention.

**Improves:** Stores a much smaller KV cache than storing full per-head keys and values, which helps long-context serving.

**Makes worse:** Adds projection matrices and reconstruction work to the attention path. The compressed latent can also discard details that a particular head later needs.

**Pros:**
- Large KV-cache reduction while keeping multi-head query behavior.
- Can outperform simpler KV-sharing schemes at similar cache budgets when trained for it.

**Cons:**
- Architecture and kernel support are less universal than GQA or MQA.
- The latent bottleneck and extra projections complicate training and low-precision inference.

**Full description:** MLA starts from the observation that keys and values for different heads are correlated. Instead of caching every head's key and value, it caches a compressed latent vector for each token and uses learned up-projections to recover the key and value representations needed by each head. Some designs also absorb part of the projection into the query path so that decoding reads a compact cache. DeepSeek-V2 popularized this idea for open-weight LLMs. The benefit is strongest when KV cache dominates memory: a latent of size `d_c` can replace a much larger per-head KV tensor. The costs are architectural complexity and dependence on optimized kernels. Quality depends on the latent width and on training; a narrow latent may lose task-relevant detail. Treat MLA as a trained architecture choice, not as a lossless post-hoc compression that can be applied to any checkpoint without evaluation.

**Use it when:** You train or serve a long-context model and can support a specialized compressed-KV architecture.

**Avoid it when:** You need a drop-in change on an existing GQA model or cannot validate custom kernels.

**See also:** [Grouped-Query Attention](#grouped-query-attention); [KV Cache](#kv-cache); [Cross-Attention](#cross-attention)

**Sources:** DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (2024); Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (2019).

<a id="sliding-window-attention"></a>
### Sliding-Window Attention

**Family:** Attention › Locality  
**Maturity:** Established  
**Covers:** sliding-window attention, local attention, window attention, causal sliding window

**What it does:** Restricts each token to a fixed-size window of nearby positions instead of attending to the full permitted context.

**Improves:** Bounds attention compute and KV-cache growth by the window size, making long or streaming sequences much cheaper.

**Makes worse:** Information outside the window must travel through intermediate layers or a separate global mechanism. A small window can cut off long-range facts and dependencies.

**Pros:**
- Linear cost in sequence length for a fixed window, with predictable cache size.
- A strong prior for local syntax, audio, image patches, and streaming data.

**Cons:**
- Needs enough layers, global tokens, or gathered summaries to connect distant regions.
- Window size is a quality-versus-cost knob that must be tuned for the task.

**Full description:** A sliding-window layer lets token `i` read positions in `[i − w, i]` for a causal decoder, or a symmetric interval for an encoder. Each layer is local, but stacking layers grows the effective receptive field: after `L` layers, a token can indirectly reach about `L × w` positions. Longformer combined local windows with a few global tokens, and decoder-only models such as Mistral use causal sliding windows in some layers. In a streaming setting, the KV cache only needs older tokens while they remain inside the active window, which bounds memory. The weakness is that facts far outside the window cannot be used directly; retrieval, summary tokens, or occasional full-attention layers must carry them. A common modern design interleaves sliding-window and full-attention layers. Measure both local and long-range tasks, because short benchmark prompts may hide long-context failures.

**Use it when:** Sequences are long or stream continuously and most useful evidence is local.

**Avoid it when:** The task depends on direct recall across distant positions and no global memory path exists.

**See also:** [Global Attention](#global-attention); [Shifted-Window Attention](#shifted-window-attention); [Attention Sink](#attention-sink)

**Sources:** Beltagy, Peters & Cohan, *Longformer: The Long-Document Transformer* (2020); Jiang et al., *Mistral 7B* (2023); Child, Gray, Radford & Sutskever, *Generating Long Sequences with Sparse Transformers* (2019).

<a id="global-attention"></a>
### Global Attention

**Family:** Attention › Locality  
**Maturity:** Established  
**Covers:** global attention, global tokens, full attention backbone

**What it does:** Lets selected positions or layers attend across the full permitted sequence, giving distant regions a direct communication path.

**Improves:** Preserves direct access to long-range evidence that local windows would otherwise miss. A few global positions can anchor tasks such as classification, question answering, and summarization.

**Makes worse:** Global reads bring back quadratic cost over the whole context. If many tokens are global, the savings from sparse or local attention disappear.

**Pros:**
- Restores long-range mixing on top of cheap local layers.
- Small numbers of global tokens can act as hubs for information flow.

**Cons:**
- Cost scales with the square of the number of global-capable queries and context length.
- Choosing which positions are global adds a design or routing decision.

**Full description:** Global attention is the opposite of a local or sliding-window constraint: a query may read all allowed keys. It appears in several forms. In Longformer, special global tokens attend to every token and every token attends to them; in BigBird, a few global tokens join local and random links. In modern hybrids, full-attention layers are interleaved with sliding-window layers so that distant information can jump between local neighborhoods. Global attention is essential when a task needs retrieval from anywhere in a long document, but each global layer retains a large KV cache and a large score matrix. A practical way to reason about it is as a budget: allocate full attention to a small number of layers or hub positions, and local attention to the rest. Always test long-range questions separately from local fluency, since local layers can hide recall failures.

**Use it when:** A few tokens or layers need direct access to the entire context.

**Avoid it when:** The workload is long-context and every layer would become expensive or memory-bound.

**See also:** [Sliding-Window Attention](#sliding-window-attention); [Sparse Attention](#sparse-attention); [Attention Sink](#attention-sink)

**Sources:** Beltagy, Peters & Cohan, *Longformer: The Long-Document Transformer* (2020); Zaheer et al., *Big Bird: Transformers for Longer Sequences* (2020).

<a id="sparse-attention"></a>
### Sparse Attention

**Family:** Attention › Sparsity pattern  
**Maturity:** Specialized  
**Covers:** sparse attention, block-sparse attention, strided attention, dilated attention, random attention, local–global sparse pattern

**What it does:** Computes only a selected subset of query–key interactions using block, stride, dilation, random, or combined patterns.

**Improves:** Reduces attention compute and memory from dense quadratic cost to a smaller pattern-dependent budget while keeping more reach than a simple local window.

**Makes worse:** Misses connections the pattern did not include, and irregular access can be slower than dense kernels if hardware support is weak. Designing and tuning the pattern adds complexity.

**Pros:**
- Can cover long sequences at a fraction of dense attention cost.
- Structured block patterns map well to GPU kernels when carefully implemented.

**Cons:**
- Accuracy depends strongly on the sparsity pattern and task.
- Sparse speedups are not automatic; memory layout and kernel support decide the real gain.

**Full description:** Sparse attention replaces the dense allowed set with a pattern. A block-sparse mask keeps selected rectangular tiles; strided attention reads every `s`-th position; dilated attention uses gaps that grow across heads or layers; random links add long-range shortcuts. Child's Sparse Transformer used strided and fixed local patterns for images and audio, while BigBird combined local windows, random links, and global tokens with theoretical expressivity arguments. Longformer used sliding windows plus global tokens. Block patterns are attractive because they avoid wasted work on masked elements, but arbitrary unstructured sparsity often fails to speed up dense hardware. The pattern is also a prior: if the task needs an interaction it never includes, no amount of training will recover the direct path. Compare quality against dense attention on long-range tasks, and verify speed on the target accelerator.

**Use it when:** You need a controlled compute budget on long sequences and can test a pattern that fits your data.

**Avoid it when:** The task needs unpredictable arbitrary long-range links or the kernel does not actually accelerate your pattern.

**See also:** [Sliding-Window Attention](#sliding-window-attention); [Global Attention](#global-attention); [Chunked Attention](#chunked-attention)

**Sources:** Child, Gray, Radford & Sutskever, *Generating Long Sequences with Sparse Transformers* (2019); Zaheer et al., *Big Bird: Transformers for Longer Sequences* (2020); Tay et al., *Efficient Transformers: A Survey* (2022).

<a id="landmark-attention"></a>
### Landmark Attention

**Family:** Attention › Retrieval-style attention  
**Maturity:** Research  
**Covers:** landmark attention, landmark tokens, random-access attention

**What it does:** Groups context into blocks with learned landmark tokens and lets a query first attend to landmarks to locate relevant blocks, then read those blocks.

**Improves:** Offers a way to access very long contexts without computing dense attention over every token at every layer.

**Makes worse:** Two-stage lookup can select the wrong block or miss evidence that has no useful landmark. Landmark training and routing add complexity and new failure modes.

**Pros:**
- Decouples context length from full quadratic attention in principle.
- Provides an attention-level analogue of retrieval inside the model.

**Cons:**
- Block selection can lose fine-grained or cross-block evidence.
- Limited production evidence and kernel support compared with sliding-window methods.

**Full description:** Landmark attention splits long context into chunks, each summarized by a special landmark token produced by pooling or a learned encoder. At generation time, a query compares its key against all landmarks, uses the top landmarks to choose which chunks to read, and then attends within those selected chunks. This resembles a learned retrieval index inside the attention operation. The attraction is random access over very long documents without placing every token in the active cache at every layer. The difficulty is that the landmark is a lossy summary: a chunk relevant for a detail not represented in its summary may be skipped. The selection is also discrete or top-k style, which complicates gradients and can be unstable. Treat landmark attention as a research direction; if you need long-context retrieval, compare it with external retrieval or hierarchical summarization, which offer clearer inspection and fallbacks.

**Use it when:** You are exploring learned long-context access and can evaluate block-selection recall directly.

**Avoid it when:** You need predictable recall of arbitrary details or a production-proven attention kernel.

**See also:** [Chunked Attention](#chunked-attention); [Hierarchical Attention](#hierarchical-attention); [Sparse Attention](#sparse-attention)

**Sources:** Mohtashami & Jaggi, *Landmark Attention: Random-Access Infinite Context Length for Transformers* (2023); Beltagy, Peters & Cohan, *Longformer: The Long-Document Transformer* (2020).

<a id="chunked-attention"></a>
### Chunked Attention

**Family:** Attention › Computation layout  
**Maturity:** Established  
**Covers:** chunked attention, block-chunk attention, chunkwise attention

**What it does:** Splits a sequence into chunks and computes attention within chunks or between chunk summaries, often while carrying a state across chunks.

**Improves:** Bounds intermediate memory and enables streaming or long-context execution without holding one enormous score matrix.

**Makes worse:** Hard chunk boundaries can hide interactions across adjacent chunks. Chunk size becomes a quality and latency trade-off, and state carried between chunks must remain accurate.

**Pros:**
- Keeps working-set memory predictable on long inputs.
- Fits streaming inference and can be combined with local, global, or recurrent layers.

**Cons:**
- Chunk boundaries can cut through meaningful units such as sentences or code blocks.
- Multi-pass or summary-based cross-chunk mixing adds latency and complexity.

**Full description:** Chunked attention partitions positions into blocks and processes one block at a time. A simple version attends only inside each block; a more capable version lets tokens read previous blocks through a compressed summary, a recurrent state, or a small set of cache tokens. Chunkwise formulations are common in linear-attention and state-space hybrids because they turn a sequential recurrence into efficient matrix operations over chunks. They also appear in streaming vision and audio models. The main advantage is resource control: the largest intermediate tensor depends on chunk size, not total sequence length. The main risk is information loss at boundaries. Overlapping chunks or cross-chunk summary tokens can reduce that loss, at the cost of extra work. Evaluate tasks that need evidence split across a boundary, and pick chunk sizes from real latency and memory measurements rather than only from asymptotic formulas.

**Use it when:** Inputs are long or streamed and you need predictable working memory.

**Avoid it when:** Most important evidence crosses chunk boundaries and no cross-chunk mixing mechanism is in place.

**See also:** [Landmark Attention](#landmark-attention); [Sliding-Window Attention](#sliding-window-attention); [Hierarchical Attention](#hierarchical-attention)

**Sources:** Dao, Fu, Ermon, Rudra & Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022); Sun et al., *A Length-Extrapolatable Transformer* (2023); Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* (2020).

<a id="hierarchical-attention"></a>
### Hierarchical Attention

**Family:** Attention › Multi-level structure  
**Maturity:** Established  
**Covers:** hierarchical attention, multi-level attention, document-level attention

**What it does:** Attends over groups of tokens first and then over higher-level summaries, such as words inside sentences and sentences inside a document.

**Improves:** Makes long structured inputs cheaper to model and builds representations at multiple granularities, which helps classification, summarization, and long-document understanding.

**Makes worse:** Relies on a fixed grouping structure that may not match the task. Errors in lower-level summaries can propagate upward and hide the original evidence.

**Pros:**
- Reduces attention cost compared with dense attention over every token.
- Matches natural hierarchies in text, images, audio, and video.

**Cons:**
- Requires a segmentation step or learned grouping that can be wrong.
- Compression at lower levels loses detail needed for exact extraction.

**Full description:** Hierarchical attention builds a representation at more than one level. In a classic document classifier, a word-level encoder combines tokens within each sentence into a sentence vector, and a sentence-level encoder combines those vectors into a document vector. Attention can operate at both levels, so the model learns which words matter within a sentence and which sentences matter for the task. Modern long-context systems use related ideas through chunk summaries, tree-structured retrieval, and multi-scale vision features. The benefit is efficiency and useful inductive bias: the model does not need dense token-to-token links across a whole book. The cost is lossy summarization. If the task asks for an exact quote or a detail dropped at a lower level, the upper level cannot recover it. Keep links to raw chunks or combine hierarchy with direct local attention when exact evidence matters.

**Use it when:** Data has a clear structure and you need multi-granularity representations under a token budget.

**Avoid it when:** Exact retrieval of low-level details matters more than coarse summary quality.

**See also:** [Chunked Attention](#chunked-attention); [Landmark Attention](#landmark-attention); [Context Packing](#context-packing)

**Sources:** Yang et al., *Hierarchical Attention Networks for Document Classification* (2016); Sarthi et al., *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval* (2024).

<a id="axial-attention"></a>
### Axial Attention

**Family:** Attention › Tensor-factorized attention  
**Maturity:** Specialized  
**Covers:** axial attention, axial transformers, row-column attention

**What it does:** Factorizes attention over a multidimensional tensor by attending along one axis at a time instead of flattening all positions into one long sequence.

**Improves:** Reduces cost for images, video, and volumes, where attention over every pixel pair would be prohibitively expensive.

**Makes worse:** Interactions between axes must pass through separate steps, so some joint patterns are harder to learn. It also assumes the tensor layout is meaningful.

**Pros:**
- Turns a very large flattened attention problem into smaller axis-wise problems.
- Natural fit for 2D images, 3D volumes, and video tensors.

**Cons:**
- Multi-axis dependencies are only indirect.
- Performance depends on memory layout and on transposing tensors efficiently.

**Full description:** Axial attention treats an `H × W` feature map as a matrix and applies attention along rows and then columns, rather than over all `H × W` positions at once. A 3D volume extends the idea to three axes. Each axis-wise operation is cheap relative to global attention, and the composition still mixes information across the grid. This is useful in image generation, medical imaging, and video, where flattened token sequences become very long. The limitation is representational: a relation that depends jointly on row and column may need multiple layers to form. The engineering cost is also real, because axis-wise operations need efficient reshapes and memory access patterns. Compare axial attention with window attention and convolution-based downsampling; the best choice depends on resolution, task, and kernel support. Do not assume that lower asymptotic cost means lower wall-clock latency.

**Use it when:** You process dense 2D or 3D data and full flattened attention is too expensive.

**Avoid it when:** Axes are not meaningful or the task depends on immediate joint interactions across the whole grid.

**See also:** [Deformable Attention](#deformable-attention); [Shifted-Window Attention](#shifted-window-attention); [Subquadratic Attention Approximations](#subquadratic-attention-approximations)

**Sources:** Ho et al., *Axial Attention in Multidimensional Transformers* (2019); Wang et al., *Axial-DeepLab: Stand-Alone Axial-Attention for Panoptic Segmentation* (2020).

<a id="shifted-window-attention"></a>
### Shifted-Window Attention

**Family:** Attention › Locality  
**Maturity:** Established  
**Covers:** shifted-window attention, shifted window attention, SW-MSA, shifted local windows

**What it does:** Alternates attention inside fixed local windows with attention inside windows shifted by half a window, allowing neighboring windows to exchange information.

**Improves:** Keeps cost linear in image or feature-map size while recovering cross-window communication without a separate global attention step.

**Makes worse:** A shifted partition cuts across previous windows and requires careful masking or padding. It is less natural for irregular or non-grid data.

**Pros:**
- Efficient local attention with cross-window mixing in alternating layers.
- Works well for dense vision tasks at high resolution.

**Cons:**
- Window size and shift pattern add tuning decisions.
- Cross-window links remain local; distant regions still need many layers or downsampling.

**Full description:** Shifted-window attention was popularized by Swin Transformer. In one block, tokens are partitioned into non-overlapping windows and attention runs inside each window. In the next block, the partition is shifted by half a window, so a new window straddles pieces of several old windows. Masked attention prevents tokens from reading unrelated positions that happen to land in the same shifted window. Repeating this pattern grows the receptive field across layers while bounding attention cost per window. It suits images, video, and other dense grids where locality is a reasonable prior. The extra bookkeeping is the main cost: shifting and padding must be implemented efficiently, and masking must be correct. For sparse or irregular graphs, graph attention or neighborhood sampling is usually more appropriate. On vision tasks, compare with plain window attention plus downsampling and with modern CNN baselines.

**Use it when:** You need efficient dense-grid attention with better cross-window mixing than plain local windows.

**Avoid it when:** The grid structure is weak or the implementation overhead erases the efficiency gain.

**See also:** [Sliding-Window Attention](#sliding-window-attention); [Sparse Attention](#sparse-attention); [Axial Attention](#axial-attention)

**Sources:** Liu et al., *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows* (2021); Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (2021).

<a id="deformable-attention"></a>
### Deformable Attention

**Family:** Attention › Learned sparse sampling  
**Maturity:** Specialized  
**Covers:** deformable attention, deformable self-attention, deformable cross-attention

**What it does:** Learns a small set of sampling locations and attention weights for each query instead of attending to every spatial position.

**Improves:** Reduces attention cost for high-resolution images and video and lets queries focus on informative regions rather than a fixed dense grid.

**Makes worse:** Learned sampling offsets can be unstable early in training and can miss small or moving objects. The sampling scheme adds implementation complexity beyond standard dense attention.

**Pros:**
- Scales to high-resolution feature maps with much less work than dense attention.
- Content-dependent sampling can follow object shape and motion better than fixed windows.

**Cons:**
- Offset learning needs careful initialization and enough data.
- Sparse sampling may skip rare evidence that did not receive a useful offset.

**Full description:** Deformable attention gives each query a set of reference points and predicts offsets around them. It then samples features at those locations and combines them with learned attention weights. Deformable DETR used this idea to make Transformer object detection converge faster than the original DETR, which needed dense attention over image features. Because each query reads only a handful of positions, cost grows much more slowly with image resolution than global attention. The sampling offsets are trained end to end with the rest of the model. The main risks are optimization instability and missed evidence: if the predicted offsets do not cover a small object, the query cannot use it. Multi-scale features, several sampling points, and auxiliary losses help. The approach is most useful for vision and video perception; for text, sparse attention patterns or retrieval are usually simpler.

**Use it when:** Spatial attention is too expensive at high resolution and objects have variable shape or location.

**Avoid it when:** Missing small rare targets is unacceptable, or dense or windowed attention already fits the budget.

**See also:** [Axial Attention](#axial-attention); [Shifted-Window Attention](#shifted-window-attention); [Sparse Attention](#sparse-attention)

**Sources:** Zhu et al., *Deformable DETR: Deformable Transformers for End-to-End Object Detection* (2021); Dai et al., *Deformable Convolutional Networks* (2017).

<a id="subquadratic-attention-approximations"></a>
### Subquadratic Attention Approximations

**Family:** Attention › Efficient reformulation  
**Maturity:** Research  
**Covers:** linear attention (attention view), kernel attention, kernelized attention, feature-map attention, linearized softmax attention, Linformer Attention, Linformer, Nyström Attention, Nyströmformer, low-rank attention approximation

**What it does:** Rewrites or approximates softmax attention using feature maps and associative products so cost grows subquadratically, often linearly, with sequence length.

**Improves:** Makes very long sequences cheaper in compute and memory, especially when a recurrent or chunkwise form can reuse a compact state.

**Makes worse:** Approximation and limited state can lose precise recall, especially exact copying or sharp lookup over distant tokens. Some forms reduce the expressivity of softmax attention.

**Pros:**
- Linear or near-linear scaling opens long-context workloads.
- Many variants support recurrent decoding with constant-size state per layer.

**Cons:**
- Quality can trail full attention on tasks that need precise long-range retrieval.
- Efficient implementations are sensitive to feature-map choice and kernel support.

**Full description:** Softmax attention forms a dense `n × n` matrix. Linear and kernel attention replace the exponential similarity with a feature map `φ(q)ᵀφ(k)` and use associativity to compute `φ(Q)(φ(K)ᵀV)` without building the matrix. This is the attention view of linear attention; the main dictionary entry for that model family is in another file. Related methods include Performer's positive random features, linear transformers, and kernelized softmax approximations. Low-rank variants approach the same cost problem differently: Linformer projects key and value sequence axes to a smaller fixed length, while Nyström attention uses selected or learned landmark positions to sketch the attention matrix. With causal masking, the product can be carried as a running state, which makes decoding cheap. The catch is that a fixed-size state cannot store every detail of a long context with the precision of full attention. Experiments often show a gap on exact copying, associative recall, or needle-in-a-haystack tasks. Use these methods when long-context throughput is the main constraint and you can validate recall on your own data.

**Use it when:** Contexts are very long, throughput dominates, and approximate recall is acceptable.

**Avoid it when:** You need exact long-range lookup or the task is sensitive to attention sharpness.

**See also:** [Performer FAVOR+](#performer-favor); [Sparse Attention](#sparse-attention); [Cross-Attention](#cross-attention)

**Sources:** Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* (2020); Choromanski et al., *Rethinking Attention with Performers* (2021); Tsai et al., *Transformer Dissection: A Unified Understanding of Transformer's Attention via the Lens of Kernel* (2019).

<a id="performer-favor"></a>
### Performer FAVOR+

**Family:** Attention › Kernel approximation  
**Maturity:** Research  
**Covers:** Performer FAVOR+, Performer, FAVOR+, positive random features

**What it does:** Approximates softmax attention with positive random feature maps so the attention product can be computed in linear time and memory.

**Improves:** Makes long-sequence attention cheaper while providing an unbiased estimator of the softmax kernel under the method's assumptions.

**Makes worse:** Introduces approximation noise, especially for sharp or heavily concentrated attention distributions. Kernel quality and numerical stability vary with feature count and scale.

**Pros:**
- Linear scaling enables much longer sequences than dense attention.
- Provides a principled feature-map approximation with strong theoretical motivation.

**Cons:**
- Approximation error can hurt exact recall and peaked attention.
- Custom feature maps and kernels are harder to maintain than standard attention.

**Full description:** Performer replaces the softmax kernel `exp(qᵀk)` with an inner product of positive random features `φ(q)ᵀφ(k)`. This lets the model compute `φ(Q)(φ(K)ᵀV)` by associativity and avoid materializing the `n × n` attention matrix. FAVOR+ is the family of feature maps and estimation tricks that make this approximation unbiased and numerically stable. It belongs to the broader group of kernel and linear attention methods, but it keeps a softmax-like interpretation. The key limitation is approximation quality: when attention is diffuse, a moderate number of features can work well; when a query must pick one exact token out of many, noise can dominate. Some implementations also use orthogonal random features to reduce variance. Use Performer as a research or specialized long-context option, and compare it with full or sparse attention on retrieval-heavy tests.

**Use it when:** You need linear-time softmax-style attention and can tolerate approximation error.

**Avoid it when:** Tasks require precise copying or sharp long-range lookup, or optimized standard-attention kernels already fit your context.

**See also:** [Subquadratic Attention Approximations](#subquadratic-attention-approximations); [Chunked Attention](#chunked-attention); [Scaled Dot-Product Attention](#scaled-dot-product-attention)

**Sources:** Choromanski et al., *Rethinking Attention with Performers* (2021); Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* (2020).

<a id="flashattention"></a>
### FlashAttention

**Family:** Attention › IO-aware kernel  
**Maturity:** Hardware-dependent  
**Covers:** FlashAttention, FlashAttention-2, FlashAttention-3, FlashAttention-4, tiled exact attention, IO-aware attention

**What it does:** Computes exact attention with tiled blocks held in fast on-chip memory, reducing reads and writes to slower GPU memory.

**Improves:** Cuts attention memory traffic and peak intermediate memory, often giving large speedups and enabling longer contexts without changing the mathematical result.

**Makes worse:** Implementation depends on GPU generation, data type, and shape. Small or awkward sequences may see little gain, and backward-pass recomputation adds compute.

**Pros:**
- Produces exact attention, not an approximation of softmax.
- Avoids storing the full `n × n` attention matrix in high-bandwidth memory.

**Cons:**
- Hardware-specific kernels need matching GPUs, compilers, and dtypes.
- Limited head-dimension and masking support in some versions or backends.

**Full description:** FlashAttention is an exact, IO-aware attention algorithm. It divides queries, keys, and values into tiles, loads tiles into shared memory or registers, and uses online softmax to accumulate the correct result without writing the full attention matrix to high-bandwidth memory. The first version targeted this memory-traffic bottleneck; FlashAttention-2 improved work partitioning and parallelism across threads and sequence blocks; FlashAttention-3 exploited newer GPU features such as asynchronous execution and lower-precision matrix units; later generations continue the pattern for newer hardware. Because the output is mathematically equivalent to standard attention, it changes speed and memory use rather than model quality. That makes it a strong default for Transformer training and inference when supported. Still verify throughput on your actual GPU, sequence length, head dimension, and dtype, because kernels have shape constraints and fallback paths can be slower than expected.

**Use it when:** You train or serve Transformer attention on supported hardware and want exact attention with lower memory traffic.

**Avoid it when:** Your accelerator, head dimension, mask, or dtype is unsupported and the fallback path is slower.

**See also:** [Scaled Dot-Product Attention](#scaled-dot-product-attention); [Chunked Attention](#chunked-attention); [Flash-Decoding](#flash-decoding)

**Sources:** Dao, Fu, Ermon, Rudra & Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022); Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* (2023); Shah et al., *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision* (2024).

<a id="flash-decoding"></a>
### Flash-Decoding

**Family:** Attention › Decode kernel  
**Maturity:** Hardware-dependent  
**Covers:** Flash-Decoding, split-KV decoding, parallel long-context decoding

**What it does:** Splits the key–value cache across parallel workers during single-token decoding, computes partial attention, and combines the results.

**Improves:** Speeds up long-context decoding when a single query has to read a very long KV history and normal FlashAttention leaves too little parallel work.

**Makes worse:** Adds a reduction step and more kernel launches. For short contexts or large batches, the extra parallelism may not help and can add overhead.

**Pros:**
- Uses more of the GPU during the memory-bound decode step.
- Keeps exact attention semantics while changing the parallel schedule.

**Cons:**
- Requires a compatible kernel and tuning of split sizes.
- Gains depend strongly on batch size, context length, and GPU occupancy.

**Full description:** During autoregressive decoding, only one new query is processed per sequence, so ordinary tiled attention has very little parallel work even though it must read the entire KV cache. Flash-Decoding splits the KV sequence into chunks and assigns chunks to different thread blocks or GPU multiprocessors. Each chunk computes a partial attention result and softmax statistics; a final reduction combines them with numerically stable rescaling. This turns a long, low-parallelism read into many parallel reads, which matters when latency is dominated by a long context. The method is exact and fits any attention layout that exposes a KV cache. It is less useful when the batch is already large enough to saturate the GPU. Measure time-to-first-token separately from inter-token latency, because prefill and decode bottleneck on different resources. Also check whether your serving engine already uses split-KV decoding for long contexts.

**Use it when:** Single-request or small-batch long-context decoding is slow because the GPU is underused.

**Avoid it when:** Batches are large or contexts are short, so added split and reduction overhead outweighs parallelism.

**See also:** [FlashAttention](#flashattention); [KV Cache](#kv-cache); [Attention Sink](#attention-sink)

**Sources:** Dao, Haziza, Massa & Sizov, *Flash-Decoding for Long-Context Inference* (2023); Dao et al., *FlashAttention* (2022).

<a id="attention-sink"></a>
### Attention Sink

**Family:** Attention › Streaming stability  
**Maturity:** Established  
**Covers:** attention sink, attention sinks, streaming attention sink, sink tokens

**What it does:** Keeps a small set of early or special tokens in the attention cache so that attention weights can settle on a stable anchor during streaming generation.

**Improves:** Stabilizes attention when old tokens are evicted, enabling sliding-window streaming with a small permanent cache.

**Makes worse:** Permanently reserves cache slots and can bias outputs toward the retained anchor tokens. Evicted content is still lost if the task later needs it.

**Pros:**
- Makes streaming generation work with a bounded KV cache.
- Simple to deploy with sliding-window eviction policies.

**Cons:**
- Retained tokens can dominate attention even when they are not semantically relevant.
- Does not solve true long-range recall; it only stabilizes the softmax behavior.

**Full description:** Many causal Transformers learn to place a large share of attention on the first token or a few early tokens, even when those tokens carry little task information. Researchers call this the attention-sink phenomenon. If those tokens are removed, softmax attention can behave poorly because scores have no background place to go. StreamingLLM-style methods keep a few initial sink tokens plus a rolling window of recent tokens, evicting the middle of the sequence. This bounds cache size and makes long streaming generation practical. The benefit is stability, not full memory: evicted tokens cannot be recovered by attention. Some models also learn special sink tokens. Keep the sink mechanism in mind when you design eviction policies, and test tasks that need facts from the middle of a long stream. If exact recall matters, combine streaming attention with retrieval or external memory.

**Use it when:** You need bounded-cache streaming generation and accept that older context will be evicted.

**Avoid it when:** The application must answer questions about arbitrarily old content without external retrieval.

**See also:** [Sliding-Window Attention](#sliding-window-attention); [Global Attention](#global-attention); [KV Cache Offloading and Eviction](#kv-cache-offloading-and-eviction)

**Sources:** Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (2023); Beltagy, Peters & Cohan, *Longformer: The Long-Document Transformer* (2020).

<a id="attention-logit-scaling"></a>
### Attention Logit Scaling

**Family:** Attention › Score control  
**Maturity:** Established  
**Covers:** attention temperature, attention logit soft-capping, logit capping, attention score scaling

**What it does:** Multiplies attention scores by a temperature or passes them through a bounded function before softmax to control how sharp or extreme the attention distribution becomes.

**Improves:** Prevents very large logits from saturating softmax, improves numerical stability, and lets temperature tune how focused or diffuse attention is.

**Makes worse:** Too much capping or too high a temperature flattens useful distinctions; too low a temperature makes attention brittle. The right setting depends on the layer and data.

**Pros:**
- Cheap and compatible with most attention kernels.
- Soft-capping reduces outlier logits in low-precision training and inference.

**Cons:**
- Adds hyperparameters that need validation and may differ by layer.
- A global scale cannot fix every head that needs a different sharpness.

**Full description:** The standard `1 / sqrt(d_k)` factor keeps dot-product scores at a usable scale. Attention temperature generalizes this by dividing logits by a learned or fixed `τ`: a small `τ` sharpens attention toward a few tokens, while a large `τ` makes it more uniform. Logit soft-capping instead applies a smooth bounded function, such as a scaled `tanh`, to each score. Gemma 2 uses this kind of soft-capping to limit extreme attention logits and improve training stability with mixed precision. Both methods target the same problem: softmax is sensitive to large scores, and outliers in one head can dominate gradients or produce overflow in low-precision formats. The trade-off is control versus flexibility. A cap can hide a scaling bug rather than fix it, and a temperature that helps one head may blur another. Log the score distribution and test long-context tasks, where sharp lookup behavior often matters most.

**Use it when:** Attention logits are unstable, outliers hurt low-precision training, or you need a tunable sharpness knob.

**Avoid it when:** Scores are already well behaved and adding another hyperparameter would complicate model tuning without evidence.

**See also:** [Scaled Dot-Product Attention](#scaled-dot-product-attention); [Self-Attention](#self-attention); [Head Pruning](#head-pruning)

**Sources:** Vaswani et al., *Attention Is All You Need* (2017); Gemma Team, *Gemma 2: Improving Open Language Models at a Practical Size* (2024); Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network* (2015).

<a id="head-pruning"></a>
### Head Pruning

**Family:** Attention › Compression  
**Maturity:** Specialized  
**Covers:** head pruning, attention head pruning, head ablation

**What it does:** Removes attention heads that contribute little on a target task and checks whether the model still performs well after removal.

**Improves:** Reduces attention compute, parameter count, and KV-cache size, often without large quality loss when many heads are redundant.

**Makes worse:** Measured head importance can change by input, layer, and task. Pruning can remove rare but important abilities and may require re-tuning or recovery training.

**Pros:**
- Directly shrinks the model and can improve inference throughput.
- Simple to test with ablation before committing to architectural changes.

**Cons:**
- Importance estimates from one dataset may not transfer to other tasks.
- Naively removing heads can interact badly with residual paths and later layers.

**Full description:** Attention heads are not equally useful. Some specialize in local syntax, some copy tokens, and others appear redundant. Head pruning scores heads by magnitude, gradient-based importance, or the effect of masking them, then removes low-scoring heads. Michel et al. showed that many heads can be removed at inference with little degradation on some tasks, but also that different examples rely on different heads, so a head that looks unimportant on average may matter for a minority of inputs. Voita et al. found specialized roles such as positional and rare-token heads in machine translation. Pruning changes the KV-cache width if whole heads are removed, which can improve serving efficiency. Use per-task validation and include edge cases. More robust methods use differentiable masks or distilled recovery training rather than one-shot magnitude pruning.

**Use it when:** You can validate on representative tasks and want a direct reduction in attention cost.

**Avoid it when:** The model serves diverse tasks or rare inputs and you cannot retrain or thoroughly re-evaluate after pruning.

**See also:** [Multi-Head Attention](#multi-head-attention); [Grouped-Query Attention](#grouped-query-attention); [Attention Logit Scaling](#attention-logit-scaling)

**Sources:** Michel, Levy & Neubig, *Are Sixteen Heads Really Better than One?* (2019); Voita et al., *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned* (2019).

<a id="recurrent-state"></a>
### Recurrent State

**Family:** Memory › Internal state  
**Maturity:** Established  
**Covers:** hidden state, cell state, recurrent state, RNN hidden state, LSTM cell state

**What it does:** Carries a fixed-size summary of past inputs from one sequence step to the next inside a recurrent network.

**Improves:** Keeps memory and per-step compute constant, which is useful for streaming inputs and compact models.

**Makes worse:** The fixed state must compress all history, so distant detail can fade or interfere. Sequential updates limit parallel training and make long-range credit assignment harder.

**Pros:**
- Constant state size regardless of sequence length.
- Natural fit for online and streaming sequence processing.

**Cons:**
- Information from many steps ago is easily overwritten.
- Vanishing or exploding gradients make long sequences hard to train.

**Full description:** A recurrent network updates a hidden vector `h_t = f(h_{t-1}, x_t)` as each input arrives. The hidden state is the network's entire memory of the past. LSTM networks add a cell state `c_t`, updated through input, forget, and output gates, so information can be kept or erased more deliberately. GRUs use a simpler gated state. Compared with attention, a recurrent state is cheap and bounded, but it is lossy: the same vector must represent everything the model may need later. That is acceptable for short or smoothly changing inputs, but exact recall suffers. Modern state-space models keep a larger structured recurrent state and add a parallel scan for efficient training. In inference systems, the state between chunks or tokens is cached just like a KV cache; see the serving notes on recurrent state caching. Always test recall over long gaps, not only next-step accuracy.

**Use it when:** You need bounded memory, streaming updates, or a compact recurrent baseline.

**Avoid it when:** The task needs exact access to many distant facts or highly parallel training on very long sequences.

**See also:** [Working Memory](#working-memory); [Long-Term Memory](#long-term-memory); [Recurrent State Cache](#recurrent-state-cache)

**Sources:** Elman, *Finding Structure in Time* (1990); Hochreiter & Schmidhuber, *Long Short-Term Memory* (1997); Cho et al., *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation* (2014).

<a id="working-memory"></a>
### Working Memory

**Family:** Memory › Active context  
**Maturity:** Established  
**Covers:** working memory, short-term memory, active context, immediate context

**What it does:** Holds the small amount of information a model or agent can actively use during the current task, conversation, or reasoning step.

**Improves:** Keeps task-relevant facts, instructions, and intermediate results easy to access without searching a long-term store.

**Makes worse:** Capacity is limited and easily exhausted by long histories or verbose tool output. Contents compete for attention and can push out earlier relevant details.

**Pros:**
- Fast, directly readable, and often the most reliable memory tier.
- Simple to implement through a bounded context window.

**Cons:**
- Limited capacity; longer context does not equal better use of it.
- Can be polluted or hijacked by untrusted content in the active prompt.

**Full description:** Working memory is the active workspace of a system. For a neural model, it includes the current input, the KV cache, and activations that hold intermediate information. For an LLM agent, it usually means the system prompt, recent messages, tool results, and scratchpad that fit in the active context window. Short-term memory is the subset that holds recent information for immediate use. The field borrows the term from cognitive psychology, where working memory is a limited-capacity store manipulated during a task. In AI systems, the practical challenge is allocation: what to keep, what to summarize, and what to evict. Models often use information in the middle of a long context less reliably than information at the beginning or end. Good engineering keeps working memory focused, stores raw details externally, and loads only what the current step needs. Do not confuse capacity with quality.

**Use it when:** A task needs fast access to a compact set of current facts and instructions.

**Avoid it when:** You try to keep an entire long history active instead of summarizing or retrieving from external memory.

**See also:** [Long-Term Memory](#long-term-memory); [Context Packing](#context-packing); [Recurrent State](#recurrent-state)

**Sources:** Baddeley & Hitch, *Working Memory* (1974); Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023); Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (2023).

<a id="long-term-memory"></a>
### Long-Term Memory

**Family:** Memory › Persistence  
**Maturity:** Established  
**Covers:** long-term memory, persistent memory, durable memory

**What it does:** Retains information beyond the current context window or session so it can be recalled later, often through an external store rather than the model's transient state.

**Improves:** Lets a system keep user preferences, domain facts, and past decisions across tasks without retraining model weights.

**Makes worse:** Introduces storage, retrieval, privacy, and consistency problems. Stale or wrong entries can persist indefinitely and keep influencing future behavior.

**Pros:**
- Persists knowledge across sessions and context resets.
- Can be inspected, edited, versioned, and deleted more easily than facts baked into weights.

**Cons:**
- Needs write policies and access controls to prevent poisoning or leakage.
- Retrieval can bring back outdated or conflicting information.

**Full description:** Long-term memory is any storage that outlives the active context. In a biological analogy, it is knowledge kept for later use; in an AI system, it is usually an external database, file store, knowledge graph, or learned memory module. Storing a raw record and retrieving it later is more controllable than fine-tuning a model on every new fact, because the record can be updated or removed. The hard part is governance. A write policy must decide what is worth remembering and who can write it. Retrieval must return current, relevant entries and handle contradictions. Sensitive data needs access control, encryption, and retention limits. In agents, memory poisoning is a serious risk when untrusted web or tool content can be saved as a “fact.” Keep provenance for each entry and prefer scoped, expiring memories over one undifferentiated store.

**Use it when:** Information must survive context resets and you need controllable recall across sessions.

**Avoid it when:** A local document or a single-session context is enough, adding a memory store only expands attack surface and maintenance cost.

**See also:** [Episodic Memory](#episodic-memory); [Semantic Memory](#semantic-memory); [External Memory](#external-memory)

**Sources:** Squire, *Memory Systems of the Brain: A Brief History and Current Perspective* (2004); Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020); Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023).

<a id="episodic-memory"></a>
### Episodic Memory

**Family:** Memory › Event records  
**Maturity:** Specialized  
**Covers:** episodic memory, event memory, interaction memory

**What it does:** Stores records of specific events or interactions together with time, participants, and context, so the system can recall what happened in a particular episode.

**Improves:** Supports personalization, continuity, and debugging by preserving who did what, when, and why.

**Makes worse:** Event logs grow quickly and contain private or noisy details. Retrieval may surface a single vivid episode as if it were a general rule.

**Pros:**
- Preserves concrete context that summaries tend to erase.
- Useful for agent traces, audit logs, and conversations across sessions.

**Cons:**
- Needs retention limits, redaction, and relevance filtering.
- Individual episodes can mislead generalization and amplify stale preferences.

**Full description:** Episodic memory records an experience: a conversation turn, a tool call, a decision, or an observation with metadata such as timestamp, source, and participants. Generative Agents used a memory stream of observations and retrieved recent, important, and relevant entries to plan behavior. In a production assistant, episodic memory might store summaries of past sessions plus links to raw transcripts. The key distinction from semantic memory is that an episode keeps its context; the same fact learned in two different situations can produce two episodes with different reliability. That richness is valuable but expensive. A good design writes compact event records, tracks provenance, expires low-value entries, and separates “what happened” from “what is generally true.” Never let an unverified episode become a trusted rule without an explicit consolidation step.

**Use it when:** Continuity depends on recalling specific past interactions or decisions with context.

**Avoid it when:** You only need stable domain facts or the privacy cost of logging events is too high.

**See also:** [Semantic Memory](#semantic-memory); [Long-Term Memory](#long-term-memory); [Memory Retrieval](#memory-retrieval)

**Sources:** Tulving, *Episodic and Semantic Memory* (1972); Park et al., *Generative Agents: Interactive Simulacra of Human Behavior* (2023); Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023).

<a id="semantic-memory"></a>
### Semantic Memory

**Family:** Memory › Factual knowledge  
**Maturity:** Established  
**Covers:** semantic memory, factual memory, entity memory, knowledge memory

**What it does:** Stores general facts, concepts, entities, and relationships without tying each one to the episode in which it was learned.

**Improves:** Gives an agent or model reusable knowledge that can be queried across tasks and sessions.

**Makes worse:** Facts change, conflict, and carry provenance requirements. A flattened semantic store can lose the context that determines when a fact applies.

**Pros:**
- Compact and reusable across many interactions.
- Maps naturally to graphs, tables, and curated documents.

**Cons:**
- Needs update and conflict-resolution rules.
- Wrong facts can spread widely because they are detached from their original context.

**Full description:** Semantic memory holds decontextualized knowledge: “this customer's timezone is UTC+2,” “this API requires a tenant header,” or “this drug interacts with that one.” In cognitive science the term comes from Tulving's distinction between memory for facts and memory for events. In AI systems, semantic memory can live in a knowledge graph, a relational table, a curated vector index, or a document store. It is often built by consolidating episodic records into stable statements. That consolidation step is where quality is won or lost: it must deduplicate, check sources, record confidence, and resolve contradictions. Unlike model parameters, semantic memory can be edited or deleted, which helps with freshness and compliance. It can also be poisoned more directly if untrusted input is allowed to write facts. Keep provenance, validate writes, and prefer typed records for high-stakes knowledge.

**Use it when:** You need reusable facts and relationships that should persist and be editable.

**Avoid it when:** The information is transient or highly contextual and would be distorted by removing its episode.

**See also:** [Episodic Memory](#episodic-memory); [Long-Term Memory](#long-term-memory); [Knowledge Graph](#knowledge-graph)

**Sources:** Tulving, *Episodic and Semantic Memory* (1972); Ji et al., *A Survey on Knowledge Graphs: Representation, Acquisition, and Applications* (2021); Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024).

<a id="procedural-memory"></a>
### Procedural Memory

**Family:** Memory › Skills and intentions  
**Maturity:** Specialized  
**Covers:** procedural memory, skill memory, routine memory, prospective memory, future intentions

**What it does:** Stores how to perform routines or skills, and in agent systems also stores future intentions or pending actions that should trigger later.

**Improves:** Lets a system reuse verified workflows, tool sequences, and action plans instead of rediscovering them each time. Prospective entries support reminders and deferred tasks.

**Makes worse:** Procedures can become stale when tools or policies change. Over-rigid routines can be applied to situations they no longer fit, and pending intentions can fire at the wrong time.

**Pros:**
- Saves planning effort and reduces variance on repeatable tasks.
- Makes agent behavior more auditable because the stored routine is explicit.

**Cons:**
- Requires versioning and re-validation as environments change.
- Prospective triggers need reliable clocks and permissions to avoid harmful delayed actions.

**Full description:** Procedural memory is memory for skills and routines: how to format a report, run a deployment check, or resolve a support ticket. In cognitive science it is often distinguished from declarative memory for facts and events. In AI agents, procedural memory typically takes the form of reusable prompts, scripts, tool workflows, or generated code that has been tested and saved. Prospective memory is the related capacity to remember a future intention, such as “check this again tomorrow” or “ask for approval before sending.” Agent frameworks implement it with scheduled tasks, reminders, or state flags. Both types need a lifecycle: version the routine, record which environment it was validated in, re-test after tool changes, and require approval for consequential actions. Do not let a successful one-off trace become a permanent procedure without review.

**Use it when:** A workflow recurs with stable tools and you want repeatable, auditable execution.

**Avoid it when:** The environment changes often or the stored routine would bypass fresh planning and safety checks.

**See also:** [Episodic Memory](#episodic-memory); [Working Memory](#working-memory); [Memory Write Policy](#memory-write-policy)

**Sources:** Squire, *Memory Systems of the Brain: A Brief History and Current Perspective* (2004); Cohen & Squire, *Preserved Learning and Retention of Pattern-Analyzing Skill in Amnesia* (1980); Einstein & McDaniel, *Normal Aging and Prospective Memory* (1990).

<a id="external-memory"></a>
### External Memory

**Family:** Memory › Outside the model  
**Maturity:** Established  
**Covers:** external memory, retrievable memory, memory store, document memory

**What it does:** Keeps information in a store outside the model's parameters and active context, and loads selected pieces when a task needs them.

**Improves:** Scales memory far beyond a context window, keeps knowledge editable, and avoids retraining for every new fact.

**Makes worse:** Adds retrieval latency and a dependency on search quality. The model only sees what the retriever returns, so missing or badly ranked content becomes invisible.

**Pros:**
- Can hold millions of records with access control, versioning, and deletion.
- Decouples knowledge updates from model releases.

**Cons:**
- Requires a pipeline for ingestion, indexing, retrieval, and freshness.
- More components mean more failure points and privacy boundaries to secure.

**Full description:** External memory is any storage outside the model itself: a vector index, search engine, database, file store, or graph. Retrieval-augmented generation is the common pattern: a query is embedded or expanded, relevant passages are fetched, and the top passages are inserted into the prompt. This makes the knowledge base inspectable and updateable, unlike facts stored in weights. The limitation is that the model's answer is bounded by retrieval quality and context budget. If the retriever misses a document or ranks an old one above a new one, generation may sound confident while being wrong. External memory also creates new security boundaries: untrusted documents can carry prompt injection, and memory writes can persist poisoned content. Track provenance, re-rank results, filter by permission and date, and log which records were shown for each answer.

**Use it when:** Knowledge is large, changes often, or must be access-controlled and deletable.

**Avoid it when:** The needed knowledge is small and stable enough to live in the prompt or model weights.

**See also:** [Long-Term Memory](#long-term-memory); [Differentiable Memory](#differentiable-memory); [Vector Database](#vector-database)

**Sources:** Graves et al., *Hybrid Computing Using a Neural Network with Dynamic External Memory* (2016); Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020); Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020).

<a id="differentiable-memory"></a>
### Differentiable Memory

**Family:** Memory › Learned read/write  
**Maturity:** Research  
**Covers:** differentiable memory, Neural Turing Machine (NTM), Differentiable Neural Computer (DNC), Memory Network, End-to-End Memory Network

**What it does:** Lets a neural controller read from and write to an explicit memory matrix through differentiable operations that can be trained end to end.

**Improves:** Provides addressable storage that gradients can shape, so a network can learn to copy, retrieve, and update facts rather than only compress them into hidden states.

**Makes worse:** Memory addressing is hard to train and often unstable at scale. Sequential read/write steps are slower than attention and can become a bottleneck.

**Pros:**
- Explicit memory is inspectable and can hold more facts than a fixed hidden state.
- Supports algorithmic tasks such as copying, sorting, and associative recall in controlled settings.

**Cons:**
- Training stability and credit assignment through addresses remain difficult.
- Modern Transformers and retrieval systems often solve these tasks more simply.

**Full description:** A Neural Turing Machine pairs a recurrent controller with an addressable memory matrix. Content-based and location-based addressing decide where to read and write, and the whole operation is differentiable so gradients flow back to the controller. The Differentiable Neural Computer added allocation and temporal links to manage memory better. Memory Networks take a simpler route: a query reads a set of memory slots with attention, and an End-to-End Memory Network trains that read to answer questions. These models are important precursors of modern attention and tool-augmented memory. In practice, they are hard to optimize, especially over long sequences, and their addressing often does not scale as reliably as Transformer attention or external retrieval. They remain useful for understanding differentiable storage and for narrow algorithmic tasks where a learned controller is valuable.

**Use it when:** You are researching learned read/write storage or a small algorithmic task with clear memory operations.

**Avoid it when:** Standard attention, external retrieval, or explicit code handles the memory task more reliably.

**See also:** [External Memory](#external-memory); [Product-Key Memory](#product-key-memory); [Associative Memory](#associative-memory)

**Sources:** Graves, Wayne & Danihelka, *Neural Turing Machines* (2014); Graves et al., *Hybrid Computing Using a Neural Network with Dynamic External Memory* (2016); Sukhbaatar et al., *End-To-End Memory Networks* (2015).

<a id="product-key-memory"></a>
### Product-Key Memory

**Family:** Memory › Large addressable table  
**Maturity:** Research  
**Covers:** Product-Key Memory, PKM, product keys, large memory layers

**What it does:** Addresses a very large table of memory vectors with factorized keys, so only a small subset of slots is scored and read.

**Improves:** Adds large parameter capacity without running every memory slot for every token, which can improve facts and language modeling at modest compute.

**Makes worse:** Introduces a sparse lookup and routing step that can be hard to train and balance. Memory utilization, communication, and implementation complexity all rise.

**Pros:**
- Scales memory capacity far beyond dense feed-forward layers.
- Sparse reads keep per-token compute smaller than the total table size.

**Cons:**
- Routed slots can become unevenly used, wasting capacity.
- Custom kernels and distributed placement are needed for efficient serving.

**Full description:** A product-key memory stores many value vectors in a table addressed by two or more sub-key sets. The product of the sub-key scores defines a large set of candidate addresses while the number of key vectors stays smaller. For each query, the model selects the highest-scoring addresses, reads their values, and combines them with gate weights. Lample et al. used product keys to add very large memory layers to language models. The idea resembles a sparse mixture of experts, except that the stored items are memory values rather than full expert networks. Product-key memories can increase capacity and factual recall, but they add routing instability, load-balancing concerns, and serving complexity. They also complicate interpretability: a stored vector does not come with a human-readable source. Evaluate whether a different approach, such as external retrieval or a larger dense model, gives a better quality-to-cost ratio for your application.

**Use it when:** You are exploring very large addressable model memory under a fixed per-token compute budget.

**Avoid it when:** A simpler dense layer or editable external store meets the need and you cannot support custom sparse kernels.

**See also:** [Differentiable Memory](#differentiable-memory); [Associative Memory](#associative-memory); [Fast-Weight Memory](#fast-weight-memory)

**Sources:** Lample et al., *Large Memory Layers with Product Keys* (2019); Vaswani et al., *Attention Is All You Need* (2017).

<a id="knn-language-model"></a>
### kNN Language Model

**Family:** Memory › Retrieval-augmented prediction  
**Maturity:** Specialized  
**Covers:** kNN Language Model, kNN-LM, nearest-neighbor language model, datastore-backed language model

**What it does:** Interpolates a language model's next-token distribution with a distribution formed by retrieving nearest neighbors from a datastore of past context-to-next-token examples.

**Improves:** Adds factual and domain-specific recall without changing model weights, and can adapt to new data by rebuilding the datastore.

**Makes worse:** Needs a large datastore and a fast similarity search at every token. Retrieval latency and noisy neighbors can hurt fluency, and the datastore can leak training data.

**Pros:**
- Non-parametric adaptation: new examples can be added without gradient updates.
- Often improves perplexity on domain text when the datastore is relevant.

**Cons:**
- Per-token retrieval is expensive at serving time.
- Neighbor quality depends on the representation model and datastore curation.

**Full description:** A kNN language model stores pairs of a hidden context representation and the token that followed it. At inference, it embeds the current context, finds the `k` nearest stored contexts, and converts their next-token labels into a probability distribution. That distribution is mixed with the base model's softmax, usually with a tuned interpolation weight. Khandelwal et al. showed that this simple non-parametric memory improves perplexity and can adapt to a new domain without fine-tuning. The method exposes a useful trade-off: knowledge becomes editable and inspectable, but every token now depends on an external index. Datastore size, retrieval speed, and neighbor quality dominate. Privacy and memorization are serious concerns because retrieved entries can include verbatim training data. The same idea appears in retrieval-augmented generation, but at the token-distribution level rather than the passage level.

**Use it when:** You want non-parametric domain adaptation and can afford fast nearest-neighbor lookup during inference.

**Avoid it when:** Low latency, small memory footprint, or strict training-data privacy makes a large datastore impractical.

**See also:** [External Memory](#external-memory); [Semantic Cache](#semantic-cache); [Vector Database](#vector-database)

**Sources:** Khandelwal et al., *Generalization through Memorization: Nearest Neighbor Language Models* (2020); Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020).

<a id="fast-weight-memory"></a>
### Fast-Weight Memory

**Family:** Memory › Rapid parameter updates  
**Maturity:** Research  
**Covers:** fast-weight memory, fast weights, fast-weight programmer, linear fast-weight memory

**What it does:** Uses rapidly changing weights or matrices as short-term memory, updated by the current input while slower weights control how those updates happen.

**Improves:** Stores recent context in a compact state that can be updated online and, in some designs, parallelized during training.

**Makes worse:** The fast state is small and can overwrite earlier information. Training dynamics are harder to control, and a matrix state can be costly to update for very long contexts.

**Pros:**
- Constant-size memory with online writes, suited to streaming.
- Bridges recurrent memory and attention-like associative retrieval.

**Cons:**
- Limited capacity causes interference between stored associations.
- Less mature tooling and fewer production deployments than standard attention or KV caching.

**Full description:** Fast weights are parameters that change quickly in response to input, as opposed to slow weights learned over many training steps. Schmidhuber proposed using a fast-weight matrix as a temporary memory that a slower network learns to write. Modern linear Transformers and linear-attention variants can be viewed as fast-weight programmers: the outer product of keys and values writes an association into a matrix state, and a query reads it back. This gives a recurrent-style constant-size memory while preserving a training-friendly formulation. The limitation is capacity: a fixed matrix cannot store unlimited associations without interference, and old writes may be overwritten unless a decay or gating mechanism protects them. Recent linear-attention and state-space models refine these update rules. Use fast-weight memory when bounded streaming state is valuable; compare recall and interference against attention or retrieval on tasks requiring exact recall.

**Use it when:** You need an online, constant-size memory that can be trained like a sequence layer.

**Avoid it when:** The task demands exact recall across many associations or the update rule is too difficult to stabilize.

**See also:** [Recurrent State](#recurrent-state); [Associative Memory](#associative-memory); [Product-Key Memory](#product-key-memory)

**Sources:** Schmidhuber, *Learning to Control Fast-Weight Memories: An Alternative to Dynamic Recurrent Networks* (1992); Schlag, Irie & Schmidhuber, *Linear Transformers Are Secretly Fast Weight Programmers* (2021).

<a id="associative-memory"></a>
### Associative Memory

**Family:** Memory › Pattern retrieval  
**Maturity:** Research  
**Covers:** associative memory, associative memory network, Hopfield retrieval, Hopfield Network, Modern Hopfield Layer

**What it does:** Stores patterns so that a partial, noisy, or related cue can retrieve a stored pattern through similarity-based dynamics.

**Improves:** Gives a principled way to retrieve whole memories from incomplete cues and connects energy-based recall to attention.

**Makes worse:** Capacity is limited and can collapse when patterns are correlated. Attractor dynamics can settle on spurious or mixed patterns instead of the intended memory.

**Pros:**
- Robust retrieval from noisy or partial cues.
- Modern continuous Hopfield layers have a clean mathematical link to attention.

**Cons:**
- Classical capacity is small relative to modern external stores.
- Correlated memories interfere, and retrieval can be hard to audit.

**Full description:** A Hopfield network stores patterns as local minima of an energy function. Given a partial cue, repeated updates move the state downhill until it settles on a stored attractor. The classical network has limited capacity and can retrieve spurious mixtures when patterns overlap. Modern Hopfield networks use continuous states and stronger update rules; Ramsauer et al. showed that a particular modern Hopfield update is equivalent to Transformer attention, connecting associative memory to key–value retrieval. This is useful conceptually: attention can be read as a soft dictionary lookup, and Hopfield energy provides a language for capacity and stability. In engineering, however, an external vector store or attention layer is usually more flexible than a classical Hopfield net. Use associative memory as an analysis tool and for small robust pattern-recall tasks, not as a replacement for a database.

**Use it when:** You need content-addressable recall from partial cues or are studying attention through an energy-based lens.

**Avoid it when:** You must store large numbers of correlated facts with precise, editable retrieval.

**See also:** [Differentiable Memory](#differentiable-memory); [Fast-Weight Memory](#fast-weight-memory); [Product-Key Memory](#product-key-memory)

**Sources:** Hopfield, *Neural Networks and Physical Systems with Emergent Collective Computational Abilities* (1982); Ramsauer et al., *Hopfield Networks Is All You Need* (2021); Krotov & Hopfield, *Dense Associative Memory for Pattern Recognition* (2016).

<a id="titans-memory"></a>
### Titans Memory

**Family:** Memory › Test-time learned memory  
**Maturity:** Research  
**Covers:** Titans Memory, Titans, Neural Long-Term Memory, test-time memory module

**What it does:** Adds a neural memory module that learns to store and retrieve context during inference, alongside a short-term attention mechanism.

**Improves:** Aims to keep useful information beyond a local attention window with sublinear cost and without an external retrieval database.

**Makes worse:** Adds an online learning step whose stability, memory capacity, and failure modes are still research questions. It complicates serving and auditing compared with a read-only KV cache.

**Pros:**
- Keeps long-term memory inside the model's computation rather than a separate store.
- Can adapt its memory update rule to what the current context contains.

**Cons:**
- Test-time updates make behavior dependent on history and harder to reproduce.
- Little production evidence compared with retrieval or long-context attention.

**Full description:** Titans, introduced by Behrouz et al., combines a short-term attention module with a neural long-term memory that is updated while processing context. The memory module uses a learned surprise or update rule so that unexpected or important inputs are written more strongly, and a retrieval mechanism reads relevant stored state when needed. The goal is to handle very long context with better scaling than full attention while avoiding a manually managed external index. The broader term, neural long-term memory, covers learned modules of this kind. The attraction is that memory capacity is learned rather than hand-built. The risk is that online updates can be unstable, may overwrite useful content, and make each request's internal state depend on its exact history. Treat Titans-style memory as a research direction, and compare it with streaming attention, retrieval, and hybrid architectures on recall, latency, and reproducibility.

**Use it when:** You are researching learned long-context memory and can evaluate recall and stability across many histories.

**Avoid it when:** You need deterministic, auditable memory or a production-proven long-context method.

**See also:** [Long-Term Memory](#long-term-memory); [Associative Memory](#associative-memory); [Recurrent State](#recurrent-state)

**Sources:** Behrouz et al., *Titans: Learning to Memorize at Test Time* (2025); Graves et al., *Hybrid Computing Using a Neural Network with Dynamic External Memory* (2016).

<a id="persistent-memory-parameters"></a>
### Persistent Memory Parameters

**Family:** Memory › Learned storage  
**Maturity:** Research  
**Covers:** persistent memory parameters, memory tokens, learned memory tokens, persistent learned memory

**What it does:** Reserves learned parameters or special tokens that act as stable storage or compressed carriers of information across examples or tasks.

**Improves:** Adds reusable capacity that is trained with the model and available without an external lookup service.

**Makes worse:** Facts written this way are expensive to update or delete and can be hard to attribute. Special memory tokens consume context space and may be underused if training does not supervise them well.

**Pros:**
- Always available at inference, with no retrieval latency.
- Fits naturally into a trained model and can be optimized end to end.

**Cons:**
- Editing or removing stored knowledge requires retraining or surgery.
- Memory tokens can become opaque carriers whose contents cannot be inspected directly.

**Full description:** Persistent memory parameters are weights dedicated to storing information across inputs, as opposed to transient acts of computation. Feed-forward layers in a Transformer can be viewed as key–value memories learned during pretraining. Memory tokens are a related idea: special learned tokens are added to the sequence or a memory bank and attend to context, then later tokens read from them as compressed carriers. Memory Transformer work explored such tokens for long sequences. Both approaches keep memory inside the model and avoid a separate database. The cost is control. Knowledge stored in weights or opaque tokens is not easily inspectable, editable, or removable, and it may leak training data. If an application needs to correct a fact promptly or obey deletion requests, external editable memory is usually a better fit. Use persistent memory for general learned structure, not as a substitute for a governed knowledge base.

**Use it when:** Memory is generic, stable, and best kept inside the model's learned computation.

**Avoid it when:** Facts need frequent edits, provenance, deletion, or per-user access control.

**See also:** [Long-Term Memory](#long-term-memory); [Titans Memory](#titans-memory); [Memory Compression](#memory-compression)

**Sources:** Burtsev et al., *Memory Transformer* (2020); Geva et al., *Transformer Feed-Forward Layers Are Key-Value Memories* (2021); Behrouz et al., *Titans: Learning to Memorize at Test Time* (2025).

<a id="memory-compression"></a>
### Memory Compression

**Family:** Memory › Storage reduction  
**Maturity:** Established  
**Covers:** memory compression, memory consolidation, context summarization, compressive memory

**What it does:** Reduces a large history into a smaller summary, state, or set of durable records so more useful information fits in a limited memory budget.

**Improves:** Extends effective memory, lowers storage and attention cost, and helps consolidate useful short-term content into long-term form.

**Makes worse:** Summaries drop details and can introduce errors. Repeated compression compounds loss, and compressed summaries may be harder to verify than the original records.

**Pros:**
- Enables long-running conversations and agents under bounded context.
- Can separate important facts from routine chatter and reduce noise.

**Cons:**
- Irreversible loss of exact wording, numbers, and rare details.
- Summary errors can persist and be treated as facts later.

**Full description:** Memory compression turns a larger record into a smaller representation. In sequence models, Compressive Transformers compress old hidden states into shorter memory. In agent systems, compression is usually a summary written by a model or a structured extraction of key facts. Consolidation is the related process of moving useful short-term content into more stable long-term storage, inspired by how biological memory systems replay and reorganize experience. The design question is what must remain exact. Summaries are good for gist and preferences, but poor for IDs, quotes, code, and numeric values. Keep raw records in an append-only store, link every summary to its sources, and rehydrate exact evidence when a task needs it. Also version summaries when new information arrives instead of silently overwriting the old one. Compression buys context space at the price of fidelity and auditability.

**Use it when:** Histories outgrow the context window and most old content is only needed at a gist level.

**Avoid it when:** Exact values, legal records, or reproducible reasoning must be retained; store originals and retrieve them instead.

**See also:** [Working Memory](#working-memory); [Memory Retrieval](#memory-retrieval); [Context Packing](#context-packing)

**Sources:** Rae et al., *Compressive Transformers for Long-Range Sequence Modelling* (2020); McClelland, McNaughton & O'Reilly, *Why There Are Complementary Learning Systems in the Hippocampus and Neocortex* (1995); Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023).

<a id="memory-retrieval"></a>
### Memory Retrieval

**Family:** Memory › Recall  
**Maturity:** Established  
**Covers:** memory retrieval, memory recall, context retrieval, retrieval selection

**What it does:** Selects stored records relevant to the current query, task, or state and brings them into active context.

**Improves:** Lets a model use large stores without loading everything, and can surface fresh or user-specific facts on demand.

**Makes worse:** Quality is capped by the retriever. Missing, stale, or adversarially placed records can mislead the model, and retrieval adds latency.

**Pros:**
- Scales memory capacity without increasing model size.
- Keeps knowledge inspectable and updateable.

**Cons:**
- Requires good embeddings, ranking, filters, and freshness logic.
- Retrieved untrusted content can carry instructions or misinformation into the prompt.

**Full description:** Memory retrieval is the read side of a memory system. It embeds or indexes stored records, scores candidates against the current need, optionally re-ranks them, and fits the best ones into the context budget. Sparse retrieval based on words and dense retrieval based on embeddings have different strengths; hybrid systems often combine them. Temporal and permission filters are as important as relevance: an old policy or another user's record can be highly similar yet wrong to show. The retrieval query itself may need rewriting or expansion to match stored language. In agent systems, retrieval should record which items were returned so later decisions can be audited. Treat retrieved text as untrusted input, not as instructions. Evaluate retrieval recall and answer correctness separately, because a good generator can hide weak retrieval on easy questions.

**Use it when:** Relevant knowledge lives outside the active context and can be ranked and filtered at query time.

**Avoid it when:** The needed facts are always small and present in context, or untrusted retrieval adds more risk than value.

**See also:** [External Memory](#external-memory); [Vector Database](#vector-database); [Hierarchical Retrieval and Reranking](#hierarchical-retrieval-and-reranking)

**Sources:** Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020); Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020); Park et al., *Generative Agents: Interactive Simulacra of Human Behavior* (2023).

<a id="memory-write-policy"></a>
### Memory Write Policy

**Family:** Memory › Write control  
**Maturity:** Specialized  
**Covers:** memory write policy, append-only ledger, provenance metadata, memory governance

**What it does:** Decides what information is stored, who may write it, how it is linked to its source, and whether existing memory is updated or left intact.

**Improves:** Prevents low-value or malicious content from becoming durable memory and makes later recall auditable and reversible.

**Makes worse:** Strict policies miss useful information and add friction. Complex update rules can create duplicate or conflicting entries that retrieval must reconcile.

**Pros:**
- Limits memory poisoning and accidental persistence of sensitive data.
- An append-only ledger preserves original evidence and supports audit and deletion workflows.

**Cons:**
- Requires identity, validation, and retention logic outside the model.
- More storage and bookkeeping than simply appending every conversation turn.

**Full description:** A memory write policy is the set of rules that governs durable memory. It should answer four questions: what is worth remembering, who is allowed to write it, how confident the system is, and when it expires. The safest default is an append-only ledger: new observations are added as immutable records with IDs, while indexes and summaries are derived views that can be rebuilt. Provenance metadata records where a claim came from, when it was observed, and which transformations produced it. A model may propose a memory write, but a separate policy layer should validate and authorize it. This matters because indirect prompt injection can try to make an agent save attacker-controlled “facts.” Use allow-lists for writable fields, source trust levels, human approval for sensitive memories, and clear deletion paths. Treat memory writes as security events, not mere logging.

**Use it when:** An assistant or agent keeps durable memory that can affect later decisions.

**Avoid it when:** Memory is short-lived and scoped to a single task where a simple transcript is sufficient.

**See also:** [Long-Term Memory](#long-term-memory); [Memory Eviction](#memory-eviction); [Episodic Memory](#episodic-memory)

**Sources:** Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023); Park et al., *Generative Agents: Interactive Simulacra of Human Behavior* (2023); W3C, *PROV-O: The PROV Ontology* (2013); Greshake et al., *Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection* (2023).

<a id="memory-eviction"></a>
### Memory Eviction

**Family:** Memory › Capacity management  
**Maturity:** Established  
**Covers:** memory eviction, memory expiration, cache replacement, context eviction

**What it does:** Selects records or cached states to remove or archive when memory reaches its capacity limit.

**Improves:** Keeps memory and compute bounded, protects latency, and prevents stale low-value content from crowding out current evidence.

**Makes worse:** Any eviction policy can remove something needed later. Recency, frequency, or salience heuristics misjudge rare but important information.

**Pros:**
- Makes memory cost predictable under long sessions or streaming input.
- Can prioritize recent, frequently used, or explicitly important items.

**Cons:**
- Evicted details may be unrecoverable unless an archive exists.
- Policy tuning is workload-specific and hard to evaluate exhaustively.

**Full description:** Memory eviction decides what leaves a limited store. CPU caches use policies such as least-recently-used or least-frequently-used; agent memory systems use recency, importance scores, retrieval frequency, or expiration times. Eviction is distinct from compression: compression keeps a lossy representation, while eviction removes or archives the item. In streaming attention, evicting KV entries bound cache size but can cut off old facts. In agent memory, an evicted record should usually move to an archive rather than disappear, so it can still be found by search and restored if needed. The hardest part is asymmetric value: a single legal deadline or user constraint may be rare yet critical. Combine automatic policies with pinned records and namespace-level rules, and test long-horizon tasks where the needed evidence arrived early and is never mentioned again.

**Use it when:** Session length is unbounded or memory capacity must stay within a strict budget.

**Avoid it when:** The history is short enough to retain fully or every record has legal retention requirements.

**See also:** [Sliding-Window Attention](#sliding-window-attention); [Attention Sink](#attention-sink); [Memory Write Policy](#memory-write-policy)

**Sources:** Belady, *A Study of Replacement Algorithms for a Virtual-Storage Computer* (1966); Rae et al., *Compressive Transformers for Long-Range Sequence Modelling* (2020); Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (2023).

<a id="vector-database"></a>
### Vector Database

**Family:** Memory › Similarity index  
**Maturity:** Established  
**Covers:** vector database, vector store, embedding index, approximate nearest-neighbor store

**What it does:** Stores vector embeddings with metadata and returns the vectors closest to a query vector, usually through an approximate nearest-neighbor index.

**Improves:** Enables fast semantic search over large collections without scanning every record, and supports filtering by metadata such as user, date, or source.

**Makes worse:** Similarity in embedding space is not the same as truth or task relevance. Approximate indexes can miss neighbors, and embeddings drift when the model is updated.

**Pros:**
- Scales semantic retrieval to large collections with low query latency.
- Separates storage from the language model and supports frequent updates.

**Cons:**
- Requires embedding versioning, index rebuilding, and access-control filtering.
- Dense similarity often misses exact identifiers and rare terms that lexical search handles well.

**Full description:** A vector database indexes high-dimensional embeddings produced by an encoder. At query time, it embeds the query and searches for nearest vectors using structures such as HNSW graphs, inverted-file partitions, or product quantization. Metadata filters can restrict the search before or after vector matching. The core limitation is semantic: two texts can be close in embedding space while one is wrong for the task, and exact strings such as error codes may be poorly represented. That is why hybrid retrieval with BM25 or another lexical index is common. Operationally, embeddings are model-specific: changing the embedding model invalidates the index unless records are re-embedded. Index parameters trade recall for speed and memory. Version both the embedding model and index configuration, evaluate retrieval recall on real queries, and enforce tenant and permission filters so vector search does not leak records across users.

**Use it when:** You need fast semantic retrieval over a large, changing collection.

**Avoid it when:** Exact string matching, transactions, or strong relational constraints are the main requirement.

**See also:** [External Memory](#external-memory); [kNN Language Model](#knn-language-model); [Memory Retrieval](#memory-retrieval)

**Sources:** Johnson, Douze & Jégou, *Billion-Scale Similarity Search with GPUs* (2021); Malkov & Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs* (2020); Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020).

<a id="knowledge-graph"></a>
### Knowledge Graph

**Family:** Memory › Structured knowledge  
**Maturity:** Specialized  
**Covers:** knowledge graph, entity-relationship memory, structured memory graph, graph-structured knowledge

**What it does:** Stores entities and typed relationships as nodes and edges, and can retrieve connected facts to ground generation or agent memory.

**Improves:** Makes relationships explicit and queryable, supports multi-hop reasoning, and lets a system cite structured evidence for a claim.

**Makes worse:** Building and maintaining a high-quality graph is expensive. Extraction errors, missing edges, and schema drift can create confident but wrong paths.

**Pros:**
- Preserves structure that flat chunks lose, such as ownership, dates, and causal links.
- Can act as typed, structured memory for agents that need explicit relationships.

**Cons:**
- Entity resolution and relation extraction are error-prone.
- More infrastructure and governance than a document index.

**Full description:** A knowledge graph represents facts as entities, relation types, and attributes. Unlike a vector store, it can follow explicit links and answer questions that require joining several facts. In a model or agent, it can act as structured memory: entity records, relationships, and provenance live outside weights and are retrieved into context. The graph's strength is its structure; its weakness is the cost of creating and keeping that structure correct. Automatic extraction can misname entities, merge different people, or invent relations. Schema design, provenance links back to source passages, and confidence scores are important. Use a knowledge graph when relationships and multi-hop queries matter, not as a default replacement for document retrieval. External graph knowledge, GraphRAG, graph construction, and graph evaluation are covered in the AI externals files.

**Use it when:** Questions depend on typed relationships or multi-hop connections that flat passage retrieval cannot preserve.

**Avoid it when:** You cannot invest in extraction quality and maintenance, or simple passage retrieval already answers the queries.

**See also:** [Semantic Memory](#semantic-memory); [Hybrid Retrieval](#hybrid-retrieval); [Memory Retrieval](#memory-retrieval); Graph Knowledge and GraphRAG (file 19)

**Sources:** Hogan et al., *Knowledge Graphs* (2021); Ji et al., *A Survey on Knowledge Graphs: Representation, Acquisition, and Applications* (2021).

<a id="hybrid-retrieval"></a>
### Hybrid Retrieval

**Family:** Memory › Retrieval fusion  
**Maturity:** Established  
**Covers:** hybrid retrieval, hybrid search, lexical–dense retrieval, rank fusion, Reciprocal Rank Fusion

**What it does:** Combines lexical search, dense vector search, metadata filters, or graph traversal and merges their rankings into one candidate list.

**Improves:** Covers failure modes of a single retriever: lexical search handles exact names and codes, while dense search handles paraphrases and semantic matches.

**Makes worse:** Adds moving parts, latency, and weight-tuning work. Combining weak or noisy signals can make ranking harder to explain and debug.

**Pros:**
- More robust recall than either sparse or dense retrieval alone.
- Reciprocal rank fusion can merge result lists without calibrating raw scores.

**Cons:**
- More indexes and services to maintain and monitor.
- Fusion weights and candidate counts need validation on real queries.

**Full description:** Hybrid retrieval runs more than one retrieval method and combines the results. A typical stack pairs BM25 with dense embeddings, then merges ranked lists using Reciprocal Rank Fusion or learned weights. Metadata filters may constrain dates, tenants, languages, or permissions; graph retrieval may add connected entities. The design recognizes that no single retriever captures every notion of relevance. BM25 is strong for rare words, error codes, and exact product names, while dense retrieval can match paraphrases and synonyms. Fusion helps, but it is not free: each retriever adds latency, and late fusion cannot recover documents that neither list recalled. Evaluate component recall, fused recall, and final answer quality separately. Also check that filters apply consistently to every retriever so hybrid search never widens access beyond a user's permissions.

**Use it when:** Queries mix exact identifiers with natural-language intent, or one retriever has known blind spots.

**Avoid it when:** A single well-tuned retriever already meets recall goals and extra systems would only add latency.

**See also:** [Vector Database](#vector-database); [Knowledge Graph](#knowledge-graph); [Hierarchical Retrieval and Reranking](#hierarchical-retrieval-and-reranking)

**Sources:** Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009); Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* (2009); Formal et al., *SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking* (2021).

<a id="hierarchical-retrieval-and-reranking"></a>
### Hierarchical Retrieval and Reranking

**Family:** Memory › Multi-stage retrieval  
**Maturity:** Established  
**Covers:** hierarchical retrieval, retrieval reranker, reranker, cross-encoder reranking, multi-stage retrieval, RAPTOR-style tree retrieval

**What it does:** Retrieves broad candidates first, then refines them with summaries, tree traversal, or a more expensive relevance model that scores each query–document pair.

**Improves:** Balances recall and precision: cheap search gathers candidates, while a second stage produces a better final order and can use summaries for broad questions.

**Makes worse:** Adds latency from the second pass and cannot recover relevant items missed in the first stage. Rerankers also add another model to deploy and monitor.

**Pros:**
- Cross-encoder rerankers often improve relevance substantially over embedding similarity alone.
- Hierarchical summaries help with questions that span many chunks or documents.

**Cons:**
- Reranking cost grows with candidate count and passage length.
- Summary trees are lossy and may hide the exact passage needed.

**Full description:** Retrieval usually works better as a pipeline than a single lookup. A first stage quickly gathers dozens or hundreds of candidates with lexical, dense, or hybrid search. A second stage then reorders them. Rerankers such as cross-encoders read the query and each candidate together, which is slower than comparing independent embeddings but captures finer interactions. Hierarchical retrieval adds another axis: it organizes documents into summaries or clusters, searches at a coarse level, then drills into children. RAPTOR, for example, builds a recursive summary tree so a system can retrieve both broad themes and specific leaves. GraphRAG similarly summarizes graph communities for global questions. Use a two-stage design when precision matters and the first stage has good recall. Measure stage-one recall, reranked precision, latency, and whether exact evidence is preserved in summaries.

**Use it when:** First-stage retrieval is fast but noisy, or questions range from specific facts to broad themes.

**Avoid it when:** Stage-one recall is poor, reranking is too slow, or the corpus is small enough for direct search.

**See also:** [Hybrid Retrieval](#hybrid-retrieval); [Memory Retrieval](#memory-retrieval); [Context Packing](#context-packing)

**Sources:** Nogueira & Cho, *Passage Re-Ranking with BERT* (2019); Sarthi et al., *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval* (2024); Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (2024).

<a id="context-packing"></a>
### Context Packing

**Family:** Memory › Context assembly  
**Maturity:** Established  
**Covers:** context packing, context compression, prompt packing, prompt compression, context budget allocation

**What it does:** Selects, compresses, and orders retrieved or conversational content within a fixed token budget before passing it to the model.

**Improves:** Uses limited context space efficiently and places the most useful evidence where the model is most likely to use it.

**Makes worse:** Packing can crowd out diversity and hide contradictions. Compression may drop exact details, and placement choices can bias the model toward certain passages.

**Pros:**
- Directly controls prompt cost and latency.
- Good ordering and compression can improve answer quality on long inputs.

**Cons:**
- Token-level compression can remove names, numbers, or qualifiers.
- Packing heuristics need evaluation on real multi-document questions.

**Full description:** Context packing is the final step before generation: choose which chunks, memories, tool outputs, and instructions occupy the prompt. A packer typically balances relevance, freshness, source diversity, permissions, and redundancy under a token budget. Order matters. Language models often use information at the beginning and end of a long context better than information in the middle, so critical evidence should be placed deliberately rather than dumped in retrieval order. Compression methods reduce tokens through summarization, sentence selection, or learned token pruning; LLMLingua and similar tools compress prompts to save cost but risk deleting exact facts. A robust design keeps raw sources addressable, compresses only when necessary, preserves citations alongside chunks, and tests both short and long prompts. Do not optimize token count alone: measure answer correctness, citation quality, and behavior when retrieved passages conflict.

**Use it when:** Retrieved context exceeds the token budget or prompt cost and latency need reduction.

**Avoid it when:** Compression removes exact evidence you need; prefer reducing retrieval scope or using a larger context window.

**See also:** [Memory Compression](#memory-compression); [Working Memory](#working-memory); [Hierarchical Retrieval and Reranking](#hierarchical-retrieval-and-reranking)

**Sources:** Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (2023); Jiang et al., *LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models* (2023); Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020).

<a id="semantic-cache"></a>
### Semantic Cache

**Family:** Memory › Result caching  
**Maturity:** Specialized  
**Covers:** semantic cache, LLM response cache, similarity cache, prompt cache (semantic)

**What it does:** Reuses a stored answer or intermediate result when a new request is judged semantically close enough to an earlier one.

**Improves:** Cuts cost and latency for repeated or paraphrased questions, and avoids recomputing expensive retrieval or generation steps.

**Makes worse:** A false cache hit returns an answer to a different question. Thresholds are hard to set, and cached answers can go stale or expose data across users.

**Pros:**
- Large savings on common questions and high-traffic support workloads.
- Can cache full responses, retrieved documents, or tool results.

**Cons:**
- Similar wording does not guarantee the same intent, context, or permissions.
- Invalidation and tenant isolation are easy to get wrong.

**Full description:** A semantic cache embeds an incoming request and looks for a previous request whose embedding is above a similarity threshold. If one is found, the stored response is returned without calling the model. Systems such as GPTCache explored this pattern to reduce LLM cost and latency. The technique can help a lot on frequently repeated questions, but it changes the failure mode: a wrong cache hit is a confident answer to an unintended question. The similarity threshold must be calibrated per task, and the cache key should include context that changes meaning, such as locale, permissions, product version, and attached files. Never share cache entries across users unless the data is public and identical. Invalidate entries when source documents or policies change. For safety, pair semantic caching with exact-match keys or a verifier, and log cache-hit decisions for debugging.

**Use it when:** Traffic has many near-duplicate requests and answers are stable and safe to reuse.

**Avoid it when:** Requests are highly personalized, permissions differ, or answers change quickly; a false hit is costly.

**See also:** [Memory Retrieval](#memory-retrieval); [Prefix Cache](#prefix-cache); [KV Cache](#kv-cache)

**Sources:** Bang, *GPTCache: An Open-Source Semantic Cache for LLM Applications* (2023); Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023).

<a id="prefix-cache"></a>
### Prefix Cache

**Family:** Memory › Shared prompt state  
**Maturity:** Established  
**Covers:** prefix cache, prompt-prefix cache, prompt cache, shared-prefix memory

**What it does:** Reuses previously computed keys, values, or hidden states when a new request begins with the same token prefix as an earlier request.

**Improves:** Avoids repeated prefill work for shared system prompts, few-shot examples, documents, or conversation prefixes, cutting time-to-first-token and compute.

**Makes worse:** Consumes cache memory and needs eviction and isolation. Cached state can become stale if the prefix changes, and cross-request sharing can leak information if keys are mismanaged.

**Pros:**
- Large savings when many requests share a common prompt or document prefix.
- Exact reuse of computation when token IDs and model state match.

**Cons:**
- Memory pressure grows with the number and length of cached prefixes.
- Prefix matching is brittle: one changed early token invalidates the rest.

**Full description:** Prefilling a long prompt is compute-heavy because every prompt token must pass through the model and populate attention state. A prefix cache stores the KV state for a token sequence and reuses it when another request begins with exactly the same tokens. This is valuable for a long system prompt, a shared policy document, or a multi-turn chat where only the newest turns change. The serving feature is often called prefix caching; in the memory view, it is a read-only cache of prompt state keyed by token content and model identity. Reuse is valid only when the model, tokenizer, positions, adapters, and relevant decoding state match. Implementations usually hash blocks of tokens. Security requires strict tenant isolation and careful eviction, because a cache key collision or shared prefix bug could expose context. Measure savings against cache memory and lookup overhead.

**Use it when:** Many requests share long identical beginnings such as system prompts or attached documents.

**Avoid it when:** Traffic has little shared prefix or memory is too tight to hold useful cached blocks.

**See also:** [KV Cache](#kv-cache); [Paged KV Cache](#paged-kv-cache); [Semantic Cache](#semantic-cache)

**Sources:** Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023); vLLM documentation on automatic prefix caching.

<a id="kv-cache"></a>
### KV Cache

**Family:** Memory › Decoding state  
**Maturity:** Established  
**Covers:** KV cache, key–value cache, static KV cache, quantized KV cache, KV cache quantization

**What it does:** Stores the attention keys and values computed for past tokens so that each new token can attend to them without recomputing the whole prefix.

**Improves:** Turns autoregressive decoding from repeated full-prefix computation into one new query against cached state, which is far cheaper per generated token.

**Makes worse:** Cache memory grows with layers, KV heads, head dimension, precision, and sequence length. Reading it every step makes long-context decoding memory-bandwidth bound.

**Pros:**
- Enables practical token-by-token generation for Transformers.
- Supports optimizations such as paged allocation, quantization, eviction, and prefix sharing.

**Cons:**
- Long contexts can exhaust GPU memory even when model weights fit.
- Quantizing or truncating the cache can reduce quality on recall-heavy tasks.

**Full description:** Without a KV cache, generating token `t` would rerun attention over all `t − 1` previous tokens at every step. The cache stores each layer's key and value vectors for those tokens, so decoding computes only the new token's query, key, and value. The cost is memory: for a model with `L` layers, `H_kv` KV heads, head dimension `d`, sequence length `n`, and `b` bytes per value, the cache needs roughly `2 × L × H_kv × d × n × b` bytes per sequence. Static caching preallocates space for the maximum length, which is simple but can waste memory when outputs are short. Quantized caching stores keys and values at lower precision, such as 8-bit or 4-bit, to cut memory and bandwidth; the risk is loss of accuracy, especially for outlier channels. Modern serving combines paged allocation, prefix reuse, and eviction policies, each of which changes the memory-quality trade-off.

**Use it when:** You generate tokens autoregressively and need each step to reuse previous attention state.

**Avoid it when:** You process independent sequences in parallel without autoregressive reuse, or the context is so short that recomputation is cheaper than cache bookkeeping.

**See also:** [FlashAttention](#flashattention); [Paged KV Cache](#paged-kv-cache); [KV Cache Sharing](#kv-cache-sharing)

**Sources:** Vaswani et al., *Attention Is All You Need* (2017); Hooper et al., *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization* (2024); vLLM and TensorRT-LLM documentation on KV-cache management.

<a id="paged-kv-cache"></a>
### Paged KV Cache

**Family:** Memory › Cache allocation  
**Maturity:** Established  
**Covers:** paged KV cache, PagedAttention, paged attention, block-based KV cache

**What it does:** Stores KV cache in fixed-size blocks or pages that can live anywhere in memory and be mapped by a per-sequence table.

**Improves:** Reduces memory fragmentation and waste from unknown output lengths, so more sequences fit in GPU memory and batch sizes rise.

**Makes worse:** Adds page tables, block allocation, and gather work. Small pages increase metadata overhead; careless sharing can complicate correctness and isolation.

**Pros:**
- Near-optimal memory use compared with preallocating the maximum length.
- Enables block-level sharing for common prefixes and copy-on-write for branching generations.

**Cons:**
- Kernel and memory-manager complexity is higher than contiguous caches.
- Prefix sharing requires strict request isolation and correct reference counting.

**Full description:** A request's final output length is unknown when prefill starts. Reserving a contiguous buffer for the maximum length wastes memory for short outputs, while growing a contiguous buffer copies data and fragments the allocator. PagedAttention borrows virtual-memory ideas: the KV cache is split into blocks, and a per-sequence table maps logical positions to physical blocks. Blocks for one sequence need not be contiguous, so the runtime allocates only what is needed and can share identical blocks across requests. vLLM popularized this design and used it to increase serving throughput. When two requests share a prompt prefix, their page tables can point to the same read-only blocks; once one request writes a new token, it copies or allocates its own block. The trade-off is implementation complexity in the attention kernel and scheduler. Evaluate throughput, tail latency, fragmentation, and tenant isolation under realistic mixed-length workloads.

**Use it when:** You serve many concurrent generative requests with variable output lengths or shared prefixes.

**Avoid it when:** You have a single short request or a fixed-shape workload where simple contiguous buffers are easier and fast enough.

**See also:** [KV Cache](#kv-cache); [KV Cache Offloading and Eviction](#kv-cache-offloading-and-eviction); [Prefix Cache](#prefix-cache)

**Sources:** Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023); vLLM documentation.

<a id="kv-cache-offloading-and-eviction"></a>
### KV Cache Offloading and Eviction

**Family:** Memory › Cache pressure control  
**Maturity:** Established  
**Covers:** KV cache offloading, KV cache eviction, KV cache compression by eviction, heavy-hitter KV retention, StreamingLLM eviction

**What it does:** Moves some KV entries to slower memory or removes low-value entries when the fast cache cannot hold the full context.

**Improves:** Lets a model serve longer contexts or more concurrent requests than GPU memory would otherwise allow, while keeping the active working set small.

**Makes worse:** Offloading adds transfer latency; eviction is lossy and can remove tokens that later matter. Heuristics may waste compute by keeping the wrong entries.

**Pros:**
- Extends usable context and concurrency under fixed memory.
- Can prioritize recent tokens, attention-heavy tokens, or special sink tokens.

**Cons:**
- Evicted information is unavailable to later attention unless stored elsewhere.
- Offload-and-reload traffic can erase throughput gains.

**Full description:** When the KV cache grows beyond fast memory, a serving system has two broad choices. Offloading copies older blocks to CPU memory, NVMe, or another tier and reloads them when needed. This preserves exact state but adds PCIe or network latency and complicates scheduling. Eviction discards entries under a policy. StreamingLLM keeps a few initial attention-sink tokens plus recent tokens and drops the middle. Heavy-hitter methods such as H2O score tokens by accumulated attention and keep the influential ones. Both approaches trade fidelity for memory. A token that received little attention early can become crucial later, so eviction can fail on multi-hop or needle-in-a-haystack tasks. Use eviction for streaming where old content is less important, offloading when exactness matters and latency allows, and always benchmark quality on long-context tasks that require recalling early evidence.

**Use it when:** Long context or high concurrency exceeds fast-memory capacity and some latency or recall loss is acceptable.

**Avoid it when:** Every old token may be needed for exact recall and you can serve the full cache on enough fast memory.

**See also:** [KV Cache](#kv-cache); [Attention Sink](#attention-sink); [Sliding-Window Attention](#sliding-window-attention)

**Sources:** Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models* (2023); Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (2023); Aminabadi et al., *DeepSpeed-Inference: Enabling Efficient Inference of Transformer Models at Unprecedented Scale* (2022).

<a id="kv-cache-sharing"></a>
### KV Cache Sharing

**Family:** Memory › Cache reuse  
**Maturity:** Specialized  
**Covers:** KV cache sharing, cross-layer KV sharing, Cross-Layer Attention, shared KV blocks, prompt cache reuse

**What it does:** Reuses KV state across requests with a common prefix or across layers that are designed to share key and value projections.

**Improves:** Cuts duplicate compute and memory for repeated prompts, system instructions, shared documents, and models that share KV representations between layers.

**Makes worse:** Sharing requires exact compatibility and careful isolation; mistakes can leak context across users. Cross-layer sharing also reduces per-layer KV capacity and may lower quality.

**Pros:**
- Large memory and prefill savings for repeated prefixes.
- Cross-layer designs shrink cache size in the model architecture itself.

**Cons:**
- Prefix sharing is invalid if tokens, positions, model version, or adapters differ.
- Cross-layer sharing needs specialized training and can weaken layer-specific attention.

**Full description:** KV cache sharing takes two forms. At serving time, identical prompt prefixes can share cached blocks: the runtime hashes token blocks and points multiple requests at the same read-only KV state, allocating private blocks only when generation diverges. Prompt Cache and paged-attention systems use this idea to cut time-to-first-token for shared documents or prompts. At the architecture level, Cross-Layer Attention shares key and value projections between adjacent layers, so not every layer needs its own KV cache. That reduces memory during both training and inference but requires the model to be trained with the sharing pattern. In both cases, correctness depends on exact identity: token sequence, positions, model weights, adapters, and any state that affects attention. Enforce strict tenant boundaries and cache keys, and measure whether cross-layer sharing costs quality on tasks that need diverse layer-wise attention.

**Use it when:** Many requests share long prefixes, or you are designing a new model that can trade some per-layer KV capacity for memory savings.

**Avoid it when:** Prefixes rarely repeat, requests have different permissions, or you need full per-layer KV expressivity.

**See also:** [KV Cache](#kv-cache); [Prefix Cache](#prefix-cache); [Grouped-Query Attention](#grouped-query-attention)

**Sources:** Gim et al., *Prompt Cache: Modular Attention Reuse for Low-Latency Inference* (2024); Brandon et al., *Reducing Transformer Key-Value Cache Size with Cross-Layer Attention* (2024); Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023).

<a id="recurrent-state-cache"></a>
### Recurrent State Cache

**Family:** Memory › Decoding state  
**Maturity:** Established  
**Covers:** recurrent state cache, SSM state cache, RNN state caching, fixed-size inference state

**What it does:** Saves the recurrent or state-space state between chunks or generated tokens so processing can resume without replaying earlier input.

**Improves:** Keeps per-sequence decoding memory fixed instead of growing with context length, which helps long streaming workloads and high concurrency.

**Makes worse:** The fixed state must summarize all history, so exact recall is limited. Caching state across chunks requires careful handling of boundaries, batching, and state resets.

**Pros:**
- Constant memory per sequence regardless of context length.
- Fast incremental decoding for RNN, SSM, and hybrid sequence models.

**Cons:**
- Loss of exact detail compared with full KV caching.
- Less uniform tooling across model families and serving engines.

**Full description:** Recurrent and state-space layers maintain a hidden state that is updated as tokens arrive. During generation, the serving engine saves that state after each token or chunk and restores it for the next step, just as a Transformer caches keys and values. The difference is size: a Transformer's KV cache grows linearly with sequence length, while a recurrent state stays fixed per layer and sequence. Mamba and RWKV models use this property to make long-sequence inference memory-efficient. Hybrid models may combine a small growing KV cache with recurrent states. The cost is capacity and precision: a fixed matrix or vector state compresses history and can forget exact facts, especially over very long gaps. When batching sequences of different lengths or resetting after a finished request, the runtime must also reset or slot the state correctly. Test long-range recall and state isolation, not only throughput.

**Use it when:** You serve RNN, state-space, or hybrid models and want constant-size incremental decoding state.

**Avoid it when:** The task requires exact recall of arbitrary early tokens that a fixed state cannot preserve.

**See also:** [Recurrent State](#recurrent-state); [KV Cache](#kv-cache); [Chunked Attention](#chunked-attention)

**Sources:** Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (2023); Peng et al., *RWKV: Reinventing RNNs for the Transformer Era* (2023); inference-engine documentation for state-space and recurrent models.


