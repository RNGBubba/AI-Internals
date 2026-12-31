# Transformers, State-Space Models, Linear Attention, and Mixture of Experts

This file covers the main sequence-modeling families after recurrent networks: Transformer layouts and efficient Transformer variants, state-space and linear-time alternatives, test-time memory layers, and conditional-computation systems such as Mixture of Experts. Each entry groups close variants and explains the mechanism, the benefits, the costs, and the conditions under which the trade-off is worth it.

<a id="transformer"></a>
### Transformer

**Family:** Architecture › Sequence model  
**Maturity:** Established  
**Covers:** Transformer, original Transformer, vanilla Transformer, attention-based sequence-to-sequence Transformer

**What it does:** Processes a sequence as a set of token vectors through stacked blocks of self-attention, position-wise feed-forward networks, residual connections, and normalization. It does not keep a recurrent hidden state between positions.

**Improves:** Parallel training across sequence positions, long-range dependency modeling, and transfer to large datasets and many tasks. It also gives a clean block structure that maps well to matrix-multiplication hardware.

**Makes worse:** Attention compares every position with every other position, so computation and activation memory grow quadratically with sequence length. The model also has weak built-in assumptions about locality and order, so it needs positional information and large amounts of data.

**Pros:**
- Trains in parallel over sequence positions, unlike a step-by-step recurrent network.
- Scales predictably with parameters, data, and compute when the training recipe is sound.
- One block design can serve language, vision, audio, code, and multimodal inputs.

**Cons:**
- Standard attention is expensive for very long contexts in both compute and memory.
- Autoregressive inference is sequential and must store a growing key-value cache.
- Needs substantial data, compute, and careful normalization to train well.

**Full description:** The original Transformer has an encoder stack and a decoder stack. Each encoder layer applies multi-head self-attention and a feed-forward network, with residual connections and normalization. Each decoder layer adds masked self-attention and cross-attention to the encoder output. The causal mask in a decoder hides future tokens, so training can evaluate next-token predictions in parallel while inference still generates one token at a time. The key internal operation is scaled dot-product attention: queries and keys produce weights, and those weights mix values. Because the feed-forward network is position-wise and attention has no inherent order, the model must add positional encodings or use relative-position methods. Almost every modern large language model is a Transformer variant or a hybrid built around it. Use the standard design as the default for general sequence learning. Measure sequence length, memory traffic, and inference latency before choosing a long-context variant.

**Use it when:** You have a general sequence task, enough data and compute, and hardware that benefits from dense matrix multiplication.

**Avoid it when:** Sequences are extremely long and full attention is too costly, or when the data is small and a simpler model or a stronger inductive bias is more reliable; use a sparse, recurrent, convolutional, or hybrid alternative.

**See also:** [Encoder-Only Transformer](#encoder-only-transformer), [Decoder-Only Transformer](#decoder-only-transformer), [Encoder–Decoder Transformer](#encoder-decoder-transformer), [Sparse-Attention Transformers](#sparse-attention-transformers); linear attention, state-space models

**Sources:** Vaswani et al., *Attention Is All You Need* (2017); Phuong & Hutter, *Formal Algorithms for Transformers* (2022).

---

<a id="encoder-only-transformer"></a>
### Encoder-Only Transformer

**Family:** Architecture › Transformer layout  
**Maturity:** Established  
**Covers:** encoder-only Transformer, bidirectional Transformer encoder

**What it does:** Runs self-attention without a causal mask, so every token can use context from both sides of the sequence. It outputs contextual vectors rather than a left-to-right token generation stream.

**Improves:** Understanding tasks such as classification, named-entity recognition, extractive question answering, sentence similarity, and retrieval. Bidirectional context produces richer token and sentence representations than a causal model of the same size.

**Makes worse:** It has no native next-token decoder, so open-ended generation needs an added head or a different architecture. Full bidirectional attention also uses quadratic memory and cannot preserve a causal generation cache in the usual way.

**Pros:**
- Every token sees the full input context in one forward pass.
- Produces strong reusable features for classification, embedding, and retrieval tasks.
- Often cheaper than a decoder of similar quality for pure understanding workloads.

**Cons:**
- Not a natural generator; adding generation turns it into a different or heavier system.
- Standard masked-language-model pretraining does not directly teach autoregressive output.
- Long inputs still face the usual quadratic attention cost.

**Full description:** An encoder-only Transformer stacks bidirectional self-attention and feed-forward blocks. During pretraining, a masked language modeling objective hides selected tokens and asks the model to recover them from both left and right context. Downstream systems either attach a task head to the pooled output or fine-tune the encoder. This layout became the basis of the BERT family and of many embedding and retrieval models. The main internal trade-off is directionality: the encoder can use future context, which is useful for understanding, but it cannot produce a sequential answer by itself. For a chat model, a reranker, or a search encoder, the encoder-only layout is appropriate. For a system that must generate text token by token, prefer a decoder-only or encoder-decoder design.

**Use it when:** The task is prediction, labeling, ranking, or embedding of a complete input, and generation is not the main job.

**Avoid it when:** You need a single model to generate free-form text efficiently; choose a [Decoder-Only Transformer](#decoder-only-transformer) or an [Encoder–Decoder Transformer](#encoder-decoder-transformer).

**See also:** [BERT](#bert), [ELECTRA](#electra), [Decoder-Only Transformer](#decoder-only-transformer)

**Sources:** Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (2019); Vaswani et al., *Attention Is All You Need* (2017).

---

<a id="decoder-only-transformer"></a>
### Decoder-Only Transformer

**Family:** Architecture › Transformer layout  
**Maturity:** Established  
**Covers:** decoder-only Transformer, GPT-style decoder, causal decoder-only Transformer, autoregressive Transformer

**What it does:** Applies causal self-attention so each position can see only itself and earlier positions, then predicts a probability distribution over the next token. Training evaluates all next-token predictions in parallel, while generation runs one step at a time and reuses past keys and values.

**Improves:** Simple scaling to large language models, in-context learning, and a unified interface for generation, summarization, translation, coding, and tool calls. It also avoids the separate source encoder used by encoder-decoder models.

**Makes worse:** The causal mask prevents a token from using future context, and sequential decoding creates a latency bottleneck. The key-value cache grows with context length and can dominate memory during serving.

**Pros:**
- Simple block layout with no cross-attention machinery.
- Scales well with data and parameters; one model can handle many tasks through prompting.
- Training is parallel even though inference is sequential.

**Cons:**
- Token-by-token generation is memory-bandwidth bound and can be slow.
- Long outputs can drift because each token conditions on earlier errors.
- Not the best fit for tasks that need full bidirectional analysis of one fixed input.

**Full description:** A decoder-only Transformer is a stack of masked self-attention blocks, feed-forward networks, and normalization layers. The causal mask makes the training objective next-token prediction on every prefix at once. At inference, the prompt is processed in a parallel prefill pass, and each new token is produced in a decode pass that reads the cached keys and values from earlier positions. GPT-style models use this layout. Its strength is generality: the same next-token objective supports conversation, code, reasoning traces, and structured output. Its central cost is that the model can never revise an earlier token during a single left-to-right pass, and serving requires large key-value caches. Systems such as paged attention, grouped-query attention, speculative decoding, and prefix caching exist mainly to reduce these costs. Choose it for open-ended generation and unified assistants. Use an encoder-only model for pure embedding or labeling work when decoder generation is unnecessary.

**Use it when:** You want a general-purpose generative model, especially for chat, code, reasoning, or tool use at scale.

**Avoid it when:** Latency and memory are tight for very long inputs and outputs, or when a bidirectional encoder is a better fit for a pure understanding task; consider hybrids or retrieval instead of enlarging the context blindly.

**See also:** [Transformer](#transformer), [Encoder-Only Transformer](#encoder-only-transformer), [Encoder–Decoder Transformer](#encoder-decoder-transformer), [Transformer-XL](#transformer-xl)

**Sources:** Radford et al., *Language Models are Unsupervised Multitask Learners* (2019); Brown et al., *Language Models are Few-Shot Learners* (2020); Vaswani et al., *Attention Is All You Need* (2017).

---

<a id="encoder-decoder-transformer"></a>
### Encoder–Decoder Transformer

**Family:** Architecture › Transformer layout  
**Maturity:** Established  
**Covers:** encoder–decoder Transformer, sequence-to-sequence Transformer, cross-attention decoder

**What it does:** Uses an encoder to build representations of a source sequence and a causal decoder that generates a target sequence while cross-attending to the encoder states. Cross-attention lets each generated token select relevant source positions.

**Improves:** Translation, summarization, speech recognition, text-to-text transformation, and other tasks where the input and output are distinct sequences. Separating source understanding from target generation can be more sample-efficient than a single decoder.

**Makes worse:** The model has two stacks and cross-attention, so it uses more parameters, memory, and latency than a comparable decoder-only model. A long source must be compressed into encoder states, and decoder cross-attention adds another attention cost per generated token.

**Pros:**
- Natural split between reading a source and writing a target.
- Encoder can use full bidirectional context over the source.
- Strong fit for translation and other explicit sequence-to-sequence tasks.

**Cons:**
- More complex to train, tune, and serve than a decoder-only model.
- Cross-attention and a separate encoder increase serving cost.
- Source encoding can become a bottleneck for very long inputs.

**Full description:** The encoder applies bidirectional self-attention and feed-forward blocks to the source tokens. The decoder applies causal self-attention to tokens generated so far, then cross-attention whose queries come from the decoder and whose keys and values come from the encoder. The original Transformer used this layout, and T5 and BART later made it a general text-to-text workhorse. The separation is helpful when the source should be fully understood before output begins, as in translation or speech transcription. It is less attractive when one decoder-only model can handle the task through prompting and when low-latency serving matters. When using this layout, watch source length limits, cross-attention cost, and the quality gap between encoder compression and full source retrieval.

**Use it when:** Input and output are clearly separate sequences, or when full-source understanding before generation improves quality.

**Avoid it when:** You need a simple general chat model with minimal serving overhead, or when the source is so long that encoder compression would lose critical detail; retrieval or chunked processing may be better.

**See also:** [Transformer](#transformer), [T5](#t5), [BART](#bart), [Decoder-Only Transformer](#decoder-only-transformer)

**Sources:** Vaswani et al., *Attention Is All You Need* (2017); Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (2020).

---

<a id="bert"></a>
### BERT

**Family:** Transformer family › Bidirectional encoders  
**Maturity:** Established  
**Covers:** BERT, RoBERTa, ALBERT, DeBERTa, BERT-style encoders, disentangled attention (DeBERTa)

**What it does:** Pretrains a bidirectional Transformer encoder by masking some input tokens and predicting them from the remaining context. The resulting contextual vectors are fine-tuned or used as frozen features for understanding tasks.

**Improves:** Classification, question answering, retrieval, entity recognition, and semantic similarity, especially when labeled data is limited. The family also produced reusable pretrained encoders that transfer across domains.

**Makes worse:** BERT-style encoders are not native generators, and masked pretraining is compute-heavy. Later members add complexity: ALBERT shares parameters in ways that can limit capacity, and DeBERTa's disentangled attention and enhanced mask decoder increase implementation and training cost.

**Pros:**
- Strong bidirectional representations with a simple fine-tuning interface.
- RoBERTa shows how better data and training choices improve a stable recipe.
- ALBERT and DeBERTa offer useful efficiency and attention-design variations.

**Cons:**
- No built-in autoregressive decoding.
- Pretraining from scratch is expensive for most teams.
- Long documents must be split or processed with a long-context variant.

**Full description:** BERT's masked-language-model objective hides a subset of tokens and trains the encoder to recover them from both sides. RoBERTa keeps the architecture but changes the recipe: more data, longer training, dynamic masking, and no next-sentence objective. ALBERT reduces memory by sharing parameters across layers and factorizing embeddings. DeBERTa separates content and position in attention scoring and adds an enhanced mask decoder; its disentangled attention is the main architectural difference. These models share the encoder-only trade-off: excellent understanding features but no native generation. Modern applications often use BERT-family models as embedders or rerankers in retrieval pipelines because they can score a full query-document pair in one pass. Choose this family when the task is understanding or ranking. Do not expect it to replace a causal language model for open-ended writing.

**Use it when:** You need strong contextual embeddings, classification, extractive answers, or reranking from a well-understood encoder.

**Avoid it when:** The product needs free-form generation or tool-calling dialogue; use a [Decoder-Only Transformer](#decoder-only-transformer) or an [Encoder–Decoder Transformer](#encoder-decoder-transformer).

**See also:** [Encoder-Only Transformer](#encoder-only-transformer), [ELECTRA](#electra), [XLNet](#xlnet)

**Sources:** Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (2019); Liu et al., *RoBERTa: A Robustly Optimized BERT Pretraining Approach* (2019); Lan et al., *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations* (2020); He et al., *DeBERTa: Decoding-Enhanced BERT with Disentangled Attention* (2021).

---

<a id="electra"></a>
### ELECTRA

**Family:** Transformer family › Efficient pretraining  
**Maturity:** Established  
**Covers:** ELECTRA, replaced-token detection, RTD, replaced token detection

**What it does:** Trains a small generator to replace some tokens and a discriminator to decide, for every token, whether it is original or replaced. The discriminator learns from a binary label at every position rather than only from masked positions.

**Improves:** Pretraining sample efficiency and encoder quality per unit of compute compared with standard masked language modeling. The discriminator receives a training signal from every token, not only from a small masked subset.

**Makes worse:** The method adds a generator and a two-stage training pipeline. Replaced tokens can be poor substitutes, and the discriminator's training distribution differs from clean downstream text, so careful tuning is needed.

**Pros:**
- Denser learning signal than masked-token prediction.
- The discriminator is a standard encoder that can replace BERT-style encoders downstream.
- Often reaches strong results with less pretraining compute.

**Cons:**
- More moving parts than BERT: generator, sampling, and discriminator.
- Generator quality affects the difficulty and realism of the detection task.
- Still an encoder-only model with no native generation.

**Full description:** ELECTRA separates the pretraining task into generation and detection. A small masked language model proposes replacements for selected tokens. A discriminator then sees the mixed sequence and predicts real or fake for every position. Because the discriminator is trained on all tokens, it gets more supervision per sequence than a BERT model trained only on masked positions. The generator is discarded after pretraining. This makes ELECTRA attractive when pretraining budget is limited and the downstream task needs an encoder. It is not a drop-in generative model. Its main costs are engineering complexity and the need to balance generator and discriminator capacity. If you already have a strong BERT-style recipe and enough compute, the gain may not justify the extra pipeline.

**Use it when:** You are pretraining an encoder and want better sample efficiency or lower compute than a masked-language-model baseline.

**Avoid it when:** You need a simple single-stage recipe or a generative model; prefer [BERT](#bert) for simplicity or a decoder-only model for generation.

**See also:** [BERT](#bert), [XLNet](#xlnet), [Encoder-Only Transformer](#encoder-only-transformer)

**Sources:** Clark et al., *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators* (2020).

---

<a id="xlnet"></a>
### XLNet

**Family:** Transformer family › Autoregressive pretraining  
**Maturity:** Specialized  
**Covers:** XLNet, permutation language modeling, two-stream self-attention

**What it does:** Trains an autoregressive model over many random permutations of the input tokens, so each predicted token can use context from both sides without inserting mask tokens. A two-stream attention design lets the model know which target is being predicted without leaking its value.

**Improves:** Modeling of bidirectional dependencies while keeping a likelihood-based objective. XLNet avoids the pretraining-versus-fine-tuning mismatch that comes from BERT's mask token.

**Makes worse:** The permutation objective and two-stream attention are complex to implement and expensive to train. The model is less straightforward to scale and has largely been surpassed by simpler encoder and decoder recipes.

**Pros:**
- Uses two-sided context without a masking token.
- Can learn dependencies among target tokens through the permutation objective.
- Strong language-understanding results in its original setting.

**Cons:**
- Higher implementation and training complexity than BERT or RoBERTa.
- Less common in modern production stacks, so tooling and kernels are less optimized.
- Not a native open-ended decoder despite its autoregressive factorization.

**Full description:** XLNet treats the joint probability of a token sequence as a product of conditionals in an arbitrary order. Training samples permutations so that a token can attend to tokens on both sides in the original sequence. Standard autoregressive attention would reveal the target or lose context, so XLNet uses two representation streams: one for content and one for the target-aware query. This preserves a valid likelihood while capturing bidirectional context. The result is attractive in theory and was competitive at publication, but its complexity and compute cost made it harder to adopt than BERT-style or decoder-only recipes. Treat XLNet as an important historical design for permutation pretraining, not as a default choice for new systems.

**Use it when:** You are studying or reproducing permutation-based pretraining, or a legacy system already uses XLNet.

**Avoid it when:** You need a simple, well-supported encoder or a modern generative model; use [BERT](#bert) or a [Decoder-Only Transformer](#decoder-only-transformer).

**See also:** [BERT](#bert), [ELECTRA](#electra), [Prefix-LM](#prefix-lm)

**Sources:** Yang et al., *XLNet: Generalized Autoregressive Pretraining for Language Understanding* (2019).

---

<a id="t5"></a>
### T5

**Family:** Transformer family › Text-to-text encoder–decoder  
**Maturity:** Established  
**Covers:** T5, Text-to-Text Transfer Transformer, span corruption, text-to-text framework

**What it does:** Casts every task as a text-to-text problem: the encoder reads a task-prefixed input string, and the decoder generates an output string. Pretraining corrupts contiguous spans of text and trains the encoder–decoder to reconstruct the missing spans.

**Improves:** Multi-task transfer, translation, summarization, question answering, and other tasks that fit an input-text to output-text interface. The shared format simplifies training and evaluation across tasks.

**Makes worse:** The encoder–decoder structure has more serving cost than a decoder-only model. Span corruption is not always the best pretraining signal for open-ended generation, and task prefixes and prompt formats must be handled consistently.

**Pros:**
- One unified interface for many tasks.
- Strong transfer learning and fine-tuning behavior.
- Clean separation between source reading and target generation.

**Cons:**
- Heavier to serve than a similar-size decoder-only model.
- Output and input lengths are bounded by encoder and decoder limits.
- Sensitive to task-prefix and preprocessing choices.

**Full description:** T5 uses a standard encoder–decoder Transformer. During pretraining, spans of the input are replaced with sentinel tokens, and the decoder reconstructs the removed spans, possibly out of order. During downstream use, a short prefix such as a task name tells the model what transformation to perform. This design made text-to-text transfer a common pattern and influenced later instruction-tuned systems. Its internal advantage is the explicit source encoding, which is useful for translation and summarization. Its cost is two stacks and cross-attention. When choosing between T5 and a decoder-only model, compare task quality, input length, output length, and serving throughput. T5 often remains strong for supervised sequence transformation; decoder-only models usually offer a simpler and cheaper general-purpose interface.

**Use it when:** You want a supervised encoder–decoder model for translation, summarization, or multi-task text transformation.

**Avoid it when:** You need low-cost open-ended chat, very long outputs, or a single decoder-only stack; test a decoder-only baseline first.

**See also:** [Encoder–Decoder Transformer](#encoder-decoder-transformer), [BART](#bart), [UL2](#ul2)

**Sources:** Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (2020).

---

<a id="bart"></a>
### BART

**Family:** Transformer family › Denoising encoder–decoder  
**Maturity:** Established  
**Covers:** BART, Bidirectional and Auto-Regressive Transformer, denoising encoder–decoder

**What it does:** Corrupts an input sequence with operations such as token masking, deletion, permutation, or infilling, then trains an encoder–decoder to reconstruct the original text. The encoder reads the corrupted input bidirectionally, and the decoder generates the clean output from left to right.

**Improves:** Summarization, translation, and other generation tasks where learning to denoise text is a useful pretraining signal. It pretrains both an encoder and a decoder in one objective.

**Makes worse:** The decoder makes the model heavier than encoder-only or decoder-only alternatives. Reconstructing exact surface text can spend capacity on noise and style instead of task-relevant structure.

**Pros:**
- Strong sequence-to-sequence fine-tuning performance.
- Flexible corruption operations can match different data types.
- Learns a bidirectional encoder and a generative decoder together.

**Cons:**
- More parameters and latency than a comparable decoder-only model.
- Pretraining objective may be wasteful for pure understanding tasks.
- Requires careful preparation of corruption and target sequences.

**Full description:** BART combines a bidirectional encoder with an autoregressive decoder. The input is corrupted by a noising function, and the model's job is to reproduce the original sequence. Different noising functions emphasize different skills: token masking teaches local reconstruction, sentence permutation teaches ordering, and document rotation teaches structure. The encoder can use full context, while the decoder generates the clean sequence. This makes BART a natural fit for summarization and translation after fine-tuning. It is less attractive when you only need embeddings or when serving cost matters, because both an encoder and a decoder must run. Compare BART with T5 on the exact task; T5's span corruption and text-to-text format may fit different data, while BART's flexible corruption can be easier to adapt to noisy inputs.

**Use it when:** You need a strong encoder–decoder generator for summarization, translation, or denoising tasks.

**Avoid it when:** You need an efficient understanding-only encoder or a low-latency decoder-only chat model.

**See also:** [Encoder–Decoder Transformer](#encoder-decoder-transformer), [T5](#t5), [UL2](#ul2)

**Sources:** Lewis et al., *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension* (2020).

---

<a id="ul2"></a>
### UL2

**Family:** Transformer family › Unified pretraining  
**Maturity:** Research  
**Covers:** UL2, Unifying Language Learning Paradigms, mixture of denoisers, mode switching

**What it does:** Trains one encoder–decoder Transformer on a mixture of denoising objectives, including causal-style, span-corruption, and extreme denoising modes. Special mode tokens tell the model which objective produced the current example.

**Improves:** Flexibility across few-shot prompting, fine-tuning, and different generation or understanding tasks. The mixture lets one model experience both autoregressive and denoising behavior during pretraining.

**Makes worse:** The training recipe is more complex, with multiple objectives and mode tokens that must be balanced and carried into downstream use. It is not automatically better than a well-tuned T5 or decoder-only recipe on every task.

**Pros:**
- Combines several useful pretraining objectives in one model.
- Can adapt its behavior through mode tokens.
- Strong few-shot and multi-task results in the original research.

**Cons:**
- Complex recipe with many hyperparameters to tune.
- Mode tokens and preprocessing add operational complexity.
- Research evidence is more limited than for simpler established layouts.

**Full description:** UL2 is built on a shared encoder–decoder backbone but changes the pretraining mixture. A causal denoiser teaches left-to-right prediction, a span denoiser teaches reconstruction, and an extreme denoiser forces longer-range reconstruction. Mode tokens identify the denoising objective so one network can learn several behaviors. The idea is to get the benefits of autoregressive and denoising pretraining without choosing only one. In practice, this adds tuning work: the mixture weights, mode tokens, and downstream prompt format must all be handled correctly. UL2 is a useful design for research on unified objectives and for tasks that need both understanding and generation. For a standard production model, a simpler T5 or decoder-only recipe may be easier to maintain. Treat claims of universal superiority as task-dependent.

**Use it when:** You are training a multi-task encoder–decoder and want to combine autoregressive and denoising pretraining signals.

**Avoid it when:** You need a simple, well-understood baseline or have limited tuning budget; start with [T5](#t5) or a decoder-only model.

**See also:** [T5](#t5), [BART](#bart), [Prefix-LM](#prefix-lm)

**Sources:** Tay et al., *UL2: Unifying Language Learning Paradigms* (2023).

---

<a id="transformer-xl"></a>
### Transformer-XL

**Family:** Transformer family › Long-context extension  
**Maturity:** Specialized  
**Covers:** Transformer-XL, Compressive Transformer, segment recurrence, segment-level memory

**What it does:** Keeps hidden states from previous segments and lets the current segment attend to them. This adds recurrence between segments while keeping parallel attention inside each segment. Compressive Transformer extends the idea by compressing older memories into shorter representations.

**Improves:** Modeling dependencies that cross segment boundaries without paying the full cost of attention over an entire long document. It also enables streaming-style processing where earlier text stays useful.

**Makes worse:** Cached segment states consume memory and can become stale as the context changes. Training with segment recurrence is more complex than training a plain Transformer, and compression in Compressive Transformer is lossy.

**Pros:**
- Extends effective context beyond a single training window.
- Reuses past hidden states across segments.
- Compressive variants can keep a longer history at a bounded cost.

**Cons:**
- Memory grows with the number and size of retained segments.
- Not equivalent to full attention over unlimited context.
- More engineering work than truncating or retrieving context.

**Full description:** A standard Transformer processes a fixed-length segment and forgets everything before it. Transformer-XL carries a cache of hidden states from earlier segments and lets the next segment attend to them. Because those cached states were computed under an earlier segment, the position scheme must be adjusted; relative position encoding is used to make this work. Compressive Transformer adds a second memory layer that compresses older states so the model can retain a longer history without storing all of it. The benefit is better long-range dependency modeling at lower cost than full attention over the same history. The risk is that cached and compressed states carry old assumptions forward. For long-document or streaming language tasks, this is a useful bridge between local attention and external memory. For retrieval-heavy tasks, modern retrieval or state-space alternatives may be simpler.

**Use it when:** You need a decoder to keep context across segments and cannot afford full attention over the whole history.

**Avoid it when:** You can fit the important material in a short window, or you need exact lookup over old text; use retrieval instead of relying on compressed recurrent memory.

**See also:** [Decoder-Only Transformer](#decoder-only-transformer), [Sparse-Attention Transformers](#sparse-attention-transformers), [Mamba](#mamba)

**Sources:** Dai et al., *Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context* (2019); Rae et al., *Compressive Transformers for Long-Range Sequence Modelling* (2020).

---

<a id="sparse-attention-transformers"></a>
### Sparse-Attention Transformers

**Family:** Transformer variant › Efficient long-context attention  
**Maturity:** Specialized  
**Covers:** Reformer, Longformer, BigBird, sparse attention pattern

**What it does:** Restricts each token to a subset of other tokens instead of computing the full all-pairs attention matrix. The subset can combine local windows, global summary tokens, random links, or content-hashed blocks.

**Improves:** Memory and compute for long sequences, because attention cost grows with the number of allowed connections rather than with sequence length squared. Some designs keep a few global tokens that can see the whole sequence.

**Makes worse:** Quality can drop if the sparse pattern misses a dependency that matters. Sparse patterns and kernels are harder to implement efficiently, and content-dependent schemes can add instability or routing overhead.

**Pros:**
- Makes longer inputs practical at lower cost than full attention.
- Longformer and BigBird keep global tokens for document-level information.
- Reformer also reduces memory with reversible layers and locality-sensitive hashing.

**Cons:**
- Sparse connectivity may miss long-range evidence.
- Performance depends heavily on hardware-aware kernel support.
- Pattern design is another hyperparameter to tune.

**Full description:** Full self-attention lets every token attend to every other token, which is simple but quadratic. Sparse Transformers choose a connectivity graph. Longformer uses a sliding local window plus a small number of global tokens. BigBird combines local, random, and global links and provides theoretical arguments for expressivity. Reformer uses locality-sensitive hashing to group similar queries and keys and also uses reversible residual layers to reduce stored activations. These patterns reduce cost but not all sparse operations run faster in practice; scattered memory access and custom kernels can offset the theoretical gain. Use sparse attention when long documents are central and you can evaluate the specific pattern on retrieval and reasoning tasks. For many products, retrieval-augmented context or a hybrid state-space model is simpler and more robust.

**Use it when:** You need longer sequences on a fixed compute budget and can verify quality with a sparse long-context kernel.

**Avoid it when:** Long-range exact recall is critical and the sparse pattern has no guaranteed path; use full attention, retrieval, or a hybrid design.

**See also:** [Transformer](#transformer), [Low-Rank Attention Approximations](#low-rank-attention-approximations), [Transformer-XL](#transformer-xl)

**Sources:** Kitaev et al., *Reformer: The Efficient Transformer* (2020); Beltagy et al., *Longformer: The Long-Document Transformer* (2020); Zaheer et al., *Big Bird: Transformers for Longer Sequences* (2020).

---

<a id="low-rank-attention-approximations"></a>
### Low-Rank Attention Approximations

**Family:** Transformer variant › Approximate attention  
**Maturity:** Research  
**Covers:** Linformer, Nyströmformer, low-rank attention, landmark attention approximation

**What it does:** Approximates the full attention matrix with fewer degrees of freedom. Linformer projects the key and value sequence dimension to a smaller fixed size; Nyströmformer selects landmark positions and reconstructs attention with a Nyström low-rank approximation.

**Improves:** Attention memory and compute for long sequences, often with simple changes to a standard Transformer block. The approximation can make long-context training feasible without a custom sparse pattern.

**Makes worse:** Approximation error can hurt tasks that need precise retrieval of a specific distant token. Linformer's projection length is fixed relative to sequence length, and Nyström landmarks may not cover all important structure.

**Pros:**
- Reduces attention cost from quadratic toward linear in sequence length.
- Fits ordinary Transformer blocks more easily than a new recurrent architecture.
- Landmark methods give a concrete low-rank approximation with tunable rank.

**Cons:**
- Quality depends on the rank and landmark choices.
- Approximate weights are not the exact attention distribution.
- Less compelling than exact kernels or modern linear attention at very large scale.

**Full description:** Linformer assumes the attention matrix has low effective rank. It learns projections that shrink the key and value sequence length to a fixed value before attention, so the attention matrix becomes much smaller. Nyströmformer instead picks landmark rows and columns and reconstructs the full attention matrix from them, using a Nyström approximation. Both methods trade exactness for lower cost. They are useful for studying approximate attention and for settings where a moderate context increase is enough. They are not the first choice for long-context recall: precise retrieval over a long document may fail when the approximation smooths away rare details. Performer attacks the same cost problem with positive random features instead of a low-rank projection; its kernel method is covered in the attention file. Modern systems more often use exact memory-efficient kernels, grouped-query attention, retrieval, or state-space hybrids. If you use a low-rank method, measure recall at specific distances and compare against full attention, not only aggregate perplexity.

**Use it when:** You want a modestly longer context with a small change to a standard attention block and can tolerate approximation error.

**Avoid it when:** Exact retrieval or high-precision long-range reasoning matters; prefer exact kernels, retrieval, or a hybrid sequence model.

**See also:** [Sparse-Attention Transformers](#sparse-attention-transformers), [Linear Attention](#linear-attention), [FNet](#fnet); Performer and kernel attention in the attention file

**Sources:** Wang et al., *Linformer: Self-Attention with Linear Complexity* (2020); Xiong et al., *Nyströmformer: A Nyström-Based Algorithm for Approximating Self-Attention* (2021); Choromanski et al., *Rethinking Attention with Performers* (2021).

---

<a id="fnet"></a>
### FNet

**Family:** Transformer variant › Parameter-free token mixing  
**Maturity:** Specialized  
**Covers:** FNet, Fourier token mixing, Fourier transform token mixing

**What it does:** Replaces the self-attention sublayer with a discrete Fourier transform applied over the sequence and hidden dimensions. Token information mixes through fixed Fourier coefficients, while feed-forward layers still learn per-token transformations.

**Improves:** Training and inference speed and memory use for moderate sequence lengths because the Fourier transform is fast and has no learned query-key projections. It also removes attention weights entirely.

**Makes worse:** The mixing pattern is fixed, so the model cannot learn content-dependent attention. That weakens precise retrieval and selective reasoning over long contexts, and Fourier kernels may not be optimized on every accelerator.

**Pros:**
- Very simple and fast compared with quadratic self-attention.
- No attention parameters, reducing model size and implementation complexity.
- Competitive on some classification and masked-model tasks in its original experiments.

**Cons:**
- No data-dependent routing of information between tokens.
- Usually trails strong attention models on complex language tasks at scale.
- Fixed spectral mixing can be a poor fit for irregular or sparse dependencies.

**Full description:** FNet keeps the Transformer's feed-forward sublayers and residual structure but swaps attention for a two-dimensional Fourier transform. One transform mixes along the sequence dimension and the other along the hidden dimension. Because the Fourier transform is unparameterized and can be computed in log-linear time, FNet is cheap to train and run. The cost is flexibility: attention learns which tokens to read based on content, while FNet applies the same global mixing rule to every input. That makes FNet a useful baseline and a good fit for settings where speed or simplicity matters more than peak accuracy. It is not a replacement for attention in retrieval-heavy or long-context reasoning systems. Compare FNet against a small attention model on the exact task before adopting it; its original gains are workload-specific.

**Use it when:** You need cheap sequence mixing for moderate lengths or want a fast non-attention baseline.

**Avoid it when:** The task needs content-based selection, precise long-range recall, or state-of-the-art language quality; use attention or a hybrid instead.

**See also:** [Transformer](#transformer), [Linear Attention](#linear-attention), [Synthesizer](#synthesizer)

**Sources:** Lee-Thorp et al., *FNet: Mixing Tokens with Fourier Transforms* (2022).

---

<a id="synthesizer"></a>
### Synthesizer

**Family:** Transformer variant › Learned attention scores  
**Maturity:** Research  
**Covers:** Synthesizer, synthetic attention, learned attention matrix, random attention weights

**What it does:** Replaces the query-key content comparison in self-attention with token-token weights produced by a learned matrix, a random matrix, or a combination of both. Each token still mixes value vectors, but the weights no longer come from a dot product between queries and keys.

**Improves:** Removes query-key projection cost and tests how much attention's content-based routing contributes to quality. Some variants simplify attention while keeping competitive performance on smaller or classification tasks.

**Makes worse:** Without content-dependent queries and keys, the model has weaker selective routing and long-range retrieval. Dense learned matrices grow with sequence length, and the design is harder to scale than standard attention.

**Pros:**
- Simpler attention computation with fewer learned projections.
- Useful for isolating the role of content-based attention in experiments.
- Random variants give a strong parameter-free baseline.

**Cons:**
- Loses the input-dependent selectivity of real attention.
- Learned dense weights do not scale well to very long sequences.
- Usually not competitive with standard attention for demanding language tasks.

**Full description:** Synthesizer asks a direct question: does attention need queries and keys? In the dense variant, a learned weight matrix maps the sequence to attention weights. The random variant uses fixed random weights, and a hybrid combines both. The values are still mixed, so tokens still exchange information, but the routing is no longer based on token content. This makes the method cheap and conceptually simple, and it performed surprisingly well on some tasks. However, content-based attention is exactly what lets a model look up a relevant fact or follow a reference. Removing that mechanism weakens selective recall and makes the model less useful for long contexts. Synthesizer is therefore valuable as a research baseline and a teaching tool, not as a default replacement for attention in modern large language models.

**Use it when:** You are testing whether content-based attention is needed for a small model or want a simple fast baseline.

**Avoid it when:** You need selective lookup, long-context reasoning, or strong general language quality; use standard or efficient content-based attention.

**See also:** [FNet](#fnet), [Talking-Heads Attention](#talking-heads-attention), [Low-Rank Attention Approximations](#low-rank-attention-approximations)

**Sources:** Tay et al., *Synthesizer: Rethinking Self-Attention for Transformer Models* (2021).

<a id="talking-heads-attention"></a>
### Talking-Heads Attention

**Family:** Transformer variant › Multi-head interaction  
**Maturity:** Research  
**Covers:** Talking-Heads Attention, talking-heads, cross-head attention mixing

**What it does:** Adds learned mixing across attention heads before the softmax, so one head's query-key logits can influence another head's attention weights. An optional value-mixing step lets heads share information after weighting as well.

**Improves:** Coordination among heads without simply adding more heads. The original work reported better translation quality at a modest parameter cost, especially in lower-resource settings.

**Makes worse:** Head specialization becomes less clean, which complicates head pruning and interpretability. The extra projections add memory traffic and require kernel support, and gains are not guaranteed at every scale.

**Pros:**
- Lets heads share information instead of remaining fully independent.
- Adds capability with a small parameter increase compared with adding more heads.
- Can be inserted into a standard multi-head block.

**Cons:**
- Extra mixing tensors increase activation memory and operation count.
- Harder to analyze or prune individual heads after they are mixed.
- Benefits vary by task and model size.

**Full description:** Standard multi-head attention computes each head independently and concatenates the results. Talking-Heads Attention inserts learned linear maps across the head dimension on the query-key logits before softmax, and optionally on the values before output projection. This lets heads coordinate which positions to emphasize. The mechanism is a small change to an existing block, but it touches tensor layouts that are sensitive to efficient kernels. It is most useful when multi-head capacity is limited and head interaction matters more than clean head independence. Modern large models often use simpler grouped-query or latent attention layouts instead, because those layouts reduce inference memory more directly. If you use talking heads, benchmark both quality and throughput, and check whether head pruning or interpretability work depends on independent heads.

**Use it when:** You have a standard multi-head model and want a cheap way to increase interaction among heads.

**Avoid it when:** Inference memory or head-level interpretability is the main constraint; grouped-query or latent attention may be a better fit.

**See also:** [Transformer](#transformer), [Synthesizer](#synthesizer), [Parallel Transformer Block](#parallel-transformer-block)

**Sources:** Shazeer et al., *Talking-Heads Attention* (2020).

---

<a id="universal-transformer"></a>
### Universal Transformer

**Family:** Transformer variant › Recurrent depth  
**Maturity:** Research  
**Covers:** Universal Transformer, recurrent-depth Transformer, weight-shared Transformer depth

**What it does:** Reuses the same Transformer block across multiple depth steps instead of giving every layer its own weights. The block is applied repeatedly to the token representations, and an optional halting mechanism can decide when each position should stop.

**Improves:** Parameter efficiency and adaptive computation depth. Weight sharing lets a model achieve greater effective depth without increasing the number of unique parameters, and iterative refinement can help on algorithmic tasks.

**Makes worse:** Repeated sequential applications increase latency at inference. Shared weights limit layer specialization, and training recurrent depth can be less stable than training a conventional stack of distinct layers.

**Pros:**
- Uses far fewer unique parameters than a deep stack of separate layers.
- Supports adaptive halting and iterative refinement.
- Can generalize to longer reasoning chains on some structured tasks.

**Cons:**
- Sequential depth steps make inference slower than a feed-forward stack.
- Weight sharing can reduce the model's representational variety.
- Halting and recurrent-depth training need careful tuning.

**Full description:** A conventional deep Transformer gives each layer its own attention and feed-forward weights. The Universal Transformer ties those weights across steps and treats depth as a recurrent process. At step one, the block transforms the token states; at step two, the same block transforms them again, optionally with a step-specific embedding so the model knows where it is in the computation. Halting, described under Adaptive Computation Time, can let easy tokens stop early. This design is attractive for parameter-constrained settings and for learning iterative algorithms. In modern language modeling, however, deep stacks with distinct layers are easier to parallelize and usually train more reliably. Use the Universal Transformer when recurrent depth or adaptive per-token compute is central to the task, and compare wall-clock latency, not only parameter count, against a standard deep baseline.

**Use it when:** You need a parameter-efficient deep model or want to study iterative refinement and adaptive halting.

**Avoid it when:** Low latency matters and there is enough memory to store a conventional stack; use [Deep Transformer](#deep-transformer) or a standard [Transformer](#transformer).

**See also:** [Deep Transformer](#deep-transformer), [Adaptive Computation Time](#adaptive-computation-time), [Parallel Transformer Block](#parallel-transformer-block)

**Sources:** Dehghani et al., *Universal Transformers* (2019); Graves, *Adaptive Computation Time for Recurrent Neural Networks* (2016).

---

<a id="deep-transformer"></a>
### Deep Transformer

**Family:** Transformer variant › Depth scaling  
**Maturity:** Established  
**Covers:** deep Transformer, very deep Transformer stack, depth scaling, residual scaling in deep Transformers

**What it does:** Stacks many Transformer blocks, often with careful normalization, initialization, and residual scaling so that gradients and activations remain stable through the full depth.

**Improves:** Model capacity and representational depth. Additional layers can improve complex language and reasoning tasks when data, width, and training compute grow together.

**Makes worse:** Deep stacks are harder to optimize and more expensive to train and serve. They add layer-to-layer latency, activation memory, and communication in distributed training, with diminishing returns beyond a point.

**Pros:**
- Adds capacity without widening every matrix.
- Can improve compositional and multi-step behavior at large scale.
- Works with established pre-normalization and initialization recipes.

**Cons:**
- Instability grows with depth without careful normalization and scaling.
- Depth increases latency and memory more than width in some serving setups.
- Returns diminish, and the best depth depends on data and model width.

**Full description:** Making a Transformer deeper means adding more attention and feed-forward blocks. Early deep models were hard to train because residual signal variance and gradient scale drifted across many layers. Pre-normalization, residual scaling, and initialization schemes such as DeepNorm made very deep stacks practical. Depth and width are different ways to spend parameters and compute: wider layers cost more per token, while deeper stacks add sequential operations and more activation storage during training. Modern large models use tens to hundreds of layers and tune depth together with width, learning rate, and batch size. When scaling depth, monitor training loss stability, gradient norms, and per-layer behavior. Do not assume a deeper model is automatically better for a small dataset; at fixed compute, a balanced depth and width usually beats an extreme stack.

**Use it when:** You have enough data and compute to benefit from more layers and can use a stable deep-training recipe.

**Avoid it when:** You have small data, tight latency, or unstable training; first tune width, data, and normalization, and compare against a [Universal Transformer](#universal-transformer) if parameter sharing is useful.

**See also:** [Transformer](#transformer), [Parallel Transformer Block](#parallel-transformer-block), [Universal Transformer](#universal-transformer)

**Sources:** Wang et al., *DeepNet: Scaling Transformers to 1,000 Layers* (2022); Xiong et al., *On Layer Normalization in the Transformer Architecture* (2020).

---

<a id="parallel-transformer-block"></a>
### Parallel Transformer Block

**Family:** Transformer variant › Block layout  
**Maturity:** Established  
**Covers:** parallel Transformer block, parallel attention and feed-forward layers, parallel Transformer layer

**What it does:** Computes the attention branch and the feed-forward branch from the same input in parallel, then adds both outputs to the residual stream. In a standard block the feed-forward network reads the attention output; here the two branches do not wait for each other.

**Improves:** Training and inference throughput by removing a sequential dependency inside each layer. It also reduces the number of residual additions and can make large-scale training faster on some hardware.

**Makes worse:** Each branch loses the chance to condition on the other branch within the same layer, which can reduce per-layer expressivity. The layout needs careful tuning, and quality results depend on scale and the rest of the architecture.

**Pros:**
- Shorter dependency chain per layer can improve hardware utilization.
- Simpler residual structure with one combined branch addition.
- Used successfully in large models such as PaLM and GPT-NeoX.

**Cons:**
- Attention and feed-forward features are mixed less deeply within a layer.
- Quality may trail a sequential block in some settings.
- Gains depend on kernel fusion and accelerator support.

**Full description:** A standard Transformer block is sequential: tokens are mixed by attention, then each token is transformed by the feed-forward network. A parallel block starts both operations from the same normalized input and adds their outputs to the residual stream. This removes a wait between the two large operations, which can improve utilization on accelerators and slightly shorten the critical path. The trade-off is representational: the feed-forward network no longer sees the attention result before transforming it. Large models such as PaLM showed that this layout can work at scale, and GPT-NeoX adopted a similar parallel-residual design. Whether it is better than a sequential block depends on the model size, training recipe, and hardware. Test both layouts on the target workload and compare loss per unit of time, not just step time.

**Use it when:** Throughput at scale is important and you can tune the model with the parallel-residual recipe.

**Avoid it when:** You are training a small model where per-layer expressivity matters more than raw speed; use a standard sequential [Transformer](#transformer) block.

**See also:** [Transformer](#transformer), [Deep Transformer](#deep-transformer), [Talking-Heads Attention](#talking-heads-attention)

**Sources:** Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways* (2022); Black et al., *GPT-NeoX-20B: An Open-Source Autoregressive Language Model* (2022).

---

<a id="prefix-lm"></a>
### Prefix-LM

**Family:** Architecture › Attention masking layout  
**Maturity:** Specialized  
**Covers:** Prefix-LM, prefix language model, prefix causal masking

**What it does:** Applies bidirectional attention across a prefix and causal attention over the generated continuation. Every continuation token can read the whole prefix and earlier continuation tokens, but prefix tokens do not read the continuation.

**Improves:** Conditioning on long instructions, documents, or multimodal prefixes with full bidirectional context while keeping left-to-right generation. It gives one model a way to combine an understanding-style prefix with a causal decoder-style suffix.

**Makes worse:** The mixed mask complicates batching and kernel implementation, and the choice of prefix length becomes a tuning variable. Training data must be segmented consistently so the model learns where bidirectional attention ends.

**Pros:**
- Prefix tokens get richer bidirectional context than in a pure causal model.
- Still supports autoregressive generation after the prefix.
- Fits encoder–decoder tasks without a separate encoder stack.

**Cons:**
- Custom attention masks can reduce kernel efficiency and complicate batching.
- Results depend on how prefix boundaries are chosen during training.
- Less standard than a simple causal or fully bidirectional mask.

**Full description:** A Prefix-LM uses a block-structured attention mask. Positions inside the prefix attend to all prefix positions, while positions in the continuation attend only to the prefix and to earlier continuation positions. This is a middle ground between a bidirectional encoder and a causal decoder. T5's prefix-LM objective and models such as UniLM explored this pattern, and later unified training recipes use similar masks. The benefit is that the model can deeply encode a prompt or source before starting generation, without adding a separate encoder. The cost is practical: dynamic prefix lengths make attention masks and batching more complex, and kernels may be less optimized than for a pure causal mask. Use Prefix-LM when a prefix is consistently the conditioning context and quality on that prefix matters. For a standard chat model, ordinary causal masking with a prepended prompt is simpler.

**Use it when:** You want bidirectional encoding of a fixed prefix and causal generation afterward in one decoder stack.

**Avoid it when:** You need maximum kernel efficiency and a simple serving pipeline; standard causal masking or an [Encoder–Decoder Transformer](#encoder-decoder-transformer) is easier.

**See also:** [T5](#t5), [UL2](#ul2), [Decoder-Only Transformer](#decoder-only-transformer)

**Sources:** Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (2020); Dong et al., *Unified Language Model Pre-training for Natural Language Understanding and Generation* (2019).

---

<a id="retrieval-augmented-transformer"></a>
### Retrieval-Augmented Transformer

**Family:** Architecture › Retrieval-coupled Transformer  
**Maturity:** Research  
**Covers:** retrieval-augmented Transformer, RETRO-style retrieval, chunked cross-attention retrieval

**What it does:** Retrieves external text chunks related to the input and inserts their representations into the Transformer computation through cross-attention, rather than only prepending them to the prompt. The original RETRO design uses chunked cross-attention so retrieval is interleaved with language modeling.

**Improves:** Knowledge capacity without adding parameters, access to fresh or rare facts, and source grounding. A smaller model can use a large external corpus that is updated without retraining the model.

**Makes worse:** Latency and operational complexity increase because every request depends on a retriever, an index, and extra attention computation. Retrieval errors, stale documents, and irrelevant chunks can inject noise, and the model needs retrieval-aware training to use the mechanism well.

**Pros:**
- Scales knowledge through an external corpus instead of model weights.
- Can update or restrict knowledge by changing the index.
- Provides retrieved evidence that can support attribution.

**Cons:**
- Quality is bounded by the retriever and the index.
- Training and serving are more complex than a standalone model.
- Retrieved context adds latency and compute.

**Full description:** A standard language model stores facts in its parameters, which makes updates expensive and can encourage hallucination. A retrieval-augmented Transformer adds a retrieval module. RETRO splits the input into chunks, retrieves nearest-neighbor chunks from a large text database, and lets each chunk's hidden states cross-attend to retrieved representations. The retriever is usually frozen while the generator learns to use the retrieved evidence. This differs from plain retrieval-augmented generation, where documents are inserted into the prompt: the architecture integrates retrieval at multiple layers. The design is powerful when knowledge freshness or corpus size matters. Its risks are classic retrieval risks: the wrong chunk is retrieved, the chunk is stale, or the generator overtrusts weak evidence. Evaluate retrieval recall, answer faithfulness, and latency together. For many applications, prompt-level retrieval is simpler; use retrieval inside the model when corpus scale and tight fusion justify the engineering cost.

**Use it when:** You need a large, updatable knowledge source and can operate a high-quality retriever and index.

**Avoid it when:** A smaller curated prompt or a plain decoder with retrieval-in-context already meets quality and latency needs.

**See also:** [Decoder-Only Transformer](#decoder-only-transformer), [Prefix-LM](#prefix-lm), [T5](#t5); retrieval-augmented generation

**Sources:** Borgeaud et al., *Improving Language Models by Retrieving from Trillions of Tokens* (2022); Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020).

---

<a id="state-space-model"></a>
### State-Space Model (SSM)

**Family:** Architecture › Linear-time sequence model  
**Maturity:** Established  
**Covers:** State-Space Model (SSM), state-space sequence model, linear state-space layer

**What it does:** Carries a hidden state through a linear recurrence: the state is updated from the previous state and the current input, and the output is read from the state. In discrete form, `h_t = A h_{t-1} + B x_t` and `y_t = C h_t + D x_t`, with matrices that may be structured or input-dependent.

**Improves:** Long-sequence efficiency. A basic SSM uses linear time in sequence length and constant state size during step-by-step inference, and structured versions can train with parallel scans on GPUs.

**Makes worse:** Compressing history into a fixed-size state limits exact recall of distant details. A basic time-invariant SSM also lacks content-based routing, and efficient structured variants need specialized kernels and careful numerical design.

**Pros:**
- Linear-time processing and low memory use during streaming inference.
- A principled continuous-time formulation suited to audio, signals, and control.
- Structured variants support parallel training on modern accelerators.

**Cons:**
- Fixed state capacity is a bottleneck for retrieval-heavy tasks.
- Basic SSMs cannot select information by content the way attention can.
- High-performance implementations require specialized kernels and tuning.

**Full description:** A state-space model describes how a hidden state evolves over time under a linear dynamical system. The continuous-time form is discretized for sequences, and the resulting recurrence can be computed token by token. Basic SSMs are time-invariant: the same dynamics apply at every step, so they are easy to analyze and parallelize when the matrices have structure. Their limitation is that the state has a fixed size, so a long sequence is summarized rather than stored exactly. Structured SSMs such as S4 made the recurrence trainable at scale with HiPPO-based initialization and parallel scans. Mamba later made the transition input-dependent, adding a selective memory mechanism. SSMs are strongest in long-form streaming, raw signals, and settings where linear cost matters. They are weaker than attention at exact copying and associative recall unless combined with attention or a larger state. Measure recall tasks, not only perplexity, when comparing an SSM to a Transformer.

**Use it when:** You need efficient long-sequence processing, streaming inference, or a compact recurrent state.

**Avoid it when:** Exact retrieval or copying from anywhere in a long context is critical; use attention, retrieval, or a hybrid design.

**See also:** [Structured State-Space Models](#structured-state-space-models), [Mamba](#mamba), [Linear Attention](#linear-attention)

**Sources:** Gu et al., *Efficiently Modeling Long Sequences with Structured State Spaces* (2022); Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (2024).

---

<a id="structured-state-space-models"></a>
### Structured State-Space Models (S4 Family)

**Family:** Architecture › Structured SSM family  
**Maturity:** Specialized  
**Covers:** Structured State Space (S4), S4, S4D, S5, HiPPO, DSS, diagonal state-space model, structured state space

**What it does:** Parametrizes state-space transition matrices with special structure so the recurrence can be trained efficiently with parallel scans. HiPPO provides memory-preserving initialization, S4 uses a structured low-rank-plus-diagonal form, S4D and DSS simplify toward diagonal transitions, and S5 uses a multi-input, multi-output formulation with parallel scan.

**Improves:** Long-range memory modeling with linear or near-linear scaling and strong results on audio, raw signals, and long-sequence benchmarks. Structured parameterizations make stable long-horizon training practical.

**Makes worse:** The mathematics and kernels are complex, and diagonal or low-rank constraints limit what the state can represent. Like other fixed-state SSMs, the family still has a capacity bottleneck for exact long-range retrieval.

**Pros:**
- Strong long-range sequence modeling with efficient parallel training.
- HiPPO initialization gives a principled memory basis.
- Several variants simplify the original S4 parameterization for speed.

**Cons:**
- Implementation requires specialized linear-algebra kernels and care with numerics.
- Structured matrices restrict expressivity compared with arbitrary recurrences.
- Exact associative recall remains weaker than full attention.

**Full description:** The S4 family makes linear state-space models practical at scale. HiPPO constructs a state that approximately preserves the history of an input signal as a polynomial projection. S4 combines HiPPO-style initialization with a structured transition matrix that is cheap to apply in a parallel scan. S4D shows that a diagonal parameterization can work well and simplify computation; DSS also studies diagonal state spaces. S5 uses a multi-input, multi-output state-space layer with parallel scan methods and a more expressive coupling. These models are attractive for continuous signals and very long sequences, where quadratic attention is wasteful. They are less effective when the task needs exact lookup of an arbitrary token. In modern systems, they usually appear as components in hybrid architectures rather than as a complete replacement for attention. Check the available kernel, numerical stability, and task-specific recall before choosing a specific variant.

**Use it when:** You need efficient long-range memory for signals, audio, or very long sequences and can support structured SSM kernels.

**Avoid it when:** Your task depends on exact token lookup, arbitrary copying, or mature off-the-shelf attention tooling; use attention or a hybrid.

**See also:** [State-Space Model](#state-space-model), [Mamba](#mamba), [Linear Attention](#linear-attention)

**Sources:** Gu et al., *Efficiently Modeling Long Sequences with Structured State Spaces* (2022); Gu et al., *HiPPO: Recurrent Memory with Optimal Polynomial Projections* (2020); Gu et al., *On the Parameterization and Initialization of Diagonal State Space Models* (2022); Smith, Warrington & Linderman, *Simplified State Space Layers for Sequence Modeling* (2023).

---

<a id="mamba"></a>
### Mamba

**Family:** Architecture › Selective state-space model  
**Maturity:** Specialized  
**Covers:** Mamba, selective state-space model, S6, selective SSM

**What it does:** Makes the state-space parameters depend on the current input, so the model can decide token by token what to write into memory and what to forget. It uses a hardware-aware parallel scan for training and a simple recurrent loop for generation.

**Improves:** Long-sequence language modeling with linear-time training cost and constant memory per generated token. It avoids the growing key-value cache of attention and performs well on long-form text, audio, and genomic sequences.

**Makes worse:** A fixed-size state still limits exact recall and copying over long contexts. Input-dependent parameters prevent the simple time-invariant convolution shortcut, so fast implementations depend on custom kernels and hardware support.

**Pros:**
- Linear scaling during training and constant state size during inference.
- Strong long-sequence modeling without a growing key-value cache.
- Simpler sequence loop than attention during decoding.

**Cons:**
- Weaker associative recall and in-context copying than strong attention models.
- Needs custom CUDA or compiler kernels for competitive speed.
- Less mature tooling and ecosystem than Transformer attention.

**Full description:** Mamba starts from a state-space recurrence but makes the transition and input/output matrices depend on the current token. A small projection network computes the selection parameters, including a step-size-like term, so the model can keep relevant facts and ignore noise. The recurrence is computed with a parallel associative scan during training and step by step during inference. Mamba usually uses a simplified block without separate attention and feed-forward sublayers, plus a gated branch. This yields linear training cost and constant memory during streaming. The trade-off is memory capacity: a fixed state cannot preserve every token, so tasks that require exact copying or associative recall are harder. Hybrid models that combine Mamba layers with a few attention layers are common. Test on recall-sensitive tasks and confirm kernel support for the target accelerator before replacing attention.

**Use it when:** Very long sequences or streaming generation make attention's quadratic cost and growing cache too expensive.

**Avoid it when:** Exact long-range lookup is central, or the deployment stack lacks optimized selective-scan kernels; consider a hybrid or [Transformer](#transformer).

**See also:** [State-Space Model](#state-space-model), [Mamba-2](#mamba-2), [Gated Linear Attention](#gated-linear-attention)

**Sources:** Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (2024).

---

<a id="mamba-2"></a>
### Mamba-2 / State Space Duality (SSD)

**Family:** Architecture › Structured state-space model  
**Maturity:** Specialized  
**Covers:** Mamba-2, State Space Duality (SSD), structured state-space duality

**What it does:** Restricts the state-transition matrix to a scalar identity-like structure and connects the resulting SSM recurrence to a matrix-multiplication form. This duality allows a chunked algorithm that uses tensor cores while keeping a recurrent inference mode.

**Improves:** Training and inference efficiency on GPUs compared with Mamba, support for larger state sizes, and a clearer theoretical link between SSMs and attention-like matrix operations.

**Makes worse:** The scalar transition restriction reduces expressivity compared with a general or more complex state-space recurrence, and exact recall is still constrained by the fixed state. Benefits depend on dedicated kernels and careful implementation.

**Pros:**
- More hardware-efficient chunked training than the original selective scan.
- Larger state capacity at lower cost in the original experiments.
- Recurrent decoding remains constant-memory per token.

**Cons:**
- Structured restriction may limit some memory-update patterns.
- Still weaker than attention on exact retrieval tasks.
- Requires optimized kernels to realize the speed claims.

**Full description:** Mamba-2 derives a state-space duality in which a structured SSM with a scalar-times-identity transition can be written as a matrix transformation resembling masked attention. That view enables a block or chunked algorithm that maps well to matrix-multiplication units. The model is not standard attention, but the duality explains how recurrence and parallel sequence mixing relate. During generation, Mamba-2 still runs as a recurrent state update. The design improves GPU utilization and supports larger states than a naive selective scan, which can help long-sequence quality. The restriction to scalar transitions is the key trade-off: it buys efficiency and theory at the cost of some expressivity. As with any state-space model, test exact recall and copying separately from perplexity. Mamba-2 is often used in hybrid stacks with attention layers that cover retrieval weaknesses.

**Use it when:** You want selective SSM efficiency with stronger GPU training performance and can use a supported kernel implementation.

**Avoid it when:** You need maximal memory expressivity or exact retrieval; consider full attention or a hybrid.

**See also:** [Mamba](#mamba), [Mamba-3](#mamba-3), [Linear Attention](#linear-attention)

**Sources:** Dao & Gu, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* (2024).

---

<a id="mamba-3"></a>
### Mamba-3

**Family:** Architecture › State-space model  
**Maturity:** Research  
**Covers:** Mamba-3, MIMO state-space model, Mamba-3 recurrence

**What it does:** Extends the Mamba-2 design with a more expressive recurrence, complex-valued state updates, and a multi-input, multi-output (MIMO) formulation. The goal is to carry more useful memory in each state unit while keeping efficient sequence processing.

**Improves:** Memory capacity and expressivity per state element. In its authors' experiments, Mamba-3 was reported to reach language-modeling perplexity comparable to Mamba-2 with roughly half the state size, though results depend on the setup.

**Makes worse:** The method is new and needs more independent validation. Complex-valued states and MIMO operations add implementation complexity and may need specialized kernels, and the fixed-state family still has limits on exact recall.

**Pros:**
- More expressive recurrence without simply enlarging the state.
- MIMO formulation can improve how state capacity is used.
- A smaller state may reduce memory in long-sequence serving if the reported results hold.

**Cons:**
- Limited production evidence and fewer mature implementations.
- Complex-valued and MIMO operations require kernel support.
- Trade-offs across tasks and hardware are not yet well mapped.

**Full description:** Mamba-3 is a 2026 research step in the selective state-space family. It keeps the linear-time recurrence and constant-state inference of Mamba but changes the update rule to be more expressive. The paper describes a more complex recurrence, complex-valued state updates, and a MIMO formulation in which multiple input and output channels interact with the state rather than operating as independent scalar streams. These changes aim to improve quality at a smaller state size. The authors report competitive perplexity against Mamba-2 with fewer state elements in their experiments. Treat that as a starting point, not a universal guarantee. Check whether kernels exist for your hardware, benchmark recall and long-context tasks, and compare against a hybrid with attention. Mamba-3 is worth tracking if you work on efficient sequence models, but it is not yet as established as Transformer attention or Mamba-2.

**Use it when:** You are experimenting with state-space architectures and want stronger memory per state element with a supported research implementation.

**Avoid it when:** You need a proven production default or lack the engineering capacity to validate new kernels and training recipes.

**See also:** [Mamba-2](#mamba-2), [State-Space Model](#state-space-model), [Gated DeltaNet](#gated-deltanet)

**Sources:** *Mamba-3* (ICLR 2026); Dao & Gu, *Transformers are SSMs* (2024), for the state-space duality background.

---

<a id="vision-mamba"></a>
### Vision Mamba

**Family:** Architecture › Visual state-space model  
**Maturity:** Research  
**Covers:** Vision Mamba (Vim), VMamba, visual state-space models

**What it does:** Treats an image as a sequence of patches and processes it with Mamba-style selective state-space layers. Vision Mamba scans patches in two directions, while VMamba uses a two-dimensional selective scan across spatial directions.

**Improves:** Long-sequence efficiency for high-resolution images and feature maps, with linear scaling in patch count and no quadratic attention matrix. It offers an alternative to Vision Transformers when memory or throughput is the bottleneck.

**Makes worse:** Flattening a 2D image into a scan order can lose spatial structure unless the scan is designed carefully. Dense prediction and fine-grained localization may need extra spatial modules, and acceleration depends on custom selective-scan kernels.

**Pros:**
- Linear attention-like cost in the number of image patches.
- Strong throughput and memory behavior on high-resolution inputs.
- Bidirectional or multi-directional scans help recover spatial relationships.

**Cons:**
- Scan order is a new design choice that affects quality.
- Fewer optimized kernels and pretrained checkpoints than ViT.
- May lag attention on fine-grained spatial reasoning and dense tasks.

**Full description:** Vision Mamba applies selective state-space modeling to vision. An image is split into patches, and the patches are flattened into a one-dimensional sequence. A plain single-direction scan would bias the model toward one traversal order, so Vision Mamba uses a bidirectional scan and VMamba introduces a 2D selective scan that cross-merges information along spatial directions. These mechanisms keep linear cost in the number of patches and can reduce memory use versus full self-attention. The trade-off is that spatial relationships are no longer encoded by the attention pattern itself; they must be reconstructed through scan order, positional information, and extra cross-scan operations. Vision Mamba is promising for high-resolution classification and dense prediction. Compare it against a strong ViT or hybrid on accuracy, throughput, and memory, not only on theoretical complexity. Kernel availability is often the deciding engineering factor.

**Use it when:** High-resolution visual inputs make attention memory a bottleneck and an optimized state-space kernel exists.

**Avoid it when:** The task needs precise spatial attention or mature pretrained models; use a Vision Transformer or convolutional hybrid.

**See also:** [Mamba](#mamba), [Mamba-2](#mamba-2), [Transformer](#transformer)

**Sources:** Zhu et al., *Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model* (2024); Liu et al., *VMamba: Visual State Space Model* (2024).

---

<a id="rwkv"></a>
### RWKV

**Family:** Architecture › Receptance-weighted recurrent model  
**Maturity:** Specialized  
**Covers:** RWKV, RWKV-4, RWKV-5 / Eagle, RWKV-6 / Finch, RWKV-7 / Goose, receptance weighted key value

**What it does:** Combines Transformer-style parallel training with recurrent inference. Tokens are mixed through weighted key-value state updates with learned receptance and decay, followed by channel-mixing feed-forward blocks. Later generations add matrix-valued states, dynamic state updates, and more expressive recurrence.

**Improves:** Constant memory and linear-time generation without a growing key-value cache. RWKV models can process long contexts efficiently and train with sequence-parallel operations.

**Makes worse:** The fixed recurrent state limits exact long-range recall, and the architecture has fewer mature kernels and pretrained tools than attention. Each generation changes important internals, so findings and optimizations do not always transfer across versions.

**Pros:**
- Constant-size state during token-by-token generation.
- Parallelizable training and efficient long-sequence inference.
- An active open-source ecosystem with several model scales.

**Cons:**
- Weaker at some associative-recall and copying tasks than attention.
- Kernel and tooling support is less broad than for Transformers.
- Rapid version changes make comparisons difficult.

**Full description:** RWKV (Receptance Weighted Key Value) is an attention-free recurrent architecture. Its token-mixing block maintains a state that accumulates weighted keys and values; a receptance term controls how much new information is accepted, and a learned decay controls how past information fades. Channel mixing then transforms each token independently. RWKV-4 uses a scalar state per channel and a simpler WKV formulation. RWKV-5, codenamed Eagle, introduces multi-headed matrix-valued states; RWKV-6, Finch, adds more dynamic state behavior and improved time mixing; RWKV-7, Goose, further generalizes the state update. These changes aim to improve language quality without the growing cache of attention. RWKV is attractive for long-context, low-memory, or CPU-friendly inference. Its main weakness is precise recall and in-context copying from distant positions. Fine-tuning and serving need RWKV-aware kernels, so verify ecosystem support.

**Use it when:** You need constant-memory long-context inference in a recurrent model and can adopt RWKV-specific tooling.

**Avoid it when:** Exact retrieval or broad off-the-shelf Transformer compatibility is required; use attention or a hybrid.

**See also:** [Linear Attention](#linear-attention), [Mamba](#mamba), [RetNet](#retnet)

**Sources:** Peng et al., *RWKV: Reinventing RNNs for the Transformer Era* (2023); RWKV project technical reports and documentation for RWKV-4 through RWKV-7.

---

<a id="retnet"></a>
### RetNet

**Family:** Architecture › Retention-based sequence model  
**Maturity:** Research  
**Covers:** RetNet, retention layer, retention mechanism, Retentive Network

**What it does:** Replaces attention with a retention mechanism that sums past value vectors weighted by a position-dependent decay. It can be computed in parallel during training, in a recurrent form during generation, or in a chunkwise form that balances both.

**Improves:** Low-cost long-sequence processing and constant-state inference. RetNet does not need the growing key-value cache of attention, and the three computation modes let training and serving use different implementations.

**Makes worse:** Decay-based retention forgets distant detail, and it lacks the content-dependent query-key routing of full attention. That can weaken in-context learning and exact retrieval, and the decay settings need tuning for each context length.

**Pros:**
- Parallel training, recurrent inference, and chunkwise computation from one formulation.
- Constant memory during step-by-step decoding.
- Strong scaling behavior in the original research.

**Cons:**
- Weaker precise recall than full attention.
- Fixed decay can be a poor match for tasks with important distant facts.
- Less production tooling than standard attention.

**Full description:** RetNet, or Retentive Network, uses a retention layer instead of self-attention. Each position retains past key-value pairs with an exponential decay based on relative distance. Because the decay depends only on position, the computation can be rearranged into a parallel form for training and a recurrent form for inference. A chunkwise form processes blocks in parallel while keeping a recurrent state between chunks. This gives RetNet some of the efficiency benefits of linear attention without the same feature-map approximation. The main limitation is memory precision: old information is always faded, and the model cannot choose to focus sharply on an arbitrary past token the way attention can. RetNet is useful for comparing decayed recurrent memory with attention and state-space models. For retrieval-heavy work, combine it with retrieval or keep attention layers. For long streaming tasks where recency dominates, it is a reasonable research option.

**Use it when:** You need constant-memory high-throughput sequence processing and recency matters more than exact distant recall.

**Avoid it when:** Long-range associative recall or content-based lookup is central; prefer attention or a hybrid.

**See also:** [Linear Attention](#linear-attention), [RWKV](#rwkv), [State-Space Model](#state-space-model)

**Sources:** Sun et al., *Retentive Network: A Successor to Transformer for Large Language Models* (2023).

---

<a id="linear-attention"></a>
### Linear Attention

**Family:** Architecture › Efficient attention formulation  
**Maturity:** Specialized  
**Covers:** Linear Attention, linear-time attention, kernelized attention, kernel attention, kernelized linear attention

**What it does:** Rewrites attention so the softmax kernel is replaced by a feature map applied to queries and keys. Instead of comparing every query with every key, the model accumulates a sum of key-value outer products and reads from it with the query, giving linear cost in sequence length and a recurrent state.

**Improves:** Training and inference efficiency on long sequences, streaming inference with a bounded state, and a clean view of attention as fast-weight memory. It avoids the full sequence-by-sequence attention matrix.

**Makes worse:** Replacing softmax with a feature map reduces expressivity and usually hurts exact associative recall. Numerical behavior depends on the feature map, and ungated linear attention can underperform full attention on language modeling at scale without careful normalization and gating.

**Pros:**
- Linear-time training and constant-size memory during generation.
- Simple recurrent formulation for streaming inputs.
- Provides a foundation for gated linear attention and delta-rule variants.

**Cons:**
- Approximation or feature-map design introduces a quality gap.
- Weaker at precise copying and long-range retrieval.
- Requires careful normalization and numerical scaling.

**Full description:** Standard attention computes a softmax over query-key scores for every pair of positions. Linear attention uses the kernel trick: it writes the softmax kernel as an inner product of feature vectors, then reorders the sums so each key-value pair is accumulated once. In recurrent form, a matrix state is updated by adding a key-value outer product and the output is read by multiplying the query with that state. This is why linear attention connects to fast-weight programmers and state-space models. The trade-off is that the feature map changes the attention distribution. A plain linear model cannot focus sharply on one token as reliably as softmax attention, which hurts tasks that need exact recall. Gating, delta-rule updates, and hybrid layers with a few full-attention blocks are common fixes. Use linear attention when linear cost or streaming memory matters. Measure recall explicitly, because aggregate loss can hide retrieval failures.

**Use it when:** Long sequences and streaming memory make standard quadratic attention impractical, and approximate recall is acceptable or supplemented by attention layers.

**Avoid it when:** Exact retrieval, copying, or sharp content-based routing is the main requirement; prefer full attention, retrieval, or a hybrid.

**See also:** [Gated Linear Attention](#gated-linear-attention), [Fast-Weight Programmer](#fast-weight-programmer), [State-Space Model](#state-space-model)

**Sources:** Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* (2020); Tsai et al., *Transformer Dissection: A Unified Understanding of Transformer's Attention via the Lens of Kernel* (2019).

---

<a id="gated-linear-attention"></a>
### Gated Linear Attention (GLA)

**Family:** Architecture › Gated linear-time sequence model  
**Maturity:** Research  
**Covers:** Gated Linear Attention (GLA), gated linear attention, data-dependent gating in linear attention

**What it does:** Adds input-dependent gates to linear attention so each token can control how much past information is kept, erased, or written into the recurrent matrix state. The gates make the state update selective while keeping linear-time training and constant-memory decoding.

**Improves:** Long-sequence modeling quality over ungated linear attention, especially when the model must forget irrelevant history. Hardware-efficient chunkwise training makes it practical to scale, and the recurrent form keeps inference memory bounded.

**Makes worse:** The extra gates and chunkwise kernels add implementation complexity, and a fixed-size matrix state still limits exact recall. Gating can also make training sensitive to initialization and normalization.

**Pros:**
- Input-dependent memory control improves on basic linear attention.
- Linear-time training and constant-memory generation.
- Chunkwise algorithms map efficiently to matrix-multiplication hardware.

**Cons:**
- More complex kernels than plain attention.
- Fixed state capacity is still a bottleneck for exact retrieval.
- Gate initialization and numerical stability need care.

**Full description:** Linear attention accumulates key-value outer products in a state. A plain linear model cannot decide per token that old information should be dropped. Gated linear attention fixes this by computing data-dependent gates from the current input. One gate controls how much of the previous state survives, and another controls how strongly the new key-value pair is written. The result is a selective recurrent memory with linear-time training. GLA uses a chunkwise parallel algorithm that processes blocks in parallel and carries a state between blocks, which makes training more hardware-friendly than a naive token loop. It is a bridge between linear attention, state-space models, and fast-weight memory. The main limitation is capacity: a matrix state compresses history, so exact copying over long contexts remains weaker than full attention. Use GLA in long-context or streaming models where some recall loss is acceptable, and compare against Mamba and hybrid attention on recall-heavy evaluations.

**Use it when:** You need a selective recurrent memory with linear-time training and can use chunkwise kernels.

**Avoid it when:** Exact long-range retrieval dominates, or your stack cannot support custom gated linear-attention kernels.

**See also:** [Linear Attention](#linear-attention), [Mamba](#mamba), [Gated DeltaNet](#gated-deltanet)

**Sources:** Yang et al., *Gated Linear Attention Transformers with Hardware-Efficient Training* (2024).

---

<a id="deltanet"></a>
### DeltaNet

**Family:** Architecture › Fast-weight sequence model  
**Maturity:** Research  
**Covers:** DeltaNet, delta rule linear Transformer, delta-rule state update

**What it does:** Updates a recurrent matrix memory with the delta rule instead of simply adding new key-value pairs. It first reads the current prediction, compares it with the target value, and writes only the correction, which lets the memory overwrite or refine associations.

**Improves:** Associative recall and memory editing relative to plain linear attention. The delta update reduces interference between stored associations and gives the state a more error-correcting behavior.

**Makes worse:** Parallel training requires a careful algorithm over the sequence, and the recurrent state still has finite capacity. The extra read-compare-write steps are more complex than simple accumulation and can be sensitive to normalization.

**Pros:**
- Better at overwriting and correcting stored associations than additive linear attention.
- Keeps linear-time training and constant-memory inference.
- Connects sequence models to classic fast-weight learning rules.

**Cons:**
- Requires specialized parallelization for efficient training.
- Finite matrix state limits exact recall over very long sequences.
- More complex to implement and tune than standard attention.

**Full description:** DeltaNet treats the recurrent state as a fast-weight memory. For each token, it computes the key-value association, reads what the current memory predicts for that key, and writes the difference between the target value and the prediction. This is the delta rule: update memory in proportion to the error. That lets a later association overwrite an earlier one instead of piling on top of it. The original work showed how linear Transformers with delta updates can be parallelized over sequence length with a chunkwise algorithm. Compared with plain linear attention, DeltaNet improves associative recall because the state can correct itself. It still cannot store unlimited facts; the matrix state has a fixed size. DeltaNet is a useful foundation for newer gated delta models and a clear example of how sequence architectures connect to online learning. Evaluate it on key-value recall and overwrite tasks, not only on perplexity.

**Use it when:** You want better associative memory than additive linear attention while keeping linear-time inference.

**Avoid it when:** You need exact full-context retrieval or cannot support the parallel delta-rule kernel.

**See also:** [Linear Attention](#linear-attention), [Gated DeltaNet](#gated-deltanet), [Fast-Weight Programmer](#fast-weight-programmer)

**Sources:** Schlag et al., *Linear Transformers Are Secretly Fast Weight Programmers* (2021); Yang et al., *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (2024).

---

<a id="gated-deltanet"></a>
### Gated DeltaNet

**Family:** Architecture › Gated delta-rule sequence model  
**Maturity:** Research  
**Covers:** Gated DeltaNet, gated delta rule, Gated Delta Networks

**What it does:** Combines the delta-rule memory update of DeltaNet with data-dependent gating. Gates decide how much old state to keep and how strongly to apply the new correction, giving the model both memory editing and forgetting control.

**Improves:** Long-sequence language modeling and associative recall compared with ungated delta rules, while retaining linear-time training and constant-memory decoding. It often serves as a strong recurrent layer in hybrid attention stacks.

**Makes worse:** The combined gating and delta update needs specialized chunkwise kernels and careful numerical control. Like all fixed-state models, it remains weaker at exact long-context retrieval than full attention.

**Pros:**
- Combines fast-weight editing with selective forgetting.
- Efficient recurrent inference without a growing cache.
- Can be mixed with a small number of attention layers in hybrid models.

**Cons:**
- Complex kernel requirements and tuning.
- Limited exact recall from a fixed-size state.
- Evidence base is still mostly research benchmarks.

**Full description:** Gated DeltaNet joins two lines of work: DeltaNet's error-correcting state update and gated linear attention's input-dependent memory control. At each step, the model computes the delta correction for a key-value association and applies gates that govern decay and writing. This gives a recurrent matrix memory that can overwrite, correct, and forget. The model uses a chunkwise parallel algorithm so training can exploit matrix-multiplication hardware. In language modeling, these layers are often paired with local or full attention in a hybrid ratio, because attention handles exact retrieval while the gated delta layers provide cheap long-range state. Compared with Mamba-style state-space layers, the memory update is closer to associative fast weights. Compared with full attention, it is far cheaper for long sequences but cannot guarantee exact lookup. Benchmark it on long-context recall, copying, and length generalization, and check whether your inference engine supports the required kernels.

**Use it when:** You are building a linear-time or hybrid long-context model and want stronger associative memory than a simple gated recurrence.

**Avoid it when:** Exact retrieval is the main need or the deployment stack lacks optimized delta-rule kernels; keep full attention layers in the mix.

**See also:** [DeltaNet](#deltanet), [Gated Linear Attention](#gated-linear-attention), [Mamba-2](#mamba-2)

**Sources:** Yang et al., *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2025); Schlag et al., *Linear Transformers Are Secretly Fast Weight Programmers* (2021).

---

<a id="based"></a>
### Based

**Family:** Architecture › Linear-attention family  
**Maturity:** Research  
**Covers:** Based, Based linear attention, fast-weight programmer interpretation in linear attention

**What it does:** Builds a linear-attention language-model layer from a hardware-efficient second-order Taylor feature map plus a small sliding-window attention component. The design aims to balance recall and throughput by combining cheap global state with exact local attention.

**Improves:** Throughput on long sequences compared with full attention, and recall on local or associative patterns compared with simpler linear attention. The architecture is designed for efficient training and decoding on standard matrix-multiplication hardware.

**Makes worse:** The feature-map approximation still has limits on distant exact recall, and the sliding-window component adds a local pattern that may not fit every task. Performance depends on custom kernels and careful normalization.

**Pros:**
- Better recall-throughput balance than plain linear attention in its original experiments.
- Uses simple feature maps that fit matrix-multiplication pipelines.
- Combines global recurrent state with exact local attention.

**Cons:**
- Approximate global memory is still capacity-limited.
- Needs specialized kernels for best results.
- Evidence base is narrower than Transformer attention.

**Full description:** Based is a linear-attention architecture designed around the trade-off between recall and efficiency. It combines two mechanisms: a global linear-attention state built from a second-order Taylor feature map, and a short sliding-window attention branch that handles local exact recall. The feature map makes the global state easier to compute with standard matrix operations, while the sliding window preserves precision for nearby tokens. The name reflects the idea of a simple baseline for linear attention. Its value is practical: it shows that careful feature design plus local attention can close part of the recall gap with full attention at much lower cost. The limits are those of linear attention in general: global memory is compressed, distant exact recall is imperfect, and the model needs kernel support. Use Based as a strong linear-attention baseline when comparing new recurrent or hybrid architectures. Measure long-distance recall separately from throughput.

**Use it when:** You want a simple linear-attention baseline with better local recall and can run its dedicated kernels.

**Avoid it when:** Workloads depend on exact global retrieval or your stack only supports standard attention kernels.

**See also:** [Linear Attention](#linear-attention), [Fast-Weight Programmer](#fast-weight-programmer), [RetNet](#retnet)

**Sources:** Arora et al., *Simple Linear Attention Language Models Balance the Recall-Throughput Tradeoff* (2024).

---

<a id="fast-weight-programmer"></a>
### Fast-Weight Programmer

**Family:** Theory › Memory interpretation of sequence layers  
**Maturity:** Research  
**Covers:** fast-weight programmer, fast-weight memory, fast weights in sequence models

**What it does:** Treats part of a network as a slow controller that writes rapidly changing weights into a memory matrix, and then reads from that memory with a query. The fast weights act as short-term associative memory that changes with each input.

**Improves:** Understanding and designing linear attention, state-space layers, and test-time memory modules. It gives a common language for delta rules, outer-product updates, and recurrent matrix states.

**Makes worse:** The interpretation does not remove the capacity limits of a fixed-size memory, and it can obscure important implementation details such as normalization, gating, and chunking. Fast-weight memory is not equivalent to persistent external storage or exact attention.

**Pros:**
- Unifies linear attention and associative memory under one model.
- Motivates better update rules such as delta-rule correction and gating.
- Connects sequence models to classic connectionist memory research.

**Cons:**
- A theoretical lens, not a complete architecture by itself.
- Fixed-size inner weights still lose information.
- Mapping the view to efficient kernels requires care.

**Full description:** Fast weights are weights that change quickly in response to input, as opposed to the slowly learned weights of the main network. In a fast-weight programmer, a controller receives an input and writes a key-value association into a matrix memory. A query later reads the memory by multiplying with the stored keys. Linear attention can be read this way: the state accumulates key-value outer products, and the query reads them. This view explains why delta-rule updates improve linear attention and why gated state updates resemble controlled memory writes. It also connects to older work on fast-weight memories and to modern test-time memory layers. The lens is valuable for research and architecture design, but it does not make a finite matrix infinite. Exact retrieval still needs a large enough state or external storage. Use it to reason about update rules, and validate any design with recall and throughput measurements.

**Use it when:** You are designing or explaining a recurrent memory layer and need a unified update-rule framework.

**Avoid it when:** You need a production architecture or exact external memory; choose a concrete layer such as [DeltaNet](#deltanet) or a retrieval system.

**See also:** [Linear Attention](#linear-attention), [DeltaNet](#deltanet), [Test-Time Training Layer](#test-time-training-layer)

**Sources:** Schmidhuber, *Learning to Control Fast-Weight Memories* (1992); Schlag et al., *Linear Transformers Are Secretly Fast Weight Programmers* (2021).

---

<a id="griffin"></a>
### Griffin

**Family:** Architecture › Hybrid recurrent model  
**Maturity:** Research  
**Covers:** Griffin, Hawk, RecurrentGemma, gated linear recurrence with local attention

**What it does:** Combines gated linear recurrences with local attention in a hybrid block. Hawk is the recurrence-only version, and RecurrentGemma is an open model built on the Griffin design.

**Improves:** Long-sequence efficiency and strong language-modeling quality. The recurrent layers carry state cheaply, while local attention handles nearby detail, giving a better efficiency-quality balance than a pure recurrent or full-attention model in some settings.

**Makes worse:** The hybrid adds two mechanisms to implement and tune, and the recurrent state still limits exact recall of distant facts. Kernel support and checkpoint availability are narrower than for standard Transformers.

**Pros:**
- Recurrent layers give efficient long-context processing and constant memory use.
- Local attention preserves precise recent-token interactions.
- Hawk shows the recurrence alone, while RecurrentGemma makes the family available as an open model.

**Cons:**
- More complex than a single attention or single recurrence layer.
- Distant exact recall is weaker than with full attention.
- Requires specialized kernels and careful hybrid tuning.

**Full description:** Griffin mixes gated linear recurrences with local attention. The recurrent layer uses a learned gate to keep or discard information in a matrix state, similar in spirit to other gated linear models. Local attention covers a fixed window of recent tokens so the model does not rely only on compressed state for nearby syntax and copying. Hawk is the version without attention, useful for isolating the recurrent component. RecurrentGemma adapts Griffin into an open language model. The hybrid is motivated by a simple observation: full attention is expensive, but pure recurrence loses precision. Local attention recovers precision where it is cheapest, while the recurrence handles long-range context. This is a practical pattern for efficient models. The main limits are implementation complexity and recall: a local window plus fixed state still cannot retrieve an arbitrary fact from far back. Evaluate on long-context recall and compare throughput with a strong Transformer baseline.

**Use it when:** You need an efficient long-context model and want a proven hybrid of recurrence and local attention.

**Avoid it when:** You rely on exact distant retrieval or need broad, mature kernel support; use attention or add retrieval.

**See also:** [Gated Linear Attention](#gated-linear-attention), [Mamba](#mamba), [RWKV](#rwkv)

**Sources:** De et al., *Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models* (2024); Google DeepMind, *RecurrentGemma* documentation and model report (2024).

---

<a id="mega"></a>
### Mega

**Family:** Architecture › Moving-average gated attention  
**Maturity:** Research  
**Covers:** Mega, Moving Average Equipped Gated Attention, moving-average sequence mixing

**What it does:** Adds an exponential moving-average branch to a gated attention block. The moving-average path summarizes recent context cheaply, while the attention path handles content-based interactions; the two are combined with learned gates.

**Improves:** Long-sequence efficiency and quality over plain attention in some settings, with linear cost from the moving-average component and better inductive bias for local recency.

**Makes worse:** The extra moving-average and gating machinery complicate implementation, and the attention component still performs the expensive content-based comparison. Benefits depend on task length and tuning.

**Pros:**
- Adds a cheap recency bias to attention.
- Gated combination can emphasize local or content-based signals.
- Reported improvements on long-sequence tasks relative to a vanilla Transformer baseline.

**Cons:**
- Does not eliminate quadratic attention cost by itself.
- More hyperparameters and implementation complexity.
- Less widely used than standard attention or state-space models.

**Full description:** Mega, or Moving Average Equipped Gated Attention, adds a moving-average component to a Transformer-like block. The moving average computes a cheap, exponentially weighted summary of recent positions. A gated attention branch computes content-based interactions, and learned gates combine the two. Positional information is handled through the moving-average machinery and attention design. The motivation is that many dependencies are local or recency-based, so a cheap summary should handle them while attention focuses on content. Mega showed competitive results on long-sequence benchmarks. Its weakness is that it is a hybrid with several parts: moving average, attention, and gating. If integrated attention still costs quadratic time, Mega does not solve the main scaling problem by itself. It is useful as a design study in adding recency inductive bias to attention and as a baseline for gated sequence mixers. Compare it with efficient attention and state-space models on the exact length and task regime.

**Use it when:** You want to add a cheap recency mechanism to an attention block and can tune the gated combination.

**Avoid it when:** You need linear scaling in sequence length; use linear attention, a state-space model, or sparse attention instead.

**See also:** [Gated Linear Attention](#gated-linear-attention), [RetNet](#retnet), [Transformer](#transformer)

**Sources:** Ma et al., *Mega: Moving Average Equipped Gated Attention* (2023).

---

<a id="hyena"></a>
### Hyena

**Family:** Architecture › Long-convolution sequence mixer  
**Maturity:** Research  
**Covers:** Hyena, Hyena Hierarchy, StripedHyena, long implicit convolutions with gating

**What it does:** Replaces attention with a stack of long implicit convolutions interleaved with learned gates. Each convolution mixes information over a wide window, and the gates let the model modulate which signals pass. StripedHyena mixes Hyena and attention-like blocks in a hybrid design.

**Improves:** Long-sequence training efficiency and quality compared with attention in some regimes. Implicit convolutions can be evaluated efficiently and provide a large receptive field without a quadratic attention matrix.

**Makes worse:** Convolutional mixing is less flexible than content-based attention for precise lookup, and custom kernels are required for efficient long convolutions. The design has fewer production implementations and less tooling than Transformers.

**Pros:**
- Subquadratic sequence mixing with a large effective receptive field.
- Gating adds input-dependent control over information flow.
- StripedHyena shows a practical hybrid with attention.

**Cons:**
- Weaker exact associative recall than strong attention.
- Specialized convolution kernels are needed for speed.
- Smaller ecosystem and fewer pretrained checkpoints.

**Full description:** Hyena is an attention alternative built from long implicit convolutions and gating. Instead of computing pairwise attention weights, it applies a sequence of global convolutions whose filters are generated implicitly by small networks. Element-wise gates between convolutions modulate the signal, and the whole operator can be computed without materializing an attention matrix. This gives a large receptive field with subquadratic cost. Hyena showed strong results on long-sequence benchmarks and helped motivate hybrid designs. StripedHyena combines Hyena-style operators with attention blocks to recover some recall ability. The central limitation is precision: convolutions smooth and mix history, so retrieving one exact token from far away is harder than with attention. Kernel efficiency also depends on the implementation and hardware. Use Hyena as an efficient long-sequence operator when approximate context is enough. For retrieval-heavy tasks, pair it with attention or external retrieval. Compare scaling, not just short-sequence loss.

**Use it when:** You need efficient long-range sequence mixing and can use optimized implicit-convolution kernels.

**Avoid it when:** Exact retrieval or broad ecosystem support matters; choose attention or a hybrid.

**See also:** [State-Space Model](#state-space-model), [Linear Attention](#linear-attention), [Mega](#mega)

**Sources:** Poli et al., *Hyena Hierarchy: Towards Larger Convolutional Language Models* (2023); Poli et al., *StripedHyena: Moving Beyond Transformers with Hybrid Signal Processing Models* (2023).

---

<a id="h3"></a>
### H3

**Family:** Architecture › Multiplicative state-space model  
**Maturity:** Research  
**Covers:** H3, Hungry Hungry Hippos, multiplicative state-space layer, gated SSM

**What it does:** Combines state-space recurrence with multiplicative gating and projection operations in a single sequence-mixing layer. The multiplicative interactions let the model compare and combine tokens more expressively than a plain linear SSM.

**Improves:** Associative recall and language-modeling quality relative to basic state-space layers, while keeping subquadratic sequence processing. It shows how multiplicative interactions can narrow the gap with attention.

**Makes worse:** The extra multiplicative operations increase complexity and cost, and the layer still uses a fixed state rather than exact attention. Implementation and kernel support are limited.

**Pros:**
- Adds multiplicative expressivity to SSMs.
- Improves recall over plain linear recurrences in its original experiments.
- Provides a bridge between SSMs and attention-style token comparison.

**Cons:**
- More complex than a standard SSM layer.
- Still weaker than full attention on some retrieval tasks.
- Limited production tooling and few optimized kernels.

**Full description:** H3, short for Hungry Hungry Hippos, starts from the observation that state-space models can lack the multiplicative interactions that make attention good at associating tokens. H3 combines a diagonal SSM with learned multiplicative gates and projections in a block inspired by query-key-value computations. This lets the layer compare signals and control memory more flexibly than an additive recurrence. The resulting model is still subquadratic and can be trained with efficient convolution or scan operations. The cost is additional operations and complexity, and the memory remains finite. H3 is best understood as part of the research path from S4 toward selective and gated sequence models such as Mamba. If you are evaluating modern architectures, compare H3 with Mamba-2 and hybrid attention models, and measure associative-recall tasks directly. It is a useful reference for why multiplicative gating matters.

**Use it when:** You are studying state-space expressivity or need a subquadratic layer with stronger token interaction.

**Avoid it when:** You need a mature production layer or exact attention-level retrieval; use a hybrid or standard attention.

**See also:** [State-Space Model](#state-space-model), [Mamba](#mamba), [Hyena](#hyena)

**Sources:** Fu et al., *Hungry Hungry Hippos: Towards Language Modeling with State Space Models* (2023).

---

<a id="test-time-training-layer"></a>
### Test-Time Training Layer (TTT)

**Family:** Architecture › Test-time memory layer  
**Maturity:** Research  
**Covers:** Test-Time Training (TTT) Layer, TTT-Linear, TTT-MLP, TTT-E2E, test-time training architecture

**What it does:** Treats part of the model as a small learner that is updated by gradient steps while processing the current sequence. Instead of only adding key-value pairs to a fixed state, the layer trains a small linear or multi-layer model on the context and uses it to predict the next token.

**Improves:** Expressive memory per parameter and long-context modeling. TTT layers can use a learned update rule and scale memory capacity more flexibly than a scalar recurrence; TTT-E2E trains the whole architecture end to end.

**Makes worse:** The inner learning step adds compute and optimization complexity during training and inference. Stability depends on the inner learning rate and architecture, and the memory is still updated online, so it is not exact external storage.

**Pros:**
- Richer memory updates than simple additive or scalar recurrences.
- Variants span linear and MLP memory modules for different cost levels.
- End-to-end training lets the outer model adapt the memory mechanism.

**Cons:**
- Inner-loop optimization is more complex than a fixed recurrence.
- Expensive kernels and careful tuning are needed for stable results.
- Research implementations are still less mature than attention.

**Full description:** Test-Time Training layers bring an online-learning view to sequence modeling. A hidden state is represented by the weights of a small learner. As tokens arrive, the layer computes a self-supervised loss on the current input and takes a gradient step on those inner weights, then uses the updated learner to process the next token. TTT-Linear uses a linear model, TTT-MLP uses a small multilayer perceptron, and TTT-E2E integrates the idea end to end so the whole model learns how to learn at test time. This is more expressive than a fixed scalar state because the memory update itself is learned. It is also more expensive: each token or chunk involves inner optimization, and the training procedure must backpropagate through that adaptation. TTT layers are an active research family, closely related to fast-weight memory and Titans-style modules. Validate stability, throughput, and recall, and prefer established layers for production unless the long-context gain is clear.

**Use it when:** You are researching long-context memory and want a learned, test-time-adaptive memory layer.

**Avoid it when:** You need mature kernels, predictable latency, or simple serving; use established recurrent or attention layers.

**See also:** [Fast-Weight Programmer](#fast-weight-programmer), [Titans](#titans), [Mamba-2](#mamba-2)

**Sources:** Sun et al., *Learning to (Learn at Test Time): RNNs with Expressive Hidden States* (2024).

---

<a id="titans"></a>
### Titans

**Family:** Architecture › Test-time neural memory  
**Maturity:** Research  
**Covers:** Titans, Titans memory module, neural long-term memory at test time

**What it does:** Adds a neural long-term memory module that learns to store and retrieve context during inference, alongside a short-term attention mechanism. The memory module is trained to memorize surprising or useful information and to forget what is no longer relevant.

**Improves:** Long-context memory beyond a local attention window, with a memory that can adapt at test time. Titans was designed to combine fast short-term attention with a slower, learned long-term memory store.

**Makes worse:** The memory update adds online learning cost and complexity, and learned memory is not exact or auditable external storage. Stability and recall depend on the memory architecture, surprise metric, and training setup.

**Pros:**
- Separates fast working attention from slower long-term memory.
- Memory is learned rather than only fixed at pretraining time.
- Targets contexts longer than a standard attention window.

**Cons:**
- More complex training and inference than a plain Transformer.
- Does not provide exact retrieval or explicit provenance.
- Research-stage kernels and limited production evidence.

**Full description:** Titans proposes a neural long-term memory module that sits beside attention. Attention handles short-term, precise context, while the memory module stores older information in its own parameters and updates them at test time. The update is guided by surprise or prediction error, so information that is not already predicted is more likely to be written. A forgetting mechanism helps prevent the memory from growing without bound or becoming stale. This is related to test-time training layers and fast-weight memory, but Titans emphasizes a separate long-term memory system. The appeal is a path toward models that keep learning during long interactions without a massive key-value cache. The risks are real: online updates can destabilize behavior, and a compressed or learned memory can lose facts silently. Use Titans as a research direction for long-context agents and streaming assistants. For production knowledge, combine any learned memory with explicit retrieval and logging. A separate memory-oriented entry exists in the attention and memory file.

**Use it when:** You are experimenting with long-horizon memory and want a learned memory module alongside attention.

**Avoid it when:** You need exact recall, auditability, or a mature serving stack; use external retrieval or a long-context attention model.

**See also:** [Test-Time Training Layer](#test-time-training-layer), [Fast-Weight Programmer](#fast-weight-programmer), [MIRAS](#miras)

**Sources:** Behrouz et al., *Titans: Learning to Memorize at Test Time* (NeurIPS 2025).

---

<a id="miras"></a>
### MIRAS

**Family:** Theory › Memory-centric sequence architecture framework  
**Maturity:** Research  
**Covers:** MIRAS, memory-centric sequence modeling framework, attentional bias and retention framework

**What it does:** Views sequence architectures as memory systems defined by four choices: what is stored, how memory is updated, what objective guides the update, and how memory is read. It provides a common framework for comparing attention, linear attention, state-space models, and test-time memory layers.

**Improves:** Understanding and designing sequence models. By describing models in terms of memory update rules and objectives, MIRAS makes it easier to derive new layers and see how existing ones relate.

**Makes worse:** The framework is an analytical lens rather than a ready-made efficient layer. Mapping a design to the framework does not guarantee good kernels, stable training, or strong quality on a specific task.

**Pros:**
- Provides a shared vocabulary for memory updates across architecture families.
- Helps researchers derive variants systematically.
- Clarifies why retention, gating, and delta rules behave differently.

**Cons:**
- Abstract; requires implementation and empirical validation.
- Does not solve hardware efficiency or capacity limits.
- Less directly useful to practitioners than a concrete architecture.

**Full description:** MIRAS proposes that many sequence layers can be understood as associative memory modules. Each module stores key-value associations and updates them according to an objective, such as reconstruction or prediction error, with a retention or regularization term that controls forgetting. Attention, linear attention, state-space models, and test-time training can all be placed in this design space. The framework is useful because it turns architecture design into explicit choices: what counts as memory, how it is written, how it is regularized, and how it is read. It also helps explain why techniques such as delta-rule updates, gating, and decay improve recall. The limitation is abstraction. A promising design still needs efficient kernels, stable optimization, and benchmark evidence. Use MIRAS to reason about a new memory layer and to compare families fairly. Do not treat a framework-level argument as a performance guarantee.

**Use it when:** You are comparing or designing memory-centric sequence layers and want a structured design space.

**Avoid it when:** You need an implementation-ready layer or deployment guidance; choose a concrete architecture with available kernels.

**See also:** [Test-Time Training Layer](#test-time-training-layer), [Titans](#titans), [Linear Attention](#linear-attention)

**Sources:** Behrouz et al., *It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization* (2025), the MIRAS framework paper.

---

<a id="nested-learning"></a>
### Nested Learning

**Family:** Theory › Multi-level optimization  
**Maturity:** Research  
**Covers:** Nested Learning, nested optimization, continual-learning paradigm, multi-level update dynamics

**What it does:** Treats a model as a set of nested optimization problems that update at different time scales. Inner levels adapt quickly to the current context, while outer levels change more slowly during training or long-term adaptation.

**Improves:** A framework for continual learning and long-horizon adaptation. Nested Learning suggests how fast context memory and slower parameter memory can be designed together instead of bolted on separately.

**Makes worse:** The paradigm is broad and research-stage. It does not by itself provide efficient kernels, stable update rules, or clear safety guarantees for models that keep changing after deployment.

**Pros:**
- Gives a principled view of memory and learning across time scales.
- Motivates architectures that adapt during use without full retraining.
- Connects inner-loop test-time updates to outer-loop training.

**Cons:**
- High-level; concrete architectures still need to be built and tested.
- Continual updates can cause drift and make evaluation harder.
- Limited production evidence and tooling.

**Full description:** Nested Learning proposes that a neural system can be organized as nested optimization processes. An inner process might update a fast memory or state using the current context, while an outer process updates shared parameters over a longer horizon. Each level has its own objective, update frequency, and memory. This view is closer to how biological systems combine fast working memory with slower learning, and it offers a way to think about continual learning without treating training and inference as completely separate. The framework is closely related to test-time training, fast-weight memory, and streaming adaptation. Its practical value is as a design guide: decide which information should update quickly, which should persist, and how the levels interact. The risks are instability, evaluation drift, and the difficulty of auditing a model that changes after deployment. Use Nested Learning as a research map, not as a turnkey production recipe.

**Use it when:** You are designing a system that must adapt across multiple time scales or researching continual learning.

**Avoid it when:** You need a stable, deterministic model with a simple evaluation story; use standard training and explicit external memory.

**See also:** [Test-Time Training Layer](#test-time-training-layer), [MIRAS](#miras), [Titans](#titans)

**Sources:** Google Research, *Introducing Nested Learning: A New ML Paradigm for Continual Learning* (2025); related work on test-time training and fast-weight memory.

---

<a id="xlstm"></a>
### xLSTM

**Family:** Architecture › Extended recurrent models  
**Maturity:** Research  
**Covers:** xLSTM, Extended Long Short-Term Memory, sLSTM, mLSTM, scalar-matrix LSTM blocks

**What it does:** Modernizes the LSTM with exponential gating and two block types: scalar-memory LSTM blocks for precise state tracking and matrix-memory LSTM blocks for storing more associations in parallel. It also uses modern normalization and residual training practices.

**Improves:** Long-sequence modeling and in-context recall compared with traditional LSTMs, while keeping recurrent inference with constant memory. The matrix-memory variant adds associative capacity that older LSTMs lacked.

**Makes worse:** Training parallelization is harder than for attention, and the recurrent state still limits exact recall over very long contexts. The architecture is newer, with fewer kernels and production deployments than Transformers.

**Pros:**
- Brings gating and memory capacity closer to modern sequence models.
- Keeps inference memory constant during recurrent generation.
- Two block types cover precise counting and associative recall patterns.

**Cons:**
- Less parallel training and less mature tooling than attention.
- Fixed state capacity is still a limit.
- Limited independent evidence outside research benchmarks.

**Full description:** xLSTM revisits the long short-term memory network with lessons from modern deep learning. Traditional LSTMs use bounded sigmoid gates and scalar cell states, which limit how long they can preserve information and how much they can store. xLSTM adds exponential gating, which lets memory gates grow or shrink more sharply. It defines an sLSTM block for scalar memory and precise state tracking, and an mLSTM block with a matrix memory and outer-product updates for associative recall. Normalization and residual connections help train deeper stacks. The mLSTM can be parallelized in a chunkwise manner, while the sLSTM remains more sequential. xLSTM is an important bridge between classic recurrence and modern linear-time architectures. Its trade-offs are familiar: efficient recurrent inference, but less training parallelism and weaker exact recall than full attention. Use it when a recurrent inductive bias or constant-memory decoding is valuable and you can validate the newer kernels.

**Use it when:** You want a modern LSTM-family model for long sequential data or streaming inference with constant memory.

**Avoid it when:** You need mature large-scale tooling or exact long-range retrieval; use attention or a hybrid.

**See also:** [RWKV](#rwkv), [Mamba](#mamba), [Gated Linear Attention](#gated-linear-attention)

**Sources:** Beck et al., *xLSTM: Extended Long Short-Term Memory* (2024).

---

<a id="liquid-neural-network"></a>
### Liquid Neural Network

**Family:** Architecture › Continuous-time recurrent model  
**Maturity:** Research  
**Covers:** Liquid Neural Network, continuous-time RNN, Neural ODE connection, liquid time-constant network

**What it does:** Uses continuous-time dynamics whose time constants depend on the input. The hidden state evolves according to learned differential equations, allowing the network to adapt its response speed to the data rather than updating on a fixed discrete clock.

**Improves:** Modeling irregularly sampled sequences, control signals, and systems with time-varying dynamics. The continuous-time view can use fewer units for some temporal tasks and gives a compact adaptive state.

**Makes worse:** ODE-style inference is more expensive and harder to stabilize than a standard discrete recurrence. Training and numerical integration add complexity, and the full Neural ODE entry belongs to the scientific computing and dynamical-systems file.

**Pros:**
- Natural fit for irregular time steps and continuous signals.
- Input-dependent time constants allow adaptive temporal behavior.
- Compact state compared with some discrete recurrent models.

**Cons:**
- Requires numerical solvers and careful stability control.
- Slower and harder to scale than standard recurrent or attention layers.
- Fewer mature kernels and production examples.

**Full description:** A continuous-time recurrent neural network defines the hidden state with a differential equation rather than a fixed step update. A liquid neural network makes the time constants of that equation depend on the input, so the system can react quickly to some signals and slowly to others. This is useful in control, robotics, and irregular sensor streams where the interval between measurements varies. The neural ODE entry in the scientific computing file covers the broader family; here the focus is the input-adaptive recurrent use. Training usually requires a numerical ODE solver or an efficient approximation, and inference must integrate the dynamics for the required horizon. That makes liquid networks harder to tune than a discrete LSTM or state-space layer. Their strength is a compact, adaptive temporal model for physical signals. For text or general long-context work, state-space models and attention are usually stronger and better supported.

**Use it when:** You are modeling irregular time series, control, or physical dynamics where adaptive time constants matter.

**Avoid it when:** You need cheap, well-supported text or long-context modeling; choose an SSM, linear attention, or Transformer instead.

**See also:** [State-Space Model](#state-space-model), [xLSTM](#xlstm), [Gated Linear Attention](#gated-linear-attention); LSTM in the recurrent models file

**Sources:** Chen et al., *Neural Ordinary Differential Equations* (2018); Hasani et al., *Liquid Time-constant Networks* (2021).

---

<a id="mixture-of-experts"></a>
### Mixture of Experts (MoE)

**Family:** Architecture › Conditional computation  
**Maturity:** Established  
**Covers:** Mixture of Experts (MoE), sparse MoE, dense MoE, expert parallelism (systems view in the kernels and serving file)

**What it does:** Replaces a dense feed-forward layer with several expert networks and a router. A sparse MoE activates only a few experts per token, while a dense MoE combines many or all experts. Total parameter count grows while per-token compute stays controlled.

**Improves:** Model capacity per unit of inference compute. Sparse MoE models can store many more parameters than a dense model of similar compute budget and often improve quality at scale.

**Makes worse:** Memory use grows with total expert parameters, even though only some experts run per token. Routing adds load-balancing challenges, communication overhead in distributed training, and harder fine-tuning and quantization.

**Pros:**
- More capacity without a proportional increase in per-token FLOPs.
- Sparse routing can improve quality at a fixed compute budget.
- Experts can specialize in different patterns, languages, or domains.

**Cons:**
- All experts usually need to fit in memory across devices.
- Routing can collapse, overload some experts, or waste capacity.
- Distributed training and serving are more complex than for dense models.

**Full description:** A mixture of experts replaces one feed-forward network with multiple expert networks plus a router. In a sparse MoE, the router scores experts for each token and sends the token to the top few. The selected experts process the token, and their outputs are combined by router weights. In a dense MoE, many or all experts contribute, which costs more per token. The main appeal is decoupling parameter count from inference FLOPs: a model may hold billions of expert parameters while activating a fraction of them for each token. That helps quality at scale but creates systems problems. All experts must be stored somewhere, so memory is high; routing must be balanced or a few experts receive most tokens; and expert parallelism adds all-to-all communication across devices. MoE also complicates fine-tuning, quantization, and evaluation because different inputs use different parameter subsets. Use MoE when compute efficiency and capacity matter more than memory simplicity. Measure active and total parameters, expert load, and serving cost.

**Use it when:** You need high model capacity under per-token compute limits and can operate a high-memory, distributed serving stack.

**Avoid it when:** Memory is tight, traffic is small, or you need the simplest possible training and deployment; use a dense model.

**See also:** [MoE Routing](#moe-routing), [Expert Choice Routing](#expert-choice-routing), [MoE Load Balancing](#moe-load-balancing)

**Sources:** Jacobs et al., *Adaptive Mixtures of Local Experts* (1991); Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer* (2017); Fedus et al., *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity* (2022).

---

<a id="moe-routing"></a>
### MoE Routing

**Family:** Conditional computation › Router design  
**Maturity:** Established  
**Covers:** Top-1 Routing, Top-2 Routing, Top-k Routing, Token Choice Routing, Noisy Top-k Routing

**What it does:** Scores each token against the experts and selects the highest-scoring experts. Top-1 sends a token to one expert, top-2 to two, and top-k to k. Noisy top-k adds noise during training to encourage exploration and balance; token choice routing means tokens select their experts.

**Improves:** Control over the cost-quality trade-off and training stability. Higher k increases capacity and gradient flow but also compute; noise can prevent early routing collapse.

**Makes worse:** Routing decisions are discrete, which complicates gradients and can cause unstable assignments. Token-choice routing can overload popular experts, and the router can collapse onto a few experts without extra losses or constraints.

**Pros:**
- Top-k values give a simple knob for compute versus quality.
- Noisy routing helps exploration during early training.
- Token-choice routing is straightforward to implement and scale.

**Cons:**
- Discrete expert selection needs carefully designed training signals.
- Popular experts can receive too many tokens.
- Top-k combines more experts and raises per-token compute.

**Full description:** A token-choice router computes a logit for each token-expert pair and selects the top k experts. In top-1, each token uses one expert; top-2 and top-k use more. The router's weights combine the selected expert outputs. Because the selection is non-differentiable, gradients usually reach the router through the selected weights and through auxiliary balancing losses. Noisy top-k routing adds learnable Gaussian noise to the logits during training so tokens explore experts instead of committing to an early arbitrary choice. The challenge is balance: if one expert becomes slightly better, it receives more tokens, trains faster, and attracts even more tokens. That collapse wastes parameters and can overload devices. Load-balancing losses, capacity limits, or expert-choice routing address the problem. Token-choice routing is simple and remains the most common design. Tune k, noise, and balancing strength together, and monitor per-expert token counts during training and serving.

**Use it when:** You need a simple per-token router and can tune k, noise, and load-balancing controls.

**Avoid it when:** Load imbalance would starve compute or you cannot support all-to-all communication; consider [Expert Choice Routing](#expert-choice-routing) or a dense model.

**See also:** [Mixture of Experts](#mixture-of-experts), [Expert Choice Routing](#expert-choice-routing), [MoE Load Balancing](#moe-load-balancing)

**Sources:** Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer* (2017); Fedus et al., *Switch Transformers* (2022); Lepikhin et al., *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding* (2021).

---

<a id="expert-choice-routing"></a>
### Expert Choice Routing

**Family:** Conditional computation › Router design  
**Maturity:** Research  
**Covers:** Expert Choice Routing, expert-choice routing, experts select tokens

**What it does:** Lets each expert choose the top tokens assigned to it, instead of each token choosing its experts. Each expert receives a fixed capacity of tokens, which makes load balance a property of the routing rule.

**Improves:** Load balance without a separate balancing loss, and predictable per-expert compute. It can also make better use of the available expert capacity in the original experiments.

**Makes worse:** Because experts pick tokens rather than tokens picking experts, different tokens may receive different numbers of experts, or none. This can complicate batching, causality in autoregressive models, and fine-grained control over per-token compute.

**Pros:**
- Naturally balances tokens across experts.
- Fixed expert capacity simplifies compute budgeting.
- Can improve pretraining efficiency in research settings.

**Cons:**
- Token coverage is uneven; some tokens may be dropped or processed more times.
- Causes and caching are harder for causal language modeling.
- Less common in production stacks than token-choice routing.

**Full description:** Expert choice routing flips the assignment direction. Each expert scores all tokens in a batch and selects the top tokens up to its capacity. This guarantees that every expert gets the same number of tokens, so load balance does not depend on a soft auxiliary loss. The total compute is predictable. The flip side is uneven per-token treatment: a token can be chosen by several experts or by none, and batching selected tokens for each expert can be complex, particularly for autoregressive language models where tokens must be processed in causal order. Research implementations have shown strong pretraining efficiency. Production MoE models more often use token-choice routing with load-balancing losses because it fits causal serving and standard kernels. Expert choice is a useful option when predictable expert load matters more than uniform token coverage. Check token dropout, causal masking, and serving latency carefully.

**Use it when:** You need fixed per-expert load and are training a non-causal or carefully engineered model where uneven token coverage is acceptable.

**Avoid it when:** Every token must receive reliable processing in an autoregressive production service; use token-choice routing with load balancing.

**See also:** [MoE Routing](#moe-routing), [MoE Load Balancing](#moe-load-balancing), [Mixture of Experts](#mixture-of-experts)

**Sources:** Zhou et al., *Mixture-of-Experts with Expert Choice Routing* (2022).

---

<a id="shared-and-routed-experts"></a>
### Shared and Routed Experts

**Family:** Conditional computation › Expert roles  
**Maturity:** Specialized  
**Covers:** Shared Expert, Routed Expert, fine-grained experts, shared expert isolation

**What it does:** Separates always-on shared experts from routed experts selected per token. The shared experts process general patterns for every token, while routed experts provide specialized capacity selected by the router.

**Improves:** Stability and knowledge sharing, and can reduce redundancy among routed experts. Shared experts carry common information while routed experts specialize, which improves parameter efficiency in models such as DeepSeekMoE.

**Makes worse:** Every token pays the cost of the shared experts, and the split adds another design choice: how many shared experts and how large they should be. Routing can still imbalance the remaining experts.

**Pros:**
- Shared experts provide a stable baseline for every token.
- Routed experts can specialize instead of duplicating common transformations.
- Fine-grained experts allow more flexible capacity allocation.

**Cons:**
- Shared experts add fixed per-token compute.
- Choosing shared versus routed capacity needs tuning.
- Still needs balancing and monitoring for the routed experts.

**Full description:** In a basic MoE, every expert is routed and no expert is guaranteed to run. Shared-expert designs add one or more experts that process every token, plus a set of routed experts chosen by the router. The shared experts learn common patterns that all tokens need, while routed experts focus on specialized knowledge. DeepSeekMoE combined shared experts with fine-grained routed experts, splitting experts into smaller pieces so the router can compose more precise combinations. This can reduce redundant knowledge across experts and improve parameter efficiency. The cost is that the shared path always runs, so per-token compute is higher than with routed experts alone. The design also adds hyperparameters: the number and width of shared experts and the granularity of routed experts. Shared and routed experts are not a replacement for load balancing. Monitor routed expert usage and total active parameters, and compare against a standard MoE with the same active compute budget. Use the split when you want stable common processing plus flexible specialization.

**Use it when:** You want routed experts to specialize without duplicating common knowledge, and you can afford an always-on shared path.

**Avoid it when:** Per-token compute is extremely tight or a simple MoE already trains stably; start with standard routing and balancing.

**See also:** [Mixture of Experts](#mixture-of-experts), [Expert Specialization](#expert-specialization), [MoE Routing](#moe-routing)

**Sources:** Dai et al., *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models* (2024); Shazeer et al., *Outrageously Large Neural Networks* (2017).

---

<a id="hierarchical-and-layer-wise-moe"></a>
### Hierarchical and Layer-Wise MoE

**Family:** Conditional computation › MoE placement  
**Maturity:** Specialized  
**Covers:** Hierarchical MoE, layer-wise MoE, expert groups, PR-MoE

**What it does:** Organizes MoE routing in stages or places it in selected layers. Hierarchical MoE can choose an expert group before choosing experts inside it; layer-wise MoE keeps some layers dense and makes only certain layers sparse.

**Improves:** Control over compute, memory, and routing complexity. Hierarchical routing can reduce the number of experts scored at once, and layer-wise placement can put MoE capacity where it helps most while limiting communication overhead.

**Makes worse:** Hierarchical routing adds a second routing decision that can be unstable or misaligned, and layer-wise sparsity requires choosing which layers benefit from experts. Poor placement wastes memory or gives little quality gain.

**Pros:**
- Hierarchical routing can make very large expert pools easier to search.
- Layer-wise MoE limits expert communication to selected layers.
- Placement can target the layers where extra capacity matters most.

**Cons:**
- More architecture choices to tune.
- Two-level routing can compound errors and balancing problems.
- Sparse layers still require all expert weights to be stored.

**Full description:** MoE does not have to be uniform. Hierarchical MoE groups experts and routes first to a group and then to experts within it, reducing the number of candidates compared while scaling to large expert pools. Layer-wise MoE, sometimes called sparse-layer MoE, leaves some layers dense and replaces only selected feed-forward layers with experts. DeepSpeed-MoE's PR-MoE is an example that mixes dense and sparse layers. The motivation is that not every layer needs the same capacity or incurs the same communication cost. Putting experts in a few layers can capture most of the benefit while simplifying the rest of the network. The challenge is tuning placement and group structure. A hierarchical router introduces another source of collapse, and sparse layers still require all experts to be resident even if only a few run. Use layer-wise placement when communication or serving simplicity matters; use hierarchical routing only if the expert pool is large enough to justify the extra router.

**Use it when:** You need to scale experts beyond a flat router or limit MoE communication to selected layers.

**Avoid it when:** A single-level MoE already fits memory and performs well; added hierarchy or placement tuning may not pay off.

**See also:** [Mixture of Experts](#mixture-of-experts), [MoE Routing](#moe-routing), [Expert Capacity and Capacity Factor](#expert-capacity-and-capacity-factor)

**Sources:** Shazeer et al., *Outrageously Large Neural Networks* (2017); Rajbhandari et al., *DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale* (2022).

---

<a id="expert-capacity-and-capacity-factor"></a>
### Expert Capacity and Capacity Factor

**Family:** Conditional computation › MoE execution limits  
**Maturity:** Established  
**Covers:** Expert Capacity, Capacity Factor, token dropping in MoE, expert buffer capacity

**What it does:** Sets a maximum number of tokens that each expert can process in one batch. The capacity factor is a multiplier over the expected average load, giving experts extra room when routing is uneven; tokens beyond capacity are dropped or passed through a residual path.

**Improves:** Predictable compute and memory per expert, which is necessary when experts are distributed across devices. A capacity factor above one absorbs some imbalance without dropping tokens.

**Makes worse:** Too-small capacity drops useful tokens and weakens gradients; too-large capacity wastes memory and compute on padding. Capacity limits only bound per-batch loss; they do not fix long-term routing collapse.

**Pros:**
- Makes expert compute and memory budgets predictable.
- Capacity factor gives a simple knob for handling imbalance.
- Enables fixed-size buffers for efficient distributed execution.

**Cons:**
- Dropped tokens lose expert processing and can hurt quality.
- Over-allocation wastes memory and hardware utilization.
- Interacts with batch size and sequence packing, so tuning is workload-specific.

**Full description:** In a sparse MoE, an expert may receive more tokens than planned if the router is imbalanced. Expert capacity defines the maximum number of token slots per expert per batch. It is usually set as the average number of tokens per expert multiplied by a capacity factor. With a factor of 1.25, for example, an expert can accept 25 percent more than the average expected load. Tokens beyond capacity are dropped from that expert, often with their router weight removed, which is why capacity affects both compute and quality. Some implementations use a residual pass-through so a skipped token still reaches the next layer. Capacity is a practical necessity for fixed-shape kernels and distributed buffers. However, it is not a substitute for good load balancing: if routing collapses over many batches, capacity only limits the damage. Monitor dropped-token rate, expert utilization, and quality under different batch sizes. With sequence packing or variable traffic, fixed capacity settings may transfer poorly from training to serving.

**Use it when:** You are deploying or training sparse MoE with fixed-size expert buffers and need predictable per-expert work.

**Avoid it when:** Drops would remove rare but important tokens; improve load balancing or use expert-choice routing instead of relying on tight capacity.

**See also:** [Mixture of Experts](#mixture-of-experts), [MoE Load Balancing](#moe-load-balancing), [MoE Routing](#moe-routing)

**Sources:** Lepikhin et al., *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding* (2021); Fedus et al., *Switch Transformers* (2022).

---

<a id="moe-load-balancing"></a>
### MoE Load Balancing

**Family:** Conditional computation › Router regularization  
**Maturity:** Established  
**Covers:** Load-Balancing Loss, Router Z-Loss, Auxiliary-Free Load Balancing, auxiliary loss in MoE

**What it does:** Adds training signals or routing rules that encourage tokens to spread across experts. A load-balancing loss penalizes uneven expert usage, a router z-loss keeps router logits small for stability, and auxiliary-free methods adjust routing biases instead of adding a large auxiliary gradient.

**Improves:** Expert utilization and training stability. Balanced routing uses the full parameter budget and avoids sending most tokens to a handful of experts.

**Makes worse:** Auxiliary losses can trade off against the main language-modeling loss and need a weight that varies by scale. Z-loss adds another term, and auxiliary-free schemes may need more careful routing updates. Balancing does not guarantee that experts learn distinct functions.

**Pros:**
- Prevents expert collapse and wasted capacity.
- Z-loss reduces extreme router logits that destabilize training.
- Auxiliary-free balancing avoids polluting the main objective with a large auxiliary gradient.

**Cons:**
- Loss weights are scale-sensitive and need tuning.
- Balanced load can be achieved with experts that are still functionally redundant.
- Different balancing methods can behave differently under fine-tuning or traffic shifts.

**Full description:** MoE routers tend to collapse: a small early advantage makes one expert receive more tokens, train faster, and attract even more tokens. Load-balancing methods counter this. The classic auxiliary loss multiplies the fraction of tokens routed to each expert by the fraction of router probability assigned to it and penalizes the sum, encouraging both uniform assignment and uniform probability. Router z-loss penalizes large logits to keep the router numerically stable, especially in low-precision training. Auxiliary-free load balancing, used in DeepSeek-V3, adjusts per-expert bias terms when choosing experts rather than adding an auxiliary loss to the main objective. No single method is best for every scale. You must tune the balancing strength against quality, monitor per-expert load and dropped tokens, and check that the router still has meaningful preferences. A perfectly uniform router can be a sign that experts are not being used to specialize. Evaluate load, stability, and task quality together.

**Use it when:** You are training a sparse MoE and need to prevent expert collapse and router instability.

**Avoid it when:** You use dense experts or expert-choice routing that already fixes load; unnecessary balancing terms may hurt the main objective.

**See also:** [MoE Routing](#moe-routing), [Expert Capacity and Capacity Factor](#expert-capacity-and-capacity-factor), [Expert Specialization](#expert-specialization)

**Sources:** Shazeer et al., *Outrageously Large Neural Networks* (2017); Zoph et al., *ST-MoE: Designing Stable and Transferable Sparse Expert Models* (2022); Wang et al., *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts* (2024).

---

<a id="expert-specialization"></a>
### Expert Specialization

**Family:** Conditional computation › MoE behavior  
**Maturity:** Specialized  
**Covers:** Expert Specialization, expert specialization in MoE, routed expert roles

**What it does:** Describes how different experts learn to handle different tokens, patterns, domains, or features. A router sends related inputs to the same experts, so those experts receive different training distributions and can develop distinct roles.

**Improves:** Parameter efficiency and interpretability when experts genuinely specialize. Fine-grained experts and shared experts can make specialization sharper and reduce redundant capacity.

**Makes worse:** Specialization is not guaranteed; experts may learn redundant functions or split by superficial token features such as language or formatting rather than meaningful knowledge. It can also make routing fragile when input distributions shift, and it complicates pruning and quantization because different experts have different sensitivities.

**Pros:**
- Can divide knowledge across experts efficiently.
- Sharp specialization makes expert behavior easier to analyze.
- Fine-grained experts can compose more precise functions.

**Cons:**
- Balanced load does not prove meaningful specialization.
- Experts may overfit to superficial routing cues.
- Domain shift can leave some experts underused or misapplied.

**Full description:** Expert specialization is the hope behind sparse MoE: different experts learn different things. When a router sends a token to a subset of experts, those experts see different distributions and gradients. Over training, some experts may specialize by language, syntax, topic, or low-level pattern. DeepSeekMoE and similar work use fine-grained experts and shared experts to encourage sharper specialization without duplicating common transformations. However, specialization is an observed property, not a guaranteed one. Without good balancing and enough data, experts may become redundant or split by simple token features that do not correspond to useful skills. Routing behavior can also drift under distribution shift, sending inputs to experts that were not trained for them. Interpretability work can examine expert affinity, activation similarity, and ablation effects to test what experts actually do. Do not assume that a balanced router produces clean domain experts. Measure specialization by expert ablation, clustering of routed tokens, and behavior under domain shift.

**Use it when:** You want to analyze or design MoE capacity so different experts handle genuinely different patterns.

**Avoid it when:** You need guaranteed uniform behavior or cannot validate expert roles; a dense model is simpler and more predictable.

**See also:** [Shared and Routed Experts](#shared-and-routed-experts), [MoE Routing](#moe-routing), [Expert Pruning, Merging, and Replication](#expert-pruning-merging-and-replication)

**Sources:** Dai et al., *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models* (2024); Shazeer et al., *Outrageously Large Neural Networks* (2017).

---

<a id="expert-pruning-merging-and-replication"></a>
### Expert Pruning, Merging, and Replication

**Family:** Conditional computation › MoE model operations  
**Maturity:** Research  
**Covers:** Expert Pruning, Expert Merging, Expert Replication, MoE expert consolidation

**What it does:** Changes an MoE's expert set after or during training. Pruning removes low-utility experts, merging combines experts with similar functions, and replication duplicates heavily used experts across devices or slots to reduce communication and overload.

**Improves:** Serving efficiency, memory footprint, and load handling. Pruning and merging can shrink a large trained MoE; replication addresses hot experts that create bottlenecks without dropping their work.

**Makes worse:** Pruning can remove rare capabilities that matter for some inputs, and merging can blur distinct expert functions. Replication increases memory use and can reduce specialization over time if replicas diverge during fine-tuning.

**Pros:**
- Pruning and merging can reduce memory and inference cost.
- Replication relieves hot-expert bottlenecks without changing routing behavior immediately.
- Expert-level operations give a coarse pruning unit that can be easier to verify than weight-level pruning.

**Cons:**
- Utility estimates on a calibration set may miss rare experts.
- Merging requires a measure of functional similarity and can lose detail.
- Replicated experts add memory and synchronization complexity.

**Full description:** MoE models have a new unit of compression and deployment: the expert. Expert pruning removes experts that receive few tokens or contribute little on a calibration set. Expert merging combines similar experts, for example by averaging or merging their weights, so several experts become one. Expert replication copies a popular expert into additional slots or across devices so its tokens can be processed in parallel and communication is reduced. These operations are attractive because they work at a coarse granularity. They are also risky. A rarely used expert may hold critical knowledge for a rare language or domain, and a calibration set can hide that loss. Merging can destroy distinctions that the router relied on. Replication adds memory and may reduce effective specialization if replicas are fine-tuned separately. Evaluate expert operations with targeted capability tests, not only average validation loss. Track per-expert token counts, ablations, and latency after deployment. Expert-level changes are one reason MoE serving tooling is more complex than dense-model serving.

**Use it when:** You need to shrink, consolidate, or balance a trained MoE and can validate the affected capabilities.

**Avoid it when:** You cannot test rare-domain behavior or need maximum knowledge retention; keep the full expert set.

**See also:** [Expert Specialization](#expert-specialization), [Mixture of Experts](#mixture-of-experts), [MoE Routing](#moe-routing)

**Sources:** Fedus et al., *Switch Transformers* (2022); Rajbhandari et al., *DeepSpeed-MoE* (2022); general model-compression survey literature on pruning and merging.

---

<a id="conditional-ffn"></a>
### Conditional FFN

**Family:** Conditional computation › Feed-forward routing  
**Maturity:** Established  
**Covers:** Conditional FFN, conditional feed-forward network, routed feed-forward layer

**What it does:** Chooses among feed-forward transformations based on the input. A small router selects one or more feed-forward experts, so different tokens or examples receive different nonlinear transformations.

**Improves:** Capacity and specialization without running every feed-forward network for every token. It is the feed-forward core of most sparse MoE designs.

**Makes worse:** Routing adds discrete decisions, load imbalance, and memory for unused paths. Conditional computation also makes the layer harder to profile because different batches exercise different parameters.

**Pros:**
- Increases parameter capacity with limited per-token FLOPs.
- Can specialize feed-forward computation to different inputs.
- Fits naturally into a Transformer block as an expert layer.

**Cons:**
- Router instability and load imbalance must be managed.
- Memory holds all candidate paths even when only some run.
- Serving latency varies with routing patterns and expert placement.

**Full description:** A standard Transformer feed-forward network applies the same two-layer transformation to every token. A conditional FFN replaces it with several feed-forward experts and a router that chooses which ones process each token. This is the basic building block of sparse MoE. The router might select one expert per token (top-1), several experts (top-k), or use a more structured scheme. Because each token runs only the selected experts, total compute per token can stay near that of a single dense FFN while parameter count grows. The price is conditional control flow: gradients must reach the router, experts must be balanced, and all expert weights must be stored. Conditional FFNs also complicate quantized kernels and serving because different requests hit different experts. Use them when extra feed-forward capacity is valuable and you can monitor routing, memory, and expert load. For small models or memory-constrained devices, a dense FFN is often the better trade-off.

**Use it when:** You want to expand feed-forward capacity without raising per-token compute, and can manage routing and memory.

**Avoid it when:** Memory or serving simplicity dominates; use a dense feed-forward network.

**See also:** [Mixture of Experts](#mixture-of-experts), [MoE Routing](#moe-routing), [Conditional Routing Across Models](#conditional-routing-across-models)

**Sources:** Shazeer et al., *Outrageously Large Neural Networks* (2017); Fedus et al., *Switch Transformers* (2022).

---

<a id="adaptive-computation-time"></a>
### Adaptive Computation Time (ACT)

**Family:** Conditional computation › Adaptive depth  
**Maturity:** Research  
**Covers:** Adaptive Computation Time (ACT), Universal Transformer Halting, pondering, learned halting

**What it does:** Lets a recurrent or weight-shared model decide how many computation steps to apply to each input or token. A halting unit produces a probability at each step, and computation stops when the cumulative probability crosses a threshold.

**Improves:** Compute allocation: easy inputs can stop early while difficult ones receive more steps. In the Universal Transformer, per-token halting adds adaptive depth without separate weights for every step.

**Makes worse:** Halting decisions are discrete and need a differentiable relaxation or a careful gradient estimator. The model can learn to halt too early or too late, and variable per-token stopping complicates batching and hardware utilization.

**Pros:**
- Allocates more compute to harder inputs.
- Works with weight-shared or recurrent-depth models.
- Can reduce average compute when many examples are easy.

**Cons:**
- Halting is hard to train reliably.
- Irregular per-token stopping reduces parallel efficiency.
- Adds hyperparameters such as the halting threshold and a ponder-cost penalty.

**Full description:** Adaptive Computation Time gives a network a learned stopping rule. At each recurrent step, a halting unit outputs a scalar in [0, 1]. The network accumulates the halting probability; when the sum passes a threshold, that position stops updating. A remainder term keeps the computation differentiable, and a ponder-cost penalty discourages using more steps than necessary. Universal Transformers apply this idea across depth, letting each token halt at a different layer. The appeal is input-dependent compute: not every token needs the same effort. The difficulty is implementation. Per-token stopping creates ragged batches and lowers hardware utilization, and the halting unit can collapse to always-early or always-late behavior without careful tuning. ACT is useful for research on adaptive depth and for settings where average compute matters more than predictable latency. For production Transformers, fixed depth or simpler early-exit schemes are usually easier to optimize and serve.

**Use it when:** You are training a recurrent-depth model and want per-example compute to adapt to difficulty.

**Avoid it when:** Predictable low latency and uniform batching matter; use fixed depth or a well-engineered [Early Exit and Adaptive Depth](#early-exit-and-adaptive-depth) scheme.

**See also:** [Universal Transformer](#universal-transformer), [Early Exit and Adaptive Depth](#early-exit-and-adaptive-depth), [Token-Adaptive Compute](#token-adaptive-compute)

**Sources:** Graves, *Adaptive Computation Time for Recurrent Neural Networks* (2016); Dehghani et al., *Universal Transformers* (2019).

---

<a id="early-exit-and-adaptive-depth"></a>
### Early Exit and Adaptive Depth

**Family:** Conditional computation › Inference depth  
**Maturity:** Research  
**Covers:** Early Exit, Depth-Adaptive Inference, adaptive-depth inference, BranchyNet-style exits

**What it does:** Attaches prediction heads to intermediate layers and lets an input leave the network when an early prediction is confident enough. Depth-adaptive inference chooses the exit depth per example or per batch.

**Improves:** Average inference cost and latency for easy inputs, because they do not need the full network. It can also provide a natural confidence signal when the early head is calibrated.

**Makes worse:** Early exits can be wrong, especially on hard or out-of-distribution inputs. Variable exit depths create irregular batching, complicate distributed serving, and make latency less predictable; calibration of the exit criterion is critical.

**Pros:**
- Saves compute on inputs that are easy to classify or predict.
- Can be added to many feed-forward or Transformer stacks.
- Gives a trade-off knob between speed and accuracy.

**Cons:**
- Confident early predictions can still be wrong.
- Ragged exit depths reduce hardware efficiency and complicate scheduling.
- Requires trained exit heads and a reliable confidence threshold.

**Full description:** Early-exit networks add classifiers or predictors at intermediate layers. During inference, if the current head's confidence or entropy meets a threshold, the input is returned immediately; otherwise it continues to deeper layers. BranchyNet popularized this pattern for vision, and similar ideas have been applied to language models with learned or confidence-based exit criteria. Depth-adaptive inference generalizes the idea: different examples or tokens use different amounts of the stack. The main benefit is average compute savings when many inputs are easy. The main risk is that a model can be confidently wrong at an intermediate layer, especially under distribution shift. Serving is also harder because requests leave at different depths, creating uneven batches and making tail latency difficult to bound. Use early exit when some inputs are reliably easy and you can calibrate the exit policy on held-out data. Measure accuracy at each exit, calibration, and tail latency, not only average speedup.

**Use it when:** You have a workload with many easy inputs and can calibrate exit confidence and serve variable depths efficiently.

**Avoid it when:** Errors are costly or batch uniformity is essential; run the full model or use a separate lightweight router with clear evaluation.

**See also:** [Adaptive Computation Time](#adaptive-computation-time), [Token-Adaptive Compute](#token-adaptive-compute), [LayerDrop](#layerdrop)

**Sources:** Teerapittayanon et al., *BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks* (2016); Schuster et al., *Confident Adaptive Language Modeling* (2022).

---

<a id="token-adaptive-compute"></a>
### Token-Adaptive Compute

**Family:** Conditional computation › Per-token budgeting  
**Maturity:** Research  
**Covers:** Token-Adaptive Compute, per-token adaptive computation, Mixture-of-Depths routing

**What it does:** Allocates different amounts of computation to different tokens within one sequence. A router can skip tokens from a layer, send only selected tokens through extra blocks, or cap the number of tokens processed at deeper layers.

**Improves:** Compute efficiency on mixed sequences where many tokens are predictable and a few carry important information. Mixture-of-Depths and similar methods keep a fixed compute budget while choosing which tokens use capacity.

**Makes worse:** Token selection adds routing complexity and can drop information from tokens that seemed unimportant early. Sparse token paths create irregular computation that is hard to map to dense hardware, and causal or sequence-level dependencies can make selection unstable.

**Pros:**
- Concentrates compute on information-rich tokens.
- Keeps total compute predictable when a fixed token budget is enforced.
- Can be combined with MoE or depth scaling.

**Cons:**
- Early routing mistakes can remove needed information.
- Irregular token sets reduce hardware efficiency.
- Training signals for token selection are difficult to design.

**Full description:** Most Transformers spend the same compute on every token and every layer. Token-adaptive compute changes that assumption. A lightweight router can decide which tokens pass through a block, which skip it, or how many layers each token receives. Mixture-of-Depths, for example, selects a fixed fraction of tokens to pass through a Transformer block while letting the rest use the residual path. This keeps the total compute budget controlled while adding capacity where it may matter more. The idea is appealing for long sequences with redundant tokens such as filler text or repeated code. The difficulty is that token importance is not known in advance, and a token that looks uninformative locally can matter later. Routing also produces irregular token sets that are difficult to batch efficiently on dense accelerators. Use token-adaptive compute as an active research direction. Evaluate on tasks where dropping tokens could matter, and compare measured throughput and tail behavior, not only average FLOPs.

**Use it when:** You are researching efficient Transformers and can validate that skipped tokens do not hurt important tasks.

**Avoid it when:** The workload needs uniform processing or strict latency predictability; use dense layers with a fixed budget.

**See also:** [Early Exit and Adaptive Depth](#early-exit-and-adaptive-depth), [Adaptive Computation Time](#adaptive-computation-time), [Mixture of Experts](#mixture-of-experts)

**Sources:** Raposo et al., *Mixture-of-Depths: Dynamically Allocating Compute in Transformer-Based Language Models* (2024); Graves, *Adaptive Computation Time* (2016).

---

<a id="layerdrop"></a>
### LayerDrop

**Family:** Conditional computation › Training-time depth dropout  
**Maturity:** Specialized  
**Covers:** LayerDrop, structured layer dropout, dropping Transformer layers during training

**What it does:** Randomly drops entire layers during training, so the network learns to function with different subsets of depth. At inference, layers can be skipped for faster execution, or the full stack can be used for best quality.

**Improves:** Robustness to layer removal and enables depth-pruned or anytime inference without retraining every smaller model. It also acts as a regularizer for deep stacks.

**Makes worse:** Training can become noisier and slower to converge if the drop rate is too high. Random layer dropping may remove critical layers, and real speedups require kernels or runtimes that can actually skip layers efficiently.

**Pros:**
- Produces a model that remains usable when some layers are removed.
- Enables a family of smaller, faster inference configurations from one training run.
- Can regularize deep Transformers.

**Cons:**
- Too much dropping weakens training and hurts final quality.
- Skipping layers can create uneven latency and accuracy across inputs.
- Actual serving speedup depends on runtime support.

**Full description:** LayerDrop is a structured form of dropout applied to whole Transformer layers. At each training step, each layer is skipped with some probability, so the model cannot rely on a fixed chain of layers. This encourages redundancy and makes the model robust to depth pruning. After training, you can drop layers to create smaller models or use a learned or fixed schedule for faster inference. LayerDrop differs from weight dropout and from dropping tokens: it removes complete depth steps. The benefit is flexibility from one training run. The costs are optimization noise and the possibility that some important computation is dropped during training. A high drop rate can also force the model to waste capacity on redundant paths. For serving, skipping layers only helps if the runtime supports dynamic depth and batches similar exit depths together. Use LayerDrop when you want depth flexibility or a regularizer for very deep networks. Compare task quality at each retained depth and validate throughput with the real runtime.

**Use it when:** You want one training run to support several depth or latency configurations and can control the drop rate.

**Avoid it when:** You need maximum quality at full depth with a simple training recipe; standard training or a smaller fixed model may be better.

**See also:** [Early Exit and Adaptive Depth](#early-exit-and-adaptive-depth), [Deep Transformer](#deep-transformer), [Universal Transformer](#universal-transformer)

**Sources:** Fan et al., *Reducing Transformer Depth on Demand with Structured Dropout* (2020).

---

<a id="conditional-routing-across-models"></a>
### Conditional Routing Across Models

**Family:** Conditional computation › System-level routing  
**Maturity:** Research  
**Covers:** Conditional Routing Across Models, model routing, LLM routing, difficulty-based model selection

**What it does:** Sends a request to one of several models or model sizes based on a predicted difficulty, task type, cost budget, or confidence score. A small router may run first, or a learned classifier can choose the model directly.

**Improves:** Cost and latency control across a fleet of models. Easy requests use a small model, while hard or high-value requests go to a larger model, often improving average quality per dollar.

**Makes worse:** Router errors send hard requests to weak models or waste large-model calls on easy ones. The router adds latency and needs evaluation data; behavior can drift as models, prompts, or traffic change.

**Pros:**
- Matches model capacity to request difficulty.
- Can reduce cost while preserving quality on high-value cases.
- Works with heterogeneous providers and model families.

**Cons:**
- Router misclassification directly harms quality.
- Adds another model or heuristic to monitor and update.
- Savings depend on traffic mix and price differences.

**Full description:** Model routing treats a set of models as a portfolio. A router examines the prompt, task metadata, or an initial cheap-model response and decides which model should handle it. The simplest routers use rules such as prompt length or task type. Learned routers use preference data or confidence estimates to predict which model will succeed at an acceptable cost. FrugalGPT and RouteLLM are examples of this direction. Routing can substantially lower average cost when many requests are easy, but it introduces a new failure mode: the router can be wrong in both directions. A hard request sent to a small model may produce a confident bad answer, while an easy request sent to a large model wastes money. The router itself adds latency and must be evaluated on held-out traffic. It can also become stale when models are updated or user behavior shifts. Use routing when you have a stable mix of models and can measure quality and cost per request. Keep an escalation path and log routing decisions for audit.

**Use it when:** You operate several models with different costs and can evaluate routing quality on realistic traffic.

**Avoid it when:** A single model meets the budget or errors from misrouting are unacceptable; use one well-tested model with retrieval or prompting improvements.

**See also:** [Expert Choice Routing](#expert-choice-routing), [Mixture of Experts](#mixture-of-experts), [Conditional FFN](#conditional-ffn)

**Sources:** Ong et al., *RouteLLM: Learning to Route LLMs with Preference Data* (2024); Chen et al., *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance* (2023).

---

<a id="mlp-mixer"></a>
### MLP-Mixer

**Family:** Architecture › Token-mixing architectures  
**Maturity:** Research  
**Covers:** MLP-Mixer, Mixer, token-mixing MLP, channel-mixing MLP, all-MLP architecture

**What it does:** Divides an image into patch tokens and alternates two multilayer perceptrons. One mixes information across tokens for each channel, and the other mixes channels within each token. It uses no attention and no convolution.

**Improves:** Gives vision models a simple block built from dense matrix multiplications. It is easy to implement, fits accelerator hardware well, and reaches strong image classification results when it is trained on large datasets.

**Makes worse:** The token-mixing MLP scales quadratically with the number of tokens, so high-resolution inputs become expensive. It also lacks the content-dependent routing of attention and needs strong regularization and large training data to compete with convolutional or attention backbones.

**Pros:**
- Simple architecture with no attention kernels or convolution indexing logic.
- Uses dense matrix operations that are straightforward to optimize on GPUs and TPUs.

**Cons:**
- Token-mixing cost grows quadratically as sequence length increases.
- Less effective than attention when the task needs content-adaptive token interactions.

**Full description:** An MLP-Mixer block splits an image into patches, projects them into token embeddings, and applies LayerNorm before the mixing steps. The token-mixing MLP transposes the token and channel axes and mixes across positions, so tokens exchange information for each channel. The channel-mixing MLP then acts on each token independently and mixes its features. Residual connections join both steps. The network ends with global average pooling and a linear classifier. The design trades the locality bias of a convolution and the adaptive routing of attention for a uniform, simple computation. It works best as a pretrained vision backbone or as a research baseline for comparing attention-free architectures. Measure image quality, pretraining cost, throughput at the target token count, and robustness under distribution shift.

**Use it when:** You want a simple attention-free vision baseline or a backbone with dense, regular operations.

**Avoid it when:** Inputs produce long token sequences, training data is limited, or the task needs content-dependent interactions.

**See also:** [Transformer](#transformer), [FNet](#fnet), [Low-Rank Attention Approximations](#low-rank-attention-approximations); Vision Transformer (file 05)

**Sources:** Tolstikhin et al., *MLP-Mixer: An all-MLP Architecture for Vision* (NeurIPS 2021); Touvron et al., *ResMLP: Feedforward networks for image classification with data-efficient training* (2021).

---

<a id="kolmogorov-arnold-network"></a>
### Kolmogorov–Arnold Network (KAN)

**Family:** Architecture › Learnable activation networks  
**Maturity:** Research  
**Covers:** KAN, Kolmogorov–Arnold Network, Kolmogorov-Arnold Networks, learnable edge functions, B-spline activation, learnable activations on edges

**What it does:** Replaces fixed linear weights and fixed node activations with learnable univariate functions on the edges of the network, often parameterized as splines. Each edge transforms its input through a trainable curve, and nodes sum the incoming values.

**Improves:** Offers a smooth function approximator whose edges can be inspected as one-dimensional curves. In some small-scale studies, the authors report compact networks and interpretable fits on scientific and mathematical tasks.

**Makes worse:** Evaluating and training spline functions adds compute and memory cost. Tooling and large-scale evidence are still limited, so parameter-efficiency and interpretability claims need independent tests against tuned baselines.

**Pros:**
- Learnable edge functions can be plotted and inspected for simple problems.
- Can approximate smooth low-dimensional functions with compact networks in reported experiments.

**Cons:**
- Spline evaluation and optimization cost rise with grid size and batch size.
- Few large-scale replications; it is not a drop-in upgrade for standard MLP or Transformer layers.

**Full description:** A Kolmogorov–Arnold Network builds on the Kolmogorov–Arnold representation theorem, which states that a continuous multivariate function can be represented through sums and compositions of univariate functions. KAN layers place learnable univariate functions on edges instead of learning only scalar weights. The functions are commonly represented with B-splines plus a residual base activation, and the spline grid can be refined during training. This changes where capacity lives: the learned function shape becomes part of the model parameters. It is an active research idea and is not yet a mature replacement for standard layers. Test it on small scientific or symbolic-fitting problems with matched parameter and compute budgets. Measure accuracy, training time, inference cost, and whether edge plots remain meaningful as the network grows.

**Use it when:** You are researching compact function fitting or interpretable scientific models and can run careful matched-budget comparisons.

**Avoid it when:** You need a proven production layer, large-scale language-model performance, or predictable training cost.

**See also:** [MLP-Mixer](#mlp-mixer), [Transformer](#transformer); Multilayer Perceptron (file 01)

**Sources:** Liu et al., *KAN: Kolmogorov–Arnold Networks* (2024).

---


