# Retrieval, Data Pipelines, and Robotics Control

This file covers the machinery around models that finds information, prepares data, and turns perception into safe action. Retrieval entries explain how search indexes trade recall, latency, memory, and precision. Data entries explain how raw records become reproducible training batches. Robotics entries explain how controllers, estimators, planners, and safety layers work together.

The entries group close variants under one canonical name. Every close variant appears in a heading or in **Covers**.

<a id="inverted-index"></a>
### Inverted Index

**Family:** Retrieval › Lexical search  
**Maturity:** Established  
**Covers:** Inverted Index, inverted file, postings list, positional index

**What it does:** Maps each vocabulary term to a postings list of the documents, and sometimes positions, where that term occurs. A query looks up its terms and combines their postings instead of scanning every document.

**Improves:** Exact-term lookup, boolean and phrase queries, and ranking are fast even on large collections. Postings lists compress well and can be updated or filtered by metadata.

**Makes worse:** The index has no model of meaning, so synonyms and paraphrases are missed. It also adds storage, build time, and maintenance work when documents or vocabulary change.

**Pros:**
- Very fast for exact words, identifiers, codes, and quoted phrases.
- Mature, explainable, and widely available in search engines and databases.

**Cons:**
- Poor recall when the query and document use different words.
- Tokenization choices affect languages, compound words, and domain terms.

**Full description:** An inverted index flips the usual document-to-words view. During indexing, a tokenizer and normalizer turn each document into terms. For every term, the index stores a posting with the document identifier, term frequency, and optionally token positions. Query processing fetches the relevant lists, intersects or unions them, and scores matching documents. Positional indexes enable phrase and proximity queries; compressed postings reduce disk and memory use. The index is a core part of BM25 and learned sparse retrieval systems and can also supply candidates for dense reranking. It is a poor fit when users rely on semantic similarity or when the corpus is mostly images or audio. Hybrid systems usually keep an inverted index for precision on rare terms and add dense retrieval for paraphrase matching.

**Use it when:** Queries depend on exact terms, names, codes, dates, or phrases, or when latency and explainability matter.

**Avoid it when:** Users describe concepts in words that do not appear in the corpus, unless the index is paired with semantic retrieval or query expansion.

**See also:** [BM25](#bm25); [TF-IDF](#tf-idf); [Hybrid Search](#hybrid-search)

**Sources:** Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (2008), chapters 1–2.

<a id="tf-idf"></a>
### TF-IDF

**Family:** Retrieval › Lexical weighting  
**Maturity:** Established  
**Covers:** TF-IDF, term frequency-inverse document frequency, tf-idf weighting

**What it does:** Weights each term in a document by how often it occurs locally and how rare it is across the collection. Common words such as "the" receive little weight, while distinctive terms receive more.

**Improves:** Keyword search and bag-of-words features become more discriminative without training a model. Rare domain terms stand out and scores are easy to explain.

**Makes worse:** Word order, negation, and meaning are ignored. Long documents and repeated boilerplate can distort scores, and corpus-wide statistics must be recomputed or maintained as data changes.

**Pros:**
- Simple, fast, interpretable baseline for search and text classification.
- Requires no labeled data or gradient training.

**Cons:**
- Cannot match synonyms unless terms are normalized or expanded.
- Fixed formulas need tuning for short queries and long documents.

**Full description:** TF-IDF combines two statistics. Term frequency measures how often a term appears in one document, often with logarithmic damping. Inverse document frequency measures how many documents contain the term, often as `log(N / df)`. Multiplying them gives a weight that grows with local repetition but falls when a term is common everywhere. The resulting vectors support cosine similarity search, clustering, and linear classifiers. The method assumes that terms are independent and that wording carries the signal, which is often false for conversational queries. BM25 improves on the basic formula by modeling term-frequency saturation and document-length normalization. Modern systems still use TF-IDF as a feature or a cheap lexical signal inside hybrid retrieval.

**Use it when:** You need a fast, explainable lexical baseline, or a feature representation for sparse text models.

**Avoid it when:** Semantic matching matters, documents contain many boilerplate terms, or the vocabulary and corpus statistics shift frequently.

**See also:** [BM25](#bm25); [Inverted Index](#inverted-index); [SPLADE](#splade)

**Sources:** Salton & Buckley, *Term-Weighting Approaches in Automatic Text Retrieval* (1988); Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (2008).

<a id="bm25"></a>
### BM25

**Family:** Retrieval › Lexical ranking  
**Maturity:** Established  
**Covers:** BM25, Okapi BM25, Best Matching 25, probabilistic lexical ranking

**What it does:** Scores a query-document pair by summing term weights that depend on term frequency, inverse document frequency, document length, and two tuning parameters. Term frequency saturates, so repeating a word many times gives diminishing returns.

**Improves:** First-stage lexical ranking is strong without labeled training data. It handles long and short documents more fairly than raw term counts and remains fast on an inverted index.

**Makes worse:** BM25 still misses synonyms, paraphrases, word order, and negation. It needs per-language tokenization and parameter tuning, and its scores are not comparable across collections.

**Pros:**
- Excellent training-free baseline and a durable part of hybrid search.
- Interpretable term-level evidence for why a result matched.

**Cons:**
- Vocabulary mismatch limits recall on conversational queries.
- Parameters such as `k1` and `b` interact with document length and domain.

**Full description:** BM25 comes from the probabilistic relevance framework. For each query term, it estimates how surprising the term is in the collection and how strongly its occurrence in a document suggests relevance. The common formula is `sum IDF(q_i) * (f_i * (k1 + 1)) / (f_i + k1 * (1 - b + b * |D| / avgdl))`. The `k1` parameter controls term-frequency saturation and `b` controls length normalization. Scores are summed over query terms, optionally with boosts for fields such as title or anchor text. BM25 does not require a neural model, which makes it cheap, robust, and easy to audit. It is often paired with dense retrieval because the two methods fail in different ways: BM25 catches exact identifiers and rare words, while dense retrieval catches paraphrase. Tune `k1`, `b`, tokenization, and field boosts on a representative query set.

**Use it when:** You need a fast, reliable lexical ranker or the lexical side of a hybrid retrieval system.

**Avoid it when:** Users rely on broad semantic descriptions or cross-lingual queries, unless BM25 is combined with expansion or dense retrieval.

**See also:** [Inverted Index](#inverted-index); [TF-IDF](#tf-idf); [Hybrid Search](#hybrid-search)

**Sources:** Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009); Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (2008).

<a id="dense-retrieval"></a>
### Dense Retrieval

**Family:** Retrieval › Semantic search  
**Maturity:** Established  
**Covers:** Dense Retrieval, dense passage retrieval, embedding-based retrieval, semantic vector search

**What it does:** Encodes queries and documents as fixed-size vectors with learned encoders, then retrieves documents whose vectors are close to the query vector under a similarity measure such as cosine similarity or dot product.

**Improves:** Recall improves when queries and documents share meaning but not words. Vectors are compact, can support cross-lingual search with the right encoder, and work well with approximate nearest-neighbor indexes.

**Makes worse:** Exact identifiers, rare names, and negation can be missed, and performance depends on training data and hard negatives. Embedding drift, index rebuilds, and ANN approximation add operational complexity.

**Pros:**
- Captures paraphrase and semantic similarity that lexical search misses.
- Compact vectors support fast large-scale retrieval and caching.

**Cons:**
- Requires representative training data and careful negative sampling.
- Quality is hard to audit because similarity in embedding space is opaque.

**Full description:** Dense retrieval has two phases. An encoder maps text to a vector, and an index such as HNSW or IVF stores document vectors for fast nearest-neighbor search. A dual encoder trains the query and document encoders so that relevant pairs have higher similarity than irrelevant pairs, often using in-batch negatives and mined hard negatives. At query time, the system encodes the query once, searches the index for top candidates, and may pass them to a reranker. Unlike BM25, the model can match "cancel my subscription" with "end my recurring plan." The trade-off is that dense vectors blur exact details and are sensitive to domain shift. Systems for legal, medical, code, or enterprise search usually combine dense retrieval with lexical retrieval, metadata filters, and a stronger reranker.

**Use it when:** Users search by meaning, questions are conversational, or the corpus is too varied for keyword matching alone.

**Avoid it when:** Queries are dominated by exact IDs, rare tokens, or strict lexical constraints with no hybrid or filter layer.

**See also:** [Bi-Encoder](#bi-encoder); [Approximate Nearest Neighbor (ANN)](#approximate-nearest-neighbor); [Hybrid Search](#hybrid-search)

**Sources:** Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020); Reimers & Gurevych, *Sentence-BERT* (2019).

<a id="bi-encoder"></a>
### Bi-Encoder

**Family:** Retrieval › Dual encoder architecture  
**Maturity:** Established  
**Covers:** Bi-Encoder, dual encoder, two-tower text encoder, independent query and document encoders

**What it does:** Encodes the query and each document separately with shared or separate encoders. Relevance is estimated from the similarity of the two resulting vectors, so document vectors can be computed once and indexed ahead of time.

**Improves:** Retrieval scales because document encoding is offline and query encoding happens once per query. The same vectors can serve semantic search, clustering, deduplication, and recommendation.

**Makes worse:** The query and document never see each other's tokens, so fine-grained matching and negation are weaker than in a cross-encoder. Training needs good negatives, and the encoder must stay aligned with the index.

**Pros:**
- Precomputation and ANN search make corpus-wide retrieval practical.
- Simple interface: one vector per query and one per document.

**Cons:**
- Lower precision than joint query-document models on hard cases.
- Re-embedding the whole corpus is required after model changes.

**Full description:** A bi-encoder passes the query through one encoder and the document through another, then compares pooled vectors with a dot product or cosine similarity. Training commonly uses a contrastive loss with positive pairs and in-batch or mined negatives. Because document vectors do not depend on the query, an index can serve millions or billions of documents with approximate nearest-neighbor search. This independence is also the weakness: the model cannot inspect how a specific query phrase aligns with a specific document sentence during scoring. Cross-encoders and late-interaction models address that gap at higher cost. The embedding model and the ANN index must be versioned together; loading a new encoder without rebuilding the index produces meaningless matches.

**Use it when:** You need scalable first-stage semantic retrieval or embeddings for search, deduplication, or recommendations.

**Avoid it when:** Highest precision on a short candidate set is required, or the encoder cannot be retrained and indexed for the target domain.

**See also:** [Dense Retrieval](#dense-retrieval); [Cross-Encoder](#cross-encoder); [Late Interaction Retrieval](#late-interaction-retrieval)

**Sources:** Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* (2019); Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020).

<a id="cross-encoder"></a>
### Cross-Encoder

**Family:** Retrieval › Joint relevance model  
**Maturity:** Established  
**Covers:** Cross-Encoder, cross-encoder reranker, joint query-document encoder, full-interaction ranker

**What it does:** Concatenates a query and a candidate document into one input and runs a Transformer over both together. Self-attention lets every query token compare with every document token, and the output head scores their relevance.

**Improves:** Relevance scoring is much more precise than independent vector similarity because the model can use token-level interaction, negation, and exact phrase context.

**Makes worse:** Every query-document pair needs a full forward pass, so scoring a large corpus is too slow and expensive. It also adds latency to the reranking stage and needs labeled relevance data or a strong teacher model.

**Pros:**
- High precision on top candidates, especially for hard or ambiguous queries.
- Can explain relevance through token-level attention and attribution.

**Cons:**
- Cost grows linearly with the number of candidates reranked.
- Cannot precompute document representations for arbitrary queries.

**Full description:** A cross-encoder treats relevance as a sentence-pair classification or regression task. The query and document are joined with separator tokens, encoded jointly, and mapped to a score. Because attention runs across the pair, the model can detect that "not available" answers a different question from "available," or that a query term modifies a specific clause. This makes cross-encoders common as the final stage of a retrieve-and-rerank pipeline. The first stage fetches, say, 100 to 500 candidates with BM25 or a bi-encoder; the cross-encoder reorders them. Running a cross-encoder over the whole corpus is usually infeasible. Batch scoring, distillation, smaller models, and truncation help manage latency, but truncation can hide evidence in long documents.

**Use it when:** You can narrow the candidate set first and need higher precision in the final ranking.

**Avoid it when:** You must score millions of documents per query or meet very tight latency without a fast reranking stack.

**See also:** [Bi-Encoder](#bi-encoder); [Reranker](#reranker); [Late Interaction Retrieval](#late-interaction-retrieval)

**Sources:** Nogueira & Cho, *Passage Re-ranking with BERT* (2019); Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (2008).

<a id="late-interaction-retrieval"></a>
### Late Interaction Retrieval

**Family:** Retrieval › Multi-vector retrieval  
**Maturity:** Specialized  
**Covers:** Late Interaction Retrieval, ColBERT, ColBERTv2, MaxSim, late-interaction retrieval, contextual late interaction

**What it does:** Encodes queries and documents independently into token-level vectors, then computes fine-grained similarity at query time. ColBERT stores one vector per token and uses MaxSim: for each query token, it takes the maximum similarity with document tokens and sums those maxima.

**Improves:** Retrieval quality is closer to a cross-encoder than a single-vector bi-encoder while still allowing document representations to be precomputed. It keeps some token-level evidence for exact phrases and rare terms.

**Makes worse:** Storage grows with document length because each document needs many vectors instead of one. Indexing, compression, and scoring are more complex, and query latency is higher than with single-vector ANN.

**Pros:**
- Strong precision with offline document encoding and sublinear search.
- Token-level matching can recover exact terms and local context.

**Cons:**
- Multi-vector indexes consume much more memory and disk.
- Requires specialized indexing and compression pipelines.

**Full description:** Late interaction separates encoding from matching. A query encoder produces one contextual vector per query token, and a document encoder produces one per document token. At search time, the system compares each query token to all document tokens and sums the best match for each query token. This preserves more information than pooling a whole document into one vector, while still avoiding a full cross-encoder pass for every candidate. ColBERT popularized this design, and ColBERTv2 adds residual compression to reduce the multi-vector storage burden. Late interaction is useful when quality matters and the corpus is large but not so latency-sensitive that only single-vector retrieval is possible. Evaluate it on memory footprint, index build time, and recall after compression, not only on ranking accuracy.

**Use it when:** You need high-quality retrieval at scale and can afford a larger, specialized index.

**Avoid it when:** Memory or index operations are tightly constrained, or a strong single-vector retriever plus a reranker already meets quality targets.

**See also:** [Bi-Encoder](#bi-encoder); [Cross-Encoder](#cross-encoder); [Reranker](#reranker)

**Sources:** Khattab & Zaharia, *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT* (2020); Khattab et al., *ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction* (2021).

<a id="splade"></a>
### SPLADE

**Family:** Retrieval › Learned sparse retrieval  
**Maturity:** Specialized  
**Covers:** SPLADE, Sparse Lexical and Expansion Model, learned sparse retrieval, sparse neural ranking

**What it does:** Uses a Transformer to assign weights to vocabulary terms, including terms that do not appear in the input. A sparsity penalty pushes most vocabulary weights to zero, producing a learned sparse vector that can be stored in an inverted index.

**Improves:** Search gains semantic term expansion while keeping lexical retrieval speed, exact-term matching, and postings-list efficiency. Results can be inspected as weighted terms.

**Makes worse:** Training is more involved than BM25 or a standard bi-encoder, and expanded postings can make lists longer. It still depends on tokenization and vocabulary, and very large vocabularies increase index size.

**Pros:**
- Combines useful semantic expansion with mature inverted-index infrastructure.
- Produces sparse, partly interpretable representations.

**Cons:**
- Learned term weights can be hard to calibrate or debug.
- Less mature tooling than dense vector search in many stacks.

**Full description:** SPLADE starts with a masked-language-model-style encoder and projects each token representation into vocabulary space. Log-saturation and max-pooling combine those projections into one sparse vector. During training, a sparsity regularizer such as the L1 norm penalizes the number of active terms, while a ranking loss pushes relevant documents above negatives. The result is a vector with nonzero weights for both observed and related terms, for example adding "laptop" to a query about a "notebook computer." Because the vector is sparse, an inverted index or learned sparse index can retrieve candidates efficiently. SPLADE often competes with dense retrieval on standard benchmarks and can be combined with it in hybrid search. Watch posting-list growth, domain-specific vocabulary, and the cost of re-encoding documents when the model changes.

**Use it when:** You want semantic retrieval while keeping lexical index infrastructure and term-level evidence.

**Avoid it when:** The team cannot support model training and custom sparse-index operations, or simpler BM25 plus dense hybrid search already works.

**See also:** [BM25](#bm25); [Inverted Index](#inverted-index); [Hybrid Search](#hybrid-search)

**Sources:** Formal, Moreira & Martins, *SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking* (2021).

<a id="reranker"></a>
### Reranker

**Family:** Retrieval › Rank refinement  
**Maturity:** Established  
**Covers:** Reranker, retrieval reranker, second-stage ranker, listwise reranker, multi-stage retrieval

**What it does:** Takes a small set of candidates from a fast retriever and reorders them with a more expensive relevance model. The reranker may score pairs, compare lists, or use a large language model to judge relevance.

**Improves:** Final result quality rises because the recall-oriented retriever only has to surface candidates, while the reranker focuses compute on precise ordering.

**Makes worse:** It adds latency and cost, and its quality is capped by the candidate set. If the first stage misses the right document, a reranker cannot recover it, and reranker bias can systematically favor certain styles.

**Pros:**
- Clean separation between cheap recall and expensive precision.
- Lets teams upgrade ranking quality without rebuilding the first-stage index.

**Cons:**
- Requires tuning candidate depth against latency and cost.
- Relevance judgments may not match the reranker's learned preferences.

**Full description:** A reranker sits after candidate generation. The first stage may return 100 passages; the reranker scores each one with a cross-encoder, a late-interaction model, or an LLM-based judge. Pairwise scorers evaluate each candidate independently, while listwise rerankers see several candidates at once and can compare them. This architecture is standard in web search, enterprise search, and retrieval-augmented generation. The main design choices are candidate count, context truncation, batching, and the relevance target (topical match, answer support, freshness, or diversity). A reranker trained on click logs may learn popularity or presentation bias rather than truth; evaluate it on labeled relevance and end-to-end task success. Also monitor score calibration, because downstream thresholds and citations often depend on stable scores.

**Use it when:** A fast retriever returns a reasonable candidate pool and the application needs better top results.

**Avoid it when:** Candidate generation has low recall, the latency budget cannot absorb a second model, or no reliable relevance signal exists for evaluation.

**See also:** [Cross-Encoder](#cross-encoder); [Hybrid Search](#hybrid-search); [Reciprocal Rank Fusion (RRF)](#reciprocal-rank-fusion)

**Sources:** Nogueira & Cho, *Passage Re-ranking with BERT* (2019); Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (2008).

<a id="approximate-nearest-neighbor"></a>
### Approximate Nearest Neighbor (ANN)

**Family:** Retrieval › Vector index search  
**Maturity:** Established  
**Covers:** Approximate Nearest Neighbor (ANN), approximate nearest-neighbor search, ANN search, vector similarity search, nearest-neighbor indexing

**What it does:** Finds vectors close to a query vector without comparing it with every stored vector. It uses a graph, partitions, quantized codes, or a combination to prune most of the collection while trying to return the true nearest neighbors with high probability.

**Improves:** Search latency and memory become practical for millions or billions of embeddings. Queries can scale horizontally and still return useful candidates for reranking.

**Makes worse:** Recall is no longer exact, and the lost neighbors are usually the hardest cases. Index builds, parameter tuning, filtered search, and re-indexing after model changes add substantial engineering cost.

**Pros:**
- Enables semantic search at a scale where exact search is too slow.
- Offers many index families for different memory, latency, and update needs.

**Cons:**
- Approximation error can silently remove relevant results.
- Recall must be measured on real queries because it varies by data and filters.

**Full description:** Exact nearest-neighbor search compares a query with every vector, which costs time linear in collection size. ANN indexes trade a small amount of accuracy for large speedups. Graph indexes connect nearby vectors and walk toward the query; partition indexes divide the space into cells and probe only some cells; quantization indexes compress vectors so more of them fit in memory; disk-based indexes combine compressed memory copies with solid-state storage. No family wins everywhere. Graph methods often lead on latency and recall but consume memory, partition methods are memory-efficient but need training, and quantization saves the most space at the cost of distance error. Evaluate ANN with recall@k against exact search, plus end-to-end task quality, because a neighbor that is missing from the index cannot be recovered by a reranker.

**Use it when:** The collection is too large for exact search and the application can tolerate a controlled, measured amount of missed neighbors.

**Avoid it when:** The collection is small enough for exact search, or every relevant neighbor must be returned for a safety-critical or regulatory task.

**See also:** [HNSW](#hnsw); [IVF (Inverted File Index)](#ivf); [Product Quantization (PQ)](#product-quantization)

**Sources:** Indyk & Motwani, *Approximate Nearest Neighbors: Towards Removing the Curse of Dimensionality* (1998); Johnson, Douze & Jégou, *Billion-Scale Similarity Search with GPUs* (2017).

<a id="hnsw"></a>
### HNSW

**Family:** Retrieval › Graph vector index  
**Maturity:** Established  
**Covers:** HNSW, Hierarchical Navigable Small World graph, hierarchical NSW index, graph-based ANN

**What it does:** Builds a multi-layer proximity graph over the stored vectors. Search starts at a sparse upper layer, moves to closer nodes greedily, and descends into denser layers until it reaches a local neighborhood near the query.

**Improves:** Search finds high-recall neighbors with low latency and does not require a training phase. It supports incremental insertion and is available in most vector databases.

**Makes worse:** The graph links and full vectors consume large amounts of RAM. Deletions often leave tombstones, filtered queries can damage recall, and construction is slower and more memory-hungry than building flat lists.

**Pros:**
- Strong recall-latency trade-off on in-memory collections.
- Simple operational model and broad library support.

**Cons:**
- Memory use grows with the number of graph edges and stored vectors.
- Hard metadata filters and frequent updates can erode graph quality.

**Full description:** HNSW extends navigable small-world graphs by separating links into layers. The top layer contains few long-range links, while lower layers contain more local links. Each node has a bounded number of neighbors controlled by a parameter such as `M`; search breadth is controlled by `efSearch`. At query time, the algorithm enters at a random or fixed entry point, greedily moves to a closer neighbor, and backtracks through a candidate queue. Increasing `efSearch` usually raises recall and latency together. HNSW is a strong default for in-memory approximate search, but memory planning matters: a billion 768-dimensional float vectors already need terabytes before graph links. Quantization, product compression, or disk-backed alternatives reduce that footprint. Always test recall after deletes, filtering, and any change to the embedding model.

**Use it when:** You need low-latency approximate vector search over a collection that fits in RAM and updates are moderate.

**Avoid it when:** Memory is tight, filters are complex and selective, or workloads require billions of vectors on a small number of nodes without compression.

**See also:** [Approximate Nearest Neighbor (ANN)](#approximate-nearest-neighbor); [IVF (Inverted File Index)](#ivf); [DiskANN](#diskann)

**Sources:** Malkov & Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs* (2016).

<a id="ivf"></a>
### IVF (Inverted File Index)

**Family:** Retrieval › Partition vector index  
**Maturity:** Established  
**Covers:** IVF, Inverted File Index, IVF-Flat, inverted file vector index, coarse quantization, nprobe search

**What it does:** Clusters stored vectors into a set of coarse cells with k-means. At query time, it compares the query with the cell centroids, chooses the closest `nprobe` cells, and scans only the vectors assigned to those cells.

**Improves:** Search skips most of the collection and is fast and memory-efficient, especially when vectors are stored flat or paired with product quantization. The number of probed cells gives a direct recall-latency control.

**Makes worse:** Search can miss relevant vectors in unprobed cells, and k-means training adds build time and depends on a representative sample. Skewed clusters and out-of-distribution queries create uneven latency and recall.

**Pros:**
- Simple, well-understood index with tunable accuracy.
- Pairs naturally with product quantization to reduce memory sharply.

**Cons:**
- Needs a training pass and periodic rebuilding as data drifts.
- Recall drops when the true neighbor lies in a cell that `nprobe` does not visit.

**Full description:** IVF divides vector space into Voronoi cells around learned centroids. Each database vector is stored in the list for its nearest centroid. A query first finds the nearest centroids, then scans the posting lists of the top `nprobe` cells. With `IVF-Flat`, those lists contain uncompressed vectors; with `IVF-PQ`, they contain compact product codes that are compared with asymmetric distance computation. Training quality matters: centroids fitted on an unrepresentative sample will misroute queries. The main tuning knobs are the number of cells, the number of probed cells, and the sample size for training. IVF works well for batch-oriented or memory-constrained collections, while graph indexes often give better latency at high recall in RAM. Measure recall against exact search for several `nprobe` values and monitor drift as new documents arrive.

**Use it when:** You want a predictable, memory-efficient vector index with a simple recall-latency knob, especially with quantized vectors.

**Avoid it when:** Queries are highly out of distribution, data arrives in a steady stream without retraining, or you need maximum in-memory recall at low latency.

**See also:** [Product Quantization (PQ)](#product-quantization); [Approximate Nearest Neighbor (ANN)](#approximate-nearest-neighbor); [ScaNN](#scann)

**Sources:** Jégou, Douze & Schmid, *Product Quantization for Nearest Neighbor Search* (2011); Sivic & Zisserman, *Video Google: A Text Retrieval Approach to Object Matching in Videos* (2003).

<a id="product-quantization"></a>
### Product Quantization (PQ)

**Family:** Retrieval › Vector compression  
**Maturity:** Established  
**Covers:** Product Quantization (PQ), PQ, IVF-PQ, Optimized Product Quantization (OPQ), subspace quantization, product codes

**What it does:** Splits each vector into several subvectors, learns a small codebook for each subspace, and stores the index of the closest codeword instead of the original numbers. Distances are approximated from codebooks during search.

**Improves:** Memory and storage shrink dramatically, often by an order of magnitude or more, while distance computation remains fast through lookup tables. It makes billion-scale vector search feasible on modest hardware.

**Makes worse:** Quantization adds distance error and lowers recall, especially when subspaces are correlated or codebooks are undertrained. Building codebooks and choosing the number of subspaces adds tuning and rebuild work.

**Pros:**
- Large compression ratio with fast approximate distance computation.
- Composes with IVF to balance memory, speed, and accuracy.

**Cons:**
- Poor codebooks can erase fine distinctions between similar vectors.
- Decoded vectors are lossy and less useful for downstream resale or re-ranking.

**Full description:** Product quantization divides a `d`-dimensional vector into `m` subvectors. Each subspace gets its own k-means codebook of, say, 256 centroids, so each subvector is stored as one byte. A full vector becomes an `m`-byte code. At query time, the system precomputes a table of distances between the query subvectors and each centroid, then sums table entries to approximate the full distance to any coded database vector. Optimized product quantization learns a rotation before splitting so that subspaces carry more balanced information. IVF-PQ partitions the collection first and stores PQ codes inside each list. PQ is a strong choice when memory dominates, but it is not free accuracy: evaluate recall after compression, train codebooks on representative data, and consider keeping original vectors for reranking the top candidates.

**Use it when:** The vector collection is too large for full-precision storage and a measured recall loss is acceptable.

**Avoid it when:** Vectors are short or highly correlated, accuracy tolerance is tight, or frequent model changes make codebook retraining too costly.

**See also:** [IVF (Inverted File Index)](#ivf); [Scalar Quantization (SQ)](#scalar-quantization); [DiskANN](#diskann)

**Sources:** Jégou, Douze & Schmid, *Product Quantization for Nearest Neighbor Search* (2011); Ge et al., *Optimized Product Quantization* (2014).

<a id="scalar-quantization"></a>
### Scalar Quantization (SQ)

**Family:** Retrieval › Vector compression  
**Maturity:** Established  
**Covers:** Scalar Quantization (SQ), SQ, int8 vector quantization, per-dimension quantization, vector scalar compression

**What it does:** Converts each vector dimension independently from a high-precision number, usually float32, into a smaller integer such as int8. A per-vector or per-dimension scale maps the stored integer back to an approximate float value.

**Improves:** Memory and bandwidth drop by roughly four times for float32 to int8 conversion. Arithmetic is simple, hardware-friendly, and often preserves recall better than aggressive product quantization because every dimension keeps its own value.

**Makes worse:** Compression is modest compared with product quantization, and outliers can force wide ranges that reduce precision for every other dimension. Distance computation must dequantize or use integer approximations, and score scales need care.

**Pros:**
- Simple to implement and fast on CPUs and GPUs.
- Usually keeps high recall with little tuning when distributions are stable.

**Cons:**
- Only about four times compression from float32 to int8.
- Clipping outliers can create recall loss on skewed embeddings.

**Full description:** Scalar quantization maps each float dimension into a small integer range. For a symmetric int8 scheme, a scale such as the maximum absolute value divided by 127 sets the mapping, and values are rounded and clipped before storage. Asymmetric schemes keep a zero point so that ranges need not be centered. At search time, distances can be approximated with integer arithmetic or by reconstructing floats. SQ is attractive when the collection needs a two-to-four-times memory reduction and the team values low complexity and predictable recall. It is less aggressive than product quantization, where subvector codebooks can reach much higher compression. Scalar quantization also applies to key-value caches and model weights, but the retrieval trade-offs there are different. Test with the real embedding distribution, especially if a few dimensions have large outliers.

**Use it when:** You need a simple, low-risk memory reduction while keeping most vector precision.

**Avoid it when:** Memory requires ten-times or greater compression, or embeddings have heavy outliers that make uniform per-vector ranges inaccurate.

**See also:** [Product Quantization (PQ)](#product-quantization); [HNSW](#hnsw); [Approximate Nearest Neighbor (ANN)](#approximate-nearest-neighbor)

**Sources:** Johnson, Douze & Jégou, *Billion-Scale Similarity Search with GPUs* (2017).

<a id="diskann"></a>
### DiskANN

**Family:** Retrieval › Disk-backed vector index  
**Maturity:** Specialized  
**Covers:** DiskANN, Vamana graph, SSD-based ANN, disk-backed approximate nearest neighbor search

**What it does:** Keeps a compact graph and compressed vector representation in memory while storing full vectors on solid-state drives. Search traverses the graph and fetches candidate vectors from SSD in batches to refine results.

**Improves:** A single node can serve billions of vectors with high recall while using far less expensive DRAM than an all-in-memory graph. It separates the memory budget from the raw vector storage budget.

**Makes worse:** SSD latency, throughput, and wear become part of the serving path, and the design is more complex to operate than an in-memory index. Updates and rebuilds require careful graph maintenance.

**Pros:**
- Dramatically lowers memory cost for very large high-recall collections.
- Supports a strong graph-based recall-latency curve with modest DRAM.

**Cons:**
- Depends on fast local SSDs and predictable I/O performance.
- Harder to deploy, tune, and update than HNSW or IVF.

**Full description:** DiskANN uses the Vamana graph, a single-layer proximity graph designed for greedy search with bounded degree. A compressed representation of vectors and the graph live in memory, while full-precision vectors sit on SSD. The search algorithm performs beam search over the graph, issuing batched reads for candidate vectors to hide some storage latency. Because each SSD read can return many bytes, batching and ordering are critical. The index is a good fit for large reference collections where memory is expensive but query traffic is moderate and high recall is required. It is less attractive for write-heavy workloads, tiny latency budgets, or environments without reliable local NVMe storage. Measure p95 and p99 latency under realistic concurrency, not only average latency.

**Use it when:** You need billion-scale high-recall search and can provision fast local SSDs with a limited DRAM budget.

**Avoid it when:** Queries must hit tight tail-latency targets, storage is networked and slow, or the index changes constantly.

**See also:** [HNSW](#hnsw); [Approximate Nearest Neighbor (ANN)](#approximate-nearest-neighbor); [Product Quantization (PQ)](#product-quantization)

**Sources:** Subramanya et al., *DiskANN: Fast Accurate Billion-Point Nearest Neighbor Search on a Single Node* (2019).

<a id="scann"></a>
### ScaNN

**Family:** Retrieval › Quantized vector index  
**Maturity:** Specialized  
**Covers:** ScaNN, Scalable Nearest Neighbors, anisotropic vector quantization, score-aware vector quantization, partitioning ANN

**What it does:** Partitions vectors into clusters and compresses each cluster with quantization tuned to the inner-product objective. It combines approximate scoring with a graph or partition search and uses anisotropic quantization to preserve ranking quality.

**Improves:** It achieves strong recall-latency-memory trade-offs on large dense retrieval workloads, especially for maximum inner-product search used by embedding models.

**Makes worse:** The index is tied to a specific library and hardware stack, requires training and tuning, and behaves differently for Euclidean distance, filters, or streaming updates. Operational portability is weaker than open index formats.

**Pros:**
- Excellent performance for large-scale inner-product search in supported infrastructure.
- Quantization is designed to preserve the ordering of top results.

**Cons:**
- Library- and hardware-specific implementation limits portability.
- Needs a representative training set and careful benchmark validation.

**Full description:** ScaNN, short for Scalable Nearest Neighbors, targets high-dimensional embeddings used in semantic search and recommendation. It partitions the dataset and learns anisotropic quantization codes that emphasize directions that matter for ranking, rather than minimizing reconstruction error uniformly. At query time, it identifies promising partitions and computes approximate inner products using lookup tables. This design can deliver low latency with high recall when vectors and queries match the training distribution. The main costs are lock-in, training requirements, and the need to re-tune when the embedding model or data distribution changes. If you use ScaNN, keep an exact-search baseline on a sample and track recall@k, latency percentiles, and memory. Compare it against HNSW or IVF-PQ on your own data before committing.

**Use it when:** You are already on a supported stack and need highly optimized large-scale inner-product vector search.

**Avoid it when:** Portability, frequent index changes, or non-standard distance and filtering semantics matter more than raw throughput.

**See also:** [IVF (Inverted File Index)](#ivf); [Product Quantization (PQ)](#product-quantization); [Approximate Nearest Neighbor (ANN)](#approximate-nearest-neighbor)

**Sources:** Guo et al., *Accelerating Large-Scale Inference with Anisotropic Vector Quantization* (2020).

<a id="cagra"></a>
### CAGRA

**Family:** Retrieval › GPU graph index  
**Maturity:** Hardware-dependent  
**Covers:** CAGRA, GPU graph ANN, GPU-accelerated graph construction, parallel graph-based nearest neighbor search

**What it does:** Builds and searches a proximity graph for nearest-neighbor queries on GPUs. Graph construction and traversal are parallelized across GPU threads, and batched queries execute many searches at once.

**Improves:** Throughput and latency for large batches of vector queries improve significantly when the index fits in GPU memory. It pairs well with GPU-based embedding generation and reranking in the same pipeline.

**Makes worse:** GPU memory is limited and expensive, so index size is tightly constrained. Single-query latency may not beat a CPU index, updates are awkward, and performance depends on GPU generation and library support.

**Pros:**
- Very high query throughput for batched semantic search on GPUs.
- Keeps embedding, indexing, and reranking on one accelerator when the pipeline allows it.

**Cons:**
- Index capacity is capped by GPU memory.
- Requires GPU hardware, compatible software, and careful capacity planning.

**Full description:** CAGRA is a GPU-oriented graph-based ANN algorithm. It builds a graph with parallel kernels, then traverses that graph for query batches using many threads. Because GPU memory bandwidth is high but capacity is limited, CAGRA works best when vectors are compressed, the working set fits on-device, and queries arrive in batches. It is useful for offline retrieval evaluation, recommendation, and high-throughput semantic search where the embedding model also runs on GPUs. It is not a drop-in replacement for a large CPU or SSD index. Moving data between host and device, handling updates, and serving mixed query sizes all add complexity. Benchmark with realistic batch sizes and concurrency, and compare total cost per query rather than only kernel time.

**Use it when:** You have GPU capacity, batched vector queries, and an index that can fit in GPU memory.

**Avoid it when:** The collection exceeds GPU memory, queries are single and latency-critical, or CPU indexes already meet the service target.

**See also:** [HNSW](#hnsw); [Approximate Nearest Neighbor (ANN)](#approximate-nearest-neighbor); [ScaNN](#scann)

**Sources:** Ootomo et al., *CAGRA: Highly Parallel Graph Construction and Approximate Nearest Neighbor Search for GPUs* (2023).

<a id="hybrid-search"></a>
### Hybrid Search

**Family:** Retrieval › Multi-signal search  
**Maturity:** Established  
**Covers:** Hybrid Search, hybrid retrieval, lexical-plus-dense retrieval, multi-retriever search, keyword-plus-vector search

**What it does:** Runs more than one retrieval signal, usually lexical search such as BM25 alongside dense vector search, and sometimes metadata filters or graph retrieval. It then merges the candidate lists or scores into one ranking.

**Improves:** Recall is higher because lexical search catches exact names and rare terms while dense search catches paraphrases and concepts. Failures of one retriever are often covered by the other.

**Makes worse:** Operating two or more indexes increases latency, cost, and tuning work. Raw scores from different retrievers are not comparable, so naive score addition can let one signal dominate.

**Pros:**
- Strong practical default for RAG and enterprise search.
- Covers both exact-term and semantic queries without choosing one weakness.

**Cons:**
- More components to deploy, monitor, and keep version-aligned.
- Fusion weights and candidate depths need repeated tuning.

**Full description:** Hybrid search combines retrievers that make different mistakes. A query such as "error code E1042 after upgrade" benefits from BM25 matching the exact code, while "why does my account keep locking" benefits from dense retrieval finding passages about lockouts. A typical pipeline fetches top candidates from each retriever, merges them with score normalization or reciprocal rank fusion, deduplicates results, and sends the combined list to a reranker. Candidate count per retriever affects both recall and cost. Score fusion is fragile because BM25 scores are unbounded and embedding similarities have different scales; rank fusion avoids that problem. Hybrid search is not a substitute for fixing a broken embedding model or missing filters. Evaluate each retriever and the fused result on the same queries, and track which signal supplied the final winning document.

**Use it when:** Queries mix exact terms, identifiers, natural-language questions, and broad concepts, or when recall failures are costly.

**Avoid it when:** A single retriever already meets quality targets and strict latency or simplicity constraints make a second index unjustified.

**See also:** [Reciprocal Rank Fusion (RRF)](#reciprocal-rank-fusion); [BM25](#bm25); [Dense Retrieval](#dense-retrieval)

**Sources:** Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (2008); Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* (2009).

<a id="reciprocal-rank-fusion"></a>
### Reciprocal Rank Fusion (RRF)

**Family:** Retrieval › Rank fusion  
**Maturity:** Established  
**Covers:** Reciprocal Rank Fusion (RRF), rank fusion, reciprocal-rank score combination, result-list merging

**What it does:** Combines several ranked result lists by summing a reciprocal score for each document's rank in each list, usually `1 / (k + rank)`. Documents that appear high in multiple lists rise to the top without comparing raw scores.

**Improves:** Heterogeneous retrievers can be combined without score calibration. The method is simple, robust, and needs no training data, which makes it a common baseline for hybrid search.

**Makes worse:** It discards score magnitude, so a very confident match in one list is treated mostly by rank. Correlated retrievers can dominate the result, and the constant `k` and candidate depth alter behavior.

**Pros:**
- No score normalization or labeled fusion data required.
- Works with lexical, dense, graph, and learned rankers together.

**Cons:**
- Weak when retrievers have very different list lengths or calibration needs.
- Can amplify duplicate or near-identical candidates from one retrieval family.

**Full description:** Reciprocal rank fusion treats each retriever as an ordered list. For a document `d`, it computes `score(d) = sum 1 / (k + rank_i(d))` across lists where `d` appears, with a small constant such as 60. The constant dampens the advantage of rank one and lets moderate ranks contribute. RRF is popular because one retriever may output cosine similarities near 0.8 while another outputs BM25 scores above 20; ranks are comparable even when scores are not. It is a fusion rule, not a relevance model. When one retriever is much stronger, weighted RRF or score calibration can help. Keep candidate lists deep enough that relevant documents appear somewhere, deduplicate near-identical chunks, and evaluate the fused ranking end to end.

**Use it when:** You need a quick, stable way to merge ranked lists from different retrieval systems.

**Avoid it when:** Score confidence carries important information, one retriever is known to be far more trustworthy, or duplicate candidates need semantic deduplication first.

**See also:** [Hybrid Search](#hybrid-search); [Reranker](#reranker); [BM25](#bm25)

**Sources:** Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* (2009).

<a id="query-expansion"></a>
### Query Expansion

**Family:** Retrieval › Query processing  
**Maturity:** Established  
**Covers:** Query Expansion, query rewriting, pseudo-relevance feedback, synonym expansion, generated query variants

**What it does:** Rewrites or augments a user query with related terms, synonyms, spelling corrections, or generated variants before retrieval. It may use a thesaurus, feedback from an initial search, or a language model.

**Improves:** Short, vague, or misspelled queries retrieve more relevant documents. Expansion can bridge vocabulary gaps between users and documents without changing the index.

**Makes worse:** Added terms can pull the query toward the wrong topic, a failure called query drift. Expansion adds latency and makes evaluation harder because the evaluated query is no longer the user's exact query.

**Pros:**
- Helps recall when users and documents use different vocabulary.
- Can be applied on top of existing lexical or dense retrievers.

**Cons:**
- Expanded terms may introduce noise or dominant but irrelevant senses.
- More query variants increase cost and complicate caching.

**Full description:** Query expansion adds or substitutes terms to improve retrieval. Classical methods use curated thesauri, co-occurrence statistics, or pseudo-relevance feedback, where the top results of an initial search supply new query terms. Modern systems often ask a language model to rewrite the query, correct spelling, or produce several search variants. The retriever then runs one expanded query or multiple variants and merges the results. Expansion is especially useful for short keyword queries and specialized domains with inconsistent terminology. The risk is drift: if the added terms reflect a more common sense of a word, the results move away from the user's intent. Keep the original query in the candidate set, limit the number of expansion terms or variants, and test on real queries. For high-stakes answers, preserve citations to the original evidence rather than the rewritten query.

**Use it when:** Queries are short, ambiguous, or full of abbreviations and jargon, and recall is more important than minimal latency.

**Avoid it when:** The query is already precise, latency is tight, or expansion would weaken exact filters and identifiers.

**See also:** [HyDE](#hyde); [Hybrid Search](#hybrid-search); [Reranker](#reranker)

**Sources:** Carpineto & Romano, *A Survey of Automatic Query Expansion in Information Retrieval* (2012).

<a id="hyde"></a>
### HyDE

**Family:** Retrieval › Hypothetical document embedding  
**Maturity:** Research  
**Covers:** HyDE, Hypothetical Document Embeddings, generated-document retrieval, hypothetical answer embedding

**What it does:** Uses a language model to write a hypothetical answer to the query, embeds that generated passage, and uses it to retrieve real documents. The generated passage supplies answer-like wording and structure that a short query lacks.

**Improves:** Zero-shot dense retrieval can work without relevance labels because the hypothetical answer lies closer in embedding space to real answers than the raw question does. It is easy to add on top of an existing dense retriever.

**Makes worse:** The generated passage can contain wrong facts or drift to another topic, pulling retrieval in the wrong direction. It adds generation latency and cost and cannot fix an encoder that lacks the required domain knowledge.

**Pros:**
- Strong zero-shot improvement for question answering when no relevance training data exists.
- Needs no change to the document index or embedding model.

**Cons:**
- Hallucinated details can become retrieval targets.
- Adds an LLM call to every query and complicates latency budgets.

**Full description:** HyDE addresses a mismatch between short queries and long answer passages. The query "what is a control barrier function" may have little lexical overlap with an explanation that defines the term. A language model generates a plausible paragraph describing a control barrier function; the dense encoder embeds that paragraph, and its vector searches for real documents with similar content. The hypothetical paragraph does not need to be factually correct in every detail to help, but false specifics can mislead the retriever. Common variants generate multiple hypothetical passages or combine HyDE with the original query. Evaluate on held-out questions, measure whether HyDE improves recall of evidence passages, and keep the original query as a fallback. Do not treat a retrieved passage as an answer until a later step verifies it.

**Use it when:** You have a dense retriever, no query-relevance training data, and queries are short questions that need explanatory passages.

**Avoid it when:** Latency or cost is tight, queries already match document wording, or the domain requires exact identifiers and the generator is likely to invent details.

**See also:** [Query Expansion](#query-expansion); [Dense Retrieval](#dense-retrieval); [Reranker](#reranker)

**Sources:** Gao et al., *Precise Zero-Shot Dense Retrieval without Relevance Labels* (2022).

<a id="chunking"></a>
### Chunking

**Family:** Retrieval › Document preparation  
**Maturity:** Established  
**Covers:** Chunking, passage splitting, fixed-size chunking, semantic chunking, hierarchical chunking, overlapping chunks, parent-document retrieval

**What it does:** Splits long documents into smaller retrievable units such as fixed-size passages, paragraphs, sections, or semantic segments. Chunks may overlap and may link back to a larger parent document.

**Improves:** Retrieval granularity matches the passage that can answer a query, and chunks fit the retrieval model and generation context. Citations can point to a specific section instead of a whole document.

**Makes worse:** Bad boundaries break sentences, tables, or arguments; overlap creates duplicate hits; and small chunks lose context. Chunk size and overlap become sensitive hyperparameters that need evaluation.

**Pros:**
- Makes long corpora searchable within fixed embedding and context limits.
- Enables precise citations and parent-document expansion when a chunk is selected.

**Cons:**
- A fixed rule cannot preserve every table, code block, or argument structure.
- Duplicate overlapping chunks waste index space and can crowd out diverse results.

**Full description:** Chunking determines the unit that is embedded, indexed, and later placed in the model's context. Fixed-size chunking is simple but can cut sentences in half. Structure-aware chunking follows headings, paragraphs, code blocks, or table boundaries. Semantic chunking groups adjacent text by embedding similarity or topic shifts, and hierarchical chunking stores summaries plus child passages. Parent-document retrieval indexes small chunks but returns the surrounding section or document to the generator. Overlap preserves continuity across boundaries at the cost of redundancy. There is no universal chunk size: legal clauses, chat logs, source code, and manuals need different rules. Evaluate chunking with retrieval recall and answer correctness on real questions, and store source metadata with every chunk so the final answer can cite the right location.

**Use it when:** Documents exceed the embedding or context limit, or answers live in identifiable sections and need traceable citations.

**Avoid it when:** Documents are already short, or the task requires whole-document reasoning that chunking would destroy unless parent expansion is added.

**See also:** [Reranker](#reranker); [Metadata Filtering](#metadata-filtering); [Hybrid Search](#hybrid-search)

**Sources:** Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020); Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (2008).

<a id="metadata-filtering"></a>
### Metadata Filtering

**Family:** Retrieval › Constrained search  
**Maturity:** Established  
**Covers:** Metadata Filtering, attribute filtering, filtered vector search, pre-filtering, post-filtering, access-control filters

**What it does:** Restricts retrieval to items that satisfy structured conditions such as tenant, date, language, document type, or access permission. Filters can run before vector search, during graph traversal, or after candidate generation.

**Improves:** Results become more precise, fresher, and compliant with permissions. Filtering out irrelevant or unauthorized records before generation reduces context waste and security risk.

**Makes worse:** Selective filters can leave too few neighbors for ANN indexes and lower recall. Pre-filtering may require specialized indexes, while post-filtering can return fewer than the requested number of results or leak existence information.

**Pros:**
- Enforces tenant isolation, freshness, and access rules close to retrieval.
- Shrinks the search space and often improves relevance for scoped queries.

**Cons:**
- Filtered ANN recall is harder to predict than unfiltered recall.
- Metadata errors or stale permissions produce wrong or unsafe results.

**Full description:** Metadata filters connect vector similarity to structured constraints. A legal search may require `tenant = 42 AND effective_date <= today AND acl CONTAINS user_group`; a support search may filter by product version and language. Pre-filtering narrows the eligible set before similarity search, which can be efficient if the index supports filtered traversal. Post-filtering retrieves top neighbors and discards those that fail the filter, which is simple but can return too few results when the filter is selective. Some graph indexes traverse only eligible nodes, while partition indexes restrict which cells are probed. Access control must be enforced in the retrieval layer, not only in the prompt. Test recall and latency for selective filters, validate metadata at ingestion, and keep authorization logic consistent across lexical, dense, and cached search paths.

**Use it when:** Results must respect access control, freshness, tenant boundaries, document type, or other structured constraints.

**Avoid it when:** Filters are unreliable or missing, or when post-filtering would silently return too few results without a fallback strategy.

**See also:** [Hybrid Search](#hybrid-search); [Chunking](#chunking); [Approximate Nearest Neighbor (ANN)](#approximate-nearest-neighbor)

**Sources:** Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (2008); Gollapudi et al., *Filtered-DiskANN: Graph Algorithms for Approximate Nearest Neighbor Search with Filters* (2023).

## Data and Feature Pipelines

<a id="data-ingestion"></a>
### Data Ingestion

**Family:** Data › Collection and landing  
**Maturity:** Established  
**Covers:** Data Ingestion, ingestion pipeline, raw landing zone, source acquisition

**What it does:** Pulls raw records from sources such as databases, APIs, files, logs, sensors, and streams and lands them in a controlled storage layer. It records source identity, timestamps, schemas, and ingestion status so later stages can process the data reliably.

**Improves:** Training and analytics pipelines become repeatable because every record has a known origin and arrival path. Incremental updates, retries, and backfills are easier to manage.

**Makes worse:** Source changes, schema drift, malformed payloads, and duplicate deliveries can corrupt downstream data. PII and access controls must be handled at the boundary, or sensitive data spreads into every later store.

**Pros:**
- Creates one controlled entry point with provenance and replayable raw history.
- Separates extraction problems from cleaning, labeling, and training work.

**Cons:**
- Requires monitoring, schema management, and backpressure handling.
- Raw landing zones can become costly, ungoverned data swamps.

**Full description:** Ingestion is the boundary between the messy outside world and the controlled data pipeline. A connector authenticates to a source, extracts records, and writes them to a raw or bronze layer with minimal transformation. Good systems assign stable identifiers, record extraction time and source version, split large payloads into manageable objects, and track checkpoints for incremental reads. Batch, change-data-capture, and streaming sources need different failure handling: a missed file, a duplicated event, or a late arrival can all break downstream assumptions. Access control and PII discovery belong here, before copies multiply. Ingestion should be idempotent so a retry does not create duplicate records, and it should emit metrics for volume, latency, and errors. Raw data should remain replayable so that bugs in cleaning or labeling do not force a new extraction.

**Use it when:** Data comes from multiple changing sources, or you need provenance, replay, and incremental updates for training or analytics.

**Avoid it when:** A small one-off dataset is already stable, and a heavyweight ingestion platform would add more operational burden than value.

**See also:** [Data Validation](#data-validation); [Data Cleaning](#data-cleaning); [Lineage Tracking](#lineage-tracking)

**Sources:** Kleppmann, *Designing Data-Intensive Applications* (2017); Sculley et al., *Hidden Technical Debt in Machine Learning Systems* (2015).

<a id="data-validation"></a>
### Data Validation

**Family:** Data › Quality control  
**Maturity:** Established  
**Covers:** Data Validation, schema validation, data contracts, range checks, drift checks, data quality tests

**What it does:** Checks incoming or transformed data against expected schemas, types, ranges, uniqueness rules, freshness, and distribution statistics. It flags or blocks records that violate the contract before they reach training or serving.

**Improves:** Broken pipelines fail early with clear diagnostics instead of silently degrading a model. Data contracts make ownership and expectations explicit across teams.

**Makes worse:** Static rules generate false alarms when legitimate behavior changes, and validation cannot prove semantic correctness. Each new schema or domain adds rules and maintenance work.

**Pros:**
- Catches schema breaks, missing fields, and distribution shifts before they cause damage.
- Makes data assumptions testable and visible to engineers.

**Cons:**
- Rules need ownership and regular review as sources evolve.
- Passing checks does not guarantee that labels or content are correct.

**Full description:** Validation can be viewed as unit tests for data. Structural checks verify column names, types, null rates, and referential integrity. Statistical checks compare ranges, quantiles, class balance, and feature distributions with a reference window. Freshness checks ensure that a daily table actually arrived. Data contracts document these expectations and assign consequences when they fail. Validation should distinguish hard failures that stop the pipeline from warnings that open an incident. In production, compare both batch and serving features so that training-serving skew is caught. Overly strict thresholds create alert fatigue, while purely descriptive dashboards are often ignored. Start with the checks that would have prevented real past incidents, version the rules with the pipeline, and add drift checks on model inputs and outputs.

**Use it when:** Data arrives from several owners or changes often, or when silent data corruption would be expensive to detect later.

**Avoid it when:** Validation is reduced to a rubber stamp with no owner or remediation path, or when checks would block all fresh data during expected seasonal shifts.

**See also:** [Data Ingestion](#data-ingestion); [Data Cleaning](#data-cleaning); [Feature Store](#feature-store)

**Sources:** Breck et al., *The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction* (2017); Polyzotis et al., *Data Management Challenges in Production Machine Learning* (2017).

<a id="data-cleaning"></a>
### Data Cleaning

**Family:** Data › Preparation  
**Maturity:** Established  
**Covers:** Data Cleaning, data cleansing, normalization, record repair, malformed record removal

**What it does:** Detects and corrects malformed, inconsistent, duplicated, or irrelevant records. Operations include trimming whitespace, normalizing encodings and units, fixing types, imputing missing values, and removing unusable rows.

**Improves:** Downstream models see more consistent inputs, fewer spurious patterns, and fewer failures from type or encoding errors. Clean schemas also make feature engineering and evaluation more reliable.

**Makes worse:** Cleaning can delete rare but valid cases, introduce bias through imputation, or erase the signal that an anomaly represented. Aggressive normalization can also create false duplicates or destroy information needed for auditing.

**Pros:**
- Removes obvious noise and inconsistencies cheaply before model training.
- Makes datasets easier to join, compare, and version.

**Cons:**
- Every repair rule encodes assumptions that may be wrong for some groups.
- Irreversible transformations can make provenance and debugging harder.

**Full description:** Cleaning turns raw records into a usable form. Common steps include Unicode normalization, timestamp parsing, unit conversion, missing-value handling, outlier review, and removal of test or placeholder rows. Cleaning rules should be explicit, versioned, and tested on samples so that they do not quietly overfit the training set. Preserve raw data and record the transformations applied, either in a cleaning script or a lineage graph. Distinguish deterministic repairs, such as decoding HTML entities, from statistical imputations, which add assumptions. For sensitive attributes, review whether cleaning or dropping missing values changes group representation. Cleaning is not a one-time step: source formats drift, and a rule that helps one language or sensor may harm another. Use validation checks after cleaning and compare model behavior before and after major cleaning changes.

**Use it when:** Raw data contains malformed records, inconsistent units, encoding problems, or missing values that would break downstream processing.

**Avoid it when:** Cleaning would delete rare events that matter, or when the transformation cannot be audited and the original data cannot be preserved.

**See also:** [Data Validation](#data-validation); [Deduplication](#deduplication); [Data Filtering](#data-filtering)

**Sources:** Rahm & Do, *Data Cleaning: Problems and Current Approaches* (2000); Sambasivan et al., *Everyone Wants to Do the Model Work, Not the Data Work* (2019).

<a id="deduplication"></a>
### Deduplication

**Family:** Data › Quality control  
**Maturity:** Established  
**Covers:** Deduplication, data deduplication, exact deduplication, training-data deduplication, URL deduplication, duplicate removal

**What it does:** Finds and removes repeated records, exact duplicates, and repeated source documents before training or evaluation. It can operate on raw text, normalized content hashes, URLs, images, or near-identical candidates.

**Improves:** Wasted training compute falls, memorization of repeated strings drops, and the model sees a more diverse sample. Removing duplicates shared between training and evaluation also reduces inflated test scores.

**Makes worse:** Deduplication can remove legitimately repeated patterns such as common code idioms or rare events that deserve weight. Aggressive URL or hash rules can drop distinct content, and building exact matches still misses paraphrases.

**Pros:**
- Reduces memorization and overfitting to repeated examples.
- Lowers storage and training cost with relatively simple rules.

**Cons:**
- Deciding what counts as the same example requires domain judgment.
- Does not catch semantic or paraphrased duplication by itself.

**Full description:** Deduplication starts with a definition of equality. Exact hashing after normalization removes identical documents and repeated boilerplate. URL-based rules collapse mirrored pages, and content hashes catch copies with different filenames. Near-duplicate methods extend this to documents that differ slightly. Deduplication should happen before splitting training and evaluation data; otherwise the same document can appear in both and make evaluation look better than it is. For language models, deduplicating pretraining data has been shown to reduce memorized output and improve training efficiency. Yet frequency is sometimes informative: repeated legal clauses or common API patterns may deserve representation. Keep counts or sampling weights when duplicates are collapsed so that legitimate prevalence is not lost. Record duplicate clusters in the lineage graph for audits.

**Use it when:** Large corpora are assembled from many scraped or user sources where repetition is likely.

**Avoid it when:** Repetition carries legitimate frequency information that the model must learn, or when dedup rules would erase rare classes.

**See also:** [Near-Duplicate Detection](#near-duplicate-detection); [Data Decontamination](#data-decontamination); [Data Cleaning](#data-cleaning)

**Sources:** Broder, *On the Resemblance and Containment of Documents* (1997); Lee et al., *Deduplicating Training Data Makes Language Models Better* (2022).

<a id="near-duplicate-detection"></a>
### Near-Duplicate Detection

**Family:** Data › Similarity and quality control  
**Maturity:** Established  
**Covers:** Near-Duplicate Detection, near-duplicate detection, MinHash, MinHash LSH, SimHash, shingling, fuzzy deduplication, semantic deduplication

**What it does:** Measures similarity between records that are not byte-identical. It converts each record into shingles, signatures, or embeddings and groups records whose similarity exceeds a threshold.

**Improves:** It catches copied-and-edited documents, mirrored pages, template text, and paraphrased duplicates that exact hashing misses. It also supports decontamination and diversity analysis.

**Makes worse:** Thresholds trade false positives against missed duplicates, and boilerplate or common phrases create spurious matches. Embedding-based detection adds model dependence and compute, while shingling misses paraphrases that change most words.

**Pros:**
- Scales to large corpora with locality-sensitive hashing and compact signatures.
- Finds template and copied-content duplicates that exact hashes miss.

**Cons:**
- Similarity thresholds need tuning on the real corpus and language mix.
- Semantic similarity can merge documents that are related but not redundant.

**Full description:** Near-duplicate detection represents each document as a set of shingles or features. MinHash estimates Jaccard similarity from compact signatures, and locality-sensitive hashing groups documents likely to exceed a threshold without comparing every pair. SimHash produces a small fingerprint for similar documents and is efficient for web-scale jobs. Embedding-based methods catch paraphrases but add model cost and opaque thresholds. Results depend on shingle size, normalization, and threshold; a threshold that works for English web pages may fail for code or tables. Near-duplicate detection is useful for deduplication, benchmark decontamination, and diversity measurement. Keep cluster representatives and duplicate counts rather than discarding information silently, and manually review samples near the threshold before trusting an aggressive pipeline.

**Use it when:** Scraped corpora or user-generated collections likely contain mirrored, templated, or lightly edited copies of the same content.

**Avoid it when:** Records are short or naturally formulaic, so similarity scores cannot distinguish duplication from valid shared structure.

**See also:** [Deduplication](#deduplication); [Data Decontamination](#data-decontamination); [Data Filtering](#data-filtering)

**Sources:** Broder, *On the Resemblance and Containment of Documents* (1997); Charikar, *Similarity Estimation Techniques from Rounding Algorithms* (2002).

<a id="data-filtering"></a>
### Data Filtering

**Family:** Data › Quality and policy control  
**Maturity:** Established  
**Covers:** Data Filtering, quality filtering, heuristic filters, classifier-based filtering, language filtering, safety filtering, dataset curation filters

**What it does:** Keeps or removes records based on rules, classifiers, scores, or policy criteria. Filters may target language, length, toxicity, spam, duplicated boilerplate, educational value, or domain relevance.

**Improves:** Training data quality and mixture control improve, and clearly harmful or off-topic material is removed before it influences the model. Filtering can also shrink datasets and reduce training cost.

**Makes worse:** Classifiers and heuristics encode bias and can systematically remove minority dialects, languages, or legitimate edge cases. Filtering can also become a hidden feedback loop when a model's own judgments generate the next training set.

**Pros:**
- Cheaply removes junk, spam, and clearly unwanted content at scale.
- Lets teams shape domain and language balance before training.

**Cons:**
- Quality and safety scores are imperfect and can be gamed or biased.
- Threshold choices strongly affect coverage and are hard to audit.

**Full description:** Data filtering turns a broad corpus into a training set. Heuristic filters remove records that are too short, too long, mostly symbols, or dominated by boilerplate. Language identification filters select target languages. Classifier-based filters score quality, toxicity, or relevance and keep records above a threshold. Model-based judging can add nuanced criteria, but it introduces the judge's biases and possible self-preference. Filters interact: removing short documents may remove valid dialogue turns, and safety filters may disproportionately delete content from marginalized groups. Treat filtering as a measured intervention. Track retention rates by source, language, and demographic slice; review samples near thresholds; and record filter versions with the dataset. A smaller, well-curated dataset can outperform a larger uncurated one, but curation must be evaluated on the capabilities and groups that matter.

**Use it when:** Raw data is noisy or uneven, or policy requires removing unsafe, irrelevant, or low-quality content before training.

**Avoid it when:** Filter thresholds are untested, the filter would erase important minority content, or a model-judge feedback loop is not being monitored.

**See also:** [Data Mixture](#data-mixture); [Data Decontamination](#data-decontamination); [Data Cleaning](#data-cleaning)

**Sources:** Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (2020); Gao et al., *The Pile: An 800GB Dataset of Diverse Text for Language Modeling* (2020).

<a id="data-decontamination"></a>
### Data Decontamination

**Family:** Data › Evaluation integrity  
**Maturity:** Established  
**Covers:** Data Decontamination, benchmark decontamination, test-set leakage, contamination detection, train-test overlap removal

**What it does:** Checks whether training data overlaps with evaluation benchmarks and removes or marks the overlapping examples. It uses exact matching, n-gram overlap, near-duplicate detection, or embedding similarity depending on the risk of paraphrase leakage.

**Improves:** Evaluation scores become more trustworthy because the model cannot simply recall the test answer. It also helps separate genuine generalization from memorization.

**Makes worse:** Decontamination cannot catch every paraphrase or derived problem, and aggressive matching may remove related training examples that teach the same skill. Benchmark contamination can persist through synthetic data, translations, or hidden test variants.

**Pros:**
- Reduces inflated benchmark scores and improves the meaning of evaluation.
- Can be automated with substring and near-duplicate checks before release.

**Cons:**
- No practical method detects all semantic leakage.
- Over-decontamination can distort the training distribution and weaken useful skills.

**Full description:** Decontamination compares training records with evaluation items and removes matches. Simple n-gram matching catches copied questions and answers. Near-duplicate methods catch small edits, and embedding-based methods can flag paraphrases. However, a model may learn a benchmark's answer pattern from a related example without literal overlap. Contamination checks should cover not only the final training corpus but also instruction-tuning sets, synthetic data, retrieval indexes, and data generated by other models. Document the matching method, threshold, and benchmark version. Hold out a private evaluation set that never enters the pipeline, and treat benchmark scores as one signal among many. When overlap is found, decide whether to remove the training example, remove the benchmark item, or report a contaminated score; do not quietly keep the overlap.

**Use it when:** You report benchmark results, compare models, or build training data from web sources that may contain public test sets.

**Avoid it when:** Decontamination would remove all examples of a required capability; in that case, use a private evaluation set and document the limitation.

**See also:** [Deduplication](#deduplication); [Near-Duplicate Detection](#near-duplicate-detection); [Data Validation](#data-validation)

**Sources:** Brown et al., *Language Models are Few-Shot Learners* (2020); Sainz et al., *NLP Evaluation in Trouble: On the Need to Measure LLM Data Contamination for Each Benchmark* (2023).

<a id="data-mixture"></a>
### Data Mixture

**Family:** Data › Training composition  
**Maturity:** Established  
**Covers:** Data Mixture, data mixing, domain weights, sampling proportions, mixture weights, data curriculum

**What it does:** Controls the proportion of each source, domain, task, or language in a training run. Weights can be fixed, tuned on validation data, or changed over the course of training.

**Improves:** The model allocates capacity toward desired capabilities and balances general knowledge with specialized skills. Upweighting small high-quality sources can improve behavior without adding much data.

**Makes worse:** Mixture weights are expensive to tune and can trade one capability for another. Small changes can shift benchmark results or group fairness, and a mixture tuned on one model size may not transfer to another.

**Pros:**
- Directly shapes what the model sees and which capabilities receive capacity.
- Can be adjusted without changing the underlying datasets.

**Cons:**
- Requires many expensive training runs or reliable scaling proxies.
- Encourages overfitting to whichever validation tasks define the objective.

**Full description:** A data mixture specifies how examples are sampled during training. A simple implementation samples source `i` with probability `p_i`; a more adaptive implementation changes `p_i` across training stages or upsamples examples with high learning value. Mixture design matters as much as raw dataset size: repeating high-quality instruction data may help more than adding noisy web text. At the same time, over-weighting one domain can cause forgetting or reduce broad robustness. Tune on a representative validation suite, not only a single benchmark, and report mixture weights with the model. If different model sizes use different optimal mixtures, use small-scale runs to propose candidates and verify at target scale. Watch for domain collapse, where a few sources dominate, and for evaluation sets that leak into the mixture.

**Use it when:** You combine heterogeneous sources and need to control capability balance, language coverage, or domain specialization.

**Avoid it when:** You have no reliable validation signal for the mixture, or the pipeline cannot track which source each example came from.

**See also:** [Data Filtering](#data-filtering); [Dataset Sharding](#dataset-sharding); [Sequence Packing](#sequence-packing)

**Sources:** Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (2020); Gao et al., *The Pile: An 800GB Dataset of Diverse Text for Language Modeling* (2020).

<a id="dataset-sharding"></a>
### Dataset Sharding

**Family:** Data › Storage and parallel access  
**Maturity:** Established  
**Covers:** Dataset Sharding, sharding, dataset shards, data partitioning for training, shard files

**What it does:** Splits a dataset into independent pieces called shards so that many workers can read, process, and checkpoint different parts in parallel. Shards may be files, row groups, or hash partitions, often with a manifest that maps each worker to its shards.

**Improves:** Large datasets become practical to read and process across machines, and a failed worker can resume from its shard checkpoint. Parallel readers can saturate storage and accelerator throughput.

**Makes worse:** Uneven shard sizes create stragglers, many small files stress storage metadata, and repartitioning later is expensive. If shards correlate with labels, domains, or time, naive training can produce biased batches.

**Pros:**
- Enables parallel loading, distributed processing, and fault recovery.
- Separates storage layout from the model training loop.

**Cons:**
- Imbalanced or badly correlated shards can distort training and slow jobs.
- Re-sharding large datasets is costly and may need rewriting metadata or indexes.

**Full description:** Sharding divides a dataset into units that can be processed independently. A common approach stores records in large columnar or binary files, then gives each distributed worker a subset of files or row ranges. Deterministic hash partitioning spreads examples evenly, while range or domain partitioning keeps related records together. A manifest records shard sizes, checksums, and assignment so that jobs can be resumed. Shuffling must happen across the whole dataset or through a shared sampler; otherwise every epoch sees the same shard order. Check for shard skew before scaling out, because one oversized shard can delay the entire job. For large model training, shard boundaries also affect data loader throughput; choosing a shard size that matches storage block sizes and worker memory reduces overhead.

**Use it when:** The dataset is too large for one process or machine, or you need resumable and parallel training.

**Avoid it when:** A single small dataset fits comfortably in memory and sharding only adds manifest, shuffle, and file-management complexity.

**See also:** [Streaming Dataset](#streaming-dataset); [Data Mixture](#data-mixture); [Dataset Versioning](#dataset-versioning)

**Sources:** Kleppmann, *Designing Data-Intensive Applications* (2017); Zaharia et al., *Resilient Distributed Datasets: A Fault-Tolerant Abstraction for In-Memory Cluster Computing* (2012).

<a id="sequence-packing"></a>
### Sequence Packing

**Family:** Data › Batching efficiency  
**Maturity:** Established  
**Covers:** Sequence Packing, sample packing, packing with boundary masks, concatenated examples, cross-contamination masking

**What it does:** Concatenates several short training examples into one longer sequence up to the model's context length. Boundary markers or block-diagonal attention masks keep examples from attending to each other.

**Improves:** Accelerator utilization rises because fewer tokens are wasted on padding. Throughput improves substantially for short examples such as classification, chat turns, or instruction pairs.

**Makes worse:** If the attention mask, position handling, or loss masking is wrong, examples leak into each other and corrupt training. Packing also complicates per-example metrics and debugging because one row mixes several examples.

**Pros:**
- Reduces padding waste and raises tokens processed per second.
- Lets long-context hardware run near capacity on short datasets.

**Cons:**
- Requires careful boundary-aware attention and loss masks.
- Bugs are subtle because training loss can look normal while examples contaminate each other.

**Full description:** Sequence packing treats a batch row as a container rather than a single example. It fills the context window with complete or truncated examples separated by end-of-sequence tokens. For a standard causal Transformer, concatenation alone is dangerous: tokens in a later example would attend to tokens from an earlier example. Implementations therefore use block-diagonal attention masks, reset position identifiers at each boundary, or run separate sequences in a custom kernel. The loss must be masked so padding and boundary tokens do not dominate. Packing is common for supervised fine-tuning and pretraining on short samples. Test it with a targeted check: compare logits and loss for packed versus unpacked examples. If they differ, the mask or position reset is wrong. Also track example-level loss for evaluation rather than relying on packed-batch averages.

**Use it when:** Many training examples are much shorter than the context window and throughput is limited by padding.

**Avoid it when:** The model stack cannot enforce example boundaries reliably, or examples are already close to the maximum context length.

**See also:** [Dynamic Padding](#dynamic-padding); [Length Bucketing](#length-bucketing); [Data Mixture](#data-mixture)

**Sources:** Krell et al., *Efficient Sequence Packing without Cross-Contamination: Accelerating Large Language Models without Impacting Performance* (2021); Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (2020).

<a id="dynamic-padding"></a>
### Dynamic Padding

**Family:** Data › Batching efficiency  
**Maturity:** Established  
**Covers:** Dynamic Padding, per-batch padding, batch-max padding, pad-to-longest, padding tokens

**What it does:** Pads each batch only to the longest sequence in that batch instead of to a fixed global maximum. Shorter sequences receive padding tokens for that batch only, and the mask marks which positions are real.

**Improves:** Memory use and compute drop when sequences vary in length, because batches of short examples no longer carry full-context padding. It is simple to add in most data loaders.

**Makes worse:** Batch shapes change from step to step, which can trigger recompilation in compiled models and reduce kernel stability. Batches with one very long example still pay its full cost.

**Pros:**
- Easy throughput win with minimal changes to the data pipeline.
- Avoids wasting compute on padding tokens for short batches.

**Cons:**
- Variable shapes can hurt compiled execution and cause memory fragmentation.
- Requires correct attention and loss masks so padding never affects predictions.

**Full description:** Dynamic padding is the default padding strategy in many sequence frameworks. A batch sampler gathers examples, the collator finds the maximum length in that batch, and shorter examples are padded to that length. Attention masks tell the model to ignore pad positions, and labels for pad positions are set to an ignore index. The alternative, padding every example to the dataset or model maximum, gives static shapes but wastes substantial memory and compute on mixed-length data. Dynamic padding works well with length bucketing and sequence packing. The main risk is performance variance from shape changes; some serving and training stacks round sequence lengths to buckets to regain static shapes while keeping most of the savings. Always verify that padding does not change a real example's logits and that loss normalization counts only real tokens.

**Use it when:** Batches contain variable-length sequences and the framework supports masking and dynamic shapes.

**Avoid it when:** The compiled model requires static shapes, or sequence length variance is so wide that bucketing and packing are better suited.

**See also:** [Length Bucketing](#length-bucketing); [Sequence Packing](#sequence-packing); [Data Loader and Prefetching](#data-loader-and-prefetching)

**Sources:** Hugging Face Transformers documentation, *Padding and Truncation*; Krell et al., *Efficient Sequence Packing without Cross-Contamination* (2021).

<a id="length-bucketing"></a>
### Length Bucketing

**Family:** Data › Batching efficiency  
**Maturity:** Established  
**Covers:** Length Bucketing, length-based batching, bucketed sampler, similar-length batching, sequence bucketing

**What it does:** Groups training examples with similar sequence lengths into the same batch. A bucketed sampler sorts or hashes examples into length bins so that padding per batch stays small.

**Improves:** Padding waste falls without changing the model architecture. Batch shapes are more predictable than fully dynamic padding, which helps some compiled stacks.

**Makes worse:** If examples are processed in length order without enough shuffling, batches become correlated with length or source, hurting training diversity. Bucket boundaries add sampler complexity and can interact badly with distributed workers.

**Pros:**
- Reduces padding and compute while keeping batches reasonably homogeneous.
- Works well with dynamic padding and multi-worker loading.

**Cons:**
- Too little shuffling creates biased or non-independent batches.
- Bucket definitions and distributed assignment need careful testing.

**Full description:** Length bucketing is a compromise between random batching and full sorting. Examples are placed into buckets by length, batches are formed within buckets, and batch order is shuffled across epochs. The simplest version sorts the dataset by length, cuts it into mini-batches, then shuffles the batch order. That saves padding but introduces correlation between examples in a batch and can make the last batch tiny. A bucketed sampler shuffles within buckets and randomizes which buckets feed each step. In distributed training, each worker must still see a representative stream; otherwise one worker may get all short examples and others all long examples. Bucketing is especially useful for speech, code, and long-document training where sequence length varies widely. Monitor both throughput and whether length-correlated gradient noise affects model quality.

**Use it when:** Sequence lengths vary substantially and padding waste is a measurable part of training cost.

**Avoid it when:** Simple random batching already fills the context window, or the sampler cannot shuffle enough to preserve training diversity.

**See also:** [Dynamic Padding](#dynamic-padding); [Sequence Packing](#sequence-packing); [Data Loader and Prefetching](#data-loader-and-prefetching)

**Sources:** Ott et al., *fairseq: A Fast, Extensible Toolkit for Sequence Modeling* (2019); Krell et al., *Efficient Sequence Packing without Cross-Contamination* (2021).

<a id="streaming-dataset"></a>
### Streaming Dataset

**Family:** Data › Scalable loading  
**Maturity:** Established  
**Covers:** Streaming Dataset, iterable dataset, streaming data loader, on-the-fly reading, shuffle buffer

**What it does:** Reads examples incrementally from storage or a remote source instead of materializing the full dataset in memory. A shuffle buffer mixes recently arrived examples, and checkpoints record how far a run has consumed.

**Improves:** Datasets larger than memory or local disk become trainable, startup latency drops, and data can be processed as it arrives. Streaming also simplifies working with remote or sharded object stores.

**Makes worse:** Reproducibility is harder because remote files can change and shuffle buffers depend on read order. Random access, epoch boundaries, and exact resumes need explicit design and can break silently.

**Pros:**
- Handles very large or continuously updated corpora without full downloads.
- Keeps memory bounded and overlaps data transfer with compute.

**Cons:**
- Shuffle quality is limited by buffer size and read order.
- Failures in remote sources can stall training, and exact reproducibility is harder.

**Full description:** A streaming dataset exposes an iterator rather than a random-access table. Under the hood it may open sharded web datasets, object-store files, or a database cursor. A shuffle buffer fills with examples, returns a random example from the buffer, and replaces it with the next read. The larger the buffer, the better the mixing, but the more memory and startup time it needs. Iterable datasets do not have a stable length in many frameworks, so epoch boundaries must be defined by the pipeline. Checkpointing a streaming loader requires recording shard position, buffer contents, and sampler state if exact resume matters. For large-scale training, streaming is often the only practical option, but teams should log dataset versions and read ranges so a model can be traced back to the exact data it saw.

**Use it when:** The corpus is too large for local storage, lives in remote object storage, or grows over time.

**Avoid it when:** You need exact random access, strict reproducibility, or small datasets that fit easily in memory.

**See also:** [Dataset Sharding](#dataset-sharding); [Data Loader and Prefetching](#data-loader-and-prefetching); [Dataset Versioning](#dataset-versioning)

**Sources:** Lhoest et al., *Datasets: A Community Library for Natural Language Processing* (2021); Kleppmann, *Designing Data-Intensive Applications* (2017).

<a id="synthetic-data-generation"></a>
### Synthetic Data Generation

**Family:** Data › Generated training data  
**Maturity:** Established  
**Covers:** Synthetic Data Generation, synthetic data, self-instruct data, teacher-generated data, simulation-generated data, generated examples

**What it does:** Creates new training examples with rules, simulators, data augmentation, or generative models. A teacher model may produce instructions, answers, dialogues, code, or images that become training data for a student or for the same model family.

**Improves:** Data volume and coverage grow without collecting every example from people. Synthetic data can target rare cases, protect privacy by avoiding real records, and supply labels at low marginal cost.

**Makes worse:** Generated data can repeat the teacher's errors, biases, and style, and training on too much of it can narrow diversity or degrade as errors compound. Provenance and licensing are easy to lose, and evaluation on generated data may flatter the model that made it.

**Pros:**
- Scales targeted examples and covers rare or expensive scenarios.
- Can reduce reliance on personal or proprietary source data.

**Cons:**
- Errors and biases are amplified when the generator is also the teacher.
- Risk of model collapse or feedback loops when generation and training repeat without fresh data.

**Full description:** Synthetic data generation is a family of methods, not one technique. Rule-based templates produce controlled variations; simulators produce labeled sensor data; generative models produce text, code, images, or audio. Self-instruct pipelines ask a strong model to propose tasks and solutions, then filter them for quality and diversity. Synthetic data is most useful when mixed with real data, filtered by independent checks, and evaluated on real held-out tasks. Watch for several failure modes: the generator's blind spots become the student's, synthetic examples drift in style, and repeated training on model outputs can shrink diversity. Keep generator version, prompts, filters, and source data in the lineage record. If privacy is the goal, verify that synthetic records do not leak rare real values.

**Use it when:** Real data is scarce, expensive, private, or missing rare scenarios, and you can validate generated examples independently.

**Avoid it when:** The generator's errors are unknown, no real evaluation set exists, or generation would mostly recycle the same narrow patterns.

**See also:** [Data Filtering](#data-filtering); [Data Decontamination](#data-decontamination); [Data Augmentation Pipeline](#data-augmentation-pipeline)

**Sources:** Wang et al., *Self-Instruct: Aligning Language Models with Self-Generated Instructions* (2023); Frid-Adar et al., *GAN-Based Synthetic Medical Image Augmentation for Increased CNN Performance in Liver Lesion Classification* (2018).

<a id="data-augmentation-pipeline"></a>
### Data Augmentation Pipeline

**Family:** Data › Training-time transformation  
**Maturity:** Established  
**Covers:** Data Augmentation Pipeline, augmentation pipeline, online augmentation, offline augmentation, transform chains, Data Augmentation

**What it does:** Applies label-preserving transformations to training examples, either ahead of time or on the fly. Image pipelines may crop, flip, color-jitter, or mix images; text pipelines may swap, delete, or paraphrase; audio pipelines may add noise or shift time.

**Improves:** Effective dataset size and diversity increase, which can improve robustness to nuisance variation. Online augmentation keeps storage small and changes transforms each epoch.

**Makes worse:** A transform that changes the label or meaning teaches the model wrong associations. Online augmentation adds CPU cost and can become a bottleneck, and train-serving transform differences cause silent skew.

**Pros:**
- Cheap way to improve robustness and reduce overfitting.
- Online pipelines create fresh variations without storing extra copies.

**Cons:**
- Every transform is a domain-specific assumption that can be wrong.
- Must stay consistent with preprocessing at inference time.

**Full description:** An augmentation pipeline is an ordered set of transforms applied to an input and, when needed, to its label or boxes. For images, geometric transforms must update bounding boxes and masks; for text, token swaps must preserve intent; for audio, additive noise must not overpower speech. Offline augmentation writes new examples to storage, giving reproducibility but using more space. Online augmentation runs inside the data loader and gives different samples each epoch, which improves diversity but adds CPU load. The general regularization method is covered under Data Augmentation in the regularization and adaptation file; this entry focuses on pipeline mechanics. Version the transform configuration, log random seeds for audit samples, and make sure the exact same normalization and resizing run at serving time.

**Use it when:** Training data is limited or nuisance variation is high, and transforms preserve the target label.

**Avoid it when:** Labels are fragile, transforms are not validated, or training and serving preprocessing cannot be kept aligned.

**See also:** [Synthetic Data Generation](#synthetic-data-generation); [Data Ingestion](#data-ingestion); [Feature Scaling](#feature-scaling)

**Sources:** Shorten, Khoshgoftaar & Furht, *Text Data Augmentation for Deep Learning* (2021); Cubuk et al., *AutoAugment: Learning Augmentation Strategies from Data* (2019).

<a id="feature-scaling"></a>
### Feature Scaling

**Family:** Data › Feature preparation  
**Maturity:** Established  
**Covers:** Feature Scaling, Standardization, Min-Max Scaling, z-score scaling, robust scaling, feature normalization

**What it does:** Rescales numeric features to comparable ranges before training or distance-based prediction. Standardization centers each feature and divides by its standard deviation; min-max scaling maps values to a fixed interval such as zero to one; robust scaling uses quantile statistics to resist outliers.

**Improves:** Gradient-based models converge more reliably when features have similar scales, and distance-based methods stop letting one large-range feature dominate. Coefficients and calibration become easier to compare.

**Makes worse:** Fitting scalers on the full dataset leaks test information, and outliers can compress most values if min-max scaling is used blindly. Tree models may gain little, while train-serving skew creates silent errors.

**Pros:**
- Simple, fast preprocessing that improves optimization and distance fairness.
- Standardization keeps outliers less dominant than min-max scaling.

**Cons:**
- Scalers must be fitted only on training data and reused everywhere else.
- Not all models benefit, so it can add complexity without improving accuracy.

**Full description:** Feature scaling brings variables onto comparable numeric footing. Standardization computes `(x - mean) / std`; min-max scaling computes `(x - min) / (max - min)` with optional clipping; robust scaling subtracts the median and divides by an interquartile range. Fit the scaler on the training split only, then store its parameters with the model and apply the identical transform at validation, test, and serving time. Missing values and outliers need explicit handling, because they can distort both mean and range. Linear models, support vector machines, neural networks, k-means, and PCA are usually scale-sensitive; decision trees and many gradient-boosted trees are mostly scale-invariant. Check whether scaling improves validation performance and calibration, and include its parameters in the feature lineage record.

**Use it when:** Features have very different units or ranges and the model uses gradients, distances, kernels, or regularization on numeric inputs.

**Avoid it when:** The model is scale-invariant and scaling only adds leakage or train-serving mismatch risk.

**See also:** [Feature Hashing](#feature-hashing); [Target Encoding](#target-encoding); [Feature Store](#feature-store)

**Sources:** Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed., 2022); scikit-learn User Guide, *Preprocessing Data*.

<a id="feature-hashing"></a>
### Feature Hashing

**Family:** Data › Feature transformation  
**Maturity:** Established  
**Covers:** Feature Hashing, hashing trick, hash kernels, signed feature hashing, hashed feature space

**What it does:** Maps each categorical feature or token to one or more indices in a fixed-size array using a hash function, and optionally applies a sign to reduce collision bias. The model learns weights directly on the hashed indices without building a vocabulary.

**Improves:** Memory stays bounded even when the raw feature space is huge or growing, which is useful for text, ads, and streaming data. New categories can be processed without retraining a vocabulary table.

**Makes worse:** Different features can collide in the same bucket and interfere with each other. The mapping is hard to interpret and audit, and changing the hash function or array size invalidates the learned model.

**Pros:**
- Bounded memory and no vocabulary-building pass.
- Naturally handles new and rare categorical values in online settings.

**Cons:**
- Hash collisions introduce noise and can hurt accuracy on small tables.
- Feature meanings become opaque to debugging and attribution.

**Full description:** Feature hashing applies a hash function such as MurmurHash or a language-level hash to each feature name, takes the result modulo the table size, and uses that index as a feature slot. The signed variant uses one bit of the hash to choose plus or minus one, which reduces the bias of collisions when many features share a bucket. This is the hashing trick used in large-scale linear models, factorization machines, and some neural feature encoders. Table size is the key trade-off: too small causes heavy collisions, while too large wastes memory. Because no vocabulary is stored, the model cannot tell which original feature maps to which weight without recomputation. Hash stability across training and serving is mandatory. Use feature hashing when cardinality is enormous or unbounded; use explicit vocabularies when interpretability matters.

**Use it when:** Categorical or text features have huge or changing cardinality and memory must stay bounded.

**Avoid it when:** The feature space is small enough for an explicit mapping, or collision noise and loss of interpretability are unacceptable.

**See also:** [Feature Scaling](#feature-scaling); [Target Encoding](#target-encoding); [Feature Store](#feature-store)

**Sources:** Weinberger et al., *Feature Hashing for Large Scale Multitask Learning* (2009); scikit-learn User Guide, *Feature Extraction*.

<a id="target-encoding"></a>
### Target Encoding

**Family:** Data › Feature transformation  
**Maturity:** Specialized  
**Covers:** Target Encoding, mean encoding, likelihood encoding, out-of-fold target encoding, smoothed target statistics

**What it does:** Replaces a categorical value with a statistic of the target for that category, such as its mean outcome, usually smoothed toward a global prior. Leakage-safe versions compute the statistic out of fold or with a time-aware split.

**Improves:** High-cardinality categories become a single compact numeric feature that tree and linear models can use without huge one-hot expansions. Encoding can capture category-level risk or rate efficiently.

**Makes worse:** Naive encoding leaks the target into features and produces overly optimistic validation scores. Rare categories are unstable, and the encoding can shift when the target distribution changes over time.

**Pros:**
- Compact representation for categories with many levels, such as postal codes or user IDs.
- Often effective with gradient-boosted trees when fitted carefully.

**Cons:**
- High leakage risk if folds, smoothing, or time order are handled incorrectly.
- Encodings depend on the training target and must be recomputed for new time periods.

**Full description:** Target encoding estimates a category's effect on the target from historical data. A simple version replaces each category with its mean target value; smoothed versions blend that mean with the global mean based on category count, and out-of-fold versions compute each training row's value from other folds. Leakage is the central danger: if a row's own target contributes to its encoding, the model can memorize instead of generalize. Use nested or out-of-fold encoding for validation, and fit encodings on a training window that precedes the prediction time in production. Encodings are especially useful for high-cardinality categorical variables in tabular models, but they can memorize rare categories and amplify historical bias. Store prior statistics and smoothing parameters with the feature definition.

**Use it when:** A categorical feature has high cardinality and a stable historical relationship with the target, and leakage-safe encoding is feasible.

**Avoid it when:** Target rates are unstable over time, categories are very rare, or the pipeline cannot guarantee out-of-fold or time-aware fitting.

**See also:** [Feature Hashing](#feature-hashing); [Feature Scaling](#feature-scaling); [Feature Store](#feature-store)

**Sources:** Micci-Barreca, *A Preprocessing Scheme for High-Cardinality Categorical Attributes in Classification and Prediction Problems* (2001); Kuhn & Johnson, *Applied Predictive Modeling* (2013).

<a id="feature-store"></a>
### Feature Store

**Family:** Data › Feature serving  
**Maturity:** Established  
**Covers:** Feature Store, online feature store, offline feature store, feature platform, point-in-time feature joins, feature registry

**What it does:** Centralizes feature definitions, transformations, storage, and serving for both training and inference. An offline store provides historical values for training, an online store provides low-latency values for serving, and a registry tracks definitions and versions.

**Improves:** Training and serving compute the same features, reducing skew and duplicated logic. Teams reuse features, apply point-in-time joins to avoid leakage, and inspect feature lineage in one place.

**Makes worse:** The platform adds latency, operational ownership, and another component that can fail. Online and offline stores can drift or lag, and centralizing features creates a dependency that slows independent teams.

**Pros:**
- Reduces training-serving skew and duplicated feature code.
- Supports point-in-time correctness, reuse, and governance.

**Cons:**
- Significant platform engineering and operational cost.
- Synchronization bugs between online and offline stores can be hard to detect.

**Full description:** A feature store is the boundary between data engineering and model serving. Feature definitions describe the source, transformation, type, freshness, and owner. The offline store holds historical feature values for training and backfills, while the online store serves the latest values within milliseconds. Point-in-time joins ensure a training row uses only feature values that were available at the prediction timestamp; without this, future information can leak into training. Materialization jobs copy computed values into the online store and must be monitored for lag and partial failures. Not every team needs a full feature store: a small team with one model may do better with a versioned transformation library and a shared batch table. Build or buy a feature store when feature reuse, online latency, and training-serving consistency are recurring problems.

**Use it when:** Several models share features, real-time inference needs fresh values, or training-serving skew and point-in-time correctness are recurring problems.

**Avoid it when:** The team has only a few batch features and can maintain a simpler versioned transformation pipeline.

**See also:** [Data Validation](#data-validation); [Data Loader and Prefetching](#data-loader-and-prefetching); [Lineage Tracking](#lineage-tracking)

**Sources:** Feast documentation, *Feast: The Open Source Feature Store*; Baylor et al., *TFX: A TensorFlow-Based Production-Scale Machine Learning Platform* (2017).

<a id="data-loader-and-prefetching"></a>
### Data Loader and Prefetching

**Family:** Data › Batch feeding  
**Maturity:** Established  
**Covers:** Data Loader, Prefetch Queue, Pinned Data Buffer, data loader workers, pinned host memory, collate function, asynchronous data loading

**What it does:** Turns stored examples into batches and moves them to the training device. It decodes records, applies transforms, groups examples with a collate function, prefetches future batches with worker processes or threads, and may copy batches into page-locked host memory for faster host-to-device transfers.

**Improves:** Accelerators stay busy because data preparation overlaps with model computation. Separating workers from the training loop lets decoding and augmentation scale with CPU cores.

**Makes worse:** Too many workers cause CPU, memory, and storage contention; pinned buffers consume non-pageable memory; and worker failures can hang a run. Ordering, seeds, and resumability become harder across parallel workers.

**Pros:**
- Hides I/O and preprocessing latency behind compute.
- Simple configuration can produce large throughput gains.

**Cons:**
- Worker and queue tuning depends on storage speed, batch size, and model speed.
- Pin memory and prefetch depth can exhaust host RAM without obvious warnings.

**Full description:** A data loader is a pipeline: an index sampler chooses examples, workers read and decode them, a collate function pads and stacks tensors, and a queue hands batches to the training step. Prefetching fills that queue ahead of time so device kernels do not wait on disk or Python transforms. Page-locked, or pinned, host memory lets the runtime use direct memory access for faster and more predictable transfers to a GPU; it is a scarce resource and must be bounded. The right number of workers depends on whether the job is CPU-bound or I/O-bound; more workers are not always faster. Log data wait time as a training metric. If the GPU is idle waiting for batches, increase prefetch or workers; if host memory is exhausted, reduce them. Check that each worker seeds augmentations and shuffles correctly so runs remain reproducible.

**Use it when:** Accelerator utilization is limited by input loading, decoding, or augmentation, or batches must move efficiently to GPUs.

**Avoid it when:** The dataset is already cached in memory or the loader overhead is smaller than the complexity of worker and pinned-memory tuning.

**See also:** [Streaming Dataset](#streaming-dataset); [Sequence Packing](#sequence-packing); [Feature Store](#feature-store)

**Sources:** PyTorch documentation, *torch.utils.data.DataLoader*; NVIDIA CUDA C++ Programming Guide, *Page-Locked Host Memory*.

<a id="dataset-versioning"></a>
### Dataset Versioning

**Family:** Data › Reproducibility  
**Maturity:** Established  
**Covers:** Dataset Versioning, data versioning, dataset snapshots, content-addressed datasets, data revision control

**What it does:** Assigns an immutable identity to a dataset snapshot, including records, metadata, and transformation versions. It may use content hashes, manifest files, or commits in a data version-control system.

**Improves:** Training runs become reproducible and comparable, and teams can roll back a bad data update. Audits can tie a model checkpoint to the exact data revision that produced it.

**Makes worse:** Storing many full snapshots is expensive, and versioning only works if every pipeline uses the recorded version. Large files, streaming sources, and mutable external data make exact versioning difficult.

**Pros:**
- Reproducibility, rollback, and clear model-to-data traceability.
- Makes experiments with data changes comparable across runs.

**Cons:**
- Storage and process overhead, especially for large or rapidly changing datasets.
- Easy to bypass when urgent jobs read unversioned data directly.

**Full description:** Dataset versioning treats data like source code. A revision might point to immutable shard files, a manifest of hashes, and a recipe describing transformations. Instead of copying everything, content-addressed storage deduplicates identical chunks and records only changes between revisions. A training job should record the dataset revision, split definition, and preprocessing version alongside model hyperparameters. For streaming or continuously updated sources, capture at least a time window, source offsets, or a snapshot identifier. Versioning is not only for legal audit: it helps debug why a model changed after a pipeline update and lets teams compare experiments fairly. Enforce versioned reads in the training pipeline; optional versioning is usually ignored under deadline pressure. Also record evaluation sets separately so a data refresh never silently changes the benchmark.

**Use it when:** Models must be reproducible, audited, or compared across data changes, or several teams share evolving datasets.

**Avoid it when:** Data is ephemeral and reproducible from a fixed, versioned source on demand, and snapshot storage would add needless cost.

**See also:** [Lineage Tracking](#lineage-tracking); [Data Validation](#data-validation); [Dataset Sharding](#dataset-sharding)

**Sources:** DVC documentation, *Data Version Control*; Sculley et al., *Hidden Technical Debt in Machine Learning Systems* (2015).

<a id="lineage-tracking"></a>
### Lineage Tracking

**Family:** Data › Provenance and audit  
**Maturity:** Established  
**Covers:** Lineage Tracking, data lineage, provenance metadata, transformation graph, data provenance, dataset lineage

**What it does:** Records how data was created, transformed, joined, and consumed. It links sources, ingestion events, cleaning and filtering steps, feature definitions, dataset versions, and model runs in a graph that can be queried.

**Improves:** Teams can trace a model behavior or bad record back to its source, measure the impact of a data change, and answer audit questions. Duplicate or stale pipelines become visible.

**Makes worse:** Lineage is only as good as the instrumentation that emits it, and metadata can drift or be omitted. Storing detailed provenance for every record adds volume and may itself contain sensitive information.

**Pros:**
- Essential for debugging, compliance, impact analysis, and reproducibility.
- Exposes hidden dependencies between datasets, features, and models.

**Cons:**
- Requires consistent instrumentation across every processing tool.
- Fine-grained lineage can be expensive to store and query.

**Full description:** Lineage tracking captures edges between artifacts. A raw source feeds an ingestion job, which produces a table; a cleaning job filters it; a feature job derives columns; a training run consumes a dataset revision; and evaluation links metrics back to that run. Standards such as W3C PROV provide vocabulary for entities, activities, and agents, while data catalogs and orchestration tools collect metadata automatically. Fine-grained lineage at the record level is powerful for poisoning or leakage investigations but costly; coarse lineage at the dataset and job level is often enough. Preserve identifiers for code commits, container images, and configuration, because data lineage without transformation code is incomplete. Redact secrets and sensitive values from lineage metadata, and test that the graph updates when pipelines change.

**Use it when:** Multiple teams or tools touch the data, or you need auditability, impact analysis, or root-cause debugging.

**Avoid it when:** Instrumentation would be incomplete and give false confidence, or when metadata would expose sensitive data without a redaction plan.

**See also:** [Dataset Versioning](#dataset-versioning); [Data Ingestion](#data-ingestion); [Data Validation](#data-validation)

**Sources:** W3C, *PROV-O: The PROV Ontology* (2013); Sculley et al., *Hidden Technical Debt in Machine Learning Systems* (2015).

## Robotics and Control

<a id="control-policy"></a>
### Control Policy

**Family:** Robotics › Control  
**Maturity:** Established  
**Covers:** Control Policy, feedback policy, closed-loop control policy, observation-to-action policy

**What it does:** Maps observations or estimated state to control actions. The policy may be a hand-designed feedback law, a learned neural network, or a planner that selects actions; in a closed loop it is reapplied as new observations arrive.

**Improves:** A policy converts perception into behavior in real time and can correct disturbances because it reacts to current state rather than following an open-loop script.

**Makes worse:** Partial observability, delays, actuator limits, and distribution shift can make the policy unstable or unsafe. A policy that works in simulation can fail when sensor noise or contact dynamics differ on the robot.

**Pros:**
- Directly connects state estimates to actions, including learned end-to-end behavior.
- Closed-loop feedback rejects disturbances that a fixed trajectory cannot.

**Cons:**
- Learned policies are hard to verify and can fail outside the training distribution.
- Feedback alone cannot enforce safety unless constraints are handled explicitly.

**Full description:** A control policy defines what action to take for each observation. Classical examples include a PID law or a state-feedback controller; learned examples include imitation policies and reinforcement-learning policies. Feedback policies are evaluated as closed-loop systems, not just on one-step prediction error, because small errors change future states and therefore future inputs. Three issues dominate design: how the policy handles partial observability, how it respects actuator and safety constraints, and how it behaves under distribution shift. Learned policies often need a state estimator, action smoothing, and a separate safety filter. When evaluating a policy, test disturbances, delay, sensor dropout, and edge cases, and report failure modes rather than only average return. A policy is only one part of the stack; its guarantees depend on the estimator, planner, and safety layer around it.

**Use it when:** The robot must choose actions continuously from sensor observations and reject disturbances in a closed loop.

**Avoid it when:** A fixed trajectory or open-loop sequence is sufficient, or when the policy cannot be bounded by a safety layer and the risk is high.

**See also:** [PID Controller](#pid-controller); [Model Predictive Control (MPC)](#model-predictive-control); [Imitation-Learned Controller](#imitation-learned-controller)

**Sources:** Åström & Murray, *Feedback Systems: An Introduction for Scientists and Engineers* (2nd ed., 2021); Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018).

<a id="pid-controller"></a>
### PID Controller

**Family:** Robotics › Feedback control  
**Maturity:** Established  
**Covers:** PID Controller, PID control, proportional-integral-derivative controller, integral windup, derivative kick

**What it does:** Computes a control action from three terms: proportional gain times current error, integral gain times accumulated error, and derivative gain times the rate of change of error. The three terms are summed and sent to the actuator.

**Improves:** A PID controller is simple, fast, model-free, and easy to implement on almost any actuator. It rejects constant disturbances through the integral term and damps oscillation through the derivative term.

**Makes worse:** Tuning is manual and interacts with saturation, delay, and noise. Integral windup can cause overshoot after saturation, and derivative action amplifies sensor noise. Multi-variable and strongly nonlinear systems are difficult for a single PID loop.

**Pros:**
- Minimal computation and no plant model are required.
- Well-understood behavior with extensive practical tuning experience.

**Cons:**
- Poor performance on systems with strong coupling, constraints, or long delays.
- Gain tuning may not generalize across payloads, surfaces, or operating points.

**Full description:** The PID law is `u(t) = Kp e(t) + Ki integral(e) dt + Kd de/dt`, where `e` is the difference between the reference and measured output. Proportional action pushes the error down, integral action removes steady-state offset, and derivative action anticipates overshoot. Real implementations add anti-windup clamping on the integral term, derivative filtering, setpoint weighting, and deadbands. Tuning begins with one term at a time or with relay/step-response methods, then validates across operating conditions. PID is common in motor speed loops, temperature control, flight stabilization, and low-level robot joints; higher-level navigation usually uses MPC or a trajectory tracking controller. If you use PID, log saturation, integral state, and command limits, and test with the real actuator delays and noise.

**Use it when:** You need a fast, reliable low-level loop for a mostly linear or well-behaved single-input process.

**Avoid it when:** The system has hard constraints, strong coupling, large delays, or nonlinear dynamics that require prediction or optimization.

**See also:** [Model Predictive Control (MPC)](#model-predictive-control); [Trajectory Tracking Controller](#trajectory-tracking-controller); [Control Policy](#control-policy)

**Sources:** Åström & Murray, *Feedback Systems: An Introduction for Scientists and Engineers* (2nd ed., 2021); Ogata, *Modern Control Engineering* (5th ed., 2010).

<a id="model-predictive-control"></a>
### Model Predictive Control (MPC)

**Family:** Robotics › Optimal and predictive control  
**Maturity:** Established  
**Covers:** Model Predictive Control (MPC), MPC, receding-horizon control, receding-horizon optimization, predictive control

**What it does:** At each control step, MPC uses a dynamic model to predict future states over a finite horizon, optimizes a sequence of actions subject to constraints, applies only the first action, and replans with the new measurement.

**Improves:** Hard constraints on states and actuators can be included directly in the optimization. The controller anticipates future behavior, handles multiple inputs and outputs, and adapts the plan as conditions change.

**Makes worse:** MPC needs a sufficiently accurate model and a solver that runs within the control period. Nonlinear or uncertain dynamics make the optimization expensive and can cause infeasibility when constraints conflict.

**Pros:**
- Handles constraints and previews future dynamics explicitly.
- Replans every step, giving feedback robustness against disturbances.

**Cons:**
- Computational cost grows with horizon, model complexity, and state dimension.
- Performance depends on model fidelity and reliable state estimates.

**Full description:** MPC solves an optimization problem such as minimizing tracking error and control effort over a horizon `N`, subject to `x_{k+1} = f(x_k, u_k)` and constraints `x_k in X`, `u_k in U`. Only the first control input is applied; then the state is re-estimated and the problem is solved again. Linear MPC with convex costs and constraints is the most common form, while nonlinear MPC handles richer dynamics at higher compute cost. In robotics, MPC is used for quadrotor flight, legged locomotion, autonomous driving, and manipulator tracking. Practical concerns include warm-starting the solver, limiting the horizon for real-time execution, handling infeasibility gracefully, and estimating state accurately. If the model drifts, the controller may be confidently wrong; safety filters and model adaptation help close that gap.

**Use it when:** You have a usable dynamics model and must optimize actions under explicit state and actuator constraints.

**Avoid it when:** The control loop is too fast or resource-limited for the solver, no reliable model exists, or simple feedback already meets the need.

**See also:** [Linear Quadratic Control (LQR/LQG)](#linear-quadratic-control); [State Estimator](#state-estimator); [PID Controller](#pid-controller)

**Sources:** Rawlings, Mayne & Diehl, *Model Predictive Control: Theory, Computation, and Design* (2nd ed., 2017); Garcia, Prett & Morari, *Model Predictive Control: Theory and Practice—A Survey* (1989).

<a id="linear-quadratic-control"></a>
### Linear Quadratic Control (LQR/LQG)

**Family:** Robotics › Optimal control  
**Maturity:** Established  
**Covers:** Linear Quadratic Regulator (LQR), Linear Quadratic Gaussian (LQG), LQR, LQG, separation principle

**What it does:** LQR computes state-feedback gains that minimize a quadratic cost for a linear system over an infinite or finite horizon. LQG combines LQR with a Kalman filter when the state is only partially observed, using the separation principle to design the estimator and controller separately.

**Improves:** The controller is optimal for the specified linear model and quadratic cost, and the design is computationally light once gains are computed. LQG brings principled handling of process and measurement noise.

**Makes worse:** LQR assumes linear dynamics and unconstrained inputs; LQG adds Gaussian noise assumptions and can have poor robustness margins. Saturation, nonlinearities, and model mismatch can degrade both methods.

**Pros:**
- Closed-form or offline-computed gains are cheap to evaluate in real time.
- Clear mathematical interpretation of cost weights and uncertainty.

**Cons:**
- Strong assumptions limit direct use on nonlinear or constrained robots.
- LQG robustness can be fragile even when each component looks well designed.

**Full description:** For a linear system `x_{k+1} = A x_k + B u_k` and cost `sum x^T Q x + u^T R u`, the LQR solution is a feedback law `u = -K x` found by solving a Riccati equation. The weight matrices `Q` and `R` encode the trade-off between state error and control effort. When only noisy measurements are available, a Kalman filter estimates the state and LQG applies LQR to that estimate. The separation principle says the estimator and controller can be designed independently for the linear-quadratic-Gaussian problem. In practice, LQR is useful around a hover or balance point, as a baseline for MPC, or as a local controller inside a larger system. Use it when linearization is accurate near the operating point; handle input limits and nonlinearity with gain scheduling, MPC, or safety filters.

**Use it when:** The system is approximately linear with a quadratic objective, or you need a principled low-compute baseline for state feedback.

**Avoid it when:** Inputs saturate frequently, dynamics are strongly nonlinear, or robustness margins cannot be verified.

**See also:** [Model Predictive Control (MPC)](#model-predictive-control); [State Estimator](#state-estimator); [PID Controller](#pid-controller)

**Sources:** Anderson & Moore, *Optimal Control: Linear Quadratic Methods* (1990); Åström & Murray, *Feedback Systems: An Introduction for Scientists and Engineers* (2nd ed., 2021).

<a id="state-estimator"></a>
### State Estimator

**Family:** Robotics › Estimation  
**Maturity:** Established  
**Covers:** State Estimator, Kalman Filter, Extended Kalman Filter (EKF), Unscented Kalman Filter (UKF), particle filter, belief state estimation, robot state estimation

**What it does:** Combines a motion model, sensor measurements, and uncertainty to estimate hidden quantities such as pose, velocity, or contact state. Filters such as the Kalman family and particle filters maintain a belief distribution and update it as each measurement arrives.

**Improves:** The controller gets a cleaner, more complete state than raw sensors provide, and uncertainty estimates support gating and safety checks. Estimates remain available during brief sensor dropouts by predicting with the dynamics model.

**Makes worse:** Wrong noise models, linearization errors, or unmodeled dynamics can cause filters to diverge. Tuning process and measurement noise is difficult, and a confident but wrong estimate can fool both the controller and a safety monitor.

**Pros:**
- Fuses noisy asynchronous measurements with a dynamics model.
- Provides uncertainty estimates that downstream components can use.

**Cons:**
- Model mismatch and bad noise parameters can produce overconfident, wrong estimates.
- Nonlinear and multimodal cases need EKF, UKF, particle filters, or learned estimators.

**Full description:** A state estimator maintains a belief over the robot's hidden state. A Kalman filter handles linear dynamics and Gaussian noise with a prediction step and a correction step; the extended Kalman filter linearizes nonlinear models, the unscented Kalman filter propagates sigma points, and particle filters represent multimodal beliefs with weighted samples. Robotics stacks often estimate pose, velocity, and sensor biases at high rate, then feed the estimate to a controller and a slower mapping layer. Observability matters: if a state cannot be inferred from the available sensors, no filter can recover it reliably. Tune noise covariances with real data, check innovation statistics, and test outliers and sensor dropouts. The general Kalman filter concept is covered in the classical machine-learning section; here the focus is its role inside a robot control loop.

**Use it when:** Robot state is noisy, partially observed, or sampled at different rates, and the controller needs a coherent state estimate.

**Avoid it when:** Raw sensor measurements are already reliable and sufficient, or the team cannot validate the filter's uncertainty and divergence behavior.

**See also:** [Sensor Fusion](#sensor-fusion); [Model Predictive Control (MPC)](#model-predictive-control); [Visual Odometry](#visual-odometry)

**Sources:** Kalman, *A New Approach to Linear Filtering and Prediction Problems* (1960); Thrun, Burgard & Fox, *Probabilistic Robotics* (2005).

<a id="sensor-fusion"></a>
### Sensor Fusion

**Family:** Robotics › Perception and estimation  
**Maturity:** Established  
**Covers:** Sensor Fusion, multisensor fusion, camera-LiDAR fusion, IMU fusion, complementary filtering, multi-sensor data fusion

**What it does:** Combines measurements from multiple sensors such as cameras, LiDAR, radar, IMUs, wheel encoders, and GNSS into one estimate or representation. Fusion may happen at the signal level, feature level, or decision level using filters, optimization, or learned models.

**Improves:** No single sensor is reliable in every condition, so fusion improves coverage, accuracy, and robustness to noise and occlusion. Redundant sensors can detect failures and keep the system operating when one source degrades.

**Makes worse:** Calibration errors and time misalignment between sensors directly corrupt the fused result. Correlated failures, such as fog affecting both camera and LiDAR, limit the expected redundancy, and the added complexity is expensive to validate.

**Pros:**
- Compensates for individual sensor weaknesses such as darkness, glare, or drift.
- Enables cross-checks and fault detection through redundancy.

**Cons:**
- Requires precise spatial and temporal calibration.
- Failure modes become harder to diagnose as more sensors are combined.

**Full description:** Sensor fusion exploits the fact that different sensors measure different physical quantities with different failure modes. Cameras provide rich semantics but struggle in darkness; LiDAR gives accurate geometry but can degrade in rain or snow; IMUs provide high-rate motion but drift over time; wheel encoders slip. Classical fusion uses Kalman filters, complementary filters, or factor graphs to combine measurements according to their uncertainty. Learned fusion uses neural networks to combine features from multiple modalities, sometimes with attention and cross-modal calibration. In all cases, calibration and synchronization are foundational: a small extrinsics error or timestamp offset can look like motion and corrupt state estimates. Validate fusion across sensor dropout, glare, weather, and correlated degradation. Log per-sensor health and fusion residuals so failures can be traced.

**Use it when:** Multiple imperfect sensors observe the same system and accuracy, coverage, or fault tolerance matters.

**Avoid it when:** One well-calibrated sensor already meets requirements and calibration or synchronization cannot be maintained.

**See also:** [State Estimator](#state-estimator); [SLAM](#slam); [Visual Odometry](#visual-odometry)

**Sources:** Hall & Llinas, *An Introduction to Multisensor Data Fusion* (1997); Thrun, Burgard & Fox, *Probabilistic Robotics* (2005).

<a id="visual-odometry"></a>
### Visual Odometry

**Family:** Robotics › Perception  
**Maturity:** Established  
**Covers:** Visual Odometry, VO, monocular visual odometry, stereo visual odometry, feature-based visual odometry, direct visual odometry

**What it does:** Estimates camera motion between consecutive frames by tracking features or matching pixel intensities and solving for relative pose. It chains these relative motions to estimate a trajectory over time.

**Improves:** Visual odometry provides relative motion in GPS-denied environments using inexpensive cameras. It gives high-rate local pose estimates and can complement LiDAR, IMU, or wheel odometry.

**Makes worse:** Errors accumulate into drift, monocular systems have scale ambiguity, and low texture, motion blur, lighting changes, or dynamic scenes break tracking. Direct methods are sensitive to photometric changes and initialization.

**Pros:**
- Camera-only or camera-plus-IMU odometry is cheap and information-rich.
- Works indoors, underwater, or in GPS-denied settings.

**Cons:**
- Accumulating drift without loop closure or external reference.
- Degrades quickly under poor texture, harsh lighting, or fast motion.

**Full description:** Visual odometry estimates the pose change between images. Feature-based methods detect keypoints, match them across frames, and solve for essential or homography geometry; direct methods align pixel intensities or photometric error. Stereo and RGB-D cameras resolve metric scale, while monocular systems estimate motion up to scale unless they use IMU preintegration or known 3D structure. The estimated motion is usually fed into a state estimator or a SLAM system, where loop closure and mapping reduce drift. Failure detection matters: track inlier counts, reprojection error, and photometric residuals so that tracking loss triggers a safe fallback. Modern stacks may replace parts of the geometric pipeline with learned depth, optical flow, or pose networks, but the core trade-off remains between local accuracy, robustness, and drift.

**Use it when:** You need local camera motion estimation in GPS-denied environments or as a component of a larger SLAM or fusion system.

**Avoid it when:** Scenes are textureless or highly dynamic and no additional sensors can constrain motion, or when globally consistent mapping is required without loop closure.

**See also:** [SLAM](#slam); [Sensor Fusion](#sensor-fusion); [State Estimator](#state-estimator)

**Sources:** Nistér, Naroditsky & Bergen, *Visual Odometry* (2004); Scaramuzza & Fraundorfer, *Visual Odometry [Tutorial]* (2011).

<a id="slam"></a>
### SLAM

**Family:** Robotics › Localization and mapping  
**Maturity:** Established  
**Covers:** SLAM, Simultaneous Localization and Mapping, visual SLAM, LiDAR SLAM, loop closure, pose-graph optimization, factor-graph SLAM

**What it does:** Builds a map of an unknown environment while simultaneously estimating the robot's pose within it. A front end tracks motion and detects loop closures; a back end optimizes poses and map landmarks under sensor and motion constraints.

**Improves:** SLAM enables autonomous navigation without a prebuilt map and can correct accumulated drift when a place is recognized again. A global map supports planning, inspection, and repeated operation in the same environment.

**Makes worse:** SLAM is computationally expensive and can fail in feature-poor, symmetric, or changing environments. Wrong loop closures corrupt the entire map, and dynamic objects violate the static-world assumption.

**Pros:**
- Provides globally consistent localization and mapping without external infrastructure.
- Loop closure reduces drift that pure odometry cannot correct.

**Cons:**
- Sensitive to perceptual aliasing, wrong data association, and dynamic scenes.
- Map maintenance, memory, and compute grow with environment size.

**Full description:** SLAM couples a front end with a back end. The front end tracks sensor motion through visual features, direct alignment, LiDAR scan matching, or learned descriptors, and detects candidate loop closures. The back end solves a large optimization problem, often a factor graph or pose graph, balancing odometry constraints against loop-closure and landmark observations. Visual SLAM uses cameras and may include IMUs; LiDAR SLAM uses geometric scans. Robust SLAM systems verify loop closures with geometric consistency, maintain multiple hypotheses, and detect tracking failure. Active SLAM chooses where to move to reduce map uncertainty. In deployed robots, map versioning, localization relocalization, and safe behavior on lost tracking are as important as the algorithm. Test in repetitive corridors, crowded spaces, changing lighting, and after long runs where drift accumulates.

**Use it when:** A robot must operate in an unknown or changing environment and needs a consistent map and pose estimate.

**Avoid it when:** The environment is already mapped and reliable localization is available, or the scene is so dynamic and feature-poor that SLAM cannot be trusted.

**See also:** [Visual Odometry](#visual-odometry); [State Estimator](#state-estimator); [Sensor Fusion](#sensor-fusion)

**Sources:** Thrun, Burgard & Fox, *Probabilistic Robotics* (2005); Cadena et al., *Past, Present, and Future of Simultaneous Localization and Mapping: Toward the Robust-Perception Age* (2016).

<a id="motion-planner"></a>
### Motion Planner

**Family:** Robotics › Planning  
**Maturity:** Established  
**Covers:** Motion Planner, path planning, trajectory planning, global planner, local planner, replanning

**What it does:** Finds a collision-free path or trajectory from the robot's current state to a goal while respecting kinematics, dynamics, and obstacle constraints. Global planners build a route through the environment; local planners adjust short-horizon motion as new obstacles appear.

**Improves:** A planner turns a goal into feasible motion and can reason about obstacle geometry before the robot commits to an action. Replanning lets the robot recover when the environment changes or tracking deviates.

**Makes worse:** Planner assumptions such as known obstacles or static worlds often fail in practice. Planning in high-dimensional or uncertain spaces is expensive, and a path that is geometrically valid may be dynamically infeasible or unsafe.

**Pros:**
- Produces goal-directed, collision-aware motion instead of purely reactive behavior.
- Can incorporate maps, constraints, and costs such as energy or smoothness.

**Cons:**
- High-dimensional planning is computationally hard, especially under uncertainty.
- Requires accurate maps, localization, and obstacle predictions to be reliable.

**Full description:** Motion planning spans global route planning and local trajectory generation. A global planner may search a grid, roadmap, or graph of free space; a local planner optimizes a short trajectory using current sensor data and the robot's dynamics. Planning can be geometric, only avoiding collisions, or dynamic, respecting velocity, acceleration, and contact constraints. In mobile robotics, planners often run in layers: a global planner supplies a route, a local planner handles obstacles and tracking, and a controller follows the result. Uncertainty appears in localization error, moving obstacles, and model mismatch, so robust systems replan frequently and maintain safety margins. Evaluate planners on success rate, path length, smoothness, planning time, and recovery behavior, not only on a single shortest path in simulation.

**Use it when:** The robot must reach goals through cluttered or changing environments and needs collision-aware paths.

**Avoid it when:** A fixed route is sufficient, or the map and state estimate are too unreliable for planning assumptions to hold.

**See also:** [Sampling-Based Motion Planning](#sampling-based-motion-planning); [Dynamic Window Approach (DWA)](#dynamic-window-approach); [Trajectory Tracking Controller](#trajectory-tracking-controller)

**Sources:** LaValle, *Planning Algorithms* (2006); Choset et al., *Principles of Robot Motion: Theory, Algorithms, and Implementations* (2005).

<a id="sampling-based-motion-planning"></a>
### Sampling-Based Motion Planning

**Family:** Robotics › Planning algorithms  
**Maturity:** Established  
**Covers:** Probabilistic Roadmap (PRM), Rapidly-Exploring Random Tree (RRT), RRT*, PRM*, sampling-based motion planning, probabilistically complete planning

**What it does:** Samples configurations in the robot's state space and connects them to build a graph or tree. PRM builds a reusable roadmap for multiple queries; RRT grows a tree from the start toward unexplored space; RRT* adds rewiring to improve path quality over time.

**Improves:** Sampling-based planners handle high-dimensional configuration spaces without explicitly representing every obstacle boundary. They are probabilistically complete under mild conditions, and PRM amortizes planning across many start-goal queries.

**Makes worse:** They offer no fixed-time completeness guarantee and can struggle in narrow passages. Paths are jagged unless smoothed, optimal variants need many samples, and the planning time varies widely across queries.

**Pros:**
- Scales to high-dimensional robot arms and mobile platforms.
- PRM supports many queries; RRT handles single-query problems efficiently.

**Cons:**
- Narrow passages and tight constraints may require excessive samples.
- Raw paths need shortcutting or optimization before execution.

**Full description:** Sampling-based planning avoids explicit construction of the free-space boundary by testing sampled configurations for collision. PRM samples many free configurations, connects nearby ones with local planners, and searches the resulting roadmap for a path. RRT grows a tree by sampling random states and extending the nearest tree node toward them, which rapidly explores large spaces. RRT* rewires the tree to improve path cost and approaches an optimal path as samples grow. These methods are widely used for manipulators, autonomous vehicles, and drones. Their performance depends on collision checking, sample distribution, nearest-neighbor search, and the local planner. Narrow passages and dynamic obstacles remain hard. Add path smoothing, safety margins, and a tracking controller, and measure success rate and planning-time percentiles rather than only average path cost.

**Use it when:** The configuration space is high-dimensional or complex, and probabilistic completeness is enough for the application.

**Avoid it when:** Hard real-time bounds are required, narrow passages dominate, or a simpler graph or optimization-based planner works reliably.

**See also:** [Motion Planner](#motion-planner); [Trajectory Tracking Controller](#trajectory-tracking-controller); [Multi-Agent Path Finding (MAPF)](#multi-agent-path-finding)

**Sources:** Kavraki et al., *Probabilistic Roadmaps for Path Planning in High-Dimensional Configuration Spaces* (1996); LaValle & Kuffner, *Rapidly-Exploring Random Trees: A New Tool for Path Planning* (2001); Karaman & Frazzoli, *Sampling-Based Algorithms for Optimal Motion Planning* (2011).

<a id="dynamic-window-approach"></a>
### Dynamic Window Approach (DWA)

**Family:** Robotics › Local planning  
**Maturity:** Established  
**Covers:** Dynamic Window Approach (DWA), dynamic window, velocity-space local planning, reactive collision avoidance

**What it does:** Samples translational and rotational velocities that are reachable within a short time window given acceleration limits, predicts the resulting short trajectories, and selects the velocity that avoids obstacles while moving toward the goal.

**Improves:** DWA is fast, interprets the robot's dynamics directly, and reacts immediately to new sensor obstacles. It is simple to implement and works well for differential-drive and similar mobile robots.

**Makes worse:** It is a local method and can get trapped in minima behind U-shaped or concave obstacles. Tuning the scoring weights is sensitive, and the prediction horizon is short, so fast obstacles or delayed sensing can cause collisions.

**Pros:**
- Real-time reactive obstacle avoidance with explicit velocity limits.
- Low computation and easy integration with wheeled robot bases.

**Cons:**
- No global path guarantee; local minima are common.
- Performance depends on sensor noise, scoring weights, and short prediction horizons.

**Full description:** DWA searches the robot's velocity space rather than its position space. The dynamic window contains velocities reachable from the current velocity within a short interval under acceleration bounds. Each candidate velocity produces a forward trajectory, which is scored for goal alignment, obstacle clearance, and speed. The best scoring trajectory supplies the next command. Because the robot's actual dynamics constrain the search, commands are feasible by construction. DWA is often paired with a global planner that supplies a waypoint or path, and it is a common baseline for mobile robots and small autonomous vehicles. Failure modes include local minima, oscillation between similar scores, and collisions when the horizon is too short. Test with dynamic obstacles, sensor dropouts, and narrow corridors, and combine DWA with a safety filter when collision risk is high.

**Use it when:** A mobile robot needs fast, reactive local obstacle avoidance and a simple global plan supplies the direction.

**Avoid it when:** The environment has deep local minima, obstacles move faster than the short horizon can handle, or global optimality and completeness are required.

**See also:** [Motion Planner](#motion-planner); [Safety Filter](#safety-filter); [Model Predictive Control (MPC)](#model-predictive-control)

**Sources:** Fox, Burgard & Thrun, *The Dynamic Window Approach to Collision Avoidance* (1997).

<a id="trajectory-tracking-controller"></a>
### Trajectory Tracking Controller

**Family:** Robotics › Control  
**Maturity:** Established  
**Covers:** Trajectory Tracking Controller, path-following controller, pure pursuit, Stanley controller, trajectory tracking control

**What it does:** Computes commands that keep a robot close to a reference path or time-parameterized trajectory. It compares the measured pose or state with the reference and applies feedback, feedforward, or optimization to reduce cross-track and timing error.

**Improves:** The robot follows planned motion accurately despite small disturbances and model errors. Path-following methods such as pure pursuit and Stanley control are simple and effective for mobile robots.

**Makes worse:** Large initial errors, actuator saturation, delays, and model mismatch can cause oscillation or deviation. A reference trajectory that violates dynamics or constraints cannot be tracked accurately by any controller.

**Pros:**
- Converts a geometric or timed plan into smooth actuator commands.
- Simple path-following variants are easy to deploy and tune.

**Cons:**
- Performance degrades when the reference is dynamically infeasible.
- Tuning must account for speed, payload, delay, and terrain.

**Full description:** A trajectory tracking controller follows a reference that includes position, velocity, and perhaps acceleration over time. Pure pursuit selects a look-ahead point on the path and steers toward it; Stanley control combines heading error and cross-track error. For more complex robots, feedback linearization, sliding-mode control, or MPC can track timed trajectories while respecting constraints. The controller's job is distinct from planning: the planner chooses what path to follow, while the tracker rejects disturbances during execution. Tracking error can be decomposed into cross-track error, heading error, and along-path timing error, and each may need different gains. Test at multiple speeds and payloads, measure settling time and overshoot, and check behavior when the tracker saturates. Always pair tracking with a safety monitor or filter on real robots.

**Use it when:** A feasible reference path or trajectory exists and the robot must follow it accurately under disturbances.

**Avoid it when:** The reference is frequently infeasible or changes so fast that replanning, not tracking, is the real problem.

**See also:** [PID Controller](#pid-controller); [Model Predictive Control (MPC)](#model-predictive-control); [Motion Planner](#motion-planner)

**Sources:** Siciliano et al., *Robotics: Modelling, Planning and Control* (2010); Åström & Murray, *Feedback Systems: An Introduction for Scientists and Engineers* (2nd ed., 2021).

<a id="imitation-learned-controller"></a>
### Imitation-Learned Controller

**Family:** Robotics › Learned control  
**Maturity:** Specialized  
**Covers:** Imitation-Learned Controller, imitation learning controller, behavioral cloning controller, DAgger controller, learned control policy from demonstrations

**What it does:** Learns a control policy from expert demonstrations, typically by supervised prediction of expert actions from observations. Methods such as DAgger improve it by collecting expert labels on states the learner actually visits.

**Improves:** Imitation can acquire complex sensorimotor behavior without hand-coding controllers or designing a reward function. It leverages human demonstrations and can generalize across similar tasks when data is diverse.

**Makes worse:** Small errors change future states, so the learner encounters states absent from demonstrations, a problem called covariate shift. Demonstrations are expensive, can contain inconsistent behavior, and provide no safety guarantee.

**Pros:**
- Learns rich behaviors directly from demonstrations.
- Avoids reward engineering and can start from a strong human prior.

**Cons:**
- Compounding errors and covariate shift degrade long-horizon performance.
- Hard to verify, interpret, and bound in safety-critical settings.

**Full description:** Behavioral cloning treats control as supervised learning: collect observation-action pairs from an expert, fit a policy, and execute it. The weakness is distribution shift. If the learned policy makes a small mistake, it enters a state the expert never demonstrated, where its next action may be much worse. DAgger addresses this by running the learner, asking the expert to label the visited states, and aggregating the data. Other methods add uncertainty estimates, corrective demonstrations, or residual controllers around a classical law. Imitation-learned controllers are common in manipulation and driving research, often paired with a safety filter. Evaluate closed-loop, not only action-prediction accuracy, because a policy with low one-step error can still drift badly over time. Include recovery demonstrations and out-of-distribution tests.

**Use it when:** Expert demonstrations exist and the task is hard to specify with rules or a reward function, with safety oversight available.

**Avoid it when:** Long-horizon reliability is required without a safety layer, or demonstrations cannot cover the states the learner will visit.

**See also:** [Control Policy](#control-policy); [Safety Filter](#safety-filter); [State Estimator](#state-estimator)

**Sources:** Ross, Gordon & Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (2011); Schaal, *Is Imitation Learning the Route to Humanoid Robots?* (1999).

<a id="safety-filter"></a>
### Safety Filter

**Family:** Robotics › Runtime safety  
**Maturity:** Specialized  
**Covers:** Safety Filter, runtime assurance, safety monitor, shielding, backup controller, safety supervisor

**What it does:** Sits between a proposed control command and the actuator and checks or modifies the command against safety constraints. It may reject unsafe actions, solve a constrained optimization, switch to a verified backup controller, or trigger an emergency stop.

**Improves:** Safety becomes a separate layer that does not rely on the learned or complex primary policy behaving correctly. A filter can enforce hard limits even when the nominal controller is uncertain.

**Makes worse:** The filter can only enforce the constraints and model it knows; wrong state estimates or unmodeled dynamics lead to false safety. It may reject too many safe commands, cause infeasibility, or create a false sense of guarantee.

**Pros:**
- Separates safety enforcement from the primary controller.
- Can provide immediate intervention and a backup behavior during failures.

**Cons:**
- Requires a trustworthy model, state estimate, and constraint definition.
- Overly conservative filters reduce performance and can make the nominal task unsolvable.

**Full description:** A safety filter monitors the proposed action and the current state, then produces a safe action or rejects the request. Common forms include a control-barrier-function quadratic program, a reachability-based safety controller, a shield that blocks actions leading to unsafe states, and a runtime monitor that switches to a backup controller when a condition is violated. The safety layer should run at the actuator rate and fail safe when inputs are stale or invalid. Its guarantees are conditional on assumptions: state estimation accuracy, model fidelity, sensor freshness, and constraint completeness. Test the filter with adversarial inputs, dropped sensors, actuator faults, and out-of-distribution commands. Also monitor how often it intervenes, because constant intervention signals that the nominal policy or the constraints are misaligned.

**Use it when:** A learned or complex controller drives a physical system and unsafe actions cannot be prevented by the primary policy alone.

**Avoid it when:** No reliable state estimate or safety model exists, and a filter would create unjustified confidence rather than real protection.

**See also:** [Control Barrier Function (CBF)](#control-barrier-function); [Model Predictive Control (MPC)](#model-predictive-control); [Imitation-Learned Controller](#imitation-learned-controller)

**Sources:** Ames et al., *Control Barrier Function Based Quadratic Programs for Safety Critical Systems* (2017); Alshiekh et al., *Safe Reinforcement Learning via Shielding* (2018).

<a id="control-barrier-function"></a>
### Control Barrier Function (CBF)

**Family:** Robotics › Safety-critical control  
**Maturity:** Research  
**Covers:** Control Barrier Function (CBF), CBF, barrier certificate, CBF-QP, safe-set constraint, control barrier certificate

**What it does:** Defines a scalar function whose zero super-level set describes safe states. A CBF constraint keeps the system inside that safe set by requiring the barrier value to remain nonnegative along the controlled dynamics, often enforced through a quadratic program.

**Improves:** CBFs provide a mathematically direct way to filter control commands for safety while staying close to a nominal controller. They handle continuous-time safety constraints and can work with nonlinear dynamics.

**Makes worse:** A valid CBF requires a model of the dynamics and careful construction; high-relative-degree constraints, uncertainty, and actuator limits complicate it. The safety filter can become infeasible when the state is already unsafe or constraints conflict.

**Pros:**
- Strong theoretical link between the barrier condition and forward-invariance of a safe set.
- Fast real-time implementation as a small quadratic program in many applications.

**Cons:**
- Designing valid barriers for complex robots is difficult.
- Guarantees are only as good as the model and state estimate used.

**Full description:** For a system `x_dot = f(x) + g(x) u` and a safe set `C = {x : h(x) >= 0}`, a CBF condition often has the form `h_dot(x, u) + alpha(h(x)) >= 0` for a class-K function `alpha`. The controller chooses the closest safe command to the nominal command while satisfying this inequality, which gives a quadratic program when the condition is affine in `u`. Extensions cover higher-order barriers, robust CBFs, and learning-based barrier certificates. CBFs are attractive in robotics because they separate a high-performance nominal policy from a safety constraint. Real deployments must handle discrete-time implementation, noisy state estimates, input bounds, and feasibility recovery. Verify the barrier on the actual model, test near the boundary, and define a fallback behavior when the optimization has no solution.

**Use it when:** The system dynamics can be modeled well enough to construct a barrier and safety must be enforced around a nominal controller.

**Avoid it when:** Dynamics or state estimates are too uncertain to certify a barrier, or the safe set cannot be expressed and validated reliably.

**See also:** [Safety Filter](#safety-filter); [Control Policy](#control-policy); [Model Predictive Control (MPC)](#model-predictive-control)

**Sources:** Ames et al., *Control Barrier Function Based Quadratic Programs for Safety Critical Systems* (2017); Ames et al., *Control Barrier Functions: Theory and Applications* (2019).

<a id="fuzzy-controller"></a>
### Fuzzy Controller

**Family:** Robotics › Control  
**Maturity:** Specialized  
**Covers:** Fuzzy Controller, fuzzy logic controller, Mamdani controller, Takagi-Sugeno controller, fuzzy rule-based control

**What it does:** Converts numeric inputs into fuzzy membership values, applies linguistic if-then rules such as "if error is large and change is positive, then reduce speed," and defuzzifies the result into a control command.

**Improves:** Fuzzy control can encode expert heuristics for systems that are hard to model precisely, and it handles gradual, imprecise concepts without a sharp threshold. Rules are relatively readable for small systems.

**Makes worse:** Rule bases grow quickly with inputs, tuning membership functions is manual, and stability and safety guarantees are weak. It can be hard to diagnose which overlapping rules dominated a command.

**Pros:**
- Captures human-like heuristics and nonlinear control without an explicit plant model.
- Tolerant of noisy or imprecise inputs in small, well-understood domains.

**Cons:**
- Poor scalability and weak formal guarantees.
- Manual tuning and verification become difficult as rules increase.

**Full description:** A fuzzy controller has four stages: fuzzification turns crisp inputs into membership degrees for linguistic sets; an inference engine applies rules; an aggregation step combines rule outputs; and defuzzification produces a numeric command. Mamdani controllers use fuzzy outputs and defuzzification, while Takagi-Sugeno controllers use functions of the inputs in rule consequents. Fuzzy logic is useful for low-dimensional control problems where an operator can articulate practical rules, such as temperature regulation or simple obstacle avoidance. It is not a general solution for safety-critical, high-dimensional, or precision-controlled systems. Validate against a conventional controller, check behavior at membership boundaries, and keep the rule set small enough to audit. Adaptive fuzzy systems can tune parameters from data, but they add complexity and can inherit the same instability risks as other learned controllers.

**Use it when:** A low-dimensional process lacks a precise model but has reliable operator heuristics and modest precision requirements.

**Avoid it when:** Formal stability and safety guarantees are needed, or the controller has many inputs and interacting rules.

**See also:** [PID Controller](#pid-controller); [Control Policy](#control-policy); [Safety Filter](#safety-filter)

**Sources:** Mamdani & Assilian, *An Experiment in Linguistic Synthesis with a Fuzzy Logic Controller* (1975); Lee, *Fuzzy Logic in Control Systems: Fuzzy Logic Controller—Part I* (1990).

<a id="multi-agent-path-finding"></a>
### Multi-Agent Path Finding (MAPF)

**Family:** Robotics › Multi-robot planning  
**Maturity:** Established  
**Covers:** Multi-Agent Path Finding (MAPF), MAPF, multi-robot path planning, conflict-based search, CBS, prioritized planning

**What it does:** Plans collision-free paths for multiple agents that share a graph or grid and may have different starts and goals. Agents move through discrete time steps while avoiding vertex and edge conflicts, often minimizing total path cost or makespan.

**Improves:** MAPF scales coordination beyond planning each robot independently, avoiding deadlocks and collisions in warehouses, fleets, and games. Algorithms such as conflict-based search can find optimal solutions for moderate fleets.

**Makes worse:** MAPF is computationally hard, and optimal solvers slow down sharply as agents increase. Real robots add continuous dynamics, imperfect communication, localization errors, and asynchronous timing, so a discrete plan may not be safe to execute directly.

**Pros:**
- Produces coordinated, collision-free plans for many agents.
- Clear abstractions and algorithms for warehouses, logistics, and simulation.

**Cons:**
- Exact optimization is expensive for large teams.
- Gap between discrete MAPF assumptions and real robot execution.

**Full description:** MAPF takes a graph, a set of agents, and start-goal pairs, then finds paths such that no two agents occupy the same vertex at the same time or traverse the same edge in opposite directions. Conflict-based search plans individual paths, detects conflicts, and branches on constraints that resolve one agent's conflict; prioritized planning orders agents and plans each around higher-priority paths. Variants handle kinematic constraints, continuous time, large fleets, and online arrivals. Deployment requires an execution layer: robots follow waypoints, replan when timing slips, and avoid each other locally when plans fail. Measure success rate, makespan, planning time, and recovery from delays. Test on realistic maps and fleet sizes rather than only small benchmark instances.

**Use it when:** Multiple robots or simulated agents share space and need coordinated, collision-free routes.

**Avoid it when:** Fleets are very large and optimality is not required, or continuous dynamics and unreliable communication dominate; use decentralized or prioritized methods with runtime coordination instead.

**See also:** [Motion Planner](#motion-planner); [Sampling-Based Motion Planning](#sampling-based-motion-planning); [Safety Filter](#safety-filter)

**Sources:** Stern et al., *Multi-Agent Pathfinding: Definitions, Variants, and Benchmarks* (2019); Sharon et al., *Conflict-Based Search for Optimal Multi-Agent Pathfinding* (2015).

<a id="contextual-retrieval"></a>
### Contextual Retrieval

**Family:** Retrieval › Chunking and indexing  
**Maturity:** Specialized  
**Covers:** contextual retrieval, context-augmented chunk embeddings, contextual chunk context, Anthropic contextual retrieval

**What it does:** Uses a language model to write a short context for each chunk that explains where and what the chunk is about, prepends that context before embedding or indexing, and optionally applies the same idea to lexical BM25 search.

**Improves:** Resolves ambiguous chunks that contain pronouns, local names, or missing background, raising retrieval recall without changing query-time search logic. It works with existing vector databases and complements hybrid search and reranking.

**Makes worse:** Adds a one-time language-model cost to every chunk and increases index storage because the text gets longer. Generated context can be wrong or can add details not present in the source, and it must be regenerated when the chunker or documents change.

**Pros:**
- Large retrieval gains on documents where chunks depend on surrounding context.
- Simple to combine with dense, lexical, and hybrid retrieval pipelines.
- Keeps the original chunk text available for verification while indexing enriched context.

**Cons:**
- Preprocessing cost grows with corpus size and document length.
- Synthetic context can introduce errors or leak instructions into the index.
- Adds storage, provenance, and reindexing work.

**Full description:** A chunk is often embedded with too little context to be understood on its own. Contextual Retrieval prompts a language model with the full document and the chunk and asks for a brief context that situates the chunk in the document. The generated context is prepended to the chunk before embedding and before building a BM25 index. At query time, retrieval proceeds normally, usually with hybrid search and a reranker. The method reduced retrieval failures in Anthropic's published experiments, but results depend on the corpus, chunk size, and prompt. Treat the generated context as metadata that needs provenance and review, not as unquestioned truth. Use structured metadata such as title, section, date, and entity names when it is already available and cheaper than generation. Cache document-level summaries to limit prompt cost, and rerun the pipeline when source documents change. Evaluate recall at k, answer support, latency, and storage, and compare against simpler contextual features. Avoid it when chunks are already self-contained or when preprocessing budget is tight.

**Use it when:** Chunks are short and ambiguous without document context, and you can afford a one-time preprocessing pass.

**Avoid it when:** Chunks are self-contained, the corpus changes constantly, or generated context could introduce more noise than it removes.

**See also:** [Chunking](#chunking), [Hybrid Search](#hybrid-search), [Late Chunking](#late-chunking)

**Sources:** Anthropic, *Introducing Contextual Retrieval* (2024); Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020).

<a id="late-chunking"></a>
### Late Chunking

**Family:** Retrieval › Chunk embeddings  
**Maturity:** Research  
**Covers:** late chunking, context-aware chunk embeddings, long-context late pooling, late pooling

**What it does:** Embeds an entire long document with a long-context embedding model first, then pools token embeddings into chunk vectors after attention has already mixed information across chunk boundaries.

**Improves:** Gives every chunk representation access to document context without generating synthetic summaries or preprocessing every chunk with a language model. It helps when chunks contain pronouns, references, or facts that depend on earlier sections.

**Makes worse:** Needs an embedding model whose context window covers the full document, and memory and compute grow with document length. Chunk vectors depend on the whole document, so incremental updates and caching are harder, and tooling support is less mature than standard chunk-then-embed pipelines.

**Pros:**
- Preserves the original text and avoids hallucinated contextual summaries.
- Captures cross-chunk context in the embedding itself.
- Requires no extra generation model call beyond the embedding pass.

**Cons:**
- Long-document inference is expensive and limited by the embedder's context window.
- Reindexing one changed chunk may require reprocessing the whole document.
- Less standard tooling and fewer comparable benchmarks than conventional chunking.

**Full description:** Standard retrieval first splits a document into chunks and embeds each chunk independently, which throws away context from neighboring chunks. Late chunking reverses the order: run the full document (or the longest span the embedding model supports) through a long-context embedding model, keep the token-level hidden states, and pool the tokens that belong to each target chunk. Because self-attention mixed the entire document, each pooled chunk vector already reflects its position and antecedents. The approach was introduced with long-context embedding models and studied on multilingual and long-document retrieval. It is not a free replacement for chunking: if the document exceeds the model window, you still need segmentation, and very large corpora raise compute and reindexing costs. Use it when documents fit the embedder window and evidence often spans chunk boundaries. Measure retrieval quality against standard chunking and contextual retrieval, and track latency, memory, and update cost. Keep original span offsets so a retrieved chunk can still be traced back to exact text.

**Use it when:** Documents fit a long-context embedding model and chunk meaning depends on surrounding document context.

**Avoid it when:** Documents are much longer than the embedder window, the corpus changes constantly, or your indexer cannot batch long sequences.

**See also:** [Chunking](#chunking), [Dense Retrieval](#dense-retrieval), [Contextual Retrieval](#contextual-retrieval)

**Sources:** Günther et al., *Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models* (2024); Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020).

<a id="active-learning"></a>
### Active Learning

**Family:** Data › Labeling strategy  
**Maturity:** Established  
**Covers:** active learning, pool-based active learning, uncertainty sampling, query by committee, BALD, expected model change, human-in-the-loop labeling

**What it does:** Selects the unlabeled examples that are expected to help a model most, asks humans to label them, and retrains on the enlarged labeled set under a labeling budget.

**Improves:** Improves label efficiency, reaching useful accuracy with fewer annotations. It focuses human effort on uncertain, diverse, or high-impact examples instead of random sampling.

**Makes worse:** Creates sampling bias because the labeled set no longer matches the data distribution. Batch selection can pick near-duplicates, noisy outliers attract queries, and the retraining and annotation loop adds operational cost.

**Pros:**
- Reduces annotation cost for large unlabeled pools.
- Targets examples where the model is uncertain or disagreement is high.

**Cons:**
- Selected data may distort evaluation and class balance.
- Needs reliable uncertainty estimates and repeated labeling cycles.

**Full description:** Active learning is a loop: train a model, score unlabeled candidates with an acquisition function, label a batch, and repeat. Uncertainty sampling picks low-confidence items; query-by-committee measures disagreement across models; BALD estimates information gain; expected model change favors examples that would alter parameters most. A random sample and a held-out test set are still needed to monitor bias and true performance. Use it when unlabeled data is abundant and labels are expensive. Avoid it when labels are cheap or the initial model is too weak to rank candidates. Measure label savings, test accuracy, diversity of queried batches, and drift between the queried set and production traffic.

**Use it when:** Labels are costly and a stable pool of unlabeled examples is available.

**Avoid it when:** You need an unbiased random sample for evaluation or labels are already easy to obtain.

**See also:** [Weak Supervision](#weak-supervision), [Data Labeling and Annotation](#data-labeling-and-annotation), [Data Filtering](#data-filtering)

**Sources:** Settles, *Active Learning Literature Survey* (2009); Ren et al., *A Survey of Deep Active Learning* (2021).

<a id="weak-supervision"></a>
### Weak Supervision

**Family:** Data › Labeling strategy  
**Maturity:** Specialized  
**Covers:** weak supervision, labeling functions, data programming, label model, Snorkel, distant supervision, programmatic labeling

**What it does:** Combines noisy labels from rules, dictionaries, existing knowledge bases, or other weak sources. A label model estimates source accuracy and correlation, then produces probabilistic training labels without hand-labeling every example.

**Improves:** Speeds up dataset creation and covers domains where expert labels are scarce. It lets domain experts encode knowledge as rules and can be updated faster than manual annotation.

**Makes worse:** Correlated labeling functions and violated model assumptions can produce confidently wrong labels. Coverage gaps, class imbalance, and spurious correlations harm the downstream model, and weak labels need validation against a gold set.

**Pros:**
- Turns cheap heuristics and existing data into training signal.
- Makes labeling logic explicit and versionable.

**Cons:**
- Requires careful rule design and correlation analysis.
- Can amplify systemic bias embedded in rules or distant sources.

**Full description:** Weak supervision starts with labeling functions: small programs, regexes, keyword lists, or database lookups that each vote on a class or tag. A label model combines these votes, learns reliability parameters, and outputs probabilistic labels for unlabeled data. The model is then trained on those labels, often with a noise-aware loss. Distant supervision is a related method that matches knowledge-base facts to text. Use weak supervision when manual labeling is too slow and experts can write useful rules. Avoid it when rules would mostly encode spurious patterns or when legal decisions require audited labels. Validate with an independently labeled gold set, inspect rule correlations, and track performance by source and slice.

**Use it when:** You can encode useful heuristics or have noisy external labels and need to scale training data.

**Avoid it when:** A small gold-labeled dataset is feasible or label errors create unacceptable harm.

**See also:** [Active Learning](#active-learning), [Data Labeling and Annotation](#data-labeling-and-annotation), [Data Cleaning](#data-cleaning)

**Sources:** Ratner et al., *Data Programming: Creating Large Training Sets, Quickly* (NeurIPS 2016); Ratner et al., *Snorkel: Rapid Training Data Creation with Weak Supervision* (2017).

<a id="data-labeling-and-annotation"></a>
### Data Labeling and Annotation

**Family:** Data › Human labeling  
**Maturity:** Established  
**Covers:** data labeling, data annotation, annotation guidelines, inter-annotator agreement, gold sets, adjudication, preference annotation, human feedback data, annotation QA

**What it does:** Defines a labeling task, writes guidelines, trains or hires annotators, measures agreement, adjudicates conflicts, and produces labeled data for training or evaluation.

**Improves:** Improves label quality and reproducibility through clear definitions, gold questions, overlap, and review. It creates the instruction and preference data used to tune and evaluate modern assistants.

**Makes worse:** Costs time and money and limits throughput. Ambiguous categories, annotator bias, guideline drift, and weak agreement can produce inconsistent labels that models learn or evaluations misread.

**Pros:**
- Clear guidelines and adjudication reduce label ambiguity.
- Agreement metrics expose tasks that are poorly defined before training.

**Cons:**
- High-quality human review is slow and expensive.
- Annotators may reflect the biases or blind spots of the organization.

**Full description:** A labeling program begins with a written codebook that defines each label, edge case, and example. A pilot round tests whether annotators agree; low agreement usually means the guideline or task must change. Production labeling uses gold questions, overlapping assignments, consistency checks, and expert adjudication. Measure inter-annotator agreement with a statistic such as Cohen's kappa or Krippendorff's alpha, chosen for the task. For language models, the same machinery produces instruction demonstrations and preference pairs for fine-tuning and evaluation. Use paid, trained annotators for high-impact labels and run regular calibration. Avoid treating a single annotator as truth. Track agreement, accuracy on gold items, throughput, cost, and drift over time, and keep annotator identities and personal data protected.

**Use it when:** You need reliable supervised, instruction, preference, or evaluation data and the labels need human judgment.

**Avoid it when:** Automatic labels are accurate enough, or the task can be evaluated without fixed labels.

**See also:** [Weak Supervision](#weak-supervision), [Active Learning](#active-learning), [Data Validation](#data-validation)

**Sources:** Krippendorff, *Content Analysis: An Introduction to Its Methodology* (4th ed., 2018); Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (2022).

<a id="parent-child-retrieval"></a>
### Parent-Child Retrieval

**Family:** Retrieval › Chunking and indexing  
**Maturity:** Specialized  
**Covers:** parent-child retrieval, small-to-big retrieval, parent document retriever, child chunk retrieval, window retrieval, hierarchical chunks, small chunk index

**What it does:** Indexes small child chunks so search matches precise phrases, but returns each child's parent section, document, or nearby window to the language model for context.

**Improves:** Improves retrieval precision without starving the model of surrounding context. It helps when a fact is split across a sentence, table, or short section and a tiny chunk is easier to match than a long one.

**Makes worse:** Returning parents increases prompt tokens, duplicates content when several children hit the same parent, and adds a mapping that can go stale. Parent granularity and child overlap need tuning.

**Pros:**
- Separates the matching unit from the context unit.
- Can improve answer support when child chunks are short and ambiguous.

**Cons:**
- Parent text can blow the context budget or repeat the same passage.
- More complex indexing, storage, and re-indexing when documents change.

**Full description:** Parent-child retrieval stores two levels of chunks. Child chunks are embedded and searched; parent chunks are kept by identifier and expanded at retrieval time. For example, a 100-token sentence is matched, then its 1,000-token section is sent to the model. Implementations range from fixed parent windows to hierarchical sections, and the child index must record document, version, and offset so stale parents are not returned. Use it when precise wording matters and broader context improves answers. Avoid it when documents are short enough to index whole, or when a reranker over larger chunks already works. Evaluate child recall, parent token cost, duplicate-parent rate, and answer quality, and cap how many tokens one retrieved item may add.

**Use it when:** Small chunks match well but answers need more surrounding context, and you can manage parent identifiers.

**Avoid it when:** Context budgets are tight, duplicates are hard to deduplicate, or simple chunking plus reranking already works.

**See also:** [Chunking](#chunking), [Late Chunking](#late-chunking), [Reranker](#reranker)

**Sources:** LlamaIndex, *Parent Document Retriever documentation*; LangChain, *Parent Document Retriever documentation*; Anthropic, *Contextual Retrieval* (2024).

<a id="binary-quantization"></a>
### Binary Quantization

**Family:** Retrieval › Vector compression  
**Maturity:** Specialized  
**Covers:** binary quantization, 1-bit quantization, binary embeddings, Hamming distance search, bit vectors, binary hashing, rescoring

**What it does:** Converts each embedding dimension into one bit, usually by thresholding or learning a sign, and searches the resulting bit vectors with Hamming distance or popcount operations.

**Improves:** Cuts embedding memory and bandwidth sharply and speeds up candidate search, because bit operations are fast and fit well in CPU or GPU cache. It enables larger indexes on the same hardware.

**Makes worse:** Recall falls because one bit per dimension discards magnitude and fine distinctions. Quality depends strongly on the embedding model and data, and most production systems need full-precision rescoring of top candidates.

**Pros:**
- Very small indexes and fast approximate matching.
- Fits cache and allows more candidates or tenants on one machine.

**Cons:**
- Short or noisy embeddings lose too much information.
- Requires calibration and a rescoring stage to recover quality.

**Full description:** Binary quantization is an extreme form of vector compression, not a separate search algorithm. Each float value becomes zero or one around a threshold or learned code, so a 1,024-dimensional embedding occupies a fraction of its original memory. Search computes Hamming distance using XOR and population count, then takes the best candidates. Many systems keep the original vectors in cold storage and rescore the top list with float dot products. This differs from scalar quantization, which keeps several bits per dimension, and product quantization, which splits the vector into subspaces. Use binary quantization when index size or speed dominates and recall can be recovered by rescoring. Avoid it for low-dimensional or highly fine-grained embeddings. Benchmark recall after rescoring, choose thresholds per model, and test on real queries.

**Use it when:** You need large, cache-friendly indexes and can rescore candidates with higher-precision vectors.

**Avoid it when:** Embedding dimensionality is small or top-1 precision cannot tolerate binary approximation.

**See also:** [Scalar Quantization (SQ)](#scalar-quantization), [Product Quantization (PQ)](#product-quantization), [HNSW](#hnsw)

**Sources:** Charikar, *Similarity Estimation Techniques from Rounding Algorithms* (STOC 2002); Qdrant, *Binary Quantization documentation*; Weaviate, *Binary quantization documentation*.


