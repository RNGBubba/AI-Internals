# Classic, Convolutional, and Recurrent Architectures

This file covers the neural-network families that came before and alongside the Transformer: associative and energy-based networks, self-organizing maps, autoencoders, convolutional and spatial models, object detectors, segmentation networks, and recurrent or temporal sequence models. Entries merge close variants and name every merged variant in **Covers**.

## Classic, associative, and self-organizing networks

<a id="radial-basis-function-network"></a>
### Radial Basis Function Network (RBFN)

**Family:** Architecture › Classic feed-forward network  
**Maturity:** Established  
**Covers:** radial basis function network, RBFN, radial basis network, Gaussian RBF network

**What it does:** Computes each hidden unit as a radial function of the distance between the input and a learned center, then combines those responses linearly to produce the output.

**Improves:** Nonlinear function approximation when the target has localized structure, because each hidden unit responds mainly near its own center and the output layer is a simple linear fit.

**Makes worse:** Scaling to high-dimensional data with many centers, and sensitivity to center placement and kernel width. Extrapolation outside the training region is usually poor.

**Pros:**
- Output weights can be fitted with fast linear methods.
- Local responses make the model easy to inspect as a set of prototypes.

**Cons:**
- Needs many centers and careful bandwidth tuning in high dimensions.
- Usually less parameter-efficient than a deep network for complex raw inputs.

**Full description:** An RBFN has three stages. The input passes to hidden units, each of which computes a kernel such as `exp(-||x - c_i||^2 / (2 * sigma_i^2))` around a center `c_i`. The output layer then forms a weighted sum of these activations. Centers can come from clustering, from a subset of training examples, or from gradient training. Once the centers and widths are fixed, the output weights have a closed-form least-squares solution, which made RBFNs attractive before deep learning became easy to train. The network behaves like a localized interpolator: it changes smoothly near seen data and reverts toward a baseline far from centers. Use it for small tabular problems, control approximations, or as a clear teaching model for kernel methods. Check validation error as centers and dimensions grow; the curse of dimensionality can make distance-based kernels uninformative.

**Use it when:** You have a modest-dimensional problem, want a smooth local approximator, and can tune centers and widths.

**Avoid it when:** The input is high-dimensional, data is scarce, or you need reliable behavior far outside the training distribution.

**See also:** [Learning Vector Quantization (LVQ)](#learning-vector-quantization-lvq); [Hopfield Network](#hopfield-network); kernel methods

**Sources:** Broomhead & Lowe, *Multivariable Functional Interpolation and Adaptive Networks* (1988); Bishop, *Pattern Recognition and Machine Learning* (2006), chapter 5.

---

<a id="hopfield-network"></a>
### Hopfield Network

**Family:** Architecture › Associative memory  
**Maturity:** Established  
**Covers:** Hopfield network, continuous Hopfield network, Hopfield retrieval, energy-minimizing associative network

**What it does:** Stores patterns in symmetric recurrent connections so that a partial or noisy cue evolves toward a stored pattern that acts as a stable energy minimum.

**Improves:** Content-addressable recall and simple analysis of convergence, because the network has an explicit energy function that decreases under asynchronous updates.

**Makes worse:** Storage capacity and interference. With many stored patterns the energy surface develops spurious attractors, and retrieval can settle on a mixture of memories.

**Pros:**
- Stores patterns without a separate lookup table or external index.
- Provides a clean model of memory as attractor dynamics.

**Cons:**
- Capacity is small relative to modern dense memory systems.
- Original binary networks need careful update rules and can get stuck in local minima.

**Full description:** A classic Hopfield network has one unit per stored-bit position and a weight matrix that is often set from outer products of the stored patterns. Given a cue, units update from the weighted sum of their neighbors until the state stops changing. Because the weights are symmetric and self-connections are removed, each update lowers a quadratic energy function, so convergence is guaranteed in the asynchronous case. The continuous version replaces binary units with graded values and is useful for optimization and dynamical analysis. Modern Hopfield networks generalize the update rule and connect associative memory to attention, but they are a separate research line. The original model is still useful for understanding attractor memory, error correction, and the link between energy, dynamics, and recall. Capacity falls quickly as patterns overlap, so test noisy queries and watch for spurious states.

**Use it when:** You need a small associative memory, a convergence model with an explicit energy, or an optimization toy with well-understood dynamics.

**Avoid it when:** You must store thousands of overlapping patterns reliably or need to scale to high-dimensional perceptual inputs.

**See also:** [Associative Memory Network](#associative-memory-network); [Boltzmann Machine](#boltzmann-machine); [Energy-Based Model](#energy-based-model)

**Sources:** Hopfield, *Neural Networks and Physical Systems with Emergent Collective Computational Abilities* (1982); Hertz, Krogh & Palmer, *Introduction to the Theory of Neural Computation* (1991).

---

<a id="boltzmann-machine"></a>
### Boltzmann Machine

**Family:** Architecture › Energy-based stochastic network  
**Maturity:** Established  
**Covers:** Boltzmann machine, restricted Boltzmann machine, RBM, deep Boltzmann machine, DBM

**What it does:** Learns an energy over binary or graded units with stochastic activations, so the network represents a probability distribution rather than a deterministic mapping.

**Improves:** Generative modeling and unsupervised feature learning, because hidden units can capture dependencies among visible units and the distribution is defined by an explicit energy.

**Makes worse:** Training cost and stability. The partition function is intractable, gradient estimates rely on sampling, and mixing can be slow, especially in deep or densely connected versions.

**Pros:**
- Provides a principled probabilistic model with hidden latent variables.
- The restricted bipartite form allows efficient block Gibbs sampling.

**Cons:**
- Sampling-based training is noisy and expensive to tune.
- Deep versions inherit difficult inference and optimization problems.

**Full description:** A Boltzmann machine defines `P(x) = exp(-E(x)) / Z`, where the energy `E` is built from pairwise interactions and biases. Learning adjusts weights so that observed data states have lower energy, which requires comparing data statistics with samples from the model distribution. In a restricted Boltzmann machine, visible units connect only to hidden units, so the two layers can be sampled alternately and training can use contrastive divergence. A deep Boltzmann machine stacks hidden layers into an undirected hierarchy, which can learn richer representations but makes inference and training harder. These models were central to the 2006–2012 deep-learning revival and are still useful for undirected generative modeling, recommender components, and energy-based thinking. They are rarely the first choice today because sampling is slow and modern autoregressive or diffusion models train more reliably.

**Use it when:** You need an undirected latent-variable model, a small generative recommender component, or a clear example of energy-based learning.

**Avoid it when:** You need fast deterministic inference, stable large-scale training, or high-throughput generation.

**See also:** [Deep Belief Network (DBN)](#deep-belief-network-dbn); [Energy-Based Model](#energy-based-model); [Hopfield Network](#hopfield-network)

**Sources:** Ackley, Hinton & Sejnowski, *A Learning Algorithm for Boltzmann Machines* (1985); Hinton, *Training Products of Experts by Minimizing Contrastive Divergence* (2002); Salakhutdinov & Hinton, *Deep Boltzmann Machines* (2009).

---

<a id="deep-belief-network-dbn"></a>
### Deep Belief Network (DBN)

**Family:** Architecture › Deep generative network  
**Maturity:** Specialized  
**Covers:** deep belief network, DBN, greedy layer-wise pretraining, deep belief net

**What it does:** Pretrains a deep model one layer at a time as a stack of restricted Boltzmann machines, then uses the learned features for generative sampling or supervised fine-tuning.

**Improves:** Training of deep networks in the era before good initialization, normalization, and activation functions. Layer-wise unsupervised pretraining gives each new layer a useful representation before the whole network is tuned.

**Makes worse:** Simplicity and reproducibility. Exact inference is difficult, greedy pretraining is not jointly optimal, and the recipe adds many stages and hyperparameters compared with modern end-to-end training.

**Pros:**
- Shows how unsupervised pretraining can unlock deeper representations.
- Combines a generative top and bottom layers that can be trained in stages.

**Cons:**
- Largely superseded by ReLU-era training and modern generative models.
- Greedy layer-wise learning can commit early to weak features.

**Full description:** A DBN is built by stacking restricted Boltzmann machines. The first RBM is trained on inputs, its hidden activations become the inputs to the next RBM, and the process continues upward. After this greedy phase, the lower layers can be reinterpreted as a directed generative model or fine-tuned with labeled data for classification. Hinton, Osindero, and Teh showed that this could train deep generative models effectively at a time when deep supervised networks were difficult to optimize. The key idea still echoes in modern practice: learn useful intermediate features before fitting a task, or initialize a large model from a broader objective. In modern stacks, autoencoders, contrastive pretraining, and next-token prediction have mostly replaced DBN pretraining. Keep a DBN in mind for historical understanding, small generative experiments, or settings where labeled data is scarce and an unsupervised warm start helps.

**Use it when:** You are studying the history of deep pretraining or have a small unlabeled dataset where a layer-wise generative warm start is practical.

**Avoid it when:** You need a modern production baseline or easy training at scale.

**See also:** [Boltzmann Machine](#boltzmann-machine); [Autoencoder (AE)](#autoencoder-ae); [Denoising Autoencoder](#denoising-autoencoder)

**Sources:** Hinton, Osindero & Teh, *A Fast Learning Algorithm for Deep Belief Nets* (2006); Bengio, Lamblin, Popovici & Larochelle, *Greedy Layer-Wise Training of Deep Networks* (2007).

---

<a id="energy-based-model"></a>
### Energy-Based Model (EBM)

**Family:** Model family › Energy-based learning  
**Maturity:** Research  
**Covers:** energy-based model, EBM, energy-based learning, energy function model

**What it does:** Learns a scalar energy for each configuration so that valid or observed inputs receive low energy, and turns those scores into probabilities through a normalization factor.

**Improves:** Flexible modeling of multimodal data and structured outputs without requiring a normalized probability network at every forward pass. Energy functions can express constraints and combine with search.

**Makes worse:** Training and evaluation, because the partition function is usually intractable. Approximate sampling, negative examples, and regularization are needed to stop the energy from becoming trivially low everywhere.

**Pros:**
- Does not force a fixed normalized output layer, so many data structures are representable.
- Naturally supports implicit prediction by searching for low-energy outputs.

**Cons:**
- Requires careful negative sampling, MCMC, or contrastive objectives.
- Likelihoods and coverage are hard to measure reliably.

**Full description:** An energy-based model assigns an energy `E_theta(x)` to a configuration. Lower energy means higher probability under `P_theta(x) = exp(-E_theta(x)) / Z_theta`, where the partition function `Z_theta` sums or integrates over all configurations. Training should lower energy on real data and raise it on model-generated regions. Because computing `Z_theta` is usually impossible, methods use contrastive divergence, persistent MCMC chains, noise contrastive estimation, score matching, or other surrogate losses. EBMs can represent multimodality and can be combined with search, making them conceptually attractive for structured prediction and world models. Modern energy-based diffusion and flow methods often avoid explicit energies, while classifier-free guidance and verifier-based search show related ideas. If you train an EBM, watch for an energy landscape that is flat or leaking probability into unrealistic regions, and evaluate samples, not only energy values.

**Use it when:** You want a flexible unnormalized model, can afford iterative sampling, and can validate sample quality directly.

**Avoid it when:** You need cheap exact likelihoods, simple training, or one-pass generation.

**See also:** [Boltzmann Machine](#boltzmann-machine); [Hopfield Network](#hopfield-network); [Deep Belief Network (DBN)](#deep-belief-network-dbn)

**Sources:** LeCun, Chopra, Hadsell, Ranzato & Huang, *A Tutorial on Energy-Based Learning* (2006); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapters 16–18.

---

<a id="associative-memory-network"></a>
### Associative Memory Network

**Family:** Memory mechanism › Content-addressable memory  
**Maturity:** Established  
**Covers:** associative memory network, associative memory, content-addressable memory, pattern completion network

**What it does:** Stores patterns or key-value associations in weights, slots, or vectors and retrieves a stored item from a partial, noisy, or related cue.

**Improves:** Recall by similarity rather than exact address. A single cue can activate a whole stored pattern, and retrieval can happen in one or a few vector operations.

**Makes worse:** Capacity and precision. Overlapping associations interfere with each other, and a dense associative memory can return a blend of memories instead of one clean item.

**Pros:**
- Provides fast content-based recall without an external search loop.
- Makes memory a visible part of the model rather than a hidden parameter side effect.

**Cons:**
- Interference limits how many similar items can be stored.
- Stored patterns are difficult to edit or delete selectively.

**Full description:** Associative memory is a broad idea rather than one architecture. In a Hopfield-style network, patterns are stored in a weight matrix and a cue relaxes to an attractor. In a slot-based memory network, a controller writes vectors to memory slots and reads a weighted mixture of those slots. In modern sequence models, key-value caches, fast-weight matrices, and attention over a memory bank all implement a form of associative lookup. The common mechanism is a similarity score between a query and stored keys, followed by a read that combines the associated values. The main engineering trade-off is capacity versus interference: more stored items or more similar keys make reads less discriminative. Effective systems often add sparsity, normalization, separate write and read rules, or an external index. Evaluate retrieval with partial and corrupted cues, and test how performance changes as the number of stored items grows.

**Use it when:** You need content-based recall, a small memory module, or an interpretable store of key-value associations.

**Avoid it when:** You need large exact databases, selective deletion, or updates that must not disturb other memories.

**See also:** [Hopfield Network](#hopfield-network); [Boltzmann Machine](#boltzmann-machine); [Autoencoder (AE)](#autoencoder-ae)

**Sources:** Hopfield, *Neural Networks and Physical Systems with Emergent Collective Computational Abilities* (1982); Graves, Wayne & Danihelka, *Neural Turing Machines* (2014); Ramsauer et al., *Hopfield Networks Is All You Need* (2020).

---

<a id="self-organizing-map"></a>
### Self-Organizing Map (SOM)

**Family:** Unsupervised architecture › Topology-preserving map  
**Maturity:** Established  
**Covers:** self-organizing map, SOM, Kohonen map, neural gas, topology-preserving prototype learning

**What it does:** Learns a grid of prototype vectors through competitive learning, moving the winning prototype and its neighbors toward each input while gradually shrinking the neighborhood.

**Improves:** Unsupervised exploration and visualization, because similar inputs map to nearby grid cells and the result is easy to plot and inspect.

**Makes worse:** High-dimensional fidelity and reproducibility. The fixed grid imposes a topology, learning depends on the schedule and initialization, and distances on the map are not faithful to distances in the original space.

**Pros:**
- Produces an intuitive low-dimensional map without labels.
- Trains online and scales more easily than many pairwise embedding methods.

**Cons:**
- Grid size, neighborhood schedule, and learning rate need careful tuning.
- No single global objective guarantees a faithful embedding.

**Full description:** A SOM contains a lattice of units, each holding a prototype in input space. For each input, the closest prototype wins. The winner and units within its current neighborhood move a fraction of the way toward the input. Early in training the neighborhood is wide, so the map organizes globally; later it shrinks, allowing finer local structure. The result is a topology-preserving projection: nearby map cells tend to represent similar data. Neural gas is a related method that uses rank-based neighbors instead of a fixed grid, so it preserves topology without a lattice. SOMs are useful for clustering, anomaly inspection, exploratory data analysis, and teaching competitive learning. They are not generative models and do not provide a calibrated density. Standardize features first, inspect the quantization and topology errors, and try several random seeds before trusting the map.

**Use it when:** You want an exploratory visual map of unlabeled data or a lightweight online clustering tool.

**Avoid it when:** You need a precise distance embedding, calibrated probabilities, or a reconstruction model.

**See also:** [Learning Vector Quantization (LVQ)](#learning-vector-quantization-lvq); [Adaptive Resonance Theory (ART)](#adaptive-resonance-theory-art); [Autoencoder (AE)](#autoencoder-ae)

**Sources:** Kohonen, *Self-Organized Formation of Topologically Correct Feature Maps* (1982); Martinetz & Schulten, *A “Neural-Gas” Network Learns Topologies* (1991); Kohonen, *Self-Organizing Maps* (2001).

---

<a id="learning-vector-quantization-lvq"></a>
### Learning Vector Quantization (LVQ)

**Family:** Classifier › Prototype-based learning  
**Maturity:** Established  
**Covers:** learning vector quantization, LVQ, LVQ1, LVQ2, labeled prototype classifier

**What it does:** Represents each class with a small set of labeled prototype vectors and classifies a new input by the label of its nearest prototype.

**Improves:** Interpretability and online learning, because each prediction can be traced to a concrete prototype and updates need only one example at a time.

**Makes worse:** Boundary accuracy and stability when classes overlap or features need different scaling. Training is sensitive to initialization, presentation order, and the distance metric.

**Pros:**
- Very small models that are easy to explain and deploy.
- Supports incremental updates without a full retraining pass.

**Cons:**
- Euclidean distance can be a poor match for complex inputs.
- Few prototypes may underfit, while too many may memorize noise.

**Full description:** LVQ begins with labeled prototypes, often initialized from class means or a self-organizing map. For an input `x`, the nearest prototype `w_i` is found. If its label is correct, the prototype moves toward `x`; if it is wrong, the prototype moves away. Several variants change the update rule, margin, or neighborhood interactions. The decision boundaries are formed by the Voronoi cells of the prototypes, so the classifier is a piecewise-linear partitioning of feature space. Because learning is local, LVQ can run online and is easy to combine with SOM visualization. It works best after careful feature scaling and when the number of prototypes reflects class complexity. Evaluate with cross-validation and check whether prototypes are meaningful representatives rather than artifacts of class imbalance. Kernelized or metric-learned versions extend the idea when fixed Euclidean distance is too restrictive.

**Use it when:** You need a compact, interpretable classifier, an online baseline, or class prototypes for inspection.

**Avoid it when:** Raw features have very different scales, classes overlap heavily, or state-of-the-art accuracy is required.

**See also:** [Self-Organizing Map (SOM)](#self-organizing-map); [Radial Basis Function Network (RBFN)](#radial-basis-function-network); [Adaptive Resonance Theory (ART)](#adaptive-resonance-theory-art)

**Sources:** Kohonen, *Improved Versions of Learning Vector Quantization* (1990); Kohonen, *Self-Organizing Maps* (2001); Bishop, *Pattern Recognition and Machine Learning* (2006).

---

<a id="adaptive-resonance-theory-art"></a>
### Adaptive Resonance Theory (ART)

**Family:** Architecture › Incremental prototype learning  
**Maturity:** Specialized  
**Covers:** adaptive resonance theory, ART, ART1, stability–plasticity dilemma, vigilance parameter

**What it does:** Compares each input with learned category prototypes and either updates a matching category or creates a new one when similarity falls below a vigilance threshold.

**Improves:** Online incremental learning without catastrophic forgetting, because existing categories are protected from large changes unless they sufficiently match the new input.

**Makes worse:** Scalability and tuning. The vigilance parameter controls a sharp trade-off between generalization and category growth, and high-dimensional or noisy inputs can produce too many categories.

**Pros:**
- Explicitly addresses the stability–plasticity dilemma.
- Can learn new classes from a stream without replaying old data.

**Cons:**
- Results are sensitive to input encoding, ordering, and vigilance settings.
- Classical ART variants are less accurate than modern deep models on raw perception tasks.

**Full description:** Adaptive Resonance Theory models category learning as a comparison between an input and a learned expectation. An input activates a prototype, and a reset mechanism checks whether the match is good enough. If it passes the vigilance threshold, the prototype adapts; otherwise the network searches for another category or creates a new one. This prevents a new example from overwriting a well-established category, which is the stability–plasticity dilemma: a learner must stay stable enough to remember old knowledge and plastic enough to learn new structure. ART began with binary inputs and expanded into fuzzy and other variants. In practice, ART is useful as a conceptual model and for small streaming or prototype-based systems where forgetting must be bounded. Deep continual-learning methods often use replay, regularization, or parameter isolation instead. Whichever approach you choose, test class ordering, novelty detection, and category count over a long stream.

**Use it when:** You need a lightweight online learner that can add categories while protecting earlier ones.

**Avoid it when:** You need strong accuracy on complex raw data or cannot tune vigilance and encoding carefully.

**See also:** [Self-Organizing Map (SOM)](#self-organizing-map); [Learning Vector Quantization (LVQ)](#learning-vector-quantization-lvq); hierarchical clustering (another file)

**Sources:** Carpenter & Grossberg, *A Massively Parallel Architecture for a Self-Organizing Neural Pattern Recognition Machine* (1987); Grossberg, *Adaptive Pattern Classification and Universal Recoding* (1976).

---

<a id="autoencoder-ae"></a>
### Autoencoder (AE)

**Family:** Representation model › Reconstruction network  
**Maturity:** Established  
**Covers:** autoencoder, AE, undercomplete autoencoder, stacked autoencoder; variational autoencoder is described here as a probabilistic extension, with its full entry in the generative-models file

**What it does:** Passes an input through an encoder to a compact latent representation and through a decoder that reconstructs the input, learning features from the reconstruction error.

**Improves:** Unsupervised representation learning, dimensionality reduction, denoising, and pretraining when labeled data is scarce.

**Makes worse:** Semantic usefulness can be poor: a high-capacity autoencoder may copy the input through the bottleneck without learning structure that helps a downstream task. The latent space can also be irregular and hard to sample.

**Pros:**
- Trains without labels using a simple reconstruction objective.
- The bottleneck gives a compact representation that can feed other models.

**Cons:**
- Reconstruction quality is not the same as task quality.
- Vanilla autoencoders do not guarantee a smooth or well-calibrated latent space.

**Full description:** An autoencoder learns two functions: `z = f(x)` and `x_hat = g(z)`. Training minimizes a reconstruction loss such as mean squared error or binary cross-entropy. An undercomplete autoencoder makes `z` smaller than the input so the network must discard some information; a stacked autoencoder composes multiple encoder and decoder stages to build deeper features. Bottlenecks, sparsity penalties, noise, and contraction are common ways to shape the latent space. The vanilla autoencoder is a foundation for many variants: denoising autoencoders learn from corrupted inputs, sparse autoencoders add activation penalties, and variational autoencoders place a probabilistic prior over the latent code. For representation learning, evaluate the frozen encoder on a downstream task rather than judging only by reconstruction. For compression, measure rate versus task distortion. Because reconstruction can reward copying nuisance detail, choose the loss and bottleneck to match what should be preserved.

**Use it when:** You need an unsupervised feature extractor, a quick compression baseline, or a simple anomaly score based on reconstruction error.

**Avoid it when:** You need calibrated generative sampling or a guaranteed semantic latent space; use a variational, diffusion, or task-specific model instead.

**See also:** [Sparse Autoencoder](#sparse-autoencoder); [Denoising Autoencoder](#denoising-autoencoder); [Self-Organizing Map (SOM)](#self-organizing-map)

**Sources:** Rumelhart, Hinton & Williams, *Learning Representations by Back-Propagating Errors* (1986); Hinton & Salakhutdinov, *Reducing the Dimensionality of Data with Neural Networks* (2006); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 14.

---

<a id="sparse-autoencoder"></a>
### Sparse Autoencoder

**Family:** Representation model › Sparse coding network  
**Maturity:** Specialized  
**Covers:** sparse autoencoder, sparse AE, sparsity-penalized autoencoder, k-sparse autoencoder

**What it does:** Adds a penalty that keeps most hidden units inactive for each input, so the reconstruction is explained by a small set of active features.

**Improves:** Feature interpretability and efficient coding. A sparse code can separate factors better than a dense bottleneck, and individual active units are easier to inspect.

**Makes worse:** Reconstruction fidelity and optimization stability. Strong sparsity can kill units or discard useful detail, while weak sparsity produces dense codes with little benefit.

**Pros:**
- Encourages specialized, inspectable hidden features.
- Can act as feature selection or a compact code for downstream models.

**Cons:**
- Requires balancing reconstruction loss against the sparsity penalty.
- Dead or redundant units are common without careful initialization and tuning.

**Full description:** A sparse autoencoder adds a term such as an L1 penalty on hidden activations, a KL-divergence sparse target, or a top-k activation rule. The encoder maps an input to a wide hidden layer, the decoder reconstructs it, and training rewards accurate reconstruction with few active units. If hidden units have nonlinear activations, a unit can represent a feature that fires for a specific pattern. Sparse autoencoders have a long history in efficient coding and feature learning. They have also become a tool in mechanistic interpretability, where a wide sparse dictionary is trained on a frozen model's activations to try to recover interpretable features; that specialized use is covered with interpretability entries. The main limits are that sparsity is only a pressure, not a guarantee: units can remain polysemantic, and reconstruction can still preserve the wrong details. Evaluate reconstruction, active-unit counts, feature stability across seeds, and whether the features have causal effects.

**Use it when:** You want a compact sparse feature code or an inspectable representation for analysis.

**Avoid it when:** Maximum reconstruction fidelity is the goal, or you cannot afford to tune the sparsity and dead-unit trade-offs.

**See also:** [Autoencoder (AE)](#autoencoder-ae); [Denoising Autoencoder](#denoising-autoencoder); [Self-Organizing Map (SOM)](#self-organizing-map)

**Sources:** Olshausen & Field, *Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images* (1996); Ng et al., *Sparse Autoencoder* (CS294A lecture notes, 2011); Bricken et al., *Towards Monosemanticity* (2023).

---

<a id="denoising-autoencoder"></a>
### Denoising Autoencoder

**Family:** Representation model › Robust reconstruction network  
**Maturity:** Established  
**Covers:** denoising autoencoder, DAE, contractive autoencoder, CAE, corruption-based autoencoder

**What it does:** Corrupts each input and trains the network to reconstruct the clean version, forcing the encoder to learn stable structure instead of copying the input.

**Improves:** Robustness to noise and missing values, and the quality of learned features for downstream tasks.

**Makes worse:** Detail preservation and training sensitivity. Too much corruption removes signal, while too little lets the encoder copy the input; the corruption type must match the noise expected at test time.

**Pros:**
- Learns representations that ignore small nuisance variations.
- Reuses the same encoder-decoder structure with a simple training change.

**Cons:**
- Corruption type and strength add hyperparameters that matter a lot.
- Aggressive denoising can erase rare but useful details.

**Full description:** A denoising autoencoder samples a corrupted version `x_tilde` of the clean input `x`, encodes `x_tilde`, and minimizes reconstruction error against `x`. Common corruptions include additive Gaussian noise, masking, and salt-and-pepper noise. The model cannot simply pass the input through, so it must learn correlations and stable features that recover the clean signal. This principle underlies masked autoencoding and diffusion denoising. A contractive autoencoder takes a related route: it adds a penalty on the Jacobian of the encoder with respect to the input, encouraging small input changes to produce small latent changes. The denoising objective is usually easier to tune than the Jacobian penalty. Both methods trade reconstruction detail for robustness. When evaluating, test under the same corruption family and strength used in training, and inspect whether the encoder preserves features needed by the downstream task.

**Use it when:** Your inputs contain noise or missing values, or you want a stronger unsupervised feature learner than a plain autoencoder.

**Avoid it when:** The input is already clean and every detail matters, or the test-time noise differs in kind from the training corruption.

**See also:** [Autoencoder (AE)](#autoencoder-ae); [Sparse Autoencoder](#sparse-autoencoder); denoising diffusion (another file)

**Sources:** Vincent, Larochelle, Bengio & Manzagol, *Extracting and Composing Robust Features with Denoising Autoencoders* (2008); Rifai, Vincent, Muller, Glorot & Bengio, *Contractive Auto-Encoders* (2011); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 14.

<a id="convolutional-neural-network"></a>
### Convolutional Neural Network (CNN)

**Family:** Architecture › Spatial neural network  
**Maturity:** Established  
**Covers:** convolutional neural network, CNN, convnet, convolutional layer, weight-shared spatial filter

**What it does:** Slides small learned filters across a grid such as an image, reusing the same weights at every position to build feature maps of local patterns.

**Improves:** Sample efficiency and parameter sharing on images, audio spectrograms, and other grid-like signals. Local patterns are detected wherever they occur, and the resulting feature maps are much smaller than a fully connected layer.

**Makes worse:** Long-range context and global reasoning. Stacked local filters need many layers or extra mechanisms to connect distant regions, and pooling discards precise location information.

**Pros:**
- Reuses parameters across positions, cutting memory and data needs.
- Captures local spatial structure that a flat fully connected layer ignores.

**Cons:**
- Inductive bias fits grids better than arbitrary graphs or unordered sets.
- Standard convolutions can be sensitive to small input shifts and adversarial perturbations.

**Full description:** A convolutional layer has learnable kernels, for example a stack of `3 x 3` filters. Each filter is applied at every valid position through a sliding dot product. Stride controls how far the window moves, padding controls the output border, and channels let each filter mix features from the previous layer. Because the same kernel is shared across positions, a CNN has far fewer parameters than a dense layer over the same image. Stacking convolutions, nonlinearities, and pooling builds a hierarchy: early layers respond to edges and colors, while later layers respond to parts and objects. This design gives approximate translation equivariance, not full invariance; pooling and downsampling add robustness but lose location detail. Modern vision also uses residual connections, normalization, grouped or depthwise convolutions, and attention hybrids. Evaluate accuracy, latency, and robustness to shifts separately, and remember that low parameter count does not always mean low compute.

**Use it when:** The input has local spatial or temporal structure and you need a strong, efficient baseline.

**Avoid it when:** The task depends on long-range interactions or irregular relations that are better represented by attention or graph message passing.

**See also:** [LeNet](#lenet); [ResNet](#resnet); [Depthwise Separable Convolution](#depthwise-separable-convolution)

**Sources:** LeCun, Boser, Denker, Henderson, Howard, Hubbard & Jackel, *Backpropagation Applied to Handwritten Zip Code Recognition* (1989); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 9.

---

<a id="lenet"></a>
### LeNet

**Family:** Architecture › Early convolutional network  
**Maturity:** Established  
**Covers:** LeNet, LeNet-5, early handwritten-digit CNN

**What it does:** Stacks convolutional, subsampling, and fully connected layers to classify small grayscale images such as handwritten digits end to end.

**Improves:** Early demonstration that gradient-based training could learn visual features directly from pixels instead of relying on hand-designed feature extractors.

**Makes worse:** Scale and efficiency relative to modern networks. Its small filters, shallow depth, and dense classifier limit accuracy on complex, high-resolution images.

**Pros:**
- Compact and easy to train on small image datasets.
- Clearly illustrates the convolution–pooling–classifier pattern.

**Cons:**
- Too small and shallow for modern large-scale vision.
- Uses outdated design choices such as average pooling and saturating activations.

**Full description:** LeNet-5 processes an input image through alternating convolutional and subsampling layers, then flattens the resulting feature maps into fully connected layers for classification. Convolutional layers learn local filters, subsampling reduces resolution, and the dense layers combine features into class scores. The architecture was used in real handwritten-check and digit-recognition systems and helped establish that convolutional weight sharing is a strong prior for images. Modern reimplementations often use ReLU, max pooling, and batch normalization for faster training. LeNet is best treated as a teaching model and a lightweight baseline. It is useful when the input is small, the classes are simple, and compute is tightly limited. For harder data, the same core ideas scale into AlexNet, VGG, ResNet, and mobile CNNs, but those families need more capacity and careful regularization.

**Use it when:** You are learning CNN mechanics, testing a pipeline on simple images, or need a tiny digit classifier.

**Avoid it when:** Your images are large, fine-grained, or visually diverse.

**See also:** [Convolutional Neural Network (CNN)](#convolutional-neural-network); [AlexNet](#alexnet); [VGG](#vgg)

**Sources:** LeCun, Bottou, Bengio & Haffner, *Gradient-Based Learning Applied to Document Recognition* (1998).

---

<a id="alexnet"></a>
### AlexNet

**Family:** Architecture › Deep convolutional network  
**Maturity:** Established  
**Covers:** AlexNet, ZFNet, ReLU-era ImageNet CNN, deconvolutional visualization network

**What it does:** Uses a deep stack of large convolutional filters, ReLU activations, dropout, and dense layers, trained on two GPUs, to classify high-resolution images.

**Improves:** Large-scale image classification and the practical training of deep CNNs, showing that GPUs, ReLU, dropout, and data augmentation work well together.

**Makes worse:** Efficiency and interpretability. The dense classifier is very large, the early kernels are broad, and internals are harder to inspect than in a compact prototype network.

**Pros:**
- Proved that deep CNNs could win on a large, diverse image benchmark.
- Established training techniques that became standard for years.

**Cons:**
- Many parameters and high memory use compared with later architectures.
- Large kernels and dense layers make it costly on modern devices.

**Full description:** AlexNet has five convolutional layers and three fully connected layers. It applies ReLU to avoid vanishing gradients, uses dropout in the classifier, and augments images with crops and flips. Model parallelism split the network across two GPUs, which was necessary at the time. ZFNet refined the recipe with smaller early filters and used deconvolutional visualization to inspect which input patterns activated hidden units. Together these models showed that learned features improve with depth and data scale, and that inspecting activations can guide architecture design. AlexNet is rarely the best accuracy-per-cost choice now, but it remains a useful historical baseline and a clear example of the CNN design pattern. If you use it today, replace the old normalization and dense head with modern practice, and measure memory and latency rather than only parameter count.

**Use it when:** You need a historical baseline, a teaching model, or a compact pipeline for moderately sized image classification.

**Avoid it when:** You need modern accuracy, low latency, or deployment on memory-limited devices.

**See also:** [LeNet](#lenet); [VGG](#vgg); [Convolutional Neural Network (CNN)](#convolutional-neural-network)

**Sources:** Krizhevsky, Sutskever & Hinton, *ImageNet Classification with Deep Convolutional Neural Networks* (2012); Zeiler & Fergus, *Visualizing and Understanding Convolutional Networks* (2014).

---

<a id="vgg"></a>
### VGG

**Family:** Architecture › Deep convolutional network  
**Maturity:** Established  
**Covers:** VGG, VGG-16, VGG-19, very deep convolutional network

**What it does:** Repeats small `3 x 3` convolutions in blocks, separates them with max pooling, and ends with a large fully connected classifier.

**Improves:** Representation depth and transfer learning. A simple, uniform block design made very deep CNNs easier to describe and reuse as frozen feature extractors.

**Makes worse:** Memory and compute efficiency. The dense classifier and long chains of full-width convolutions make VGG heavy at inference and expensive to fine-tune.

**Pros:**
- Simple and uniform architecture that is easy to implement.
- Pretrained features transfer well to many vision tasks.

**Cons:**
- Very large parameter count and high memory bandwidth demand.
- Plain deep stacks become hard to optimize beyond a certain depth.

**Full description:** VGG replaces large kernels with stacks of `3 x 3` convolutions. Two consecutive `3 x 3` layers have the same effective receptive field as one `5 x 5` layer but add an extra nonlinearity; three layers match a `7 x 7` field. Max pooling halves spatial resolution between blocks while channel width grows. VGG-16 and VGG-19 differ mainly in depth. Because the design is regular, VGG is a convenient teaching example and a strong transfer-learning source for style transfer, perceptual losses, and small-dataset tasks. Its weakness is cost: the fully connected layers contain most of the parameters, and every convolution reads and writes large feature maps. Modern replacements use global average pooling, residual connections, depthwise convolutions, and better scaling. If you only need a frozen feature extractor, choose the smallest layer that preserves task accuracy and measure latency, not just top-1 accuracy.

**Use it when:** You need a simple pretrained visual backbone or a clear baseline for transfer learning.

**Avoid it when:** Memory, latency, or parameter count matters, or you need to train a very deep model from scratch.

**See also:** [AlexNet](#alexnet); [ResNet](#resnet); [Inception / GoogLeNet](#inception-googlenet)

**Sources:** Simonyan & Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition* (2015).

---

<a id="inception-googlenet"></a>
### Inception / GoogLeNet

**Family:** Architecture › Multi-branch convolutional network  
**Maturity:** Established  
**Covers:** Inception, GoogLeNet, Inception module, Inception-ResNet, multi-scale convolutional block

**What it does:** Runs several filter sizes and a pooling path in parallel inside one block, then concatenates their outputs so the next layer sees features at multiple scales.

**Improves:** Parameter efficiency and multi-scale feature extraction. Small `1 x 1` bottleneck convolutions reduce channel width before expensive `3 x 3` and `5 x 5` branches, so depth can grow without a matching explosion in cost.

**Makes worse:** Architectural simplicity and runtime balance. Separate branches create several small kernels and synchronization points, which can underuse hardware and complicate optimization.

**Pros:**
- Captures local and wider patterns at the same stage.
- `1 x 1` bottlenecks reduce computation before large convolutions.

**Cons:**
- Hand-designed branch structure needs careful tuning.
- Multiple parallel paths add memory and kernel-launch overhead.

**Full description:** An Inception block takes one input and sends it through several branches: a `1 x 1` convolution, a `1 x 1` reduction followed by a `3 x 3` convolution, a similar path with `5 x 5`, and often a pooling branch followed by projection. The outputs are concatenated along channels. GoogLeNet stacks these blocks deeply and uses global average pooling instead of a huge dense head. Inception-ResNet combines the multi-branch idea with residual additions, which helps train deeper versions. The central trade-off is between representational breadth and implementation cost. The branches can be fused or reordered only with care, and their shapes must be balanced so no branch dominates. Inception is useful in vision pipelines that need strong multi-scale features without the parameter count of VGG. Evaluate accuracy, throughput, and memory together, because a module with fewer parameters can still be slower on a given accelerator.

**Use it when:** You need multi-scale image features and want parameter-efficient convolutional blocks.

**Avoid it when:** You need a simple uniform architecture or are targeting hardware where many small branches run poorly.

**See also:** [VGG](#vgg); [ResNet](#resnet); [Grouped Convolution](#grouped-convolution)

**Sources:** Szegedy et al., *Going Deeper with Convolutions* (2015); Szegedy, Ioffe, Vanhoucke & Alemi, *Inception-v4, Inception-ResNet and the Impact of Residual Connections on Learning* (2017).

<a id="resnet"></a>
### ResNet

**Family:** Architecture › Residual convolutional network  
**Maturity:** Established  
**Covers:** ResNet, residual network, Pre-Activation ResNet, ResNeXt, bottleneck residual block, identity shortcut, grouped residual transformations

**What it does:** Adds a shortcut that carries each block's input around its learned layers, so a deep stack learns residual corrections instead of a complete new representation at every stage.

**Improves:** Trainability of very deep networks. Gradients can flow through identity paths, and blocks can learn small changes, which made 50-, 101-, and 152-layer CNNs practical.

**Makes worse:** Activation memory and some latency, because shortcuts keep extra tensors alive. Very deep residual models can also be harder to prune or interpret than shallow networks.

**Pros:**
- Enables much deeper convolutional stacks with stable optimization.
- Bottleneck and grouped variants offer strong accuracy at manageable cost.

**Cons:**
- Deep stacks still cost memory and compute at inference.
- Skip paths can carry noise and make feature attribution less direct.

**Full description:** A basic residual block computes `y = x + F(x)`, where `F` is usually two or three convolutions with normalization and activation. When the channel count or spatial size changes, a projection shortcut matches shapes. A bottleneck block uses `1 x 1` convolutions to reduce channels, a `3 x 3` convolution for spatial mixing, and another `1 x 1` convolution to expand back. Pre-activation ResNet moves batch normalization and activation before the convolutions, which improves gradient flow in very deep variants. ResNeXt groups the `3 x 3` convolution into parallel groups and sums their outputs, adding cardinality as a new capacity knob. These choices made residual networks a default vision backbone for years. They remain strong for dense prediction and edge deployment. Measure latency as well as accuracy: a deeper residual model can have fewer parameters than a wide one yet run more slowly due to sequential depth and memory traffic.

**Use it when:** You need a proven backbone for classification, detection, or segmentation and want a strong accuracy baseline.

**Avoid it when:** Latency and memory budgets are tight; choose a mobile or distilled model instead.

**See also:** [VGG](#vgg); [DenseNet](#densenet); [Grouped Convolution](#grouped-convolution)

**Sources:** He, Zhang, Ren & Sun, *Deep Residual Learning for Image Recognition* (2016); Xie, Girshick, Dollár, Tu & He, *Aggregated Residual Transformations for Deep Neural Networks* (2017).

---

<a id="densenet"></a>
### DenseNet

**Family:** Architecture › Densely connected convolutional network  
**Maturity:** Established  
**Covers:** DenseNet, dense block, dense connectivity, feature-reuse CNN, transition layer

**What it does:** Connects each layer inside a dense block to every later layer by concatenating feature maps, so each layer receives the outputs of all earlier layers in that block.

**Improves:** Feature reuse and gradient flow while using fewer parameters than many ResNet variants. Later layers can combine low-level and high-level features directly.

**Makes worse:** Memory and implementation efficiency. Concatenating feature maps creates many live activations and expensive channel copies, especially during training and at high resolution.

**Pros:**
- Strong feature reuse with relatively few parameters.
- Direct paths from early layers help optimization and small-data transfer.

**Cons:**
- High activation memory and memory-bandwidth demand.
- Concatenation-heavy graphs can be slower than plain convolutions on some hardware.

**Full description:** A DenseNet is built from dense blocks separated by transition layers. Inside a block, each layer produces a small number of new channels, called the growth rate, and appends them to a shared feature collection. Layer `l` receives the concatenation of all previous layer outputs in the block. A transition layer then uses a `1 x 1` convolution and pooling to reduce channels and resolution before the next block. Because features are reused rather than repeatedly transformed, DenseNet can reach strong accuracy with fewer parameters. The price is activation memory: autodiff must keep many concatenated tensors for backward passes, and inference must move growing feature maps through memory. This makes DenseNet a good fit for settings where parameter count matters more than peak memory, and a poor fit for high-resolution or tight-latency deployment. Measure memory traffic and batch-size limits, not only FLOPs or parameter count.

**Use it when:** Parameter efficiency and feature reuse matter, and you have enough memory for large activation maps.

**Avoid it when:** You are memory-constrained, need high-resolution outputs, or require the simplest possible inference graph.

**See also:** [ResNet](#resnet); [Inception / GoogLeNet](#inception-googlenet); [Convolutional Neural Network (CNN)](#convolutional-neural-network)

**Sources:** Huang, Liu, van der Maaten & Weinberger, *Densely Connected Convolutional Networks* (2017).

---

<a id="squeezenet"></a>
### SqueezeNet

**Family:** Architecture › Compact convolutional network  
**Maturity:** Established  
**Covers:** SqueezeNet, Fire module, squeeze-and-expand block, parameter-efficient CNN

**What it does:** Uses Fire modules that first squeeze channels with a small `1 x 1` convolution and then expand them through parallel `1 x 1` and `3 x 3` convolutions.

**Improves:** Parameter count and model-file size. SqueezeNet reaches accuracy in the AlexNet range with far fewer parameters by shrinking channels before spatial convolutions and delaying downsampling.

**Makes worse:** Compute efficiency and activation memory. A tiny parameter count does not guarantee few floating-point operations, and wide expand layers still process large feature maps.

**Pros:**
- Very small weight files, useful for storage-limited deployment.
- Simple Fire-module design is easy to implement and teach.

**Cons:**
- Low parameters do not translate directly into low latency.
- Accuracy is not competitive with modern efficient networks on complex datasets.

**Full description:** The Fire module is the building block. A squeeze convolution with `1 x 1` kernels reduces channel count. Expand layers then apply `1 x 1` and `3 x 3` convolutions in parallel and concatenate the results. By keeping most spatial convolutions on reduced channels and delaying pooling, SqueezeNet keeps parameter count low. The original work also explored model compression and showed that small models can retain useful accuracy. However, parameter count and runtime cost are different quantities. Sparse or low-parameter layers can still be slow if they perform many multiply-accumulates on large tensors, and deep but thin networks may not use accelerators well. SqueezeNet is a useful case study in compact design and a lightweight option for simple image tasks, but modern deployment choices usually favor MobileNet, EfficientNet-lite, or quantized models after measuring end-to-end latency.

**Use it when:** Weight storage is the main constraint and the task is relatively simple.

**Avoid it when:** You need modern accuracy or low on-device latency; measure both before choosing it.

**See also:** [MobileNet](#mobilenet); [AlexNet](#alexnet); [Depthwise Separable Convolution](#depthwise-separable-convolution)

**Sources:** Iandola, Han, Moskewicz, Ashraf, Dally & Keutzer, *SqueezeNet: AlexNet-Level Accuracy with 50x Fewer Parameters and <0.5MB Model Size* (2016).

---

<a id="mobilenet"></a>
### MobileNet

**Family:** Architecture › Efficient mobile convolutional network  
**Maturity:** Established  
**Covers:** MobileNet, MobileNetV2, MobileNetV3, inverted residual, linear bottleneck, depthwise separable mobile CNN, width and resolution multipliers

**What it does:** Builds a lightweight CNN from depthwise separable convolutions and, in later versions, inverted residual blocks that expand channels, filter them spatially, and project them back to a narrow output.

**Improves:** On-device inference efficiency. Depthwise separable convolutions cut multiply-accumulates and parameters, while width and resolution multipliers let a designer trade accuracy for latency.

**Makes worse:** Accuracy and hardware utilization. Depthwise layers have low arithmetic intensity, so they can be memory-bound on GPUs, and aggressive multipliers reduce representational capacity.

**Pros:**
- Small enough for phones, browsers, and embedded accelerators.
- Tunable multipliers give a simple accuracy–latency control.

**Cons:**
- Can underuse parallel compute compared with standard convolutions.
- Later versions add complexity and still trail large models on hard tasks.

**Full description:** MobileNetV1 replaces a standard convolution with a depthwise convolution, which filters each channel separately, followed by a pointwise `1 x 1` convolution that mixes channels. MobileNetV2 introduces inverted residuals: a `1 x 1` expansion widens a narrow input, a `3 x 3` depthwise convolution filters it, and a `1 x 1` projection compresses it again. A linear bottleneck avoids losing information when a low-dimensional projection is passed through ReLU. MobileNetV3 adds squeeze-and-excitation blocks, hard-swish activations, and platform-aware architecture search. Width and resolution multipliers scale channels and input size. These models are good defaults for edge vision, but the best choice depends on the hardware. Benchmark with the actual runtime, batch size, quantization, and memory budget; a model with fewer FLOPs can be slower if it is dominated by memory access or poorly supported depthwise kernels.

**Use it when:** You must run image models on phones, embedded devices, or browsers with limited compute.

**Avoid it when:** You need maximum accuracy on complex scenes or are serving large batches on hardware optimized for dense matrix multiplication.

**See also:** [Depthwise Separable Convolution](#depthwise-separable-convolution); [ShuffleNet](#shufflenet); [EfficientNet](#efficientnet)

**Sources:** Howard et al., *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications* (2017); Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks* (2018); Howard et al., *Searching for MobileNetV3* (2019).

---

<a id="shufflenet"></a>
### ShuffleNet

**Family:** Architecture › Efficient mobile convolutional network  
**Maturity:** Established  
**Covers:** ShuffleNet, ShuffleNetV2, channel shuffle, pointwise group convolution, efficient group-convolution block

**What it does:** Uses grouped pointwise convolutions to cut cost, then shuffles channels so information can mix between groups in the next block.

**Improves:** Efficiency at very small compute budgets. Channel shuffle restores cross-group communication without adding an expensive full-width `1 x 1` convolution, and ShuffleNetV2 adds practical guidelines for real hardware cost.

**Makes worse:** Implementation simplicity and portability. Channel permutation and grouped kernels need specialized support, and accuracy drops under aggressive width or group settings.

**Pros:**
- Strong accuracy per FLOP at low mobile-compute budgets.
- Shows that memory access cost matters, not only multiply-accumulates.

**Cons:**
- Shuffle operations and grouped convolutions can be slow on some runtimes.
- Small models still lose accuracy on fine-grained or large-scale tasks.

**Full description:** The ShuffleNet unit starts with a grouped pointwise convolution, which performs channel mixing within groups at lower cost than a full `1 x 1` convolution. A channel shuffle then permutes output channels so the next grouped layer sees a mixture from all groups. This solves a problem with pure grouped convolution: groups never exchange information, which weakens representation learning. ShuffleNetV2 revisits the design using hardware measurements and proposes four practical guidelines, including balancing input and output channel widths and reducing memory access cost. The lesson is important for deployment: FLOPs are an incomplete proxy for speed, because memory reads, kernel launches, and poor parallelism can dominate. ShuffleNet is useful for extremely constrained mobile vision. Test it with the target runtime and batch size, compare against MobileNet, and check whether the grouped and shuffle operations are fused by the inference stack.

**Use it when:** You need an efficient mobile backbone and your runtime supports grouped convolutions well.

**Avoid it when:** Portability, simple kernels, or maximum accuracy is more important than squeezing the compute budget.

**See also:** [Grouped Convolution](#grouped-convolution); [MobileNet](#mobilenet); [Depthwise Separable Convolution](#depthwise-separable-convolution)

**Sources:** Zhang, Zhou, Lin & Sun, *ShuffleNet: An Extremely Efficient Convolutional Neural Network for Mobile Devices* (2018); Ma, Zhang, Zheng & Sun, *ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design* (2018).

<a id="efficientnet"></a>
### EfficientNet

**Family:** Architecture › Scaled efficient convolutional network  
**Maturity:** Established  
**Covers:** EfficientNet, EfficientNetV2, RegNet, compound scaling, training-aware scaling, network design space

**What it does:** Scales a small baseline CNN's depth, width, and input resolution together with a fixed compound rule, instead of tuning one dimension at a time.

**Improves:** Accuracy per parameter and compute. Balanced scaling avoids the diminishing returns of making only one dimension larger, and EfficientNetV2 adds faster training blocks and a training-aware search.

**Makes worse:** Simplicity and portability. The scaling rule depends on a searched baseline, and larger compound models can have high memory or latency on devices that do not match the search hardware.

**Pros:**
- Strong accuracy–efficiency trade-off across a family of model sizes.
- Provides a principled recipe for scaling width, depth, and resolution together.

**Cons:**
- Architecture search and scaling coefficients are costly to reproduce.
- Small model variants may lose accuracy, while large variants can be memory-bound.

**Full description:** EfficientNet starts from a compact baseline found by neural architecture search. It defines depth `d = alpha^phi`, width `w = beta^phi`, and resolution `r = gamma^phi`, with its coefficients chosen so that a doubling of compute roughly follows the constraint `alpha * beta^2 * gamma^2 ≈ 2`. This compound scaling gave strong accuracy with fewer FLOPs than many hand-scaled models. EfficientNetV2 changes the block mix, uses Fused-MBConv in early stages, and makes the search aware of training speed, so the final model trains faster and often runs faster. RegNet approaches the problem differently: it studies a design space and finds simple quantized rules for width and depth that generalize across budgets. For deployment, do not trust FLOPs alone. Benchmark the chosen variant with real batch sizes, target hardware, and quantization, because resolution and depthwise layers change memory traffic and latency.

**Use it when:** You need a strong image backbone across multiple compute budgets and can benchmark on the target hardware.

**Avoid it when:** You want a simple architecture with predictable runtime, or you cannot afford the search and tuning overhead.

**See also:** [MobileNet](#mobilenet); [ConvNeXt](#convnext); [Depthwise Separable Convolution](#depthwise-separable-convolution)

**Sources:** Tan & Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks* (2019); Tan & Le, *EfficientNetV2: Smaller Models and Faster Training* (2021); Radosavovic et al., *Designing Network Design Spaces* (2020).

---

<a id="convnext"></a>
### ConvNeXt

**Family:** Architecture › Modernized convolutional network  
**Maturity:** Established  
**Covers:** ConvNeXt, modernized CNN, large-kernel depthwise CNN, Transformer-style training recipe for CNNs

**What it does:** Upgrades a ResNet-style CNN with larger depthwise kernels, inverted bottlenecks, fewer normalization and activation layers, and a Transformer-like training recipe.

**Improves:** Competitiveness of pure convolutional networks against Vision Transformers at large scale, without attention's quadratic cost in image resolution.

**Makes worse:** Latency and data requirements. Large `7 x 7` depthwise kernels increase memory traffic, and the model relies on strong augmentation, regularization, and long training to realize its advantage.

**Pros:**
- Keeps convolutional locality while adopting lessons from Transformer design.
- Scales well and remains simple to deploy compared with attention models.

**Cons:**
- Large depthwise kernels can be slow on some accelerators.
- Needs a heavy training recipe and substantial data to reach top accuracy.

**Full description:** ConvNeXt starts from a ResNet-50-style macro design and modernizes each piece. It uses a `4 x 4` patchify stem with overlap, depthwise `7 x 7` convolutions, an inverted bottleneck that expands channels by a factor of four, GELU activations, LayerNorm instead of BatchNorm, and fewer activation and normalization layers per block. Separate downsampling layers change resolution between stages. The training recipe borrows from vision Transformers: strong augmentation, label smoothing, stochastic depth, EMA weights, and long schedules. The result is a pure CNN that is competitive with Swin-style Transformers on several benchmarks. The trade-off is that some gains come from the recipe rather than the block alone. Compare against a strong ResNet baseline trained the same way, and measure kernel support on the target GPU. Very large depthwise kernels can become memory-bound, so theoretical FLOP counts may understate runtime.

**Use it when:** You want a strong convolutional backbone and do not need attention's global mixing.

**Avoid it when:** You cannot train with a modern recipe or target hardware handles large depthwise kernels poorly.

**See also:** [ResNet](#resnet); [EfficientNet](#efficientnet); [Depthwise Separable Convolution](#depthwise-separable-convolution)

**Sources:** Liu, Mao, Wu, Feichtenhofer, Darrell & Xie, *A ConvNet for the 2020s* (2022).

---

<a id="depthwise-separable-convolution"></a>
### Depthwise Separable Convolution

**Family:** Layer › Efficient convolution  
**Maturity:** Established  
**Covers:** depthwise separable convolution, depthwise convolution, pointwise convolution, separable convolution, Xception block

**What it does:** Splits a standard convolution into a depthwise step that filters each channel separately and a `1 x 1` pointwise step that mixes channels.

**Improves:** Parameter count and arithmetic cost by roughly a factor of the kernel area times the output channel count, which is large for typical vision layers.

**Makes worse:** Hardware efficiency and representational capacity. Each depthwise filter sees only one channel, and the extra low-intensity operation can be memory-bound rather than compute-bound.

**Pros:**
- Much cheaper than a dense convolution for the same spatial kernel.
- A core building block for mobile vision models.

**Cons:**
- Low arithmetic intensity can underuse GPU matrix units.
- Can lose accuracy compared with a full convolution at the same width.

**Full description:** A standard convolution with `C_in` input channels, `C_out` output channels, and a `K x K` kernel costs about `C_in * C_out * K^2` weights per spatial position. A depthwise separable convolution first applies one `K x K` filter per input channel, costing `C_in * K^2`, and then applies a `1 x 1` pointwise convolution to mix channels, costing `C_in * C_out`. Xception popularized this factorization by treating depthwise and pointwise operations as separable spatial and channel transformations. MobileNet made it a standard mobile building block. The factorization works well when spatial filtering and channel mixing can be separated, but it is not free: depthwise convolutions have low arithmetic intensity, so their runtime may be dominated by memory reads and poor accelerator utilization. Measure actual latency with fused kernels, and check accuracy after changing width or kernel size. A model with fewer FLOPs can be slower than a dense CNN on a GPU.

**Use it when:** You need a lightweight vision model and your runtime has efficient depthwise kernels.

**Avoid it when:** You need maximum accuracy or your hardware and compiler handle depthwise convolution poorly.

**See also:** [Grouped Convolution](#grouped-convolution); [MobileNet](#mobilenet); [ConvNeXt](#convnext)

**Sources:** Chollet, *Xception: Deep Learning with Depthwise Separable Convolutions* (2017); Howard et al., *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications* (2017).

---

<a id="grouped-convolution"></a>
### Grouped Convolution

**Family:** Layer › Sparse-channel convolution  
**Maturity:** Established  
**Covers:** grouped convolution, group convolution, grouped filters, cardinality, channel groups

**What it does:** Splits input and output channels into groups and runs a separate convolution inside each group, so each output channel sees only part of the input.

**Improves:** Compute and parameter efficiency, because cost falls roughly in proportion to the number of groups. Groups can also act as a structural prior that encourages specialization.

**Makes worse:** Cross-group communication and hardware utilization. Channels in different groups never mix inside the layer, and highly grouped operations can be slow or poorly supported on some libraries.

**Pros:**
- Reduces work without removing spatial filtering.
- Provides a controllable capacity knob through the number of groups.

**Cons:**
- Requires later mixing layers to exchange information across groups.
- Group count is another hyperparameter that can hurt accuracy if set too high.

**Full description:** In a standard convolution, every output channel combines all input channels. With `G` groups, the input channels are split into `G` slices and each slice has its own filters that produce a matching slice of output channels. Cost and parameters drop by about `G`, while the receptive field stays the same. AlexNet used grouped convolution to fit a model across two GPUs, and ResNeXt turned groups into a deliberate design choice called cardinality. ShuffleNet adds a channel permutation to mix information between groups, while depthwise convolution is the extreme case where each group has one channel. Grouped convolution is useful when you want efficient spatial processing or multiple specialized branches. The risk is that groups isolate information, so the network needs pointwise mixing, shuffles, or residual paths. Benchmark with supported kernels, because grouped operations are not equally optimized on every accelerator.

**Use it when:** You want to cut convolution cost or add parallel specialization while keeping spatial filters.

**Avoid it when:** Groups would block needed information flow, or the target runtime lacks fast grouped kernels.

**See also:** [Depthwise Separable Convolution](#depthwise-separable-convolution); [ResNet](#resnet); [ShuffleNet](#shufflenet)

**Sources:** Krizhevsky, Sutskever & Hinton, *ImageNet Classification with Deep Convolutional Neural Networks* (2012); Xie, Girshick, Dollár, Tu & He, *Aggregated Residual Transformations for Deep Neural Networks* (2017).

---

<a id="dilated-convolution"></a>
### Dilated / Atrous Convolution

**Family:** Layer › Multi-scale spatial convolution  
**Maturity:** Established  
**Covers:** dilated convolution, atrous convolution, atrous spatial pyramid pooling, rate parameter, multi-scale context aggregation

**What it does:** Inserts gaps between filter taps, so a convolution can cover a wide area without increasing its parameter count or reducing feature-map resolution.

**Improves:** Long-range spatial context in dense prediction, especially segmentation and audio, where preserving resolution matters.

**Makes worse:** Gridding and memory efficiency. Stacked dilated layers can sample only a sparse lattice of positions, missing information between taps, and wide feature maps consume substantial memory.

**Pros:**
- Expands the receptive field without extra pooling or parameters.
- Preserves spatial resolution for per-pixel outputs.

**Cons:**
- Fixed dilation schedules can create gridding artifacts.
- Needs careful rate and kernel combinations to cover context uniformly.

**Full description:** A dilated convolution with rate `r` places kernel weights every `r` positions. A `3 x 3` kernel with rate two covers a `5 x 5` area using the same nine weights. Stacking layers with increasing rates grows the receptive field exponentially, while keeping the output at high resolution. DeepLab uses atrous convolution and atrous spatial pyramid pooling, which applies several rates in parallel to capture context at multiple scales. WaveNet and temporal convolutional networks also use dilated causal convolutions for long audio and sequence histories. The trade-off is coverage: if every path uses the same rate, some input positions never influence the output. Mixed rates, hybrid convolution, or a final global context step reduce this problem. Dilated layers also keep large activation maps alive, so memory and bandwidth can dominate. Check output quality at boundaries and on large images, and visualize effective receptive fields rather than assuming the theoretical span is fully used.

**Use it when:** You need wide context in segmentation, audio, or sequence models without downsampling.

**Avoid it when:** Memory is tight or sparse sampling would miss important fine detail.

**See also:** [Convolutional Neural Network (CNN)](#convolutional-neural-network); [DeepLab](#deeplab); [Temporal Convolutional Network (TCN)](#temporal-convolutional-network-tcn)

**Sources:** Yu & Koltun, *Multi-Scale Context Aggregation by Dilated Convolutions* (2016); Chen, Papandreou, Kokkinos, Murphy & Yuille, *DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs* (2017).

<a id="deformable-convolution"></a>
### Deformable Convolution

**Family:** Layer › Adaptive spatial convolution  
**Maturity:** Specialized  
**Covers:** deformable convolution, deformable ConvNet, learnable sampling offsets, modulated deformable convolution

**What it does:** Learns an offset for each sampling point of a convolution, so the kernel can follow object shapes instead of sampling a fixed grid.

**Improves:** Geometric flexibility. Objects that are rotated, scaled, or non-rigid can be covered by filter taps that shift to informative locations, which helps detection and segmentation.

**Makes worse:** Regularity and latency. Irregular memory access is harder to optimize than a dense grid, and offset prediction adds parameters, kernel work, and training instability.

**Pros:**
- Adapts receptive fields to object geometry without a separate warping stage.
- Fits naturally into detection and segmentation backbones.

**Cons:**
- Offset learning can be noisy and harder to train.
- Irregular sampling reduces hardware efficiency and can complicate deployment.

**Full description:** A standard convolution samples input features at fixed offsets such as `(-1, -1), (0, 0), (1, 1)`. A deformable convolution adds a small parallel branch that predicts an offset for each tap, then samples the feature map at the shifted position, often with bilinear interpolation. The offsets are learned end to end, so the network can stretch or bend its receptive field around an object. Modulated variants also predict a weight for each sample, letting the layer downweight unreliable locations. Deformable ConvNets improved object detection and semantic segmentation when they were introduced, especially for non-rigid shapes. The cost is practical: shifted sampling breaks the regular memory pattern that convolution kernels optimize, so theoretical FLOP savings may not translate into speed. Offset branches can also overfit or become unstable on small datasets. Use it when geometry variation is a known bottleneck and your runtime supports the operation efficiently; otherwise, a well-tuned standard or dilated CNN is easier to maintain.

**Use it when:** Objects have large geometric variation and accuracy matters more than the simplest possible kernel.

**Avoid it when:** You need maximum inference speed, predictable memory access, or a small training set.

**See also:** [Dilated / Atrous Convolution](#dilated-convolution); [Convolutional Neural Network (CNN)](#convolutional-neural-network); [DeepLab](#deeplab)

**Sources:** Dai et al., *Deformable Convolutional Networks* (2017); Zhu, Xiong, Dai, Yuan & Wei, *Deformable ConvNets v2* (2019).

---

<a id="transposed-convolution"></a>
### Transposed Convolution

**Family:** Layer › Learnable upsampling  
**Maturity:** Established  
**Covers:** transposed convolution, fractionally strided convolution, deconvolution, learnable upsampling

**What it does:** Expands a feature map by inserting gaps or zeros between activations and then applying a learned convolution, producing a larger output with trainable spatial weights.

**Improves:** Learnable upsampling in decoders, segmentation heads, and generative models, where nearest-neighbor or bilinear resizing cannot recover task-specific detail.

**Makes worse:** Output artifacts and parameter cost. Uneven kernel overlap can create checkerboard patterns, and the layer adds many weights when kernel size and channels are large.

**Pros:**
- Learns an upsampling transformation instead of using a fixed resize.
- Fits naturally into encoder–decoder and segmentation networks.

**Cons:**
- Can produce checkerboard artifacts if stride and kernel size interact badly.
- Adds computation and a large number of parameters at high resolution.

**Full description:** A transposed convolution is the gradient of a standard convolution with respect to its input. With stride greater than one, it maps each input value to a spread-out region of the output and sums the contributions. It is sometimes called deconvolution, but it does not invert a convolution; it is a learnable upsampler. U-Net decoders, semantic segmentation heads, and image generators use it to grow spatial resolution. Checkerboard artifacts appear when some output pixels receive more overlapping kernel contributions than others. Choosing a kernel size divisible by the stride, using bilinear or nearest-neighbor resizing followed by a normal convolution, or using sub-pixel convolution can reduce the effect. At high resolution, the layer's memory and compute cost can be large, so some models upsample late or use depthwise operations. Evaluate output images for periodic artifacts, not only aggregate metrics. If you need smooth and cheap upsampling, a fixed resize plus convolution is often a safer default.

**Use it when:** A decoder must learn task-specific upsampling and you can control kernel and stride choices.

**Avoid it when:** Artifact risk is unacceptable or high-resolution parameter and compute cost is too large.

**See also:** [U-Net](#u-net); [Fully Convolutional Network (FCN)](#fully-convolutional-network-fcn); [Convolutional Neural Network (CNN)](#convolutional-neural-network)

**Sources:** Zeiler, Krishnan, Taylor & Fergus, *Deconvolutional Networks* (2010); Dumoulin & Visin, *A Guide to Convolution Arithmetic for Deep Learning* (2016); Odena, Dumoulin & Olah, *Deconvolution and Checkerboard Artifacts* (2016).

---

<a id="u-net"></a>
### U-Net

**Family:** Architecture › Encoder–decoder segmentation network  
**Maturity:** Established  
**Covers:** U-Net, U-Net++, encoder–decoder segmentation CNN, nested skip pathways

**What it does:** Contracts an image through an encoder, expands it through a decoder, and copies high-resolution features across skip connections so each output pixel can use both local detail and broad context.

**Improves:** Accurate localization for segmentation and image-to-image tasks, especially when the output must align with the input grid.

**Makes worse:** Memory and compute at high resolution. Skip connections keep large feature maps alive, and many output pixels make both training and inference expensive.

**Pros:**
- Combines fine spatial detail with deep semantic context.
- Works well with small datasets thanks to strong architectural priors.

**Cons:**
- High-resolution skip maps consume substantial activation memory.
- Can overfit to local texture and ignore global shape.

**Full description:** U-Net has a contracting path and an expanding path. The encoder applies convolutions and downsampling to build context. The decoder upsamples back toward the input resolution. At each stage, a skip connection copies encoder feature maps to the decoder, where they are concatenated with the upsampled features. This lets the decoder recover precise boundaries that were lost during downsampling. The original U-Net was designed for biomedical segmentation with limited labeled data, using overlap-tile prediction and elastic augmentation. U-Net++ adds nested skip pathways that bridge the semantic gap between shallow encoder and decoder features. U-Net-style networks are also common denoisers in diffusion models, where conditioning enters through cross-attention or normalization. If you train one, watch memory at the highest resolution, compare against a simpler FCN, and evaluate boundary quality separately from region overlap. Deep supervision and careful augmentation often matter as much as block design.

**Use it when:** You need pixel-accurate segmentation or an encoder–decoder image transformation with strong local detail.

**Avoid it when:** Output resolution is huge and memory is limited, or the task needs global scene reasoning more than local alignment.

**See also:** [Fully Convolutional Network (FCN)](#fully-convolutional-network-fcn); [Feature Pyramid Network (FPN)](#feature-pyramid-network-fpn); [Transposed Convolution](#transposed-convolution)

**Sources:** Ronneberger, Fischer & Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation* (2015); Zhou, Siddiquee, Tajbakhsh & Liang, *UNet++: A Nested U-Net Architecture for Medical Image Segmentation* (2018).

---

<a id="fully-convolutional-network-fcn"></a>
### Fully Convolutional Network (FCN)

**Family:** Architecture › Dense prediction network  
**Maturity:** Established  
**Covers:** fully convolutional network, FCN, dense prediction CNN, convolutional segmentation head

**What it does:** Replaces the classifier's fully connected layers with convolutions so the network can take arbitrary input sizes and output a spatial map of predictions.

**Improves:** Dense prediction efficiency. One forward pass produces labels or scores for every pixel or location, instead of classifying cropped patches separately.

**Makes worse:** Boundary precision and global context. Downsampling for semantic context loses fine detail, and a small receptive field can leave predictions fragmented.

**Pros:**
- Produces per-pixel outputs in a single pass.
- Accepts variable input sizes and shares computation across locations.

**Cons:**
- Raw output often needs upsampling or skip connections for sharp edges.
- Large input maps still require high memory.

**Full description:** A fully convolutional network keeps spatial structure through the whole model. Convolution and pooling layers build deep features at reduced resolution, and classifier layers are written as `1 x 1` convolutions that produce class scores at each spatial position. The output is then upsampled to the input size. FCNs demonstrated end-to-end semantic segmentation on natural images and showed that a classification backbone can be converted into a dense predictor. Because downsampling removes location detail, FCNs often fuse predictions from several layers or combine with skip connections, as in U-Net and DeepLab. Training typically uses per-pixel cross-entropy with class balancing, and evaluation reports pixel accuracy and region overlap such as mean intersection-over-union. The main limitation is resolution: high-quality masks need either high-resolution feature pyramids, dilated context, or a decoder that restores detail. For deployment, optimize input crop size and output stride, since memory grows quickly with resolution.

**Use it when:** You need semantic segmentation or another pixel-wise prediction task and want a simple end-to-end baseline.

**Avoid it when:** You need sharp boundaries at very high resolution without a decoder or pyramid.

**See also:** [U-Net](#u-net); [DeepLab](#deeplab); [Feature Pyramid Network (FPN)](#feature-pyramid-network-fpn)

**Sources:** Long, Shelhamer & Darrell, *Fully Convolutional Networks for Semantic Segmentation* (2015); Shelhamer, Long & Darrell, *Fully Convolutional Networks for Semantic Segmentation* (2017).

---

<a id="feature-pyramid-network-fpn"></a>
### Feature Pyramid Network (FPN)

**Family:** Architecture › Multi-scale feature extractor  
**Maturity:** Established  
**Covers:** feature pyramid network, FPN, multi-scale feature fusion, top-down feature pyramid

**What it does:** Builds a feature pyramid from a backbone's stages and adds a top-down pathway with lateral connections, so each scale gets both semantic and high-resolution information.

**Improves:** Object detection and segmentation across a wide range of object sizes, because small objects can use high-resolution features while large objects use deeper semantic ones.

**Makes worse:** Memory and compute. Maintaining several feature levels increases activation storage and adds extra convolutions and fusion operations.

**Pros:**
- Handles scale variation much better than a single feature map.
- Composes flexibly with many backbones and detection heads.

**Cons:**
- Adds memory traffic and inference latency.
- Top-down fusion can mix mismatched semantic levels and needs careful design.

**Full description:** A backbone naturally produces feature maps at several resolutions: early maps are large and detailed, while late maps are small and semantically strong. An FPN adds a top-down path. Deep, coarse features are upsampled and combined with lateral `1 x 1` projections from the corresponding backbone stage. Each fused level then feeds a detection or segmentation head. This gives every scale a mix of semantics and spatial detail, which improved small-object detection in particular. Later variants add bottom-up paths, attention, or bi-directional fusion. The cost is that multiple pyramid levels must be stored and processed, increasing memory and latency, especially for high-resolution images. When using an FPN, choose the number of levels to match the object sizes in your data, and measure per-level latency. If small objects dominate, high-resolution levels matter; if not, they mostly add cost. FPN is a modular pattern rather than one fixed network, so the backbone and head determine its actual behavior.

**Use it when:** Objects or regions appear at very different scales and a single feature map is insufficient.

**Avoid it when:** All relevant objects are similar in size, or latency and memory are too limited for multiple levels.

**See also:** [Faster R-CNN](#faster-r-cnn); [DETR](#detr); [U-Net](#u-net)

**Sources:** Lin, Dollár, Girshick, He, Hariharan & Belongie, *Feature Pyramid Networks for Object Detection* (2017).

<a id="deeplab"></a>
### DeepLab

**Family:** Architecture › Semantic segmentation network  
**Maturity:** Established  
**Covers:** DeepLab, atrous spatial pyramid pooling, ASPP, DeepLabv3, DeepLabv3+, dilated segmentation network

**What it does:** Applies atrous convolutions at several rates in parallel to capture multi-scale context while keeping feature maps at high resolution for dense prediction.

**Improves:** Semantic segmentation accuracy, especially for objects of varying size, by combining wide context with precise spatial output.

**Makes worse:** Memory use and boundary detail. High-resolution feature maps with dilated convolutions are expensive, and coarse context can still blur small or thin structures.

**Pros:**
- Captures multi-scale context without aggressively downsizing the image.
- A strong, reusable segmentation baseline with clear building blocks.

**Cons:**
- High-resolution maps and ASPP branches consume memory.
- Boundaries may be imprecise without a decoder or refinement step.

**Full description:** DeepLab uses atrous convolution to increase the receptive field without reducing resolution. Its atrous spatial pyramid pooling module applies several dilation rates and a global pooling branch to the same feature map, then fuses the results so the classifier sees objects at multiple scales. DeepLabv3 refined the ASPP design and removed the reliance on a dense conditional random field that earlier versions used for boundary refinement. DeepLabv3+ adds a lightweight encoder–decoder path that restores finer boundaries and can attach to a strong backbone. The main trade-off is resolution versus context: higher-resolution feature maps improve localization but cost much more memory, while aggressive downsampling loses small objects. Dilated convolutions can also introduce gridding artifacts if rates are chosen poorly. Evaluate per-class intersection-over-union, boundary quality, and latency at deployment resolution. DeepLab remains a solid baseline for segmentation, particularly when you need a convolutional model with predictable behavior and no Transformer pretraining.

**Use it when:** You need multi-scale semantic segmentation and want a proven convolutional architecture.

**Avoid it when:** Memory is very tight or boundaries require higher resolution than the ASPP path can preserve.

**See also:** [Dilated / Atrous Convolution](#dilated-convolution); [Fully Convolutional Network (FCN)](#fully-convolutional-network-fcn); [Feature Pyramid Network (FPN)](#feature-pyramid-network-fpn)

**Sources:** Chen, Papandreou, Kokkinos, Murphy & Yuille, *DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs* (2017); Chen, Papandreou, Schroff & Adam, *Rethinking Atrous Convolution for Semantic Image Segmentation* (2017); Chen, Zhu, Papandreou, Schroff & Adam, *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation* (2018).

---

<a id="mask-r-cnn"></a>
### Mask R-CNN

**Family:** Architecture › Instance segmentation network  
**Maturity:** Established  
**Covers:** Mask R-CNN, instance segmentation head, RoIAlign, mask branch

**What it does:** Adds a small convolutional mask branch to Faster R-CNN so each detected object gets both a bounding box and a pixel-level mask.

**Improves:** Instance segmentation, because the model separates individual objects rather than labeling only semantic regions. RoIAlign also reduces misalignment when extracting features from a region.

**Makes worse:** Compute and memory. The mask head runs per detected object, and high-resolution masks multiply cost, especially when many objects overlap.

**Pros:**
- Produces boxes, classes, and masks in one framework.
- RoIAlign gives more accurate spatial features than coarse region pooling.

**Cons:**
- Slower than box-only detectors.
- Mask quality depends on proposal quality and can struggle with crowded, overlapping objects.

**Full description:** Mask R-CNN extends Faster R-CNN by adding a parallel branch that predicts a binary mask for each region proposal. It also introduces RoIAlign, which samples region features at exact floating-point coordinates with bilinear interpolation instead of quantizing them to a coarse grid. This matters for masks, where a one-pixel shift can hurt overlap metrics. The backbone and feature pyramid produce shared features; the region proposal network finds candidate objects; each proposal is classified, refined, and passed to the mask head. Because the mask branch is per-region, runtime grows with the number of detections and the mask resolution. Training uses a multi-task loss for classification, box regression, and masks. Mask R-CNN is a strong baseline for instance segmentation and a good example of multi-task detection design. It is heavier than single-stage detectors, so compare latency at your expected object count and image size, not only on a fixed benchmark.

**Use it when:** You need separate masks for individual objects and can afford a two-stage detector.

**Avoid it when:** You need real-time throughput or many-object scenes exceed your compute budget.

**See also:** [Faster R-CNN](#faster-r-cnn); [Feature Pyramid Network (FPN)](#feature-pyramid-network-fpn); [U-Net](#u-net)

**Sources:** He, Gkioxari, Dollár & Girshick, *Mask R-CNN* (2017).

---

<a id="faster-r-cnn"></a>
### Faster R-CNN

**Family:** Architecture › Two-stage object detector  
**Maturity:** Established  
**Covers:** Faster R-CNN, region proposal network, RPN, R-CNN family, two-stage detector, anchor boxes

**What it does:** Uses a convolutional backbone to propose candidate object regions with a region proposal network, then classifies and refines each proposal in a second stage.

**Improves:** Object detection accuracy and speed over earlier multi-stage pipelines, because the proposal and detection stages share convolutional features.

**Makes worse:** Latency and training complexity. Two stages and many proposals add overhead, and anchor sizes, matching rules, and non-maximum suppression require careful tuning.

**Pros:**
- High localization accuracy, especially for small or overlapping objects.
- Shares backbone computation across proposal generation and classification.

**Cons:**
- Slower and more complex than single-stage detectors.
- Anchor design and proposal settings affect results on new datasets.

**Full description:** Faster R-CNN has two stages. First, a region proposal network slides over backbone features and predicts objectness scores and box adjustments for anchor boxes of several sizes and aspect ratios. The best proposals are filtered and passed to the second stage, where RoI pooling or RoIAlign extracts a fixed-size feature for each proposal. A classifier predicts the category, and a box regressor refines the coordinates. Earlier R-CNN variants ran a separate CNN on every proposal, which was far slower; Faster R-CNN made the proposal network convolutional and shared the backbone. The architecture remains accurate and interpretable: you can inspect proposals and per-region scores. Its main weakness is latency, especially with high-resolution inputs and many proposals. If you use it, tune anchor scales to the object sizes in your data, control the number of proposals, and measure end-to-end time including non-maximum suppression. It is often compared with single-stage detectors such as YOLO and RetinaNet.

**Use it when:** Accuracy and localization matter more than raw speed, or objects are small and crowded.

**Avoid it when:** You need real-time detection or a simple low-latency pipeline.

**See also:** [Mask R-CNN](#mask-r-cnn); [Feature Pyramid Network (FPN)](#feature-pyramid-network-fpn); [YOLO](#yolo)

**Sources:** Ren, He, Girshick & Sun, *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks* (2015); Girshick, Donahue, Darrell & Malik, *Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation* (2014).

---

<a id="yolo"></a>
### YOLO

**Family:** Architecture › Single-stage object detector  
**Maturity:** Established  
**Covers:** YOLO, You Only Look Once, SSD, Single Shot Detector, single-stage object detector

**What it does:** Predicts object boxes and class scores directly from a grid or feature map in one forward pass, avoiding a separate region-proposal stage.

**Improves:** Detection speed and deployment simplicity, because one network produces all detections and can run at interactive frame rates.

**Makes worse:** Small-object accuracy and training stability. Dense predictions create many candidates, class imbalance is severe, and early grid-based versions struggled with fine localization.

**Pros:**
- Fast, end-to-end detection with a simple inference path.
- Mature variants cover many accuracy and device budgets.

**Cons:**
- Small or heavily overlapping objects can be missed.
- Post-processing and assignment rules still need careful tuning.

**Full description:** YOLO formulates detection as a single regression problem. The image is divided into cells or feature-map locations, and each location predicts boxes, objectness scores, and class probabilities. Later YOLO versions add anchors, feature pyramids, better backbones, and improved label assignment. SSD uses a related single-stage idea: it places default boxes at several feature-map scales and predicts offsets and class scores, then removes duplicates with non-maximum suppression. The advantage is speed and a clean deployment graph. The challenge is that the loss sees a huge imbalance between background locations and true objects, and small objects occupy few pixels. Modern variants address this with better assignment, decoupled heads, feature fusion, and stronger data augmentation. When evaluating a detector, report mean average precision across object sizes, not just one aggregate number, and measure latency at the same input resolution and hardware. Also check recall at a fixed false-positive rate if missed detections are costly.

**Use it when:** You need fast object detection on images or video and can tune the model for your object scales.

**Avoid it when:** Very small objects dominate, or localization must be extremely precise without extra refinement.

**See also:** [Faster R-CNN](#faster-r-cnn); [RetinaNet](#retinanet); [Feature Pyramid Network (FPN)](#feature-pyramid-network-fpn)

**Sources:** Redmon, Divvala, Girshick & Farhadi, *You Only Look Once: Unified, Real-Time Object Detection* (2016); Liu, Anguelov, Erhan, Szegedy, Reed, Fu & Berg, *SSD: Single Shot MultiBox Detector* (2016).

---

<a id="retinanet"></a>
### RetinaNet

**Family:** Architecture › Single-stage object detector  
**Maturity:** Established  
**Covers:** RetinaNet, focal loss detector, dense single-stage detector, one-stage detector with feature pyramid

**What it does:** Predicts dense object boxes and classes across a feature pyramid and uses focal loss to reduce the contribution of easy background examples.

**Improves:** One-stage detection accuracy, showing that the gap to two-stage detectors came partly from extreme foreground–background imbalance rather than from the lack of proposals.

**Makes worse:** Training sensitivity and dense-compute cost. Focal-loss parameters need tuning, and evaluating many anchors across pyramid levels increases memory and inference work.

**Pros:**
- Simple one-stage inference with strong accuracy.
- Focal loss directly targets the background-imbalance problem.

**Cons:**
- Dense heads and many anchors are compute-heavy on high-resolution images.
- Focal-loss settings and anchor design need dataset-specific tuning.

**Full description:** RetinaNet uses a backbone and feature pyramid to produce predictions at several resolutions. Each pyramid level has a classification subnet and a box-regression subnet. The key change is focal loss: instead of treating every example equally, it multiplies cross-entropy by a factor that downweights well-classified examples. The focusing parameter controls how strongly easy examples are suppressed, and a class-balancing weight is often added. This lets the dense detector train without easy background examples overwhelming the gradient. RetinaNet helped establish that one-stage detectors can match two-stage accuracy, and it remains a clean baseline for detection research. Its cost is the dense computation over many spatial locations and anchors, plus the need to tune loss and anchor settings. When comparing detectors, use the same backbone, input resolution, and augmentation, and report both accuracy and latency. A one-stage model's simpler inference graph often makes it attractive for deployment even when offline accuracy is similar.

**Use it when:** You want a strong one-stage detector with a clear dense-head design and can tune focal loss.

**Avoid it when:** You need the lowest possible latency or are not able to tune dense assignment and loss settings.

**See also:** [YOLO](#yolo); [Faster R-CNN](#faster-r-cnn); [Feature Pyramid Network (FPN)](#feature-pyramid-network-fpn)

**Sources:** Lin, Goyal, Girshick, He & Dollár, *Focal Loss for Dense Object Detection* (2017).

<a id="detr"></a>
### DETR

**Family:** Architecture › Transformer-based object detector  
**Maturity:** Established  
**Covers:** DETR, Detection Transformer, set-prediction detector, object queries, Hungarian matching detector, DETR variants

**What it does:** Uses a Transformer encoder–decoder with a fixed set of learned object queries to predict all objects in an image at once, then matches predictions to ground truth with bipartite matching.

**Improves:** Detection pipeline simplicity. DETR removes hand-designed anchors and non-maximum suppression, because each query is trained to claim at most one object and the output is a set.

**Makes worse:** Training efficiency and small-object accuracy. The original model trains slowly, needs long schedules, and its global attention is expensive on high-resolution feature maps.

**Pros:**
- End-to-end set prediction with no anchor generation or duplicate-removal step.
- Attention gives each query a global view of the image.

**Cons:**
- Slow convergence and high compute for high-resolution inputs.
- Small-object detection is weaker without multi-scale or deformable attention.

**Full description:** DETR treats detection as set prediction. A CNN or ViT backbone produces a feature map, a Transformer encoder models global relations, and a decoder receives a fixed number of learned object queries. Each query outputs a class and a normalized box. During training, a bipartite matching algorithm assigns queries to ground-truth objects so the loss is computed on a one-to-one assignment. This avoids duplicate boxes and makes non-maximum suppression unnecessary. The original DETR used global cross-attention over image tokens, which is costly for large images and slow to train because each query must learn where to look. Later variants add multi-scale feature pyramids, deformable attention, and better query initialization to address both issues. DETR is valuable when you want a clean detection head that integrates with Transformer backbones, and it is a good example of set-based losses. Evaluate training time, small-object recall, and inference latency at production resolution before choosing it over a mature convolutional detector.

**Use it when:** You want an end-to-end Transformer detector and can afford longer training or a multi-scale variant.

**Avoid it when:** You need fast training, low latency on large images, or the strongest small-object recall without extra engineering.

**See also:** [Faster R-CNN](#faster-r-cnn); [YOLO](#yolo); [Feature Pyramid Network (FPN)](#feature-pyramid-network-fpn)

**Sources:** Carion, Massa, Synnaeve, Usunier, Kirillov & Zagoruyko, *End-to-End Object Detection with Transformers* (2020); Zhu, Su, Lu, Li, Wang, Dai & Qiao, *Deformable DETR* (2021).

---

<a id="keypoint-pose-network"></a>
### Keypoint / Pose Network

**Family:** Architecture › Structured visual prediction  
**Maturity:** Established  
**Covers:** keypoint network, pose network, human pose estimation, heatmap regression, part affinity fields, OpenPose, HRNet, high-resolution representation network

**What it does:** Predicts the locations of body joints or other structured landmarks as heatmaps or coordinates, and sometimes groups those keypoints into skeletons or affinity fields.

**Improves:** Structured visual understanding for motion capture, fitness, gesture recognition, and robotics, because keypoints give a compact pose description instead of raw pixels.

**Makes worse:** Occlusion and resolution sensitivity. Hidden or tiny joints become ambiguous, and accuracy drops when people are crowded, cropped, or viewed from unusual angles.

**Pros:**
- Compact outputs that are easy to visualize and use downstream.
- Heatmaps handle spatial uncertainty better than direct coordinate regression in many settings.

**Cons:**
- Needs careful keypoint definitions and consistent annotations.
- Occlusion and multi-person association remain hard.

**Full description:** Pose networks usually predict a heatmap for each keypoint, with a peak at the estimated joint location, or regress coordinates directly. Heatmaps preserve spatial uncertainty and work well with convolutional backbones. Bottom-up methods such as OpenPose detect all keypoints in an image and group them into people using part affinity fields, while top-down methods first detect each person and then estimate that person's pose. HRNet keeps several high-resolution branches in parallel and exchanges information between them, preserving fine spatial detail that ordinary downsampling would lose. Multi-person association, occlusion reasoning, and temporal smoothing are separate challenges from the keypoint detector itself. Training data must define joint conventions and handle missing or unseen points explicitly. When deploying, measure per-joint error, performance by occlusion level, and runtime scaling with the number of people. Keypoints are only useful if the downstream task tolerates the chosen representation and its failure modes.

**Use it when:** You need joint or landmark positions for humans, hands, animals, or objects with a clear keypoint schema.

**Avoid it when:** The task needs dense surface shape, heavy occlusion is common, or people are too small in the input image.

**See also:** [Mask R-CNN](#mask-r-cnn); [Fully Convolutional Network (FCN)](#fully-convolutional-network-fcn); [Convolutional Neural Network (CNN)](#convolutional-neural-network)

**Sources:** Toshev & Szegedy, *DeepPose: Human Pose Estimation via Deep Neural Networks* (2014); Cao, Simon, Wei & Sheikh, *Realtime Multi-Person 2D Pose Estimation Using Part Affinity Fields* (2017); Wang et al., *Deep High-Resolution Representation Learning for Visual Recognition* (2020).

## Recurrent, temporal, and sequence networks

<a id="recurrent-neural-network-rnn"></a>
### Recurrent Neural Network (RNN)

**Family:** Architecture › Recurrent sequence network  
**Maturity:** Established  
**Covers:** recurrent neural network, RNN, simple RNN, vanilla RNN, Elman network, Jordan network

**What it does:** Reuses a hidden state across sequence steps, combining the current input with the previous state to produce an updated representation and output.

**Improves:** Variable-length sequence processing and weight sharing over time, because the same transition parameters apply at every step and the hidden state carries information forward.

**Makes worse:** Long-range learning and training parallelism. Gradients vanish or explode over many steps, and each step depends on the previous one, which limits parallel execution along the sequence.

**Pros:**
- Handles variable-length inputs with a compact state.
- Streams naturally over time with constant per-step memory.

**Cons:**
- Struggles to remember information across long gaps.
- Sequential computation is slow to train on modern accelerators.

**Full description:** A simple RNN updates its hidden state as `h_t = tanh(W_h h_{t-1} + W_x x_t + b)`, then maps `h_t` to an output. An Elman network feeds hidden state back to itself; a Jordan network feeds output information back instead. Training uses backpropagation through time, which unrolls the recurrence and applies the chain rule over many steps. Because the same weight matrix is multiplied repeatedly, gradients shrink or grow exponentially when its singular values are far from one. Truncated backpropagation limits the unrolled window to reduce memory, at the cost of shorter credit assignment. RNNs are useful for small sequence tasks, streaming control, and teaching temporal computation. Modern sequence work usually chooses LSTM/GRU, temporal convolution, or attention instead. If you use a simple RNN, add gradient clipping, choose a sensible truncation length, and inspect error as the required dependency distance grows.

**Use it when:** You need a tiny streaming model, a teaching example, or a baseline for short sequences.

**Avoid it when:** Dependencies span hundreds of steps or training speed requires parallel sequence computation.

**See also:** [Long Short-Term Memory (LSTM)](#long-short-term-memory-lstm); [Gated Recurrent Unit (GRU)](#gated-recurrent-unit-gru); [Bidirectional RNN](#bidirectional-rnn)

**Sources:** Rumelhart, Hinton & Williams, *Learning Representations by Back-Propagating Errors* (1986); Jordan, *Serial Order: A Parallel Distributed Processing Approach* (1986); Elman, *Finding Structure in Time* (1990); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 10.

---

<a id="bidirectional-rnn"></a>
### Bidirectional RNN

**Family:** Architecture › Recurrent sequence network  
**Maturity:** Established  
**Covers:** bidirectional RNN, BiRNN, bidirectional LSTM, BiLSTM, bidirectional GRU, BiGRU

**What it does:** Runs two recurrent networks over the same sequence, one from left to right and one from right to left, then combines their states so each position sees past and future context.

**Improves:** Contextual labeling and encoding quality on offline tasks such as named-entity recognition, part-of-speech tagging, and speech transcription, because each position can use evidence from both directions.

**Makes worse:** Streaming and causal use. The backward pass needs future inputs, so the model cannot produce a left-to-right output before the whole sequence is known. It also doubles recurrent compute and state.

**Pros:**
- Uses full surrounding context for each position.
- Often improves tagging and encoding accuracy over a one-way RNN.

**Cons:**
- Not suitable for strict real-time generation.
- Twice the recurrent work and more complex state management.

**Full description:** A bidirectional RNN has a forward recurrent layer that reads `x_1` through `x_T` and a backward layer that reads `x_T` through `x_1`. At each position, the two hidden states are concatenated, summed, or otherwise combined before prediction. The forward state summarizes the left context and the backward state summarizes the right context. This is powerful for tasks where the entire input is available, such as annotation, retrieval encoders, and speech recognition. It is invalid for autoregressive generation when the backward layer would see future tokens that are not yet available. Training costs roughly twice a unidirectional model with the same width, though the two directions can run in parallel. In an encoder–decoder system, a bidirectional encoder is fine because the whole source sequence is known before decoding begins. For deployment, check whether any feature pipeline unintentionally supplies future information, and measure whether the accuracy gain justifies the extra latency and memory.

**Use it when:** The full input is available and labels benefit from both left and right context.

**Avoid it when:** Outputs must be generated causally in real time or compute is tightly limited.

**See also:** [Recurrent Neural Network (RNN)](#recurrent-neural-network-rnn); [Long Short-Term Memory (LSTM)](#long-short-term-memory-lstm); [Seq2Seq](#seq2seq)

**Sources:** Schuster & Paliwal, *Bidirectional Recurrent Neural Networks* (1997); Graves & Schmidhuber, *Framewise Phoneme Classification with Bidirectional LSTM and Other Neural Network Architectures* (2005).

---

<a id="long-short-term-memory-lstm"></a>
### Long Short-Term Memory (LSTM)

**Family:** Architecture › Gated recurrent network  
**Maturity:** Established  
**Covers:** long short-term memory, LSTM, cell state, input gate, forget gate, output gate, peephole LSTM, coupled input–forget gate, CIFG; xLSTM is noted here as an extended family with its full entry in the Transformer and alternatives file

**What it does:** Maintains a separate cell state protected by input, forget, and output gates, so the network can keep information across many steps and expose it only when useful.

**Improves:** Long-range memory and gradient flow compared with a simple RNN. Additive updates to the cell state give gradients a more direct path through time.

**Makes worse:** Parameter count and sequential latency. Each LSTM cell has several gate matrices, and the recurrence still cannot run fully in parallel across time.

**Pros:**
- Handles much longer dependencies than a vanilla RNN.
- Gates learn when to write, retain, and reveal information.

**Cons:**
- More parameters and memory than a simple RNN or GRU.
- Still struggles with very long sequences and remains slow to train on accelerators.

**Full description:** An LSTM step computes a forget gate `f_t`, an input gate `i_t`, a candidate cell update, and an output gate `o_t`. The cell state updates as `c_t = f_t * c_{t-1} + i_t * g_t`, and the hidden state is `h_t = o_t * tanh(c_t)`. The gates are sigmoid outputs between zero and one, so the cell can keep or erase information over time. The additive cell path reduces the vanishing-gradient problem that plagues simple recurrences, though it does not eliminate it. A peephole LSTM lets gates see the cell state directly. A coupled input–forget gate sets `i_t = 1 - f_t`, reducing parameters by forcing an erase when writing. LSTMs were the standard for translation, speech, and time series before Transformers. They remain useful for streaming, low-resource, and embedded sequence tasks. The extended xLSTM family adds exponential gating and matrix memory and is covered in the alternatives file.

**Use it when:** You need recurrent memory for streaming data or a compact sequence model with established tooling.

**Avoid it when:** You need parallel training on long sequences or very long-range retrieval.

**See also:** [Gated Recurrent Unit (GRU)](#gated-recurrent-unit-gru); [Recurrent Neural Network (RNN)](#recurrent-neural-network-rnn); [Seq2Seq](#seq2seq)

**Sources:** Hochreiter & Schmidhuber, *Long Short-Term Memory* (1997); Gers & Schmidhuber, *Recurrent Nets That Time and Count* (2000); Greff, Srivastava, Koutník, Steunebrink & Schmidhuber, *LSTM: A Search Space Odyssey* (2017).

---

<a id="gated-recurrent-unit-gru"></a>
### Gated Recurrent Unit (GRU)

**Family:** Architecture › Gated recurrent network  
**Maturity:** Established  
**Covers:** gated recurrent unit, GRU, reset gate, update gate

**What it does:** Uses an update gate and a reset gate to blend the old hidden state with a new candidate, keeping useful history while allowing part of the state to be overwritten.

**Improves:** Efficiency relative to an LSTM by using fewer gates and no separate cell state, while keeping much of the long-range memory benefit.

**Makes worse:** Memory control and long-sequence training. Merging the hidden and cell states reduces flexibility, and like all recurrent models it still runs step by step.

**Pros:**
- Fewer parameters and simpler state than an LSTM.
- Often matches LSTM accuracy on small and medium sequence tasks.

**Cons:**
- Less flexible memory protection than a separate cell state.
- Remains sequential and weak on very long sequences.

**Full description:** A GRU step computes an update gate `z_t` and a reset gate `r_t`. The reset gate controls how much of the previous hidden state contributes to the candidate: `h_tilde_t = tanh(W_h [r_t * h_{t-1}, x_t])`. The update gate then interpolates between the old state and the candidate: `h_t = z_t * h_{t-1} + (1 - z_t) * h_tilde_t`. This lets the model carry information forward when `z_t` is near one and replace it when `z_t` is near zero. Compared with an LSTM, a GRU has two gates instead of three and no separate cell state, so it uses fewer parameters and less state. Empirical comparisons often find similar accuracy, though no single variant dominates every task. GRUs are a good default for small sequence models, on-device streaming, and fast baselines. As with any recurrent model, use gradient clipping, test on dependency lengths longer than training, and consider attention or temporal convolution when sequences grow long.

**Use it when:** You want a compact gated recurrent model with fast training and fewer parameters.

**Avoid it when:** You need very long memory, large-scale parallel training, or maximum expressiveness per state.

**See also:** [Long Short-Term Memory (LSTM)](#long-short-term-memory-lstm); [Recurrent Neural Network (RNN)](#recurrent-neural-network-rnn); [Attention-Based Seq2Seq](#attention-based-seq2seq)

**Sources:** Cho et al., *Learning Phrase Representations Using RNN Encoder–Decoder for Statistical Machine Translation* (2014); Chung, Gulcehre, Cho & Bengio, *Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling* (2014).

<a id="independently-recurrent-neural-network-indrnn"></a>
### Independently Recurrent Neural Network (IndRNN)

**Family:** Architecture › Recurrent sequence network  
**Maturity:** Specialized  
**Covers:** independently recurrent neural network, IndRNN, element-wise recurrence, decoupled recurrent weights

**What it does:** Makes each neuron's recurrent weight independent, so a hidden unit combines its own previous state with the current input without directly multiplying other hidden units at the same step.

**Improves:** Long-sequence training and gradient stability. Decoupling the recurrent weights stops repeated matrix multiplication across time from mixing all neurons, which reduces vanishing and exploding gradients.

**Makes worse:** Cross-neuron temporal mixing. Because each unit carries only its own state, the model needs input projections, depth, or output mixing to combine information across neurons over time.

**Pros:**
- Enables useful recurrent memory over much longer sequences than a vanilla RNN.
- Allows deeper recurrent stacks than a standard recurrent cell.

**Cons:**
- Recurrent weight values need careful range constraints.
- Less direct mixing between neurons than a full recurrent matrix.

**Full description:** In a standard RNN, the hidden state is multiplied by a full recurrent matrix, so every unit depends on every other unit's previous state. IndRNN replaces that matrix with an element-wise recurrence: `h_t = sigma(W x_t + u * h_{t-1} + b)`, where `u` is a vector of per-neuron recurrent weights. Each neuron's gradient along time depends on its own weight, making the gradient path easier to control. With suitable bounds on `u` and proper initialization, IndRNN can process very long sequences and can be stacked into deep networks with ReLU. The trade-off is that temporal mixing across neurons is weaker, so the architecture relies on input and output weights or depth to integrate information. It remains a recurrent model, so training is still sequential along time. IndRNN is useful when you want a simple RNN that handles longer dependencies without switching to attention, for example in lightweight sequence tasks or as a teaching bridge between RNNs and modern gated or linear models.

**Use it when:** You need a lightweight recurrent model with more stable long-sequence gradients than a vanilla RNN.

**Avoid it when:** You need rich cross-channel memory at every step or fully parallel sequence training.

**See also:** [Recurrent Neural Network (RNN)](#recurrent-neural-network-rnn); [Long Short-Term Memory (LSTM)](#long-short-term-memory-lstm); [Echo State Network (ESN)](#echo-state-network-esn)

**Sources:** Li, Li, Cook, Zhu & Gao, *Independently Recurrent Neural Network (IndRNN): Building a Longer and Deeper RNN* (2018).

---

<a id="recurrent-highway-network"></a>
### Recurrent Highway Network

**Family:** Architecture › Deep recurrent network  
**Maturity:** Specialized  
**Covers:** recurrent highway network, RHN, highway gates in recurrent transitions, depth across time

**What it does:** Places highway-style gating inside the recurrent transition so information can pass through several learned layers per time step without being overwritten.

**Improves:** Credit assignment along both time and depth. Highway gates let a recurrent network keep a memory path open while computing a more complex update at each step.

**Makes worse:** Parameter count and optimization complexity. Multiple gates per transition add work, and the extra depth across time can be unstable without careful initialization.

**Pros:**
- Combines deep per-step computation with recurrent state.
- Gives a learned path for preserving information across many steps.

**Cons:**
- More parameters and gates than a single-layer LSTM or GRU.
- Largely superseded by attention and state-space models at scale.

**Full description:** A recurrent highway network extends the highway idea from feed-forward networks to recurrent transitions. At each time step, several highway layers transform the state, and carry gates decide how much of the old state passes through unchanged while transform gates decide how much of a new candidate is written. This creates a deep transition per step and a protected memory path across steps. The construction targets the same long-range credit-assignment problem as LSTM gates, but adds depth as another way to increase recurrent capacity. In practice, RHNs can learn long dependencies on synthetic tasks, yet they are harder to tune and more expensive than a well-chosen GRU or LSTM. They are a useful historical bridge between simple recurrent cells and modern deep or linear sequence models. If you experiment with them, constrain the carry gates, use gradient clipping, and compare against a gated baseline with similar parameter count, not just similar depth.

**Use it when:** You are studying deep transitions in recurrent networks or need very expressive per-step recurrence on a small task.

**Avoid it when:** You need a practical large-scale model or simple, stable training.

**See also:** [Long Short-Term Memory (LSTM)](#long-short-term-memory-lstm); [Independently Recurrent Neural Network (IndRNN)](#independently-recurrent-neural-network-indrnn); [Gated Recurrent Unit (GRU)](#gated-recurrent-unit-gru)

**Sources:** Zilly, Srivastava, Koutník & Schmidhuber, *Recurrent Highway Networks* (2017); Srivastava, Greff & Schmidhuber, *Training Very Deep Networks* (2015).

---

<a id="echo-state-network-esn"></a>
### Echo State Network (ESN)

**Family:** Architecture › Reservoir computing  
**Maturity:** Specialized  
**Covers:** echo state network, ESN, reservoir computing, echo state property, liquid state machine, LSM, spiking reservoir

**What it does:** Keeps a fixed random recurrent reservoir and trains only a linear readout from the reservoir states to the target output.

**Improves:** Training speed and simplicity. The recurrent part needs no backpropagation, and the readout can be fitted with ridge regression or another linear method.

**Makes worse:** Capacity and reproducibility. A fixed random reservoir may not contain useful features, and its dynamics depend on spectral radius, sparsity, input scaling, and random seed.

**Pros:**
- Avoids backpropagation through time entirely.
- Handles temporal patterns with very fast training once the reservoir is fixed.

**Cons:**
- Readout capacity is limited by the fixed random features.
- Sensitive to reservoir hyperparameters and random initialization.

**Full description:** An echo state network has a large recurrent reservoir with fixed random weights. Inputs drive the reservoir, producing a trajectory of states that act as nonlinear temporal features. Only the output weights are learned, usually by regularized least squares. The echo state property means the reservoir's state should depend on recent inputs rather than its initial condition, which is controlled mainly by the spectral radius of the recurrent matrix and input scaling. A liquid state machine is a related reservoir model that uses spiking neurons and is often used for temporal signal processing. Reservoir computing is attractive when training data is limited, training must be fast, or a hardware reservoir is available. It is less competitive when the task needs large learned representations or huge memory capacity. Evaluate held-out temporal error across seeds, reservoir sizes, and spectral radii; a good fit on one seed can be misleading.

**Use it when:** You need very fast training on a small temporal task or are exploring reservoir or neuromorphic computing.

**Avoid it when:** You need a compact learned representation for complex data or dense scaling to large tasks.

**See also:** [Recurrent Neural Network (RNN)](#recurrent-neural-network-rnn); [Temporal Convolutional Network (TCN)](#temporal-convolutional-network-tcn); [WaveNet](#wavenet)

**Sources:** Jaeger, *The “Echo State” Approach to Analysing and Training Recurrent Neural Networks* (2001); Maass, Natschläger & Markram, *Real-Time Computing Without Stable States* (2002); Lukoševičius & Jaeger, *Reservoir Computing Approaches to Recurrent Neural Network Training* (2009).

---

<a id="temporal-convolutional-network-tcn"></a>
### Temporal Convolutional Network (TCN)

**Family:** Architecture › Causal convolutional sequence model  
**Maturity:** Established  
**Covers:** temporal convolutional network, TCN, causal convolution, dilated causal convolution, residual temporal convolution

**What it does:** Uses causal one-dimensional convolutions, usually with dilation and residual blocks, to model a sequence with a controlled history window and parallel computation across time.

**Improves:** Training parallelism and stable gradients compared with recurrent networks. Unlike an RNN, all positions can be computed together during training, and the receptive field grows with depth and dilation.

**Makes worse:** Streaming memory and fixed context. A TCN must keep a history buffer of inputs or activations, and its receptive field is finite unless you add depth or special memory.

**Pros:**
- Parallel training over sequence positions.
- No recurrent state path for gradients to traverse step by step.

**Cons:**
- Finite receptive field unless dilated depth grows substantially.
- Inference cost and history buffering grow with the chosen context.

**Full description:** A TCN applies causal convolutions, meaning position `t` depends only on positions at or before `t`. Dilation inserts gaps so a small kernel can cover a long history, and residual connections help train deep stacks. A typical block contains dilated causal convolution, normalization, activation, and dropout, with a `1 x 1` residual projection when channel counts differ. Because the same kernels run over all time positions, training is highly parallel. At inference, the model needs a rolling buffer of past inputs or intermediate activations, so memory grows with the receptive field. The effective history is set by kernel size, dilation pattern, and number of layers; anything beyond it is invisible. TCNs are strong baselines for audio, forecasting, and control when a fixed window is enough. Compare them with recurrent models and attention at the same latency, and test inputs that require memory just beyond the nominal receptive field.

**Use it when:** You need parallel training and local temporal patterns with a known context length.

**Avoid it when:** Dependencies exceed a practical fixed window or memory for streaming buffers is very limited.

**See also:** [WaveNet](#wavenet); [Seq2Seq](#seq2seq); [Echo State Network (ESN)](#echo-state-network-esn)

**Sources:** Bai, Kolter & Koltun, *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling* (2018); van den Oord et al., *WaveNet: A Generative Model for Raw Audio* (2016).

<a id="wavenet"></a>
### WaveNet

**Family:** Generative architecture › Causal dilated convolutional audio model  
**Maturity:** Established  
**Covers:** WaveNet, dilated causal audio generator, WaveNet-style vocoder backbone, raw-audio autoregressive CNN

**What it does:** Generates raw audio one sample at a time with a stack of dilated causal convolutions, predicting a probability distribution for the next waveform value from a long history.

**Improves:** Audio generation quality and efficient parallel training. Causal dilation gives an exponentially growing receptive field without recurrence, and gated residual blocks model fine waveform detail.

**Makes worse:** Generation speed and compute cost. Sampling is sequential at audio rate, so producing even a short clip requires thousands of forward passes, and the model cannot adapt its context beyond its receptive field.

**Pros:**
- Produces high-quality speech and audio without recurrent state.
- Trains in parallel across time steps using teacher forcing.

**Cons:**
- Autoregressive sampling is very slow for raw waveforms.
- Fixed receptive field and heavy compute limit long or real-time generation.

**Full description:** WaveNet processes an audio waveform with stacks of dilated causal convolutions. Each layer sees only current and past samples, and dilation doubles across layers, so the receptive field grows exponentially with depth. Gated activation units and residual connections help train many layers. The output layer predicts a categorical distribution over quantized amplitude values, often after μ-law companding, and generation samples one value, feeds it back, and repeats. During training, all positions can be computed in parallel because the true past audio is known. During generation, each sample depends on the previous sample, so a WaveNet decoder is inherently sequential. WaveNet showed that convolutional generative models could produce realistic speech and music. It was widely used as a neural vocoder and inspired temporal convolutional networks. Modern speech systems often use parallel vocoders, flow matching, or diffusion because autoregressive waveform sampling is slow. Use WaveNet-style blocks when you need strong local sequence modeling and fast training, but plan for slow sampling or distillation.

**Use it when:** You need a high-quality autoregressive audio model or a convolutional sequence backbone with a large receptive field.

**Avoid it when:** You need low-latency real-time synthesis at audio sample rates or very long context.

**See also:** [Temporal Convolutional Network (TCN)](#temporal-convolutional-network-tcn); [Seq2Seq](#seq2seq); [Echo State Network (ESN)](#echo-state-network-esn)

**Sources:** van den Oord et al., *WaveNet: A Generative Model for Raw Audio* (2016); van den Oord et al., *Parallel WaveNet: Fast High-Fidelity Speech Synthesis* (2018).

---

<a id="convlstm"></a>
### ConvLSTM

**Family:** Architecture › Spatiotemporal recurrent network  
**Maturity:** Specialized  
**Covers:** ConvLSTM, convolutional LSTM, spatiotemporal LSTM, convolutional recurrent cell

**What it does:** Replaces the fully connected transformations inside an LSTM with convolutions, so the gates and cell state keep a spatial layout while evolving over time.

**Improves:** Spatiotemporal prediction, because the model combines local spatial pattern extraction with recurrent memory in one cell. It preserves 2D structure that a flattened vector would lose.

**Makes worse:** Compute and memory. Convolutional gates over full feature maps are expensive, the recurrence is sequential, and the model can blur sharp spatial details over long rollouts.

**Pros:**
- Learns spatial and temporal dependencies jointly.
- Keeps a structured hidden state instead of a flat vector.

**Cons:**
- High memory and compute cost on large grids.
- Long autoregressive rollouts tend to degrade or drift.

**Full description:** In a ConvLSTM, each gate is computed with a convolution over the current input map and the previous hidden-state map instead of a dense matrix multiplication. The cell state and hidden state are tensors with height, width, and channels. This lets the cell learn local spatial transformations while still using LSTM-style gating to control what is remembered. ConvLSTMs were introduced for precipitation nowcasting, where radar maps form a spatial time series, and have been used for video prediction and other grid-based dynamics. The main advantage is inductive bias: nearby cells interact directly, and memory remains spatial. The main cost is compute and optimization difficulty as resolution and horizon grow. Autoregressive rollouts may accumulate blur and drift because each predicted frame becomes the next input. Evaluate at multiple forecast horizons, compare against strong convolutional or Transformer baselines, and consider injecting known future inputs or a probabilistic output head for uncertainty.

**Use it when:** You need short-horizon prediction on grid data such as radar, video frames, or physical fields with strong local dynamics.

**Avoid it when:** The grid is very large, the horizon is long, or spatial sharpness and calibrated uncertainty are critical.

**See also:** [Long Short-Term Memory (LSTM)](#long-short-term-memory-lstm); [Temporal Convolutional Network (TCN)](#temporal-convolutional-network-tcn); [Recurrent Neural Network (RNN)](#recurrent-neural-network-rnn)

**Sources:** Shi, Chen, Wang, Yeung, Wong & Woo, *Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting* (2015).

---

<a id="seq2seq"></a>
### Seq2Seq

**Family:** Architecture › Encoder–decoder sequence model  
**Maturity:** Established  
**Covers:** sequence-to-sequence, seq2seq, encoder–decoder RNN, neural machine translation architecture, teacher forcing

**What it does:** Encodes a source sequence into a hidden representation, then uses a decoder to generate an output sequence one token at a time conditioned on that representation and the previously generated tokens.

**Improves:** Variable-length mapping between sequences, enabling end-to-end translation, summarization, transcription, and other transduction tasks without hand-aligned rules.

**Makes worse:** Long-input retention and exposure bias. A single fixed encoder vector becomes an information bottleneck, and training with ground-truth previous tokens does not match inference with the model's own mistakes.

**Pros:**
- Flexible framework for many input–output sequence tasks.
- Decouples source encoding from target generation.

**Cons:**
- Without attention, performance drops as source sequences grow longer.
- Sequential decoding and exposure bias can cause drift and omissions.

**Full description:** A seq2seq model has an encoder RNN and a decoder RNN. The encoder reads the input sequence and produces a final state or set of states. The decoder starts from that representation and generates a target sequence, often with start and end tokens. During training, teacher forcing feeds the true previous target token so all positions can be optimized in parallel. At inference, the decoder must feed its own predictions, so errors can accumulate; this mismatch is called exposure bias. The original seq2seq models compressed the whole input into one fixed-length vector, which made long sentences hard. Attention-based seq2seq added a way for the decoder to look back at all encoder states and largely fixed that bottleneck. Modern translation and generation systems use Transformers, but the encoder–decoder pattern and teacher-forcing idea remain fundamental. Evaluate with sequence-level metrics, long-input slices, and rolling generation tests rather than only teacher-forced loss.

**Use it when:** You need a clear encoder–decoder baseline for translation, summarization, or small transduction tasks.

**Avoid it when:** Inputs are long and no attention or memory mechanism is available.

**See also:** [Attention-Based Seq2Seq](#attention-based-seq2seq); [Long Short-Term Memory (LSTM)](#long-short-term-memory-lstm); [Neural Transducer](#neural-transducer)

**Sources:** Sutskever, Vinyals & Le, *Sequence to Sequence Learning with Neural Networks* (2014); Cho et al., *Learning Phrase Representations Using RNN Encoder–Decoder for Statistical Machine Translation* (2014).

---

<a id="attention-based-seq2seq"></a>
### Attention-Based Seq2Seq

**Family:** Architecture › Attention encoder–decoder  
**Maturity:** Established  
**Covers:** attention-based seq2seq, additive attention, Bahdanau attention, Luong attention, encoder–decoder attention, soft alignment

**What it does:** Lets each decoder step score every encoder state, take a weighted sum of the most relevant states as a context vector, and use that vector to predict the next token.

**Improves:** Translation and generation over long inputs by removing the fixed-vector bottleneck and giving the decoder a direct path to relevant source positions.

**Makes worse:** Compute and memory grow with source length times target length, and attention weights do not guarantee a faithful or monotonic explanation of the model's reasoning.

**Pros:**
- Improves long-sequence accuracy and implicit word alignment.
- Plugs into an existing encoder–decoder with modest changes.

**Cons:**
- Attention scores add a quadratic source–target cost.
- Soft alignment can skip, duplicate, or misalign content, especially with noisy inputs.

**Full description:** At decoder step `i`, attention scores compare the previous decoder state with each encoder state `h_j`. Additive attention, used by Bahdanau and colleagues, computes `e_ij = v^T tanh(W_s s_{i-1} + W_h h_j)`. A softmax turns the scores into weights `alpha_ij`, and the context vector is `c_i = sum_j alpha_ij h_j`. The decoder combines `c_i` with its state to predict the next token. Luong attention computes scores with dot products or a bilinear form and often applies attention after the recurrent step. Either way, the decoder can focus on different source positions as generation proceeds. This mechanism was a major step for machine translation and inspired Transformer attention. Attention weights are useful diagnostics but should not be treated as ground-truth explanations. When evaluating, inspect alignment on long and reordered inputs, test for omissions, and account for the quadratic cost if both sequences are long.

**Use it when:** You need a recurrent encoder–decoder for medium-length sequences and want the accuracy gain of looking back at the source.

**Avoid it when:** Source and target sequences are both very long, or you need a fully parallel modern architecture.

**See also:** [Seq2Seq](#seq2seq); [Long Short-Term Memory (LSTM)](#long-short-term-memory-lstm); [Bidirectional RNN](#bidirectional-rnn)

**Sources:** Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* (2015); Luong, Pham & Manning, *Effective Approaches to Attention-Based Neural Machine Translation* (2015).

<a id="neural-transducer"></a>
### Neural Transducer

**Family:** Architecture › Streaming sequence transduction  
**Maturity:** Specialized  
**Covers:** neural transducer, RNN transducer, RNN-T, transducer loss, prediction network, joint network, streaming speech recognition

**What it does:** Combines an encoder that reads input frames, a prediction network that summarizes previous output symbols, and a joint network that scores the next symbol, including a blank symbol for staying at the same input position.

**Improves:** Streaming speech recognition and other online transduction tasks, because one model learns alignments directly from unsegmented input–output pairs and can emit symbols as input arrives.

**Makes worse:** Training and decoding complexity. The loss sums over many possible input–output alignments with a dynamic program, and inference needs beam search over a lattice, which costs memory and compute.

**Pros:**
- Handles variable input–output alignment without frame-level labels.
- Supports low-latency streaming with bounded lookahead.

**Cons:**
- Training is more complex than a simple connectionist temporal classification model.
- Blank-heavy, peaky alignments and beam search tuning affect accuracy and latency.

**Full description:** A neural transducer has three parts. The transcription network encodes acoustic frames into vectors `h_t`. The prediction network encodes previously emitted symbols into vectors `g_u`. The joint network combines `h_t` and `g_u` to produce a distribution over the next output symbol, including a special blank that means “consume more input without emitting.” Because the alignment between input frames and output symbols is unknown, training marginalizes over all valid paths with a forward–backward dynamic program called the transducer loss. This is closely related to connectionist temporal classification, which also uses a blank, but the transducer includes a prediction network and can model label context. RNN-T became widely used for on-device speech recognition because it streams naturally and avoids a separate pronunciation lexicon. The costs are real: training is heavier than simpler sequence objectives, inference uses beam search, and latency depends on lookahead. Evaluate word error rate by latency bucket and test noisy, accented, and long-form audio.

**Use it when:** You need streaming recognition with learned alignment and can afford transducer training and beam-search decoding.

**Avoid it when:** You need a simple offline transcription model or your latency budget allows a larger non-streaming system.

**See also:** [Seq2Seq](#seq2seq); [Attention-Based Seq2Seq](#attention-based-seq2seq); [Temporal Convolutional Network (TCN)](#temporal-convolutional-network-tcn)

**Sources:** Graves, *Sequence Transduction with Recurrent Neural Networks* (2012); He et al., *Streaming End-to-End Speech Recognition for Mobile Devices* (2019).
