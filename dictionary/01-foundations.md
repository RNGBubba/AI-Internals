# Foundations: Units, Activations, Normalization, and Position

This file covers the parts that almost every neural network is built from: the basic unit, how units are connected, how non-linearity and normalization stabilize learning, and how sequence models represent order and position. Each entry groups close variants under one canonical name and states the real trade-offs.

<a id="artificial-neuron"></a>
### Artificial Neuron

**Family:** Foundations › Units and connectivity  
**Maturity:** Established  
**Covers:** Artificial neuron / unit, weighted sum, bias term, activation input

**What it does:** Computes a weighted sum of its inputs, adds a bias, and passes the result through an activation function.

**Improves:** Gives a network a small learnable decision unit that can combine evidence from many inputs.

**Makes worse:** A single unit can only form a simple weighted boundary. Stacking many units makes the computation harder to interpret and increases memory and compute cost.

**Pros:**
- Simple, fast, and easy to vectorize across a batch.
- Forms the shared building block for layers, attention projections, and recurrent cells.

**Cons:**
- Weak expressive power on its own.
- Its bias and weights add parameters that must be regularized and stored.

**Full description:** An artificial neuron receives a vector `x`, multiplies it by a weight vector `w`, adds a scalar bias `b`, and applies a non-linearity `f`, giving `y = f(w·x + b)`. The weights decide which inputs matter and in which direction; the bias shifts the threshold. In modern hardware, many neurons run together as one matrix multiplication, with the activation applied afterward. The unit itself is not intelligent: useful behavior comes from depth, width, and training. Bias terms can be omitted when a following normalization layer makes them redundant, which saves parameters. For debugging, inspect activation distributions and the effect of removing a unit; do not interpret a single weight as a complete explanation of the model.

**Use it when:** You need the basic linear-plus-nonlinear building block of a neural layer.

**Avoid it when:** A simple linear model is enough, or when a task needs explicit relational structure that a standard unit does not provide.

**See also:** [Multilayer Perceptron (MLP)](#multilayer-perceptron); [Fully Connected Layer](#fully-connected-layer); Perceptron Learning Rule

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 6; LeCun, Bengio & Hinton, *Deep learning*, Nature (2015).

<a id="perceptron-family"></a>
### Perceptron Family

**Family:** Foundations › Units and connectivity  
**Maturity:** Established  
**Covers:** Perceptron, McCulloch–Pitts neuron, ADALINE, threshold logic unit, adaptive linear neuron

**What it does:** Uses a linear score and a simple output rule to classify or approximate a target, with early versions learning by adjusting weights from errors.

**Improves:** Establishes the core idea that a machine can learn weights from examples without hand-coded rules.

**Makes worse:** A single-layer perceptron cannot solve problems that are not linearly separable, such as XOR. ADALINE's linear error is easier to train but still limited to linear decisions.

**Pros:**
- Historically important and cheap to compute.
- ADALINE introduces a continuous error signal that anticipates gradient-based learning.

**Cons:**
- Too weak for complex patterns on its own.
- The hard threshold creates zero or undefined gradients.

**Full description:** The McCulloch–Pitts neuron models a binary threshold unit. The perceptron adds a learning rule: if an example is misclassified, move the weights toward the correct class. ADALINE instead compares the linear output to a target using squared error, which makes the update smoother even though the final decision is still linear. These models show why depth and suitable non-linear activations are needed. The perceptron convergence theorem guarantees a solution only when the data are linearly separable and the learning rate is suitable. Modern networks still use the same weighted-sum idea, but replace the single step with differentiable activations and stacked layers. Study these models to understand linear boundaries and early learning rules, not as a default classifier.

**Use it when:** You need a transparent linear classifier or a teaching example for learning rules.

**Avoid it when:** The classes are not linearly separable or you need probabilistic, non-linear, or structured outputs.

**See also:** [Artificial Neuron](#artificial-neuron); [Threshold and Linear Activations](#threshold-and-linear-activations); Logistic Regression

**Sources:** McCulloch & Pitts, *A Logical Calculus of the Ideas Immanent in Nervous Activity* (1943); Rosenblatt, *The Perceptron* (1958); Widrow & Hoff, *Adaptive Switching Circuits* (1960).

<a id="multilayer-perceptron"></a>
### Multilayer Perceptron (MLP)

**Family:** Foundations › Units and connectivity  
**Maturity:** Established  
**Covers:** Multilayer Perceptron, MLP, Feed-Forward Neural Network, FNN, FFN, feed-forward network

**What it does:** Stacks fully connected layers with non-linear activations so each layer builds a new representation from the previous one.

**Improves:** Provides a general-purpose function approximator that can learn non-linear patterns through depth and width.

**Makes worse:** Dense connections scale poorly with input size, and very deep plain stacks can suffer unstable gradients and overfitting without residuals, normalization, and regularization.

**Pros:**
- Flexible and well understood as a baseline.
- Easy to implement efficiently with matrix multiplication.

**Cons:**
- No built-in notion of space, order, or relationships.
- Large dense layers can dominate parameter count and memory.

**Full description:** An MLP applies a sequence of affine maps and non-linear activations: `h₁ = f(W₁x + b₁)`, `h₂ = f(W₂h₁ + b₂)`, and so on, ending in a task head. With enough width or depth, an MLP can approximate a wide class of functions, but that says nothing about whether training will find a useful solution from limited data. In Transformers, the term FFN usually refers to the position-wise two-layer MLP inside each block; in other contexts FFN means the whole network. Plain MLPs treat input dimensions independently and ignore sequence order, so they are common for tabular data, small classifiers, and as sublayers rather than for raw long sequences. Depth helps build hierarchical features, but residual connections and normalization are usually needed to train deep variants reliably.

**Use it when:** You need a strong baseline for tabular or fixed-size inputs, or a compact transformation inside a larger model.

**Avoid it when:** Inputs are large images, long sequences, or graphs with important local or relational structure.

**See also:** [Fully Connected Layer](#fully-connected-layer); [GELU](#gelu); [Residual Connection](#residual-connection); Transformer

**Sources:** Rosenblatt, *Principles of Neurodynamics* (1962); Hornik, Stinchcombe & White, *Multilayer Feedforward Networks are Universal Approximators* (1989); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="fully-connected-layer"></a>
### Fully Connected Layer

**Family:** Foundations › Units and connectivity  
**Maturity:** Established  
**Covers:** Fully Connected / Dense Layer, Linear Layer / Projection, Bias Parameter, dense layer, projection

**What it does:** Maps every input feature to every output feature with a learned weight matrix and optional additive bias.

**Improves:** Lets any input dimension influence any output dimension, which makes it a flexible projection and mixing operation.

**Makes worse:** Costs `input_size × output_size` parameters and multiplications, and has no parameter sharing, so it scales badly for large inputs.

**Pros:**
- Dense matrix multiplication is highly optimized on GPUs and TPUs.
- Serves as the standard query, key, value, and output projection in attention.

**Cons:**
- Parameter count grows quadratically with width.
- Ignores structure such as locality or permutation symmetry.

**Full description:** A fully connected layer computes `y = xW + b`, where `x` is the input row vector, `W` is a learned matrix, and `b` is a bias vector. The same weights are shared across all examples in a batch. Setting `b` to zero is common before normalization, because normalization can absorb or cancel a constant shift. In Transformers, "linear layer" often means a projection with no bias, while "dense layer" emphasizes that all inputs and outputs interact. Weight tying can share the input embedding matrix with the final output projection to save parameters. Because every input can affect every output, dense layers are powerful but data-hungry. For large images or sequences, convolution, attention, or low-rank factorization can impose useful structure and reduce cost.

**Use it when:** You need a learned linear projection, feature mixer, or classification head.

**Avoid it when:** Input dimension is very large and locality or shared weights would give a better inductive bias.

**See also:** [Multilayer Perceptron (MLP)](#multilayer-perceptron); [Logits and Task Heads](#logits-and-task-heads); Low-Rank Factorization

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 6; PyTorch documentation, *Linear* layers.

<a id="residual-connection"></a>
### Residual Connection

**Family:** Foundations › Units and connectivity  
**Maturity:** Established  
**Covers:** Residual Connection / Skip Connection, residual path, residual block

**What it does:** Adds a block's input to its output so the block learns a change to the representation instead of a full replacement.

**Improves:** Gives gradients and identity information a short path through deep networks, making very deep stacks easier to optimize.

**Makes worse:** Adds memory traffic and keeps extra activation tensors alive in training. It can also carry stale or noisy features forward and makes attribution harder.

**Pros:**
- Enables much deeper networks without proportional optimization difficulty.
- Is simple and cheap relative to most architectural changes.

**Cons:**
- Costs activation memory and some bandwidth.
- Can hide which branch caused a prediction or failure.

**Full description:** A residual block computes `y = x + F(x)`, where `x` is the input and `F` is a learned transformation. The shortcut lets identity information pass unchanged and gives the gradient a direct route backward. If the shapes differ, a projection or pooling operation is placed on the shortcut. Pre-activation residual blocks move normalization and activation before the convolution, which became common in very deep CNNs. Transformers use the same pattern around attention and feed-forward sublayers. The connection does not guarantee good representations: a model can learn to rely on the shortcut, and residual streams become sums of many contributions that are hard to separate. Still, it is a default choice for deep stacks because it improves trainability at low conceptual cost.

**Use it when:** You are stacking many layers and need stable gradient flow.

**Avoid it when:** Input and output shapes are incompatible without an expensive projection, or when the architecture needs every feature to be freshly computed.

**See also:** [Highway Network](#highway-network); [Dense Connectivity](#dense-connectivity); [Pre-Norm and Post-Norm](#pre-norm-post-norm); ResNet

**Sources:** He, Zhang, Ren & Sun, *Deep Residual Learning for Image Recognition* (2016); He et al., *Identity Mappings in Deep Residual Networks* (2016).

<a id="highway-network"></a>
### Highway Network

**Family:** Foundations › Units and connectivity  
**Maturity:** Specialized  
**Covers:** Highway Network, gated skip connection, transform gate, carry gate

**What it does:** Uses learned gates to blend a layer's transformed output with its untouched input, allowing information to pass through many layers.

**Improves:** Makes very deep networks trainable and lets each layer choose how much to change the representation.

**Makes worse:** The gates add parameters and memory, complicate interpretation, and can saturate so that some layers learn to do little.

**Pros:**
- Introduced gated shortcut paths before residual connections became standard.
- More flexible than a fixed identity shortcut.

**Cons:**
- Extra gating computation and parameters.
- Gate saturation can block learning or make behavior opaque.

**Full description:** A highway layer computes a transform output `T(x)` and a gate `C(x)` in `(0, 1)`, then returns `C(x) ⊙ T(x) + (1 - C(x)) ⊙ x`. The gate decides how much of each feature to carry unchanged. This is a direct predecessor of residual connections: if the carry gate is fixed at one and the transform is treated as a residual, the formula reduces to `x + T(x)`. Highway networks helped show that very deep feed-forward stacks could be optimized, but their learned gates are more expensive and less stable than plain identity shortcuts. They remain a useful conceptual link between gated recurrent structures and residual networks. In modern models, residual connections are the default, while gating is used inside recurrent cells and gated linear units.

**Use it when:** You need a deep network whose layers can learn per-feature skip strength, or you are studying gated connectivity.

**Avoid it when:** A plain residual connection is sufficient, or when gate saturation would make training hard to diagnose.

**See also:** [Residual Connection](#residual-connection); [Gated Unit](#gated-unit); [GLU Family](#glu-family)

**Sources:** Srivastava, Greff & Schmidhuber, *Highway Networks* (2015); Srivastava, Greff & Schmidhuber, *Training Very Deep Networks* (2015).

<a id="dense-connectivity"></a>
### Dense Connectivity

**Family:** Foundations › Units and connectivity  
**Maturity:** Specialized  
**Covers:** dense connectivity, DenseNet, dense block, feature reuse

**What it does:** Connects each layer to all later layers in a block by concatenating earlier feature maps into each new layer's input.

**Improves:** Encourages feature reuse, strengthens gradient flow, and can match the accuracy of deeper networks with fewer parameters.

**Makes worse:** Concatenation grows the number of input channels quickly, so memory and convolution cost can become high. Feature tensors from many layers must be kept alive.

**Pros:**
- Strong gradient flow and direct feature reuse.
- Parameter efficiency in convolutional vision backbones.

**Cons:**
- Activation memory grows with block depth.
- Concatenation and channel growth complicate efficient implementation.

**Full description:** In a dense block, layer `ℓ` receives the concatenation of the outputs of all earlier layers in that block, then produces its own feature map for later layers. DenseNet adds transition layers between blocks to reduce channels and resolution. Unlike a residual connection, which adds features, dense connectivity keeps every earlier feature available separately. This helps reuse low-level textures alongside high-level semantics, and it reduces the need for extremely deep chains. The cost is practical: many tensors stay in memory for backpropagation, and the channel dimension grows linearly with the number of layers. Dense blocks are less common in language Transformers but remain a clear example of how connectivity choices shape the memory-quality trade-off.

**Use it when:** You are designing a compact vision backbone and want strong feature reuse.

**Avoid it when:** Activation memory is tight or your hardware makes concatenation-heavy blocks inefficient.

**See also:** [Residual Connection](#residual-connection); [Bottleneck Block](#bottleneck-block); Convolutional Neural Network

**Sources:** Huang, Liu, van der Maaten & Weinberger, *Densely Connected Convolutional Networks* (2017); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="gated-unit"></a>
### Gated Unit

**Family:** Foundations › Units and connectivity  
**Maturity:** Established  
**Covers:** gated unit, gate, information gate, multiplicative gating

**What it does:** Uses a learned gate, usually a sigmoid or similar function, to control how much of a signal is allowed through a path.

**Improves:** Lets a network make data-dependent decisions about what to remember, ignore, or mix, which is useful for memory and selective routing.

**Makes worse:** Gates add parameters and non-linear interactions, can saturate, and make the flow of information harder to inspect.

**Pros:**
- Enables selective memory and adaptive computation.
- Reused across LSTM, GRU, GLU, and attention gates.

**Cons:**
- Saturation slows learning and can freeze a path.
- Extra projections increase compute and memory.

**Full description:** A gate computes a value between zero and one for each feature, often with a sigmoid, and multiplies another signal by that value elementwise. A value near zero blocks the signal; a value near one passes it. Gates appear in recurrent cells, where they decide what to forget and what to write, and in feed-forward blocks such as SwiGLU, where one projection controls another. Because the gate depends on the input, the network can behave differently for different examples. Training gates is harder than training a fixed path: early saturation can starve a branch of gradient, and gate patterns can be distributed across many features. Techniques such as careful initialization, normalization, and bias offsets help. The main evaluative question is whether the selectivity improves quality enough to justify the extra parameters and opacity.

**Use it when:** The model needs data-dependent selection, memory control, or conditional flow.

**Avoid it when:** A fixed linear path is adequate or when gate saturation is already causing dead branches.

**See also:** [GLU Family](#glu-family); [Hard-Swish and Hard-Sigmoid](#hard-swish-hard-sigmoid); Long Short-Term Memory (LSTM); Highway Network

**Sources:** Hochreiter & Schmidhuber, *Long Short-Term Memory* (1997); Dauphin, Fan, Auli & Grangier, *Language Modeling with Gated Convolutional Networks* (2016).

<a id="bottleneck-block"></a>
### Bottleneck Block

**Family:** Foundations › Units and connectivity  
**Maturity:** Established  
**Covers:** bottleneck block, bottleneck layer, inverted bottleneck, expansion projection, reduction projection

**What it does:** Reduces feature width before an expensive operation and expands it afterward, or expands width before a cheap depthwise operation and projects back down.

**Improves:** Lowers computation and parameter count for a target receptive field or channel capacity.

**Makes worse:** Compression can discard information, and very narrow bottlenecks reduce representational capacity. The extra projections add depth and shape constraints.

**Pros:**
- Cuts cost in deep residual CNNs and mobile vision models.
- Makes wider internal expansions affordable in efficient blocks.

**Cons:**
- Too much compression hurts accuracy.
- Adds layers that must be tuned and fused for speed.

**Full description:** A classic bottleneck uses a 1×1 projection to reduce channels, a 3×3 convolution at the reduced width, and a 1×1 projection to restore channels. ResNet uses this pattern to make deeper blocks affordable. An inverted bottleneck does the opposite: it expands channels with a 1×1 projection, applies a cheap depthwise convolution, then projects back down; MobileNetV2 popularized this design, often with a linear output to avoid destroying information with a non-linearity. The right direction depends on which operation is expensive. Bottlenecks force a trade-off between capacity and compute, and they can make optimization harder if the narrow layer is too tight. Measure accuracy at the actual deployment shape, because theoretical savings may not translate into latency gains without fused kernels.

**Use it when:** You need to cut parameters or FLOPs in a residual or mobile vision block.

**Avoid it when:** The task needs high per-layer capacity or the hardware cannot exploit the narrower shapes efficiently.

**See also:** [Dense Connectivity](#dense-connectivity); [Fully Connected Layer](#fully-connected-layer); Depthwise Separable Convolution

**Sources:** Szegedy et al., *Going Deeper with Convolutions* (2015); He et al., *Deep Residual Learning for Image Recognition* (2016); Sandler et al., *MobileNetV2* (2018).

<a id="siamese-and-multi-branch-networks"></a>
### Siamese and Multi-Branch Networks

**Family:** Foundations › Units and connectivity  
**Maturity:** Established  
**Covers:** Siamese Network, Twin / Multi-Branch Network, shared-weight encoder, twin network

**What it does:** Runs two or more inputs through separate branches, either with shared weights in a Siamese design or with independent branches in a multi-branch design, then compares or combines the outputs.

**Improves:** Learns similarity, matching, or complementary feature views without duplicating all parameters when branches share weights.

**Makes worse:** Shared weights force both inputs into one representation, which can blur differences; independent branches multiply parameters. Pair-based training also makes batch construction and negative sampling important.

**Pros:**
- Natural fit for retrieval, verification, and one-shot similarity.
- Weight sharing reduces parameters and gives consistent embeddings.

**Cons:**
- Needs careful positive and negative pairs.
- Can collapse to a trivial representation if the objective is poorly balanced.

**Full description:** A Siamese network applies the same encoder to two inputs and compares the resulting vectors with a distance or similarity score. This is the basis of many embedding models for faces, signatures, and text retrieval. Multi-branch networks use separate pathways to process different views or modalities, then merge representations by concatenation, addition, or attention. Shared weights give a symmetric comparison and save parameters; independent branches can specialize but double the cost. Training depends heavily on how pairs are chosen: easy negatives teach little, while false negatives can punish correct matches. Siamese models are efficient at inference because one encoder can be precomputed for a large candidate set, unlike a cross-encoder that must process each pair jointly.

**Use it when:** You need to compare or retrieve items in a shared embedding space.

**Avoid it when:** Pair construction is unreliable, or the task needs fine-grained interaction between two inputs better handled by joint attention.

**See also:** [Encoder–Decoder Architecture](#encoder-decoder-architecture); [Bottleneck Representation](#bottleneck-representation); Contrastive Learning

**Sources:** Bromley et al., *Signature Verification Using a Siamese Time Delay Neural Network* (1993); Koch, Zemel & Salakhutdinov, *Siamese Neural Networks for One-shot Image Recognition* (2015).

<a id="encoder-decoder-architecture"></a>
### Encoder–Decoder Architecture

**Family:** Foundations › Units and connectivity  
**Maturity:** Established  
**Covers:** Encoder, Decoder, Encoder–Decoder, encoder-decoder network, representation encoder, output decoder

**What it does:** Uses an encoder to map an input into a hidden representation and a decoder to turn that representation into an output, reconstruction, or generated sequence.

**Improves:** Separates understanding the input from producing the output, which helps when the two have different structures, such as a sentence and a translation.

**Makes worse:** The whole input must pass through a bottleneck, which can lose detail. Encoder and decoder training also couples two networks that may need different capacity.

**Pros:**
- Flexible for translation, summarization, segmentation, and autoencoding.
- Supports pretraining an encoder once and using it for multiple decoders or tasks.

**Cons:**
- A fixed-size encoding can lose long or fine-grained information.
- Decoding can be slower than encoding, especially for long outputs.

**Full description:** The encoder reads the input and produces hidden states or a compressed representation; the decoder conditions on that representation to produce outputs. In an RNN sequence-to-sequence model, the encoder's final state seeds the decoder, and attention lets the decoder look back at all encoder states. In a Transformer encoder–decoder, the decoder uses cross-attention to query encoder outputs. Autoencoders use the same structure for reconstruction, while U-Net-style networks use skip connections to pass fine detail around the bottleneck. The architecture is a good fit when input and output are different objects or lengths. It is less natural when both are the same stream, where a decoder-only model with causal attention is simpler. When training, decide whether the encoder is frozen, jointly trained, or pretrained separately.

**Use it when:** Input and output have different structures or you need an explicit latent summary.

**Avoid it when:** A single causal stream or a simple classifier head is enough.

**See also:** [Bottleneck Representation](#bottleneck-representation); [Siamese and Multi-Branch Networks](#siamese-and-multi-branch-networks); Transformer; Seq2Seq

**Sources:** Sutskever, Vinyals & Le, *Sequence to Sequence Learning with Neural Networks* (2014); Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* (2015); Vaswani et al., *Attention Is All You Need* (2017).

<a id="bottleneck-representation"></a>
### Bottleneck Representation

**Family:** Foundations › Units and connectivity  
**Maturity:** Established  
**Covers:** bottleneck representation, latent bottleneck, compressed representation, information bottleneck

**What it does:** Forces information through a narrower or noisier intermediate representation so the model keeps the features that matter for the task.

**Improves:** Reduces overfitting, lowers compute for downstream layers, and can encourage abstraction or useful compression.

**Makes worse:** Too much compression drops information the task needs, creating a quality ceiling. The bottleneck also concentrates errors, so a bad summary harms every downstream step.

**Pros:**
- Acts as a structural regularizer.
- Makes latent representations smaller and cheaper to store or pass.

**Cons:**
- Requires tuning the width or noise level.
- Can hurt tasks that need fine-grained details.

**Full description:** A bottleneck is any narrow stage through which information must pass, such as an autoencoder's latent vector, the low-rank middle of a residual block, or the fixed vector between an encoder and decoder. The information bottleneck perspective frames good representations as a trade-off: compress away nuisance detail while retaining information about the target. In practice, width, noise, and regularization control that trade-off. Bottlenecks are not automatically useful; if the downstream task needs exact locations or rare tokens, a tight bottleneck can erase them. Some architectures use multiple bottlenecks or skip connections to keep fine detail available. Evaluate a bottleneck by measuring what is lost on the hardest examples, not only by parameter savings.

**Use it when:** You want compression, regularization, or a compact summary between two stages.

**Avoid it when:** The task requires high-fidelity detail or the bottleneck would sit on a latency-critical path.

**See also:** [Encoder–Decoder Architecture](#encoder-decoder-architecture); [Latent Space](#latent-space); [Bottleneck Block](#bottleneck-block)

**Sources:** Tishby, Pereira & Bialek, *The Information Bottleneck Method* (1999); Hinton & Salakhutdinov, *Reducing the Dimensionality of Data with Neural Networks* (2006).

<a id="latent-space"></a>
### Latent Space

**Family:** Foundations › Representations  
**Maturity:** Established  
**Covers:** latent space, feature space, embedding space, hidden representation, latent vector

**What it does:** Represents inputs as points or vectors in a learned feature space where distance and direction encode useful structure.

**Improves:** Makes similarity search, clustering, interpolation, and transfer learning possible without hand-designed features.

**Makes worse:** The space is shaped by training data and objectives, so it can encode spurious correlations, biases, or gaps that are invisible until deployment. Axes are usually not interpretable.

**Pros:**
- Compact and reusable across many downstream tasks.
- Supports vector search and generative modeling.

**Cons:**
- Hard to audit and explain.
- Distance metrics may not match human notions of similarity.

**Full description:** A latent space is the internal coordinate system a model learns for data. An image encoder might map a picture to a 768-dimensional vector; a language model maps a token and its context to a hidden state. Training pushes examples with similar targets or semantics closer in a way the objective rewards. That space is not a neutral map: it reflects the data, the loss, and the augmentations used. In generative models, decoders sample from a latent distribution to create new outputs. In retrieval, approximate nearest-neighbor search finds vectors close to a query. Practitioners should test whether distances are meaningful for the target task and should not assume that one latent space transfers to all uses.

**Use it when:** You need compact representations for similarity, retrieval, clustering, or generation.

**Avoid it when:** You need explicit symbols or direct human-readable reasoning over the features.

**See also:** [Bottleneck Representation](#bottleneck-representation); Embedding Layer; Variational Autoencoder (VAE)

**Sources:** Bengio, Courville & Vincent, *Representation Learning: A Review and New Perspectives* (2013); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 5.

<a id="logits-and-task-heads"></a>
### Logits and Task Heads

**Family:** Foundations › Outputs  
**Maturity:** Established  
**Covers:** Logits Head, Task Head, Multi-Task Head, classification head, output projection

**What it does:** Maps a model's hidden representation to unnormalized scores or task-specific outputs, such as class logits, token logits, boxes, or action values.

**Improves:** Connects a general backbone to a concrete prediction format and allows one shared representation to serve several tasks.

**Makes worse:** A single head can dominate training or overfit a small labeled dataset. Multi-task heads can conflict when tasks need different features or loss scales.

**Pros:**
- Clean separation between representation learning and output format.
- Multi-task heads share expensive backbone computation.

**Cons:**
- Output layers can add many parameters for large vocabularies.
- Task weighting is sensitive and needs tuning.

**Full description:** A head is the final module that turns a hidden state into a prediction. For language models, the logits head projects the final hidden vector to vocabulary size; for classifiers, it maps a pooled vector to class scores. Softmax or sigmoid then turns logits into probabilities, depending on whether classes are exclusive. Multi-task heads can be separate branches over a shared trunk, or a shared projection followed by task-specific layers. Loss weighting matters: a large cross-entropy loss can overwhelm a small regression loss unless they are scaled. Tied embeddings reuse the input token matrix for the output head, saving parameters. When adapting a backbone, replace or regularize the head carefully and check that its output calibration matches the task.

**Use it when:** You are attaching a backbone to a task or serving several outputs from one representation.

**Avoid it when:** The task is better expressed by a structured decoder, a retrieval index, or an explicit planner.

**See also:** [Fully Connected Layer](#fully-connected-layer); [Softmax and LogSoftmax](#softmax-and-logsoftmax); [Multilayer Perceptron (MLP)](#multilayer-perceptron)

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 6; Ruder, *An Overview of Multi-Task Learning in Deep Neural Networks* (2017).

<a id="threshold-and-linear-activations"></a>
### Threshold and Linear Activations

**Family:** Foundations › Activations  
**Maturity:** Established  
**Covers:** Step / Threshold, Linear Activation, identity activation, hard threshold

**What it does:** A threshold activation outputs a discrete decision based on whether its input crosses a cutoff; a linear activation passes its input through unchanged.

**Improves:** The threshold gives a hard yes/no decision, while a linear activation preserves magnitude and avoids saturation.

**Makes worse:** The hard step has no useful gradient, so it blocks standard backpropagation. A purely linear activation adds no non-linearity, so stacking linear layers collapses into one linear map.

**Pros:**
- Threshold units are cheap and easy to interpret.
- Linear activations are the right choice for regression outputs and scaling paths.

**Cons:**
- The step function is not differentiable at the threshold.
- A linear-only network cannot learn non-linear boundaries.

**Full description:** A threshold unit fires above a cutoff and stays silent below it. It was central to early neuron models but is rarely trained directly with gradients; variants such as the straight-through estimator or spiking dynamics are used when a hard decision is needed. A linear activation is simply `f(x) = x`. It is useful at the output of a regression head, inside residual scaling, or in gates where a bounded range is not wanted. If every layer in a deep network uses only linear activations, the composition is still a linear function, so depth adds no expressive power. Non-linear activations are what let layers build curved decision boundaries and hierarchical features. Use hard thresholds only when a discrete output is truly required.

**Use it when:** You need a final regression value, an unscaled gate, or a hard decision with a separate gradient strategy.

**Avoid it when:** You expect a stack of layers to learn non-linear patterns; insert a differentiable non-linearity instead.

**See also:** [Sigmoid](#sigmoid); [ReLU Family](#relu-family); [Perceptron Family](#perceptron-family)

**Sources:** McCulloch & Pitts, *A Logical Calculus of the Ideas Immanent in Nervous Activity* (1943); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 6.

<a id="sigmoid"></a>
### Sigmoid

**Family:** Foundations › Activations  
**Maturity:** Established  
**Covers:** sigmoid, logistic sigmoid, logistic function

**What it does:** Maps any real input to a value between zero and one using `1 / (1 + exp(-x))`.

**Improves:** Produces a smooth, bounded gate or probability and has a well-defined gradient everywhere.

**Makes worse:** Large positive or negative inputs saturate the curve, making gradients near zero. Its outputs are not zero-centered, which can slow optimization in deep stacks.

**Pros:**
- Natural for binary probabilities and gates.
- Smooth and differentiable with a simple derivative.

**Cons:**
- Vanishing gradients when saturated.
- Not zero-centered, unlike tanh.

**Full description:** The sigmoid turns a real score into `(0, 1)`, where values near zero and one represent strong negative and positive evidence. Its derivative is `σ(x)(1 - σ(x))`, which peaks at 0.25 and becomes tiny when `|x|` is large. This makes sigmoid useful for bounded gates and binary output heads, but risky as the main activation in deep networks trained without normalization. In modern language models, sigmoid often appears inside gates, such as SwiGLU and GRU, rather than as the activation of every hidden unit. For multi-class outputs, softmax is preferred because it produces a normalized distribution over mutually exclusive classes. When using sigmoid for probabilities, check calibration separately, because the raw output is not guaranteed to match observed frequencies.

**Use it when:** You need a binary probability or a smooth gate in a bounded range.

**Avoid it when:** You are building a deep unnormalized stack where saturation would block learning.

**See also:** [Tanh](#tanh); [Softmax and LogSoftmax](#softmax-and-logsoftmax); [Gating Function](#gating-function)

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 6; LeCun, Bottou, Orr & Müller, *Efficient BackProp* (1998).

<a id="tanh"></a>
### Tanh

**Family:** Foundations › Activations  
**Maturity:** Established  
**Covers:** tanh, hyperbolic tangent, zero-centered sigmoid

**What it does:** Maps any real input to a value between minus one and one, centered at zero.

**Improves:** Gives a zero-centered bounded non-linearity, which often optimizes better than sigmoid in hidden layers and recurrent states.

**Makes worse:** Like sigmoid, it saturates at large magnitudes, so gradients can vanish. It also cannot represent unbounded positive values.

**Pros:**
- Zero-centered outputs help gradient flow.
- Strong fit for bounded recurrent states and gates.

**Cons:**
- Saturation causes vanishing gradients.
- Usually weaker than ReLU-style activations in very deep feed-forward stacks.

**Full description:** Tanh is a rescaled sigmoid, `tanh(x) = 2σ(2x) - 1`, with outputs in `(-1, 1)`. Because its average output is closer to zero, it reduces the zig-zagging that can occur when all activations are positive. Its derivative is `1 - tanh²(x)`, which becomes small when the input is far from zero. Tanh remains common in recurrent cells, where a bounded state is useful, and in generative models that parameterize values between minus one and one. In deep convolutional or Transformer stacks, ReLU, GELU, or SwiGLU are usually better defaults. If you use tanh in a deep network, pair it with normalization and suitable initialization, and inspect whether activations are spending most of their time saturated.

**Use it when:** You need a bounded, zero-centered hidden state or output.

**Avoid it when:** You need unbounded features or very deep plain stacks without careful normalization.

**See also:** [Sigmoid](#sigmoid); [ReLU Family](#relu-family); Long Short-Term Memory (LSTM)

**Sources:** LeCun, Bottou, Orr & Müller, *Efficient BackProp* (1998); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="relu-family"></a>
### ReLU Family

**Family:** Foundations › Activations  
**Maturity:** Established  
**Covers:** ReLU, Leaky ReLU, PReLU, ELU, SELU, Squared ReLU, rectified linear unit

**What it does:** Uses a simple non-linearity that keeps positive inputs and suppresses or rescales negative ones, with variants that change the negative slope or the positive shape.

**Improves:** Speeds up training, avoids saturation for positive inputs, and produces sparse activations compared with sigmoid or tanh.

**Makes worse:** Standard ReLU can create dead units that never activate again. ELU and SELU cost more to compute, and Squared ReLU can amplify large activations and needs normalization.

**Pros:**
- Cheap and effective for deep networks.
- Variants address dead units, mean shift, or high-frequency features.

**Cons:**
- Some variants add exp or extra multiplication cost.
- Dead or exploding activations still need monitoring.

**Full description:** ReLU returns `max(0, x)`. It is cheap, sparse, and lets gradients pass unchanged for active units. Its weakness is that a unit with a negative bias can stay off for every example and receive no gradient. Leaky ReLU uses a small negative slope, and PReLU learns that slope. ELU curves the negative side smoothly toward a negative saturation value, while SELU scales the function so activations tend toward a stable mean and variance under specific conditions. Squared ReLU uses `max(0, x)²`, which amplifies large positive values and has been used in some efficient language-model primitives. None of these is universally best: test on your architecture and check dead-unit rates, activation magnitudes, and downstream quality.

**Use it when:** You need a fast, strong default activation for deep networks.

**Avoid it when:** Dead units, exploding activations, or hardware support make another variant safer for the target model.

**See also:** [GELU](#gelu); [SiLU / Swish](#silu-swish); [Gradient Clipping](#gradient-clipping)

**Sources:** Nair & Hinton, *Rectified Linear Units Improve Restricted Boltzmann Machines* (2010); Maas, Hannun & Ng, *Rectifier Nonlinearities Improve Neural Network Acoustic Models* (2013); Clevert, Unterthiner & Hochreiter, *Fast and Accurate Deep Network Learning by Exponential Linear Units* (2015); Klambauer et al., *Self-Normalizing Neural Networks* (2017).

<a id="gelu"></a>
### GELU

**Family:** Foundations › Activations  
**Maturity:** Established  
**Covers:** GELU, Gaussian Error Linear Unit, Gaussian error linear unit

**What it does:** Weights each input by the probability that a standard Gaussian random variable is below it, giving a smooth non-monotonic curve.

**Improves:** Provides a smooth activation that often improves optimization and final quality in Transformers compared with ReLU.

**Makes worse:** More expensive than ReLU because of the error-function or tanh approximation, and its smooth tail can leave small negative values active.

**Pros:**
- Strong empirical result in BERT and GPT-style models.
- Smooth gradients and no hard zero cut-off.

**Cons:**
- Higher compute cost than ReLU.
- Still needs normalization and careful initialization in deep stacks.

**Full description:** GELU is defined as `x · Φ(x)`, where `Φ` is the standard normal cumulative distribution function. It behaves like an identity for large positive inputs, like zero for large negative inputs, and curves smoothly near the origin. A common efficient approximation uses `tanh`. The function was introduced as a stochastic regularizer interpretation and became a default in many language and vision Transformers. Because it is not simply `max(0, x)`, it preserves a little negative information and has smoother behavior around zero. That can help optimization, but it also costs more operations and may require fused kernels to avoid extra memory traffic. When comparing GELU with SwiGLU or ReLU, use the same training budget and check throughput, not only loss.

**Use it when:** You are training a Transformer or another deep network where a smooth strong default is needed.

**Avoid it when:** Inference cost is tight and a faster activation gives equivalent quality on your task.

**See also:** [SiLU / Swish](#silu-swish); [GLU Family](#glu-family); [ReLU Family](#relu-family)

**Sources:** Hendrycks & Gimpel, *Gaussian Error Linear Units (GELUs)* (2016); Devlin et al., *BERT* (2019).

<a id="silu-swish"></a>
### SiLU / Swish

**Family:** Foundations › Activations  
**Maturity:** Established  
**Covers:** SiLU, Swish, Sigmoid Linear Unit, sigmoid-weighted linear unit

**What it does:** Multiplies an input by its own sigmoid, `x · σ(x)`, producing a smooth curve that dips slightly below zero for small negative values.

**Improves:** Gives smooth gradients and often better accuracy than ReLU in deep models, especially in gated feed-forward blocks.

**Makes worse:** Costs a sigmoid evaluation and multiplication per element. Its non-monotonic dip and unbounded positive side can complicate low-precision quantization.

**Pros:**
- Smooth, strong empirical performance.
- Forms the gate in SwiGLU blocks.

**Cons:**
- More expensive than ReLU or Leaky ReLU.
- Slight negative dip can interact badly with clipping or quantization.

**Full description:** SiLU, also called Swish, computes `xσ(x)` elementwise. For large positive inputs it is nearly linear; for large negative inputs it approaches zero; near zero it has a small negative minimum. Swish was found through activation search, and SiLU is the same function used as the gating component in SwiGLU. The smooth multiplication gives gradients that pass through both the identity and sigmoid paths, which often improves deep Transformer training. The cost is one sigmoid plus one multiply, so fused implementations matter at scale. If you quantize a model, check the negative dip and outlier behavior, because approximation error near zero can differ from ReLU. In most modern architectures, SiLU appears inside a gated block rather than as the sole activation of a plain MLP.

**Use it when:** You want a smooth activation or the gate for a SwiGLU feed-forward block.

**Avoid it when:** You need the cheapest possible activation or a hardware path that favors ReLU.

**See also:** [GLU Family](#glu-family); [GELU](#gelu); [ReLU Family](#relu-family)

**Sources:** Ramachandran, Zoph & Le, *Searching for Activation Functions* (2017); Elfwing, Uchibe & Doya, *Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning* (2018).

<a id="softplus-softsign-mish"></a>
### Softplus, Softsign, and Mish

**Family:** Foundations › Activations  
**Maturity:** Specialized  
**Covers:** Softplus, Softsign, Mish, smooth ReLU approximation, smooth bounded activation

**What it does:** Provides smooth alternatives to ReLU or tanh: softplus is a smooth positive curve, softsign is a bounded S-shaped curve, and Mish multiplies an input by a softplus-based gate.

**Improves:** Gives smoother gradients than ReLU or hard thresholds in settings that benefit from continuous curvature.

**Makes worse:** All three cost more than ReLU. Softplus never reaches zero, softsign saturates slowly, and Mish adds another non-linear operation that can increase memory traffic.

**Pros:**
- Smooth gradients can help optimization in small or noisy networks.
- Softsign is a bounded, zero-centered alternative to tanh.

**Cons:**
- Higher compute cost than ReLU-family activations.
- Mish and softplus are less common in standard Transformer blocks.

**Full description:** Softplus is `log(1 + exp(x))`, a smooth version of ReLU that is strictly positive and approaches zero as `x` becomes negative. Softsign is `x / (1 + |x|)`, a rational curve bounded between minus one and one that saturates more slowly than tanh. Mish is `x · tanh(softplus(x))`, a smooth non-monotonic function that often performs well in computer vision and some sequence models. Each was proposed as an alternative to a sharper or saturating baseline. None is a universal upgrade: softplus has a costly exponential, softsign's slow saturation changes optimization, and Mish needs fused kernels to be efficient. Use them when a specific task benefits from the curve, and compare against GELU or SiLU under the same training budget.

**Use it when:** You need a smooth positive or bounded activation and can pay the extra compute.

**Avoid it when:** Throughput is critical or your hardware is optimized for ReLU or GELU.

**See also:** [ReLU Family](#relu-family); [SiLU / Swish](#silu-swish); [GELU](#gelu)

**Sources:** Dugas et al., *Incorporating Second-Order Functional Knowledge for Better Option Pricing* (2000); Glorot & Bengio, *Understanding the Difficulty of Training Deep Feedforward Neural Networks* (2010); Misra, *Mish: A Self Regularized Non-Monotonic Activation Function* (2019).

<a id="softmax-and-logsoftmax"></a>
### Softmax and LogSoftmax

**Family:** Foundations › Activations  
**Maturity:** Established  
**Covers:** Softmax, LogSoftmax, normalized exponential, log-probabilities

**What it does:** Softmax turns a vector of scores into a probability distribution; log-softmax returns the logarithms of those probabilities in a numerically stable form.

**Improves:** Gives a normalized distribution for multi-class classification, attention weights, and next-token probabilities.

**Makes worse:** Softmax is sensitive to large logit differences and can saturate toward one-hot outputs, weakening gradients. Computing it on very large vocabularies costs time and memory.

**Pros:**
- Outputs sum to one and are easy to interpret as probabilities.
- Log-softmax pairs naturally with negative log-likelihood loss.

**Cons:**
- Expensive for very large vocabularies unless approximated or chunked.
- Probabilities can be overconfident and need calibration.

**Full description:** Softmax computes `exp(zᵢ) / Σⱼ exp(zⱼ)`. Subtracting the maximum logit before exponentiating avoids overflow without changing the result. In attention, softmax normalizes compatibility scores across keys; at an output head, it normalizes token or class scores. Log-softmax applies the log after the same stabilization and is preferred when training with negative log-likelihood because it avoids taking the log of a very small probability. Softmax is not a calibration guarantee: a model can output 0.99 for an answer that is correct only 70 percent of the time. It also hides competition between classes, since raising one score lowers all others. For very large label sets, hierarchical or sampled approximations can reduce cost.

**Use it when:** You need normalized probabilities over mutually exclusive choices.

**Avoid it when:** Classes are independent binary labels, where per-label sigmoid is usually right.

**See also:** [Sigmoid](#sigmoid); [Logits and Task Heads](#logits-and-task-heads); Attention Mechanism

**Sources:** Bridle, *Probabilistic Interpretation of Feedforward Classification Network Outputs* (1990); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 6.

<a id="glu-family"></a>
### GLU Family

**Family:** Foundations › Activations  
**Maturity:** Established  
**Covers:** GLU, Gated Linear Unit, SwiGLU, GeGLU, ReGLU, gated feed-forward activation

**What it does:** Splits a projection into a value path and a gate path, then multiplies the value by the activated gate elementwise.

**Improves:** Adds input-dependent multiplicative interaction inside a feed-forward block and often improves language-model quality at a given parameter budget.

**Makes worse:** Needs an extra projection compared with a plain MLP, so it costs more parameters and matrix work. The hidden width is often reduced to keep the total budget similar, which changes tuning.

**Pros:**
- Strong empirical results in modern LLM feed-forward blocks.
- The gate gives each feature a data-dependent multiplier.

**Cons:**
- Extra projection raises compute and memory.
- Faster gating can complicate low-precision kernels and fusion.

**Full description:** A gated linear unit projects an input `x` to two vectors, `a` and `b`, and returns `a ⊙ f(b)`, where `f` is an activation. The original GLU uses a sigmoid gate. SwiGLU uses SiLU, GeGLU uses GELU, and ReGLU uses ReLU. These variants are common in Transformer feed-forward networks: Shazeer's experiments found gated variants improved quality over a standard ReLU or GELU MLP under comparable compute. The trade-off is that the block has three weight matrices instead of two, so implementations usually choose a smaller intermediate width. Gated blocks also have more activation memory and need careful fusion to avoid extra memory round trips. When comparing with a plain MLP, match active parameter count and training tokens, not just nominal hidden size.

**Use it when:** You are designing a Transformer feed-forward block and want strong quality per token.

**Avoid it when:** Memory or kernel simplicity matters more, or your baseline width is already fixed for legacy reasons.

**See also:** [SiLU / Swish](#silu-swish); [GELU](#gelu); [Gating Function](#gating-function); Feed-Forward Network (FFN)

**Sources:** Dauphin, Fan, Auli & Grangier, *Language Modeling with Gated Convolutional Networks* (2016); Shazeer, *GLU Variants Improve Transformer* (2020).

<a id="maxout"></a>
### Maxout

**Family:** Foundations › Activations  
**Maturity:** Specialized  
**Covers:** Maxout, maxout network, maxout unit

**What it does:** Computes several affine transformations of the input and outputs their elementwise maximum.

**Improves:** Learns a piecewise-linear convex activation and can approximate ReLU or Leaky ReLU as special cases.

**Makes worse:** Doubles or multiplies the number of parameters in the layer, because each maxout unit needs multiple affine pieces. It also offers no sparsity guarantee and is less common in modern stacks.

**Pros:**
- Can learn the shape of the activation from data.
- Has no fixed saturation on the positive side.

**Cons:**
- Parameter count grows with the number of pieces.
- Expensive and rarely used in large Transformers.

**Full description:** A maxout unit with `k` pieces computes `maxⱼ (Wⱼx + bⱼ)`. The result is a continuous piecewise-linear function. With `k = 2`, it can represent ReLU and Leaky ReLU under suitable weights, but it can also learn other convex shapes. Maxout was introduced as a way to learn activations jointly with the network, and it pairs naturally with dropout. Its main cost is parameter growth: each unit carries `k` weight vectors instead of one, which multiplies layer size and compute. For that reason it is rarely a default in modern language or vision models, where fixed activations and gated blocks dominate. It remains useful conceptually for understanding how piecewise-linear networks gain expressivity and where convexity comes from.

**Use it when:** You are studying learned activation shapes or need a small piecewise-linear module.

**Avoid it when:** Parameter efficiency and standard accelerator support are priorities.

**See also:** [ReLU Family](#relu-family); [GLU Family](#glu-family); [Multilayer Perceptron (MLP)](#multilayer-perceptron)

**Sources:** Goodfellow, Warde-Farley, Mirza, Courville & Bengio, *Maxout Networks* (2013); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="gaussian-rbf-activation"></a>
### Gaussian / RBF Activation

**Family:** Foundations › Activations  
**Maturity:** Specialized  
**Covers:** Gaussian / RBF Activation, radial basis function, radial basis function network, RBFN

**What it does:** Responds most strongly when an input is near a learned center and decays as distance from that center increases.

**Improves:** Creates localized, distance-based features that are useful for function approximation, control, and low-dimensional interpolation.

**Makes worse:** Locality makes high-dimensional coverage expensive: many centers may be needed, and distant inputs can receive near-zero response and gradient. Choosing centers and widths is sensitive.

**Pros:**
- Interpretable notion of similarity to a prototype.
- Strong fit for small, smooth function-approximation problems.

**Cons:**
- Scales poorly with input dimension.
- Sensitive to center and width selection.

**Full description:** A radial basis function activation is usually `φ(x) = exp(-||x - c||² / (2σ²))`, where `c` is a center and `σ` controls width. Each hidden unit fires in a local neighborhood. A radial basis function network combines these responses in an output layer; with fixed centers it can be trained as a linear readout, and with learned centers it resembles a small neural network. RBF units are related to kernel methods and Gaussian processes, which share the idea of similarity in a feature space. They are most effective in low dimensions or when data lie near a smaller manifold. In high dimensions, distances concentrate and local bumps become hard to place efficiently, so ReLU/GELU MLPs or attention are usually better for large-scale representation learning.

**Use it when:** You need a localized similarity feature or a small smooth function approximator.

**Avoid it when:** Input dimension is high or data are sparse across a large space.

**See also:** [Multilayer Perceptron (MLP)](#multilayer-perceptron); [Softmax and LogSoftmax](#softmax-and-logsoftmax); Gaussian Process

**Sources:** Broomhead & Lowe, *Multivariable Functional Interpolation and Adaptive Networks* (1988); Park & Sandberg, *Universal Approximation Using Radial-Basis-Function Networks* (1991).

<a id="gating-function"></a>
### Gating Function

**Family:** Foundations › Activations  
**Maturity:** Established  
**Covers:** gating function, information gate, gate function, multiplicative gate

**What it does:** Computes a data-dependent weight, usually between zero and one, that controls how much of another signal flows through a path.

**Improves:** Enables selective memory, conditional computation, and multiplicative interactions that fixed activations cannot express.

**Makes worse:** Adds parameters and can saturate, freezing a path or making the model's decisions harder to explain. Gate behavior may also drift under distribution shift.

**Pros:**
- Lets the network choose what to keep, forget, or route per example.
- Central to LSTM, GRU, GLU, and attention gates.

**Cons:**
- Saturation can stop learning in a branch.
- Adds compute and makes internal routing less transparent.

**Full description:** A gate computes something like `g = σ(Wx + b)` and multiplies a candidate signal by `g`. In an LSTM, gates decide what enters, leaves, and persists in the cell state. In a GLU, one projection gates another. In attention, the softmax weights normalize a similar selection over positions. Gates are powerful because they make computation depend on the input rather than on a fixed architecture. The risk is non-identifiability: many gate patterns can produce the same output, and saturation can leave a branch with almost no gradient. Useful diagnostics include gate means, variance, and fraction of near-saturated values. Initialization and bias tuning matter, especially in deep or recurrent models. Ask whether better selectivity on the task justifies the added opacity and cost.

**Use it when:** You need input-dependent control of memory, features, or information flow.

**Avoid it when:** The task is simple enough for fixed weighting and you need transparent behavior.

**See also:** [Gated Unit](#gated-unit); [GLU Family](#glu-family); [Hard-Swish and Hard-Sigmoid](#hard-swish-hard-sigmoid)

**Sources:** Hochreiter & Schmidhuber, *Long Short-Term Memory* (1997); Dauphin et al., *Language Modeling with Gated Convolutional Networks* (2016).

<a id="hard-swish-hard-sigmoid"></a>
### Hard-Swish and Hard-Sigmoid

**Family:** Foundations › Activations  
**Maturity:** Specialized  
**Covers:** Hard-Swish / Hard-Sigmoid, h-swish, h-sigmoid, piecewise-linear activation

**What it does:** Replaces smooth sigmoid or swish curves with cheap piecewise-linear approximations that have flat tails and a few linear segments.

**Improves:** Reduces expensive non-linear operations on mobile or edge hardware while keeping much of the accuracy of the smooth versions.

**Makes worse:** The flat segments can saturate and lose gradient more abruptly. The approximations can shift calibration or accuracy, especially in models not designed for them.

**Pros:**
- Cheaper than exact sigmoid or swish on many devices.
- Works well in mobile vision networks.

**Cons:**
- Less smooth, with hard transitions.
- Quality depends on training with the approximation in mind.

**Full description:** Hard-sigmoid replaces the smooth curve with a clipped linear ramp, typically `clip((x + 3) / 6, 0, 1)`. Hard-swish multiplies `x` by hard-sigmoid, giving a cheap shape close to Swish. MobileNetV3 popularized these functions to reduce latency on mobile accelerators while preserving accuracy. They are not just free speedups: the sharp corners change gradients, and the clipped tails saturate for large magnitudes. Quantized or low-precision networks may benefit more because piecewise-linear operations avoid expensive transcendental functions. If you adopt them, train or fine-tune with the chosen approximation and compare against exact Swish on your target device, not just on FLOP counts.

**Use it when:** You are optimizing for edge or mobile inference and want cheap non-linearities.

**Avoid it when:** The task needs smooth gradients or your model was trained with exact SiLU and cannot tolerate approximation drift.

**See also:** [SiLU / Swish](#silu-swish); [Sigmoid](#sigmoid); [Gating Function](#gating-function)

**Sources:** Howard et al., *Searching for MobileNetV3* (2019); Sandler et al., *MobileNetV2* (2018).

<a id="batch-normalization"></a>
### Batch Normalization

**Family:** Foundations › Normalization  
**Maturity:** Established  
**Covers:** Batch Normalization, BatchNorm, batch norm

**What it does:** Normalizes each feature across the examples in a mini-batch, then applies a learned scale and shift.

**Improves:** Stabilizes and speeds up training of deep convolutional networks and allows higher learning rates.

**Makes worse:** Introduces a dependency between examples in a batch, which causes problems with small batches, streaming inference, and variable-length sequences. Batch statistics can leak information across examples and shift under distribution change.

**Pros:**
- Large empirical speedups in deep vision networks.
- Reduces sensitivity to initialization and learning-rate choices.

**Cons:**
- Behaves differently in training and evaluation.
- Poor fit for small batches and autoregressive sequence models.

**Full description:** BatchNorm computes the mean and variance of each channel over the batch and spatial positions, standardizes the activations, then applies learnable `γ` and `β`. During training it uses batch statistics and updates running averages; during evaluation it usually uses those running averages so one example can be processed alone. This worked extremely well for deep CNNs, but the batch coupling is a liability when memory limits batch size or when examples have different lengths and padding. It also creates a train-evaluation mismatch if the running estimates are poor. LayerNorm later became the standard for Transformers because it normalizes each example independently. Use BatchNorm where large batches and convolutional feature maps are natural, and verify running statistics on the deployment distribution.

**Use it when:** You are training a deep convolutional network with reasonably large batches.

**Avoid it when:** Batches are small, examples are variable-length, or you need strict per-example inference independence.

**See also:** [Layer Normalization](#layer-normalization); [Group and Instance Normalization](#group-and-instance-normalization); Convolutional Neural Network

**Sources:** Ioffe & Szegedy, *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift* (2015); Santurkar et al., *How Does Batch Normalization Help Optimization?* (2018).

<a id="layer-normalization"></a>
### Layer Normalization

**Family:** Foundations › Normalization  
**Maturity:** Established  
**Covers:** Layer Normalization, LayerNorm, layer norm

**What it does:** Normalizes the features of each example or token independently, then applies a learned scale and shift.

**Improves:** Stabilizes Transformer and recurrent training without coupling examples in a batch, and works with batch size one and variable-length inputs.

**Makes worse:** Adds mean and variance reductions that cost memory traffic, and its learned scale and shift add parameters. It can also wash out information if the normalized axis does not match the meaningful feature structure.

**Pros:**
- Independent per token, so it fits sequence models and online inference.
- Reliable default for Transformers and RNNs.

**Cons:**
- Reduction cost on accelerators can be significant.
- Requires choosing which dimensions form the normalization group.

**Full description:** LayerNorm computes the mean and variance over a chosen set of features for each example and normalizes them, then applies elementwise `γ` and `β`. In a Transformer it normally normalizes over the hidden dimension of each token, not over the sequence or batch. That independence avoids BatchNorm's batch coupling and train-evaluation mismatch. The original Transformer placed LayerNorm after each residual sublayer (post-norm); later work showed that placing it before the sublayer (pre-norm) makes deep Transformers easier to train. LayerNorm is not merely cosmetic: the reduction adds a synchronization point and memory reads, and fused kernels are common. RMSNorm removes the mean subtraction and often matches quality at lower cost, but LayerNorm can still be more stable in some models.

**Use it when:** You are building a Transformer, RNN, or any model that needs per-example normalization.

**Avoid it when:** A cheaper RMSNorm passes your quality tests, or when normalization would erase essential magnitude information.

**See also:** [RMSNorm](#rmsnorm); [Pre-Norm and Post-Norm](#pre-norm-post-norm); [Batch Normalization](#batch-normalization)

**Sources:** Ba, Kiros & Hinton, *Layer Normalization* (2016); Xiong et al., *On Layer Normalization in the Transformer Architecture* (2020).

<a id="rmsnorm"></a>
### RMSNorm

**Family:** Foundations › Normalization  
**Maturity:** Established  
**Covers:** RMSNorm, Root Mean Square Layer Normalization, root mean square normalization

**What it does:** Divides each feature by the root mean square of the feature vector, then applies a learned scale, without subtracting the mean.

**Improves:** Cuts the reduction and some arithmetic from LayerNorm while usually preserving training stability and quality in Transformers.

**Makes worse:** Removing mean subtraction can hurt models where feature offsets carry useful information. It also still requires a full reduction and is sensitive to outliers in the squared sum.

**Pros:**
- Cheaper than LayerNorm and easy to fuse.
- Widely used in modern large language models.

**Cons:**
- Less expressive than LayerNorm's separate centering.
- Quality can vary with architecture and precision.

**Full description:** RMSNorm computes `x / sqrt(mean(x²) + ε) ⊙ γ`. It normalizes magnitude but leaves the feature mean unchanged. Because Transformers often learn an invariant or stable mean, removing mean subtraction frequently has little quality cost while lowering the number of operations and memory passes. It is simple to implement as a fused kernel and works well in low-precision training when the reduction is accumulated carefully. The trade-off is that it is not a drop-in universal improvement: for some small models or non-Transformer architectures, centering matters. It also inherits a risk from squaring large outliers. When switching from LayerNorm, compare loss curves, downstream tasks, and numerical behavior at the longest context and lowest precision you plan to use.

**Use it when:** You want a fast normalization for a modern Transformer and can validate the quality change.

**Avoid it when:** Your architecture relies on centered features or you see instability from large activations.

**See also:** [Layer Normalization](#layer-normalization); [RMS Scaling](#rms-scaling); [QK-Norm](#qk-norm)

**Sources:** Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019); Touvron et al., *LLaMA: Open and Efficient Foundation Language Models* (2023).

<a id="group-and-instance-normalization"></a>
### Group and Instance Normalization

**Family:** Foundations › Normalization  
**Maturity:** Established  
**Covers:** Group Normalization, GroupNorm, Instance Normalization, InstanceNorm

**What it does:** Normalizes features over selected channel groups (GroupNorm) or over each channel and spatial location independently per example (InstanceNorm).

**Improves:** Avoids batch-size dependence in vision models. GroupNorm works well for detection and segmentation when batches are small; InstanceNorm is useful for style transfer and generative image models.

**Makes worse:** Both discard some cross-channel information, and neither is a natural fit for standard sequence Transformers. Group size or channel grouping becomes another hyperparameter.

**Pros:**
- Independent of batch size and safe for online inference.
- GroupNorm is a strong default for small-batch dense prediction.

**Cons:**
- Less effective than BatchNorm in some large-batch classification settings.
- Group structure must be chosen carefully.

**Full description:** GroupNorm splits channels into groups and computes mean and variance within each group for each example. With one channel per group it becomes InstanceNorm; with all channels in one group it becomes LayerNorm over channels. It was introduced for vision models where small batches make BatchNorm unreliable. InstanceNorm normalizes each channel's spatial map separately, removing per-image contrast and style information; that is helpful for style transfer, where content and style must be separated, but harmful for tasks where absolute intensity matters. Both avoid batch coupling and work at batch size one. The main decision is which statistics should be shared: too little sharing loses useful cross-channel context, while too much can erase style or local contrast. Test on the actual task and batch regime.

**Use it when:** You need batch-independent normalization for images, video, or small-batch vision training.

**Avoid it when:** Cross-channel statistics across a batch are important, or the task relies on absolute channel intensity.

**See also:** [Batch Normalization](#batch-normalization); [Layer Normalization](#layer-normalization); StyleGAN

**Sources:** Wu & He, *Group Normalization* (2018); Ulyanov, Vedaldi & Lempitsky, *Instance Normalization: The Missing Ingredient for Fast Stylization* (2016).

<a id="local-response-normalization"></a>
### Local Response Normalization

**Family:** Foundations › Normalization  
**Maturity:** Specialized  
**Covers:** Local Response Normalization, LRN, local response norm

**What it does:** Normalizes each activation using the squared responses of nearby channels at the same spatial location.

**Improves:** Creates a form of lateral inhibition or competition between neighboring feature channels, which helped early deep CNNs.

**Makes worse:** It is mostly obsolete in modern architectures; better normalization and activations replaced it. It adds a cross-channel reduction and can suppress useful features when channel ordering is arbitrary.

**Pros:**
- Cheap local competition mechanism.
- Historically important in AlexNet.

**Cons:**
- Rarely gives a benefit over modern normalization.
- Depends on channel adjacency, which has little inherent meaning.

**Full description:** LRN computes a scale for each activation based on a local window of channels around it, using a formula like `a / (k + α Σ a²)^β`. The summed squared responses make strongly active channels inhibit nearby ones. AlexNet used it after ReLU, and it was inspired by biological lateral inhibition. Later architectures found that BatchNorm, GroupNorm, and careful activation design made it unnecessary. Its weakness is that channel order is learned and has no fixed spatial meaning, so a local window is somewhat arbitrary. It remains in historical descriptions of CNNs and in a few specialized models. If you see an old architecture with LRN, you can usually replace it with a modern normalization if you retrain and validate; do not assume replacement is safe without testing.

**Use it when:** You are reproducing a historical CNN that depends on it.

**Avoid it when:** You are designing a new vision model and can choose modern normalization instead.

**See also:** [Batch Normalization](#batch-normalization); [Group and Instance Normalization](#group-and-instance-normalization); Convolutional Neural Network

**Sources:** Krizhevsky, Sutskever & Hinton, *ImageNet Classification with Deep Convolutional Neural Networks* (2012); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="weight-normalization"></a>
### Weight Normalization

**Family:** Foundations › Normalization  
**Maturity:** Specialized  
**Covers:** Weight Normalization, weight norm, weight reparameterization

**What it does:** Reparameterizes a weight vector into a learned magnitude and a unit-direction vector, changing optimization without changing the layer's function class.

**Improves:** Speeds convergence and can stabilize training in generative models and small networks without adding normalization layers at inference.

**Makes worse:** Reparameterization adds computation and gradients through the norm; it does not fix activation-scale growth throughout a deep network. It is less common in modern Transformers.

**Pros:**
- No extra normalization pass at inference.
- Can be combined with other normalizations.

**Cons:**
- Modest benefit compared with LayerNorm or BatchNorm in many tasks.
- Adds implementation complexity and custom code to training loops.

**Full description:** Weight normalization writes each weight vector as `w = g · v / ||v||`, where `g` is a learned scalar magnitude and `v` is an unconstrained direction vector. Gradients are computed with respect to both. The layer still computes the same kind of linear map, but the optimizer sees a different geometry: the direction and magnitude are decoupled. This often helps early optimization, and unlike BatchNorm it does not couple examples. It was used in generative models such as WaveNet and in reinforcement learning. In deep modern networks, activation normalization is usually more central. Weight normalization can be combined with activation normalization, but benchmark it rather than assuming a gain; the right comparison is at equal training steps and comparable compute.

**Use it when:** You want optimization stabilization without adding a normalization layer to the forward pass.

**Avoid it when:** Your baseline already trains stably with activation normalization, or latency budgets cannot afford extra reparameterization overhead.

**See also:** [Layer Normalization](#layer-normalization); [Spectral Normalization](#spectral-normalization); Weight Decay

**Sources:** Salimans & Kingma, *Weight Normalization: A Simple Reparameterization to Accelerate Training of Deep Neural Networks* (2016); van den Oord et al., *WaveNet* (2016).

<a id="spectral-normalization"></a>
### Spectral Normalization

**Family:** Foundations › Normalization  
**Maturity:** Specialized  
**Covers:** Spectral Normalization, spectral norm, Lipschitz normalization

**What it does:** Divides a weight matrix by an estimate of its largest singular value so the layer's Lipschitz constant is bounded.

**Improves:** Stabilizes GAN discriminator training and can improve robustness by limiting how much a small input change can amplify.

**Makes worse:** The power iteration used to estimate the singular value adds overhead and a hyperparameter. It constrains only weight norms, not the full network's sensitivity, and may reduce capacity if applied too aggressively.

**Pros:**
- Strong stabilizer for adversarial training.
- Gives a controllable bound on layer amplification.

**Cons:**
- Adds recurrent estimation work in training.
- Not a complete robustness guarantee.

**Full description:** Spectral normalization rescales each weight matrix `W` by roughly `1 / σ₁(W)`, where `σ₁` is its largest singular value. The normalized layer therefore has a spectral norm near one. Computing the exact singular value is expensive, so implementations use a few steps of power iteration and update the estimate each training step. In GANs, this controls the discriminator's Lipschitz constant, which made training much more stable and reduced mode-seeking behavior. Outside GANs it can act as a regularizer or robustness tool, though the effective Lipschitz constant of the full network also depends on activations, composition, and residual paths. It is not a certificate against adversarial inputs. Use it when a bounded layer gain is valuable, and measure both stability and any loss in capacity.

**Use it when:** You are training a GAN discriminator or need a per-layer Lipschitz bound.

**Avoid it when:** The extra power-iteration overhead is not justified or the full model's robustness is the real goal.

**See also:** [Weight Normalization](#weight-normalization); Gradient Clipping; Generative Adversarial Network (GAN)

**Sources:** Miyato, Kataoka, Koyama & Yoshida, *Spectral Normalization for Generative Adversarial Networks* (2018); Goodfellow et al., *Generative Adversarial Networks* (2014).

<a id="scalenorm-deepnorm"></a>
### ScaleNorm and DeepNorm

**Family:** Foundations › Normalization  
**Maturity:** Research  
**Covers:** ScaleNorm, DeepNorm, residual scaling, deep Transformer normalization

**What it does:** ScaleNorm normalizes by a single scalar norm; DeepNorm combines scaled residual connections with a specific initialization and normalization scheme for very deep Transformers.

**Improves:** ScaleNorm simplifies normalization, while DeepNorm makes extremely deep Transformer stacks trainable by controlling residual growth.

**Makes worse:** Both depend on precise initialization and architecture choices. DeepNorm can be sensitive to scaling constants and is less standard than pre-norm LayerNorm, while ScaleNorm removes per-feature flexibility.

**Pros:**
- ScaleNorm is simple and cheap.
- DeepNorm showed stable training for Transformer stacks far deeper than usual.

**Cons:**
- Gains depend on exact parameterization.
- Less tooling and fewer proven deployments than LayerNorm.

**Full description:** ScaleNorm replaces per-feature normalization with a single factor, `x / ||x|| · g`, where `g` is a learned scale. It removes the mean and per-feature statistics, making it cheaper but less flexible. DeepNorm targets a different issue: in a residual network, adding many sublayers can make the residual stream grow and destabilize training. DeepNet scales the residual branch by `α` and initializes weights according to `β`, with the exact values tied to depth. This allowed very deep Transformers to train without diverging. The practical lesson is that normalization and residual scaling are coupled: changing one without the other can break deep training. Use these methods when you are pushing depth and can reproduce the paper's recipe; otherwise, pre-norm LayerNorm or RMSNorm is easier to maintain.

**Use it when:** You are experimenting with very deep residual Transformers and can match the required initialization and scaling.

**Avoid it when:** You need a standard, well-supported configuration or cannot validate deep-training stability carefully.

**See also:** [Pre-Norm and Post-Norm](#pre-norm-post-norm); [Residual Connection](#residual-connection); [RMSNorm](#rmsnorm)

**Sources:** Nguyen & Salazar, *Transformers without Tears: Improving the Normalization of Self-Attention* (2019); Wang et al., *DeepNet: Scaling Transformers to 1,000 Layers* (2022).

<a id="qk-norm"></a>
### QK-Norm

**Family:** Foundations › Normalization  
**Maturity:** Established  
**Covers:** QK-Norm, query-key normalization, normalized attention logits

**What it does:** Normalizes query and key vectors, usually with LayerNorm or RMSNorm, before computing attention scores.

**Improves:** Prevents attention logits from growing too large, which stabilizes training and improves low-precision behavior in large Transformers and vision models.

**Makes worse:** Adds normalization operations and parameters to every attention layer. It also changes the geometry of queries and keys, which can affect fine-grained matching and must be validated.

**Pros:**
- Strong stabilizer for large or deep attention models.
- Reduces extreme attention logits that cause softmax saturation.

**Cons:**
- Extra compute and memory traffic in attention.
- May hurt tasks that rely on large score differences.

**Full description:** Attention scores are computed as `QKᵀ / √d`. If queries and keys grow in magnitude, scores can become large, the softmax saturates, and gradients vanish. QK-Norm normalizes each query and key vector before the dot product, often with the same normalization used elsewhere in the block. This constrains the score scale and improves stability, especially when scaling model width, depth, or learning rate. Vision Transformers and several large language models have used query-key normalization to train more aggressively. The cost is extra normalization work inside the attention kernel and a change in how similarity is represented. Because attention is often memory-bound at inference, fuse the normalization or measure its real overhead. Do not assume that stabilizing scores fixes all attention pathologies such as sinks or entropy collapse.

**Use it when:** Attention logits are unstable, training is diverging at high learning rates, or you are training a very large Transformer.

**Avoid it when:** The baseline is stable and the extra attention overhead is not justified by measured gains.

**See also:** [Layer Normalization](#layer-normalization); [RMSNorm](#rmsnorm); [Sandwich Norm](#sandwich-norm); Scaled Dot-Product Attention

**Sources:** Henry, Dachan, Krotov & Kharitonov, *Query-Key Normalization for Transformers* (2020); Dehghani et al., *Scaling Vision Transformers* (2023).

<a id="sandwich-norm"></a>
### Sandwich Norm

**Family:** Foundations › Normalization  
**Maturity:** Research  
**Covers:** Sandwich Norm, sandwich LayerNorm, sandwich normalization

**What it does:** Places normalization both before and after a Transformer sublayer, with separate learned scales on the two placements.

**Improves:** Gives extra control over activation magnitude and can stabilize deep or high-resolution Transformer training where pre-norm or post-norm alone is insufficient.

**Makes worse:** Adds normalization passes and parameters, increasing compute and memory traffic. It complicates the block and can be harder to fuse than a single normalization.

**Pros:**
- More stable in some very deep or generative Transformers.
- Keeps pre-norm's gradient path while bounding the sublayer output.

**Cons:**
- Extra reductions and parameters.
- Limited independent evidence compared with standard pre-norm.

**Full description:** In a sandwich-normalized block, the sublayer input is normalized, the sublayer runs, and the result is normalized again before the residual addition, usually with distinct scale parameters. The first normalization gives a well-scaled input; the second prevents the sublayer from injecting an overly large update. This pattern appeared in generative Transformers such as CogView. It is related to post-norm but keeps a clean residual path. The cost is straightforward: two normalization passes per sublayer and more memory reads, which matters in latency-sensitive inference. Many modern models train stably with a single pre-norm plus QK-Norm and careful scaling. Treat sandwich norm as a targeted stability tool rather than a default, and compare against simpler alternatives on your architecture.

**Use it when:** Deep or high-resolution Transformer training is unstable despite pre-norm and QK-Norm.

**Avoid it when:** A single normalization works reliably or inference overhead is a major constraint.

**See also:** [Pre-Norm and Post-Norm](#pre-norm-post-norm); [QK-Norm](#qk-norm); [Layer Normalization](#layer-normalization)

**Sources:** Ding et al., *CogView: Mastering Text-to-Image Generation via Transformers* (2021); Xiong et al., *On Layer Normalization in the Transformer Architecture* (2020).

<a id="pre-norm-post-norm"></a>
### Pre-Norm and Post-Norm

**Family:** Foundations › Normalization  
**Maturity:** Established  
**Covers:** Pre-Norm, Post-Norm, pre-LN, post-LN, normalization placement

**What it does:** Decides whether normalization is applied before a sublayer (pre-norm) or after the residual addition (post-norm).

**Improves:** Pre-norm gives a direct identity path and makes deep Transformers easier to optimize; post-norm can improve the final normalized representation when training is stable.

**Makes worse:** Pre-norm leaves the residual stream unnormalized, so its scale can grow with depth and may need extra output normalization. Post-norm can make deep stacks harder to optimize without warmup and careful initialization.

**Pros:**
- Pre-norm is a robust default for large Transformers.
- Post-norm keeps every block's output at a controlled scale.

**Cons:**
- Pre-norm can produce large residual magnitudes.
- Post-norm is more sensitive to depth and learning rate.

**Full description:** In post-norm, a block computes `LayerNorm(x + Sublayer(x))`, as in the original Transformer. In pre-norm it computes `x + Sublayer(LayerNorm(x))`, leaving the residual path untouched. The pre-norm path gives gradients an identity route to earlier layers and usually trains deep models without elaborate warmup. The original paper's post-norm can still work well at moderate depth, and some models normalize the final output to control the stream. Recent architectures often use pre-norm plus RMSNorm, QK-Norm, or a final normalization. The choice affects initialization, learning-rate warmup, and the scale of activations entering attention. When changing placement, re-tune warmup and check gradient norms and residual-stream growth; do not mix pre- and post-norm assumptions silently.

**Use it when:** You are configuring a Transformer block and need to choose where normalization sits.

**Avoid it when:** You cannot retune optimization after changing placement; keep the configuration that matches the model's training recipe.

**See also:** [Layer Normalization](#layer-normalization); [Residual Connection](#residual-connection); [Sandwich Norm](#sandwich-norm)

**Sources:** Vaswani et al., *Attention Is All You Need* (2017); Xiong et al., *On Layer Normalization in the Transformer Architecture* (2020); Liu et al., *On the Variance of the Adaptive Learning Rate and Beyond* (2020).

<a id="adaptive-conditional-normalization"></a>
### Adaptive and Conditional Normalization

**Family:** Foundations › Normalization  
**Maturity:** Established  
**Covers:** Adaptive LayerNorm, AdaLN, Conditional Normalization, FiLM, feature-wise modulation

**What it does:** Uses a conditioning signal, such as a class label, timestep, or text embedding, to generate the scale and shift applied by a normalization layer.

**Improves:** Lets one network change its behavior per condition without separate weights, and is central to diffusion Transformers and conditional generators.

**Makes worse:** Adds projection layers and conditioning paths that cost parameters and compute. It can let strong conditioning dominate or leak information, and the modulation is harder to interpret than a fixed normalization.

**Pros:**
- Efficient conditioning across many classes, timesteps, or prompts.
- Strong results in diffusion and generative vision models.

**Cons:**
- Extra projections and memory.
- Conditioning can overpower or be ignored by the network.

**Full description:** Standard normalization learns fixed `γ` and `β`. Conditional normalization predicts them from a condition `c`, for example an embedding of a class, timestep, or instruction. AdaLN is the Transformer version widely used in diffusion models, where a timestep and class embedding modulate each block. FiLM applies a similar feature-wise affine transformation to convolutional feature maps. Because the modulation is applied elementwise across features, it is much cheaper than adding a separate network per condition and can express fine-grained control. The risk is that conditioning becomes a bottleneck or a leakage path: if `c` is too informative or poorly regularized, the model may rely on it instead of learning robust features. Check both conditional and unconditional behavior, and inspect whether scale/shift statistics vary meaningfully across conditions.

**Use it when:** You need one model to adapt to classes, timesteps, prompts, or other conditions with low overhead.

**Avoid it when:** Conditions are rare, unbalanced, or unavailable at inference in the way the training setup assumes.

**See also:** [Layer Normalization](#layer-normalization); [Pre-Norm and Post-Norm](#pre-norm-post-norm); Diffusion Transformer (DiT); FiLM

**Sources:** Perez, Strub, de Vries, Dumoulin & Courville, *FiLM: Visual Reasoning with a General Conditioning Layer* (2018); Peebles & Xie, *Scalable Diffusion Models with Transformers* (2023).

<a id="rms-scaling"></a>
### RMS Scaling

**Family:** Foundations › Normalization  
**Maturity:** Research  
**Covers:** RMS Scaling, root-mean-square scaling, RMS normalization factor

**What it does:** Scales activations, weights, or residual updates by a factor derived from their root-mean-square magnitude.

**Improves:** Keeps signal magnitude predictable across layers and can stabilize deep or low-precision training without a full mean-centering normalization.

**Makes worse:** The benefit depends on where and how the factor is applied. A global scale can hide per-feature outliers, and removing mean centering may hurt some architectures.

**Pros:**
- Cheap, simple, and easy to fold into existing normalization kernels.
- Helps control activation growth in deep residual stacks.

**Cons:**
- Less standardized than LayerNorm or RMSNorm.
- Global scaling does not fix channel-specific imbalance.

**Full description:** RMS scaling measures `sqrt(mean(x²))` for a tensor and uses it to rescale that tensor or a related update. RMSNorm is the best-known form, but similar scaling ideas appear in residual-stream normalization, weight scaling, and mixed-precision training. The goal is to keep the magnitude of activations or gradients in a range where non-linearities and low-precision formats behave well. Because the square is sensitive to outliers, implementations often accumulate in higher precision or add a small epsilon. RMS scaling is not a complete normalization: it does not center the data and may not correct differences between channels. Treat it as a stability mechanism to measure, not a guarantee. Compare on your model with gradient norms, activation percentiles, and downstream quality.

**Use it when:** Activation scale grows with depth or precision and you need a cheap control mechanism.

**Avoid it when:** You have not diagnosed the scale problem, or a standard normalization gives a stronger, better-tested result.

**See also:** [RMSNorm](#rmsnorm); [Gradient Clipping](#gradient-clipping); [Layer Normalization](#layer-normalization)

**Sources:** Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019); Touvron et al., *LLaMA* (2023), which uses RMSNorm in its Transformer blocks.

<a id="gradient-clipping"></a>
### Gradient Clipping

**Family:** Foundations › Numerical stabilization  
**Maturity:** Established  
**Covers:** gradient clipping, norm clipping, value clipping, global norm clipping

**What it does:** Caps the size of gradients before an optimizer step, either by clipping each value or by rescaling the gradient vector when its norm exceeds a threshold.

**Improves:** Prevents rare large gradients from causing destructive updates, which is especially important in recurrent networks, Transformers, and reinforcement learning.

**Makes worse:** Clipping can hide a real numerical or data problem and slow learning if the threshold is too low. Global clipping also couples parameters, so one large gradient can shrink all updates.

**Pros:**
- Cheap and effective protection against loss spikes.
- Standard in RNN, Transformer, and policy-gradient training.

**Cons:**
- Threshold is another hyperparameter to tune.
- Can mask exploding gradients instead of fixing their cause.

**Full description:** Norm clipping computes the global gradient norm and, if it exceeds `c`, multiplies all gradients by `c / norm`. Value clipping instead clamps each coordinate independently, which changes the direction more aggressively. Clipping is usually applied before the optimizer and before gradient accumulation is averaged. It helps when occasional batches produce enormous gradients, such as in recurrent unrolling or policy optimization. However, frequent clipping is a signal to inspect learning rate, initialization, normalization, and data outliers. In mixed precision, also check for skipped optimizer steps caused by non-finite gradients. Clipping does not guarantee stability, and clipping too tightly can bias updates and slow convergence. Log the clip fraction and pre-clip norm rather than treating the threshold as set-and-forget.

**Use it when:** Training shows occasional loss spikes or gradient-norm outliers.

**Avoid it when:** You would use clipping to hide persistent instability that needs a root-cause fix.

**See also:** [Loss Scaling](#loss-scaling); [RMS Scaling](#rms-scaling); Gradient Accumulation

**Sources:** Pascanu, Mikolov & Bengio, *On the Difficulty of Training Recurrent Neural Networks* (2013); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="loss-scaling"></a>
### Loss Scaling

**Family:** Foundations › Numerical stabilization  
**Maturity:** Established  
**Covers:** loss scaling, dynamic loss scaling, static loss scaling, FP16 loss scaling

**What it does:** Multiplies the loss by a large factor before backpropagation so small gradients stay representable in low-precision arithmetic, then unscales the gradients before the optimizer update.

**Improves:** Makes FP16 training viable when many gradients would otherwise underflow to zero.

**Makes worse:** Too large a scale overflows gradients to infinity, causing skipped steps. It adds bookkeeping and is unnecessary for BF16 or FP32 training in most cases.

**Pros:**
- Enables mixed-precision training on hardware without BF16.
- Dynamic scaling can adapt the factor when overflow or underflow appears.

**Cons:**
- Overflow causes wasted updates and requires careful handling.
- Adds complexity compared with BF16, which usually needs no loss scaling.

**Full description:** FP16 has a limited exponent range, so gradients smaller than its minimum normal value round to zero. Loss scaling multiplies the loss by `S`, which multiplies all gradients by `S`; after backpropagation, the implementation divides gradients by `S` before clipping and the optimizer step. Dynamic loss scaling starts with a large `S` and reduces it when an overflow is detected, then periodically tries to raise it again. Static scaling uses a fixed value. BF16 keeps FP32's exponent range, so it usually avoids this problem. When debugging mixed precision, watch for skipped steps, NaN losses, and scale growth. Loss scaling is a numerical workaround, not a regularizer; it should not change the intended learning objective.

**Use it when:** You are training in FP16 or another format with a narrow exponent range.

**Avoid it when:** You use BF16/FP32 or the framework already handles scaling automatically and you do not need to tune it manually.

**See also:** [Gradient Clipping](#gradient-clipping); Mixed Precision; BF16

**Sources:** Micikevicius et al., *Mixed Precision Training* (2018); NVIDIA, *Mixed Precision Training* documentation.

<a id="absolute-positional-embedding"></a>
### Absolute Positional Embedding

**Family:** Foundations › Position and sequence representation  
**Maturity:** Established  
**Covers:** Absolute Positional Embedding, Learned Positional Embedding, position embeddings, position IDs

**What it does:** Adds or assigns a vector for each absolute position in a sequence so the model can distinguish the first token from later tokens.

**Improves:** Gives otherwise order-blind attention or feed-forward layers a direct signal for token order.

**Makes worse:** Learned tables have a fixed maximum length and extrapolate poorly beyond positions seen in training. Absolute positions also make it harder to express purely relative patterns consistently across shifts.

**Pros:**
- Simple to implement and easy to inspect.
- Works well for fixed-length or in-distribution sequences.

**Cons:**
- Learned embeddings do not extend cleanly to longer contexts.
- Adds a position table that must be stored and trained.

**Full description:** In an absolute scheme, each position `i` has a vector `pᵢ` that is added to the token embedding at that position. The table can be learned, as in BERT and early GPT models, or fixed with sinusoids. Learned embeddings are flexible but tied to the training length: a model trained on 2,048 positions has no learned vector for position 4,000. Some implementations resize or interpolate the table, but that is a new intervention that needs evaluation. Absolute positions are useful when location itself matters, such as sentence structure or document layout. Relative schemes may generalize better to unseen lengths, while absolute positions remain common because they are simple and effective within a known context window.

**Use it when:** Sequences have a known maximum length and absolute order is a useful signal.

**Avoid it when:** You need reliable length extrapolation far beyond the training context.

**See also:** [Sinusoidal Positional Encoding](#sinusoidal-positional-encoding); [Relative Positional Encoding](#relative-positional-encoding); [RoPE Context Extension](#rope-context-extension)

**Sources:** Vaswani et al., *Attention Is All You Need* (2017); Devlin et al., *BERT* (2019); Gehring et al., *Convolutional Sequence to Sequence Learning* (2017).

<a id="sinusoidal-positional-encoding"></a>
### Sinusoidal Positional Encoding

**Family:** Foundations › Position and sequence representation  
**Maturity:** Established  
**Covers:** Sinusoidal Positional Encoding, fixed sinusoidal embedding, sinusoidal position encoding

**What it does:** Adds deterministic sine and cosine waves at geometrically spaced frequencies to token embeddings to encode absolute position.

**Improves:** Provides a parameter-free position signal with a regular pattern that can represent both nearby and distant positions and may extrapolate somewhat beyond training lengths.

**Makes worse:** The pattern is fixed and not learned for the task; extrapolation is still unreliable in practice, and the frequencies are another design choice. It also interacts with token embedding scale.

**Pros:**
- No learned position parameters.
- Deterministic and easy to reproduce.

**Cons:**
- Fixed frequencies may not suit every modality or sequence length.
- Does not solve long-context extrapolation by itself.

**Full description:** For position `pos` and dimension index `i`, sinusoidal encoding uses `sin(pos / 10000^(2i/d))` for even dimensions and cosine for odd dimensions. Different dimensions oscillate at different wavelengths, so the vector acts like a smooth, multi-scale clock. The original Transformer added this encoding to token embeddings and also used it in the encoder and decoder. Because the functions are defined for any position, they can be computed beyond the training length, but attention and learned weights still may not generalize there. Modern decoder-only models often prefer rotary position embeddings, which encode relative position inside attention scores. Sinusoidal encoding remains a clean baseline, common in encoder models and educational implementations, and useful when a fixed, parameter-free position signal is wanted.

**Use it when:** You want a simple deterministic position signal without adding parameters.

**Avoid it when:** You need strong extrapolation or task-specific learned position behavior.

**See also:** [Absolute Positional Embedding](#absolute-positional-embedding); [Relative Positional Encoding](#relative-positional-encoding); [Rotary Position Embedding (RoPE)](#rotary-position-embedding)

**Sources:** Vaswani et al., *Attention Is All You Need* (2017); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="relative-positional-encoding"></a>
### Relative Positional Encoding

**Family:** Foundations › Position and sequence representation  
**Maturity:** Established  
**Covers:** Relative Positional Encoding, Relative Position Bias, relative position representations, bucketed relative bias

**What it does:** Encodes the distance or relative offset between two positions rather than only each position's absolute index.

**Improves:** Matches how many sequence relationships work, such as adjacency or local order, and often generalizes better across shifts and lengths.

**Makes worse:** Computing or storing a relative bias adds complexity, especially for long contexts and attention kernels. Very long distances may be bucketed or clipped, losing exact offset information.

**Pros:**
- Better inductive bias for local order and translation-invariant patterns.
- Shared bias patterns can apply at any absolute position.

**Cons:**
- Adds memory or compute to attention.
- Long-range relative positions need approximation or clipping.

**Full description:** Relative encoding represents the relation between positions `i` and `j` as a function of `i - j`. Shaw et al. added relative position vectors to attention scores; T5 uses learned relative position biases with buckets, sharing a small set of parameters across many distances. Because the same offset bias applies wherever a pair occurs, relative schemes can transfer to sequences longer than those seen in training, though not automatically. The cost is mostly in attention: full relative tables grow with the square of context length, so practical models use clipping, buckets, or rotary methods. Relative position is a better match for tasks such as local syntax, but long-range retrieval may still need explicit content-based attention or positional signals. Check length generalization separately from in-distribution quality.

**Use it when:** Local order and shift consistency matter more than the exact absolute index.

**Avoid it when:** You need precise absolute positions or your attention kernel cannot support the added bias cheaply.

**See also:** [Rotary Position Embedding (RoPE)](#rotary-position-embedding); [ALiBi](#alibi); [Absolute Positional Embedding](#absolute-positional-embedding)

**Sources:** Shaw, Uszkoreit & Vaswani, *Self-Attention with Relative Position Representations* (2018); Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (2020).

<a id="rotary-position-embedding"></a>
### Rotary Position Embedding (RoPE)

**Family:** Foundations › Position and sequence representation  
**Maturity:** Established  
**Covers:** Rotary Position Embedding, RoPE, rotary embedding, rotary positional encoding

**What it does:** Rotates pairs of query and key dimensions by an angle proportional to position, so their dot product depends on relative position.

**Improves:** Encodes relative order directly inside attention, needs no added position table, and is the dominant position method in modern decoder-only language models.

**Makes worse:** Standard RoPE generalizes poorly to contexts much longer than training unless the frequencies are scaled or interpolated. It also modifies activations in a way that must be handled by attention kernels and caching.

**Pros:**
- Relative-position behavior without an extra bias matrix.
- Strong empirical performance and broad kernel support.

**Cons:**
- Long-context extension requires deliberate tuning.
- Rotations complicate some fused attention and quantization paths.

**Full description:** RoPE splits each query and key vector into pairs and rotates pair `(2i, 2i+1)` by `pos · θᵢ`, with frequencies `θᵢ` forming a geometric sequence. When a query at position `m` and a key at position `n` are dotted, the rotation leaves a term that depends on `m - n`, so attention sees relative distance. This is elegant and parameter-free, and it works well with standard attention. The catch is that positions beyond the trained range produce rotations the model has not seen. Methods such as position interpolation, NTK-aware scaling, YaRN, and LongRoPE adjust frequencies or positions to extend context. There is no free lunch: longer contexts also change attention entropy and can hurt short-context behavior. Validate on tasks at both short and long lengths.

**Use it when:** You are building a modern decoder-only Transformer and need a strong position encoding.

**Avoid it when:** You need exact absolute positions or your target kernel cannot efficiently apply the rotations.

**See also:** [RoPE Context Extension](#rope-context-extension); [ALiBi](#alibi); [Relative Positional Encoding](#relative-positional-encoding)

**Sources:** Su, Lu, Pan, Murtadha, Wen & Liu, *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021; journal version 2024); Touvron et al., *LLaMA* (2023).

<a id="rope-context-extension"></a>
### RoPE Context Extension

**Family:** Foundations › Position and sequence representation  
**Maturity:** Research  
**Covers:** XPos, YaRN, LongRoPE, NTK-aware RoPE Scaling, Position Interpolation (PI), RoPE frequency scaling

**What it does:** Modifies RoPE frequencies or position indices so a model trained on a shorter context can attend to longer sequences.

**Improves:** Extends usable context without training a new model from scratch and can preserve short-context behavior when tuned carefully.

**Makes worse:** Every method changes attention patterns at long distances, and poor settings degrade short-context quality or make attention unstable. Longer context also increases KV-cache memory and prefill cost.

**Pros:**
- Enables context extension with modest fine-tuning or sometimes without training.
- Several well-tested recipes exist for common model families.

**Cons:**
- Requires calibration and long-context evaluation.
- Quality at extreme lengths is rarely uniform across tasks.

**Full description:** RoPE's frequency spectrum controls how quickly attention phases rotate. Position interpolation divides positions by a scale factor so a longer sequence fits the original range. NTK-aware scaling changes frequencies non-uniformly to preserve high-frequency detail while slowing low-frequency rotation. YaRN combines frequency interpolation with attention temperature scaling and is designed for efficient extension. LongRoPE searches for per-dimension scaling and includes a progressive extension recipe. XPos adds a length-extrapolatable exponential decay to rotary attention. These methods attack the same problem from different angles, and their behavior depends on the base frequency, model, and target length. This entry covers the position-encoding side; the full `Attention Sink` mechanism and its streaming trade-offs are described with attention and memory. Always evaluate retrieval, reasoning, and short-prompt regression after extension.

**Use it when:** You need to extend a RoPE model's context at reasonable cost and can fine-tune or validate on long inputs.

**Avoid it when:** The base model already supports your target length, or you cannot test long-context quality and memory behavior.

**See also:** [Rotary Position Embedding (RoPE)](#rotary-position-embedding); [ALiBi](#alibi); [Prefix Tokens](#prefix-tokens)

**Sources:** Chen et al., *Extending Context Window of Large Language Models via Positional Interpolation* (2023); Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models* (2023); Ding et al., *LongRoPE* (2024); Sun et al., *A Length-Extrapolatable Transformer* (2022).

<a id="alibi"></a>
### ALiBi

**Family:** Foundations › Position and sequence representation  
**Maturity:** Specialized  
**Covers:** ALiBi, Attention with Linear Biases, linear attention bias

**What it does:** Adds a negative bias proportional to distance directly to attention scores instead of adding position vectors to token embeddings.

**Improves:** Encourages locality with a simple linear penalty and extrapolates better to longer sequences than many absolute-position baselines.

**Makes worse:** The fixed linear distance penalty may not match tasks that need precise long-range position or non-monotonic distance effects. It does not by itself make arbitrary lengths easy for every architecture.

**Pros:**
- Simple and parameter-free with respect to position.
- Often strong length extrapolation in language modeling.

**Cons:**
- Inductive bias toward nearby tokens can hurt long-range recall.
- Less common in current decoder-only models than RoPE.

**Full description:** ALiBi adds a bias of `-m · |i - j|` to the attention score between query `i` and key `j`, with a slope `m` chosen per head. Nearby keys are penalized less than distant keys. Because the rule is defined for any distance, the model can be evaluated on sequences longer than those used in training without a position table. ALiBi was introduced as a simpler alternative to learned position embeddings and showed strong extrapolation. Its limitation is the built-in monotonic locality bias: some tasks need equal access to a distant fact or a position-dependent pattern that is not captured by distance alone. ALiBi remains a useful baseline and appears in some production models, but RoPE variants dominate modern LLM training.

**Use it when:** You need cheap relative position behavior and expect moderate length extrapolation.

**Avoid it when:** The task depends on precise long-range positional structure or your model family expects RoPE.

**See also:** [Relative Positional Encoding](#relative-positional-encoding); [Rotary Position Embedding (RoPE)](#rotary-position-embedding); [RoPE Context Extension](#rope-context-extension)

**Sources:** Press, Smith & Lewis, *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation* (2022); Raffel et al., *T5* (2020).

<a id="prefix-tokens"></a>
### Prefix Tokens

**Family:** Foundations › Position and sequence representation  
**Maturity:** Established  
**Covers:** Prefix Tokens, prefix token, task prefix, prompt prefix, Attention Sink (positional and streaming role)

**What it does:** Places special or literal tokens at the start of a sequence to set task context, format, or a stable anchor for streaming attention.

**Improves:** Frames a prompt, carries task instructions or modality markers, and can act as a stable attention point in streaming generation.

**Makes worse:** Prefixes consume context budget and can bias later tokens. Learned special tokens may be brittle across tasks or languages. The separate `Attention Sink` mechanism is owned by the attention-and-memory file; this entry covers only its positional/streaming role.

**Pros:**
- Cheap way to set task or format context.
- Stable early tokens can stabilize streaming attention.

**Cons:**
- Uses tokens and can prime unwanted behavior.
- Special-token meanings can fail under distribution shift.

**Full description:** Prefix tokens are tokens placed before the main content: a start token, system prompt, task identifier, modality marker, or literal instruction. In encoder-decoder models, a decoder start token tells the decoder when generation begins. In streaming attention, Xiao et al. showed that keeping a few initial tokens, called attention sinks, helps attention remain stable when older middle tokens are evicted. Those sink tokens need not be semantically meaningful; they absorb excess attention so other tokens are not distorted. This file treats that as a positional-streaming role; the full `Attention Sink` entry in the attention file covers the mechanism and its eviction trade-offs. For prefix tokens generally, remember that early content has disproportionate influence and consumes budget, so keep prefixes short and test their effect.

**Use it when:** You need to establish format, task, or a stable streaming anchor at the start of a sequence.

**Avoid it when:** The prefix is large relative to the context budget or its influence is untested on your task.

**See also:** [Rotary Position Embedding (RoPE)](#rotary-position-embedding); [Segment and Type Embedding](#segment-type-embedding); Attention Sink (covered in the attention and memory file)

**Sources:** Raffel et al., *T5* (2020); Brown et al., *Language Models are Few-Shot Learners* (2020); Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (2024).

<a id="segment-type-embedding"></a>
### Segment and Type Embedding

**Family:** Foundations › Position and sequence representation  
**Maturity:** Established  
**Covers:** Segment Embedding, Type Embedding, segment type embedding, token type IDs

**What it does:** Adds a learned vector that marks which segment, speaker, or input type a token belongs to.

**Improves:** Lets one sequence contain multiple parts, such as question and answer or two sentences, while the model distinguishes their roles.

**Makes worse:** Segment IDs add a lookup and are limited to the segment categories seen in training. In many decoder-only models they are unnecessary or replaced by attention masks and special tokens.

**Pros:**
- Simple way to encode paired-input structure.
- Works alongside position embeddings without changing attention shape.

**Cons:**
- Learned segment types may not transfer to new roles.
- Can be redundant with explicit separators and causal masks.

**Full description:** BERT adds a segment embedding to every token, with IDs such as sentence A and sentence B, then trains on tasks involving pairs of sentences. The embedding tells the model which side of a pair a token came from. Type embeddings can also mark modalities, speakers, or document sections in multimodal and multi-party models. They are added to token embeddings just like position vectors. Unlike attention masks, which control what can be attended to, segment embeddings only supply a learned label; the model must learn how to use it. In decoder-only language models, role and turn structure is often encoded with special tokens and chat templates instead. If segment labels can be inferred from surrounding text, learned type embeddings may add parameters for little gain.

**Use it when:** A single input contains structured parts or modalities whose roles must be distinguished.

**Avoid it when:** Special tokens, masks, or explicit formatting already express the structure more reliably.

**See also:** [Prefix Tokens](#prefix-tokens); [Absolute Positional Embedding](#absolute-positional-embedding); [Temporal and Coordinate Embeddings](#temporal-coordinate-embeddings)

**Sources:** Devlin et al., *BERT* (2019); Vaswani et al., *Attention Is All You Need* (2017).

<a id="temporal-coordinate-embeddings"></a>
### Temporal and Coordinate Embeddings

**Family:** Foundations › Position and sequence representation  
**Maturity:** Specialized  
**Covers:** Temporal Embedding, Spatial / Coordinate Embedding, time embedding, spatial positional encoding, coordinate encoding

**What it does:** Encodes when an observation occurred or where it lies in space, using learned or analytic features added to a model's representation.

**Improves:** Lets sequence, forecasting, vision, and 3D models use time gaps and spatial positions that token order alone does not express.

**Makes worse:** Coordinate systems must be normalized and consistent. Raw timestamps or high-frequency coordinates can overwhelm other features, and embeddings learned on one range may fail outside it.

**Pros:**
- Adds physical meaning to tokens or patches.
- Analytic encodings can generalize across unseen coordinates.

**Cons:**
- Sensitive to scaling and coordinate-frame choices.
- Can leak dataset-specific position shortcuts.

**Full description:** Temporal embeddings encode timestamps or elapsed time, for example with sinusoidal features, learned embeddings for time buckets, or continuous-time functions. Spatial and coordinate embeddings describe position in 2D or 3D, sometimes by expanding coordinates into Fourier features so a small network can represent high-frequency detail. Vision Transformers add spatial position embeddings to patches; NeRF-style models encode 3D coordinates and viewing directions. Transformers for forecasting may add calendar and time-delta features. The central risk is shortcut learning: a model may memorize that certain coordinates or dates correlate with labels instead of learning the underlying process. Normalize inputs, validate outside the training range, and test whether the embedding helps when coordinates are shifted or withheld.

**Use it when:** Time gaps, calendar structure, or spatial coordinates carry real information the model must use.

**Avoid it when:** Coordinates are noisy identifiers that would encourage spurious shortcuts.

**See also:** [Patch and Frame Embeddings](#patch-frame-embeddings); [Segment and Type Embedding](#segment-type-embedding); [Sinusoidal Positional Encoding](#sinusoidal-positional-encoding)

**Sources:** Kazemi et al., *Time2Vec: Learning a Vector Representation of Time* (2019); Mildenhall et al., *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis* (2020); Lim et al., *Temporal Fusion Transformers* (2021).

<a id="patch-frame-embeddings"></a>
### Patch and Frame Embeddings

**Family:** Foundations › Position and sequence representation  
**Maturity:** Established  
**Covers:** Patch Embedding, Frame Embedding, patch tokenization embedding, video frame embedding

**What it does:** Converts image patches or video frames into vectors or tokens so a Transformer-style model can process visual input as a sequence.

**Improves:** Reuses sequence architecture for images and video, and makes local patch or frame identity available to attention.

**Makes worse:** Fixed patch sizes blur fine detail; large frames or many patches create long sequences and high attention cost. Frame embeddings must contend with redundant neighboring frames.

**Pros:**
- Clean bridge from vision to Transformer architectures.
- Patch and frame tokens can share weights with modality-specific encoders.

**Cons:**
- Sequence length grows with resolution and frame count.
- Fixed tokenization may lose small objects or precise motion.

**Full description:** A patch embedding cuts an image into fixed-size patches, flattens each patch, and applies a linear or convolutional projection to produce token vectors. Position embeddings are then added, and a class token or pooled representation may be used for classification. A frame embedding does something similar for each video frame or spacetime tube, sometimes adding temporal position information. These embeddings are the entry point for Vision Transformers and video Transformers. Their design affects cost and accuracy: smaller patches preserve detail but multiply token count, while larger patches are cheaper but lose local structure. Frames are highly redundant, so video models often use tubelets, frame sampling, or temporal attention to reduce work. Compare against convolutional tokenizers when fine local detail matters.

**Use it when:** You want to process images or video with attention-based sequence models.

**Avoid it when:** High resolution or fine-grained motion makes patch tokens too numerous or too coarse.

**See also:** [Temporal and Coordinate Embeddings](#temporal-coordinate-embeddings); [Segment and Type Embedding](#segment-type-embedding); Vision Transformer (ViT)

**Sources:** Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (2021); Arnab et al., *ViViT: A Video Vision Transformer* (2021); Bertasius, Wang & Torresani, *Is Space-Time Attention All You Need for Video Understanding?* (2021).

---

*This file covers seed sections 1–4. The canonical Attention Sink entry lives in the attention and memory file.*
