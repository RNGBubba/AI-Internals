# Regularization, Adaptation, and Reinforcement Learning

This part covers three connected questions: how to stop a model from fitting noise, how to adapt a pretrained model without retraining everything, and how to improve behavior from feedback or interaction. Entries group aliases and close variants so that the trade-off is easy to compare.

A few seed terms belong to related files to avoid duplicate entries: **Early Stopping** is a training control covered with schedules; **Ensemble Learning**, **Bagging**, and **Boosting** are covered with classical machine learning; **Model Predictive Control** as a general control method is covered with robotics and control; and compression-focused **Knowledge Distillation** is covered with pruning and compression. This file covers the adaptation objectives that use a teacher, including logit, feature, and sequence-level distillation.

## Regularization, data augmentation, and generalization

<a id="l1-regularization"></a>
### L1 Regularization

**Family:** Training › Regularization  
**Maturity:** Established  
**Covers:** L1 regularization, L1 penalty, L1 norm penalty, Lasso penalty

**What it does:** Adds a penalty proportional to the sum of absolute parameter values to the training loss. The resulting pressure drives many weights exactly to zero.

**Improves:** Produces sparse models, performs automatic feature selection, and can make simple linear models easier to interpret and cheaper to store.

**Makes worse:** Introduces a non-smooth term at zero, can destabilize optimization when features are correlated, and may underfit by removing useful small effects.

**Pros:**
- Creates genuinely sparse parameters in linear and sparse-feature models.
- Reduces sensitivity to irrelevant input features when the sparsity assumption is reasonable.

**Cons:**
- Does not usually speed up dense neural networks, because sparse weights still occupy dense tensors.
- Picks one feature from a correlated group somewhat arbitrarily and can be unstable across samples.

**Full description:** For a parameter vector `θ`, L1 regularization adds `λ * Σ|θ_i|` to the loss. Its gradient with respect to each parameter is `λ * sign(θ_i)`, so every update pushes small values toward zero with constant force. In linear regression this is the Lasso. It is useful when the true signal is sparse or when a compact selected feature set is needed. In deep learning, L1 is less common than weight decay because the sparsity rarely maps to faster GPU kernels and can harm accuracy. Use it with standardized features and cross-validation, or combine it with L2 in elastic net when features are correlated.

**Use it when:** You need feature selection, a sparse linear baseline, or a compact set of nonzero weights.

**Avoid it when:** Dense features matter, features are highly correlated, or the deployment stack cannot benefit from sparse storage.

**See also:** [L2 Regularization](#l2-regularization), [Weight Decay](#weight-decay), [Dropout](#dropout).

**Sources:** Tibshirani, *Regression Shrinkage and Selection via the Lasso* (1996); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 7.

<a id="l2-regularization"></a>
### L2 Regularization

**Family:** Training › Regularization  
**Maturity:** Established  
**Covers:** L2 regularization, L2 penalty, L2 norm penalty, ridge penalty, Tikhonov regularization

**What it does:** Adds a penalty proportional to the sum of squared parameter values to the loss. This shrinks all weights smoothly toward zero instead of forcing exact zeros.

**Improves:** Reduces overfitting, stabilizes ill-conditioned solutions, and handles correlated inputs more gracefully than L1 because it spreads weight across them.

**Makes worse:** Biases large weights downward and can underfit when strong features need large coefficients. It also does not produce sparse models.

**Pros:**
- Smooth and differentiable, so it is easy to combine with gradient-based optimizers.
- Gives a unique, stable solution for many linear problems with correlated features.

**Cons:**
- Requires tuning the strength and can shrink important effects too much.
- Depends on feature and parameter scale, so unnormalized inputs distort the effective penalty.

**Full description:** L2 regularization adds `(λ/2) * Σ θ_i²` to the objective, which adds `λ * θ_i` to the gradient. Unlike L1, the pull becomes weaker as a weight approaches zero, so weights become small but rarely exactly zero. In linear regression this is ridge regression. It improves conditioning by making the Hessian better behaved and often reduces variance at the cost of a little bias. In neural networks, L2 is closely related to weight decay, but the two differ when adaptive optimizers such as Adam are used. Standardize inputs and tune `λ` on a validation set or with cross-validation.

**Use it when:** You need a smooth default regularizer for dense models or a stable linear baseline with correlated features.

**Avoid it when:** You need sparse feature selection, or when parameter scales differ greatly and the penalty is not applied carefully.

**See also:** [L1 Regularization](#l1-regularization), [Weight Decay](#weight-decay), [Noise Injection](#noise-injection).

**Sources:** Hoerl & Kennard, *Ridge Regression: Biased Estimation for Nonorthogonal Problems* (1970); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 7.

<a id="weight-decay"></a>
### Weight Decay

**Family:** Training › Regularization  
**Maturity:** Established  
**Covers:** weight decay, decoupled weight decay, L2 decay, AdamW decay

**What it does:** Shrinks weights by a small factor on every optimizer step. In decoupled weight decay, this shrinkage is applied separately from the gradient-based update.

**Improves:** Controls parameter norm, improves generalization in long training runs, and helps prevent weights from growing without bound.

**Makes worse:** Over-shrinks useful parameters if the rate is too high and interacts differently with adaptive optimizers than a plain L2 loss term does.

**Pros:**
- Cheap to apply and widely supported by modern optimizers.
- Separates regularization strength from the main gradient step when decoupled.

**Cons:**
- The best rate depends on learning rate, batch size, architecture, and training duration.
- Decoupled decay and an L2 loss penalty are not interchangeable under Adam-style scaling.

**Full description:** In plain stochastic gradient descent, adding an L2 penalty and applying weight decay are almost equivalent. With Adam, the adaptive denominator rescales the L2 gradient, so the effective shrinkage depends on the gradient history. Loshchilov and Hutter introduced AdamW, which applies `θ <- θ - η * λ * θ` directly after the adaptive update. Decoupled weight decay is now a standard default for Transformer training. It is often applied to matrices and embeddings but excluded from normalization parameters and biases. Tune it together with the learning rate; a rate that helps short runs can hurt long runs or small fine-tuning jobs.

**Use it when:** You train neural networks with SGD or Adam-style optimizers and want a cheap, stable norm penalty.

**Avoid it when:** You use a very small dataset or fine-tune for a long time without validation, where excessive shrinkage can erase pretrained knowledge.

**See also:** [L2 Regularization](#l2-regularization), [Dropout](#dropout), [Mixup](#mixup).

**Sources:** Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (ICLR 2019); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 7.

<a id="dropout"></a>
### Dropout

**Family:** Training › Regularization  
**Maturity:** Established  
**Covers:** dropout, inverted dropout, standard dropout, Monte Carlo dropout

**What it does:** Randomly sets a fraction of activations to zero during each training step and scales the remaining activations so their expected sum stays stable.

**Improves:** Reduces co-adaptation between units, acts like an implicit ensemble of subnetworks, and can improve generalization on data-limited tasks.

**Makes worse:** Adds gradient noise, slows convergence, and wastes capacity on every step. It can also conflict with batch normalization and may hurt large pretrained models that already have abundant data.

**Pros:**
- Simple, well understood, and applicable to many architectures.
- Keeping dropout active at inference enables rough uncertainty estimates through repeated samples.

**Cons:**
- Effective behavior depends strongly on rate, placement, and model scale.
- Randomly disabling units makes training less efficient and can increase variance.

**Full description:** During training, dropout samples a binary mask and multiplies each activation by it; inverted dropout divides by the keep probability so inference needs no change. At test time, standard dropout is disabled and all units are used. In a large fully connected layer, this stops units from relying on specific partners and approximates training many shared-weight subnetworks. For modern Transformers, dropout is often small or absent in pretrained language models, but remains useful in fine-tuning, small datasets, and attention or residual-dropout variants. Monte Carlo dropout leaves masks active at inference and averages several predictions to estimate uncertainty. Choose the rate on validation data and check interactions with normalization and learning-rate schedules.

**Use it when:** You train on limited data, have large dense layers, or need a simple uncertainty approximation.

**Avoid it when:** The model is already underfitting, data is abundant, or normalization and inference-latency constraints make dropout a poor fit.

**See also:** [DropConnect](#dropconnect), [Stochastic Depth and DropPath](#stochastic-depth), [Label Smoothing](#label-smoothing).

**Sources:** Srivastava, Hinton, Krizhevsky, Sutskever & Salakhutdinov, *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* (JMLR 2014); Gal & Ghahramani, *Dropout as a Bayesian Approximation* (ICML 2016).

<a id="dropconnect"></a>
### DropConnect

**Family:** Training › Regularization  
**Maturity:** Specialized  
**Covers:** DropConnect, weight dropout, connection dropout

**What it does:** Randomly removes individual connections, or weights, during training instead of zeroing whole neuron activations.

**Improves:** Regularizes the weight space directly, can be interpreted as sampling from a large family of sparse subnetworks, and may improve robustness to noisy weights.

**Makes worse:** Produces irregular sparse gradients and less efficient dense GPU execution. It is also harder to combine with structured kernels and normalization than ordinary dropout.

**Pros:**
- Regularizes individual weights rather than whole units.
- Provides a different source of diversity than activation dropout.

**Cons:**
- Usually slower and more complex to implement than dropout.
- Rarely gives enough gain to justify its cost in modern large-scale training.

**Full description:** DropConnect samples a mask for each weight matrix at every training step, computing activations with a randomly pruned set of connections. Standard dropout can be seen as a special case that shares one mask across all incoming weights of a unit. The method was introduced as a general regularization framework and produced strong results on small benchmark networks, including ensemble-style approximations at inference. In practice, unstructured weight masks break the regular dense matrix multiplications that GPUs are optimized for, so the regularization benefit must be weighed against lower hardware efficiency. It remains useful conceptually and in small models, but most production systems prefer dropout, weight decay, stochastic depth, or data augmentation.

**Use it when:** You work with small or medium dense networks and want a stronger weight-level regularizer than dropout.

**Avoid it when:** Throughput matters, weights are already heavily quantized or sparse, or the model relies on optimized dense kernels.

**See also:** [Dropout](#dropout), [Stochastic Depth and DropPath](#stochastic-depth), [Noise Injection](#noise-injection).

**Sources:** Wan, Zeiler, Zhang, LeCun & Fergus, *Regularization of Neural Networks using DropConnect* (ICML 2013); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 7.

<a id="stochastic-depth"></a>
### Stochastic Depth and DropPath

**Family:** Training › Regularization  
**Maturity:** Established  
**Covers:** Stochastic Depth, DropPath, layer dropping, random depth, path dropping, survival probability

**What it does:** Randomly skips residual blocks during training. DropPath applies the same idea per example by dropping a residual branch while keeping the shortcut path.

**Improves:** Regularizes deep residual networks, reduces average training cost, and makes very deep stacks easier to optimize.

**Makes worse:** Introduces high per-step variance and gives each example a different effective depth. Irregular skipping can also reduce hardware use and complicate reproducibility.

**Pros:**
- Enables deeper networks without a proportional increase in training time.
- Acts as a strong regularizer in vision Transformers and convolutional residual networks.

**Cons:**
- Inference must use the full network or a tuned scaling rule, so training and test behavior differ.
- Drop decisions per example can make compiled or batched execution less efficient.

**Full description:** A residual block normally computes `y = x + F(x)`. Stochastic depth replaces this with `y = x + b * F(x)`, where `b` is zero with probability `p` and one otherwise. Early work used a single layer-drop decision per batch; later variants such as DropPath sample independently for each example and sometimes scale the surviving branch. The shortcut keeps information flowing even when a block is skipped, so the network behaves like an implicit ensemble of shallower paths. Inference uses the full model and may rescale activations to preserve expected magnitude. Use stochastic depth when training deep residual or Transformer stacks and when regularization or training cost matters. Keep the drop rate low for fine-tuning or small data, and verify that the inference rule matches the training rule.

**Use it when:** You train deep residual or Transformer models and want to cut training cost while adding regularization.

**Avoid it when:** You need exact per-example reproducibility, have a shallow model, or rely on kernels that cannot handle variable per-example masks cheaply.

**See also:** [Dropout](#dropout), [DropConnect](#dropconnect), [Noise Injection](#noise-injection).

**Sources:** Huang, Sun, Liu, Sedra & Weinberger, *Deep Networks with Stochastic Depth* (ECCV 2016); Larsson, Maire, Shakhnarovich & Bansal, *FractalNet* (2017).

<a id="label-smoothing"></a>
### Label Smoothing

**Family:** Training › Regularization  
**Maturity:** Established  
**Covers:** label smoothing, smoothed labels, soft target regularization

**What it does:** Replaces a one-hot target with a mixture of the true class and a uniform distribution over all classes.

**Improves:** Discourages extremely large logits, reduces overconfidence on noisy labels in some settings, and can improve generalization in image classification and speech recognition.

**Makes worse:** Distorts the true target distribution, can hurt probability calibration and negative log-likelihood, and makes outputs harder to use for knowledge distillation or uncertainty estimates.

**Pros:**
- Simple to add to a standard cross-entropy loss.
- Can make models less brittle when training labels contain some errors.

**Cons:**
- The smoothing strength adds another hyperparameter and can erase useful confidence differences.
- It teaches the model that wrong classes have equal probability, which is usually false.

**Full description:** With `K` classes and smoothing value `ε`, the target for the correct class becomes `1 - ε`, and every other class receives `ε / (K - 1)`. The cross-entropy loss then penalizes logits for growing without bound and pulls the wrong-class logits toward equal values. This can improve top-1 accuracy on benchmarks and was widely used in convolutional classifiers and speech models. However, the modified target is not the real label distribution. Research on calibration shows that label smoothing can make a model less calibrated and can harm distillation if the teacher's softened outputs are matched too literally. Use a small `ε`, evaluate log loss and calibration as well as accuracy, and avoid it when calibrated probabilities or faithful uncertainty are required.

**Use it when:** You train a classifier with noisy or hard labels and care mainly about accuracy and stability.

**Avoid it when:** You need calibrated probabilities, undistorted posteriors, or clean distillation targets.

**See also:** [Mixup](#mixup), [CutMix](#cutmix), [Adversarial Training](#adversarial-training).

**Sources:** Szegedy, Vanhoucke, Ioffe, Shlens & Wojna, *Rethinking the Inception Architecture for Computer Vision* (CVPR 2016); Müller, Kornblith & Hinton, *When Does Label Smoothing Help?* (NeurIPS 2019).

<a id="mixup"></a>
### Mixup

**Family:** Training › Data augmentation  
**Maturity:** Established  
**Covers:** mixup, mix-up augmentation, linear interpolation augmentation, manifold mixup

**What it does:** Creates a training example by taking a weighted linear combination of two inputs and their labels.

**Improves:** Encourages smoother decision boundaries, improves generalization and robustness to small corruptions, and can reduce memorization of noisy labels.

**Makes worse:** Produces synthetic inputs that may not resemble real data, can hurt tasks with discrete or structured inputs, and can blur fine-grained label distinctions.

**Pros:**
- Easy to implement and adds little inference cost.
- Works well as a regularizer in image classification and some speech and tabular settings.

**Cons:**
- Mixed labels can be wrong when both examples are valid but the interpolated input is not.
- Gains are inconsistent for text, graphs, and tasks where small input changes alter meaning.

**Full description:** Given two examples `(x_i, y_i)` and `(x_j, y_j)` and a mixing coefficient `λ` drawn from a Beta distribution, mixup trains on `x = λ x_i + (1 - λ) x_j` with target `y = λ y_i + (1 - λ) y_j`. The linear target matches the linear input, which encourages the network to behave approximately linearly between training examples. This smooths the function and can improve calibration and robustness, especially when labels are noisy. Manifold mixup applies the same mixing to hidden representations rather than raw inputs. Mixup is least convincing for text tokens and other discrete structures, where an interpolated input has no clear meaning. Tune the Beta parameter, check whether the task benefits, and keep real examples in the mix so the model still sees natural inputs.

**Use it when:** You train a continuous-input model such as an image or audio classifier and want a cheap smoothness regularizer.

**Avoid it when:** Inputs are discrete, labels are structured, or the task depends on precise local details that interpolation destroys.

**See also:** [CutMix](#cutmix), [Label Smoothing](#label-smoothing), [Data Augmentation](#data-augmentation).

**Sources:** Zhang, Cisse, Dauphin & Lopez-Paz, *mixup: Beyond Empirical Risk Minimization* (ICLR 2018); Verma et al., *Manifold Mixup* (ICML 2019).

<a id="cutmix"></a>
### CutMix

**Family:** Training › Data augmentation  
**Maturity:** Established  
**Covers:** CutMix, cut-and-mix augmentation, regional mixing

**What it does:** Cuts a rectangular region from one image and pastes it into another, then mixes the labels in proportion to the pasted area.

**Improves:** Regularizes classifiers, encourages use of local object parts, and improves localization and robustness compared with label-only mixing.

**Makes worse:** Creates spatially inconsistent images, can hide small or important objects, and depends on spatial locality that text and tabular data do not have.

**Pros:**
- Keeps real pixels and local texture instead of blending the whole image.
- Can improve both classification accuracy and object localization.

**Cons:**
- The pasted patch can remove the evidence needed for the original label.
- Mixing ratio and patch size need tuning, and gains are mainly shown in vision.

**Full description:** CutMix selects a bounding box in image `A`, replaces that region with the same region from image `B`, and sets the label to a weighted combination based on the area of each source. Unlike mixup, most pixels remain natural, so the model still sees sharp edges and textures. The cut prevents the classifier from relying on a single discriminative part because that part may belong to the other image. The original paper reported improvements over mixup and Cutout on ImageNet classification and localization. The method requires spatial structure, so it is not directly applicable to text or tabular features. The generated image may also be nonsensical, so evaluate whether the task benefits. Use it with standard image pipelines and keep augmentation strength moderate during fine-tuning.

**Use it when:** You train a vision classifier or detector and want a spatial regularizer that preserves local detail.

**Avoid it when:** The task needs the whole image context, objects are tiny and easily occluded, or inputs are not spatial.

**See also:** [Mixup](#mixup), [Random Erasing](#random-erasing), [Data Augmentation](#data-augmentation).

**Sources:** Yun, Han, Oh, Chun, Choe & Yoo, *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features* (ICCV 2019).

<a id="random-erasing"></a>
### Random Erasing

**Family:** Training › Data augmentation  
**Maturity:** Established  
**Covers:** Random Erasing, Cutout, random occlusion, random masking augmentation

**What it does:** Selects a random rectangular region of an image and fills it with random pixels, a constant value, or noise during training.

**Improves:** Reduces over-reliance on a single visible part, improves robustness to occlusion, and acts as a cheap regularizer for image classifiers.

**Makes worse:** Can erase the only evidence for a small object or a subtle medical or defect cue. It also adds random noise that may not match real test-time occlusion.

**Pros:**
- Very simple and inexpensive to add to an image pipeline.
- Encourages distributed evidence rather than one salient patch.

**Cons:**
- Randomly deleting informative regions can hurt fine-grained tasks.
- The occlusion distribution is artificial and does not guarantee robustness to real-world occlusion.

**Full description:** Random Erasing chooses an area, aspect ratio, and fill mode, then overwrites that region during training only. Cutout is a closely related version that fills a square region with a constant value. Both methods force the network to classify from the remaining evidence, which can improve generalization on datasets where objects are sometimes partly hidden. They were introduced for image classification and have been adapted to person re-identification, detection, and other vision tasks. The main risk is deleting the signal itself: a small lesion in a scan or a tiny defect on a product can disappear. Tune the erased area and probability, avoid erasing during validation, and test on real occlusion if robustness is the goal.

**Use it when:** You train a vision model on data where objects can be partly occluded or where you want a cheap regularizer.

**Avoid it when:** The decisive cue is small, localized, or rare, or the task is not spatial.

**See also:** [CutMix](#cutmix), [Data Augmentation](#data-augmentation), [Noise Injection](#noise-injection).

**Sources:** Zhong, Zheng, Kang, Li & Yang, *Random Erasing Data Augmentation* (AAAI 2020); DeVries & Taylor, *Improved Regularization of Convolutional Neural Networks with Cutout* (2017).

<a id="data-augmentation"></a>
### Data Augmentation

**Family:** Training › Data and regularization  
**Maturity:** Established  
**Covers:** data augmentation, augmentation policy, AutoAugment, RandAugment, label-preserving transformations

**What it does:** Applies transformations to training inputs that should preserve the label, such as crops, flips, color changes, noise, or time shifts.

**Improves:** Expands the effective dataset, teaches invariance to nuisance variation, and often improves accuracy and robustness when data is limited.

**Makes worse:** Can change the label without anyone noticing, introduce unrealistic artifacts, and add CPU and storage cost. Excessive augmentation also slows convergence and can hurt clean accuracy.

**Pros:**
- Cheap way to improve generalization without collecting new labeled data.
- Policies can be tuned automatically for a dataset or domain.

**Cons:**
- Every augmentation encodes an assumption about which changes are safe.
- Learned policies can overfit the validation benchmark or create unrealistic samples.

**Full description:** Data augmentation defines a set of transformations that preserve task semantics, then samples them during training. In vision, common operations are random resized crops, horizontal flips, color jitter, rotation, and erasing. In audio they include time masking and pitch shifts; in time series, jittering and scaling. AutoAugment searches for a policy, while RandAugment reduces the search to two hyperparameters. The key issue is label preservation: a horizontal flip is safe for a general object classifier but wrong for reading text or distinguishing left and right anatomy. Strong augmentation acts as a regularizer and can compensate for small datasets, yet it can also erase subtle cues. Start from domain-appropriate transforms, measure clean and shifted validation performance, and avoid augmentation that creates impossible inputs.

**Use it when:** You have limited labeled data or want a model to ignore known nuisance variation.

**Avoid it when:** Transformations can change the label, the domain has strict physical constraints, or you fine-tune a very large pretrained model with little data.

**See also:** [Mixup](#mixup), [CutMix](#cutmix), [Random Erasing](#random-erasing).

**Sources:** Shorten & Khoshgoftaar, *A Survey on Image Data Augmentation for Deep Learning* (2019); Cubuk, Zoph, Shlens & Le, *RandAugment* (2019); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 7.

<a id="adversarial-training"></a>
### Adversarial Training

**Family:** Training › Robustness  
**Maturity:** Established  
**Covers:** adversarial training, adversarial example training, PGD training, FGSM training, robust optimization

**What it does:** Generates small input perturbations that make the current model fail, then trains the model on those perturbed examples.

**Improves:** Robustness against worst-case perturbations within a chosen threat model, and sometimes general smoothness and margin quality.

**Makes worse:** Increases training cost because each step needs an inner attack loop, usually lowers clean accuracy, and can overfit to the specific attack used.

**Pros:**
- One of the few methods with strong empirical robustness to bounded-norm attacks.
- Makes the model's decision boundary less sensitive to small input changes when tuned well.

**Cons:**
- Robustness often transfers poorly to attacks outside the training threat model.
- The extra forward and backward passes can multiply training time several-fold.

**Full description:** Adversarial training solves a min-max problem: find a small perturbation `δ` within a norm ball that maximizes the loss, then update the weights to reduce the loss on `x + δ`. Fast Gradient Sign Method training uses one gradient step to make the attack cheap; projected gradient descent training uses several steps and is stronger. Madry and colleagues popularized the view of adversarial training as robust optimization. The method works, but robustness is narrow: a model trained against small L-infinity perturbations may still fail under rotation, blur, or natural distribution shift. It also tends to reduce accuracy on clean inputs and can overfit to the attack budget. Use it when the threat model is explicit, evaluate against held-out attacks, and budget for the extra compute.

**Use it when:** Your deployment faces deliberate bounded perturbations and you can afford a stronger, slower training loop.

**Avoid it when:** The threat is ordinary distribution shift, or the cost cannot be justified by a precise security requirement.

**See also:** [Noise Injection](#noise-injection), [Data Augmentation](#data-augmentation), [Label Smoothing](#label-smoothing).

**Sources:** Goodfellow, Shlens & Szegedy, *Explaining and Harnessing Adversarial Examples* (ICLR 2015); Madry, Makelov, Schmidt, Tsipras & Vladu, *Towards Deep Learning Models Resistant to Adversarial Attacks* (ICLR 2018).

<a id="noise-injection"></a>
### Noise Injection

**Family:** Training › Regularization  
**Maturity:** Established  
**Covers:** noise injection, input noise, activation noise, weight noise, gradient noise injection

**What it does:** Adds random noise to inputs, activations, weights, or gradients during training to change the optimization and robustness landscape.

**Improves:** Acts as a regularizer, encourages smoother and more robust representations, and can improve exploration or escape sharp local minima.

**Makes worse:** Adds variance, can slow convergence, and makes learning rate and noise scale harder to tune. Noise is not privacy protection unless applied through a calibrated privacy mechanism.

**Pros:**
- Simple to implement in data loaders, layers, or optimizer steps.
- Can improve robustness to sensor noise and small input corruption.

**Cons:**
- Too much noise erases signal and destabilizes training.
- Different noise locations have different effects, so the design is empirical.

**Full description:** Noise injection can happen at several places. Input noise simulates measurement error and is related to Tikhonov regularization. Activation noise, including Dropout, prevents units from relying on exact values. Weight noise perturbs parameters during training or evaluation, which can improve robustness to quantization and hardware error. Gradient noise adds decaying randomness to updates, which sometimes helps very deep networks train. The noise distribution and schedule matter: Gaussian input noise with the wrong scale can make a clean task harder than necessary, and gradient noise is not the same as differential privacy. Start with a small input-noise level, measure clean validation performance, and anneal the noise if early exploration helps but later precision is needed.

**Use it when:** You want a cheap robustness regularizer or train in a noisy sensing environment.

**Avoid it when:** Clean accuracy is already fragile, the noise model is unknown, or the goal is formal privacy.

**See also:** [Dropout](#dropout), [Adversarial Training](#adversarial-training), [Data Augmentation](#data-augmentation).

**Sources:** Bishop, *Training with Noise is Equivalent to Tikhonov Regularization* (1995); Neelakantan et al., *Adding Gradient Noise Improves Learning for Very Deep Networks* (2015).

<a id="snapshot-ensemble"></a>
### Snapshot Ensemble

**Family:** Training › Regularization  
**Maturity:** Specialized  
**Covers:** Snapshot Ensemble, snapshot ensembling, cyclic annealing snapshots

**What it does:** Trains one model with a cyclic learning-rate schedule and saves the weights at the bottom of each cycle as separate ensemble members.

**Improves:** Produces an ensemble from one training run, improves accuracy and uncertainty at little extra training cost, and encourages exploration between cycles.

**Makes worse:** Increases inference cost because several snapshots must be evaluated, and the members are correlated because they come from one trajectory.

**Pros:**
- Avoids the cost of training several independent models from scratch.
- Uses sharp learning-rate drops to move the model into different nearby minima.

**Cons:**
- Needs careful cycle length and learning-rate tuning to produce diverse snapshots.
- Ensemble size multiplies inference latency and memory unless the snapshots are distilled.

**Full description:** Snapshot ensembling combines cyclic cosine annealing with checkpoint collection. The learning rate rises to a high value to move the model out of a current minimum, then falls to a low value so the model settles into another one. Each cycle end contributes a snapshot, and predictions average over all snapshots. The original work reported accuracy competitive with deep ensembles at a fraction of the training cost. The catch is correlation: snapshots from one run share data order and initialization, so they are usually less diverse than independently trained models. Use it when training budget is tight and a small inference overhead is acceptable. Check that the cycle schedule actually explores different minima, and evaluate the whole ensemble on calibration and latency.

**Use it when:** You can train one model but want some of the benefit of an ensemble within a fixed training budget.

**Avoid it when:** Inference memory or latency is tightly constrained, or training time is too short for several cycles.

**See also:** [Weight Decay](#weight-decay), [Dropout](#dropout), [Test-Time Augmentation](#test-time-augmentation).

**Sources:** Huang, Li, Pleiss, Liu & Weinberger, *Snapshot Ensembles: Train 1, get M for free* (ICLR 2017); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 7.

<a id="test-time-augmentation"></a>
### Test-Time Augmentation

**Family:** Training › Evaluation and robustness  
**Maturity:** Established  
**Covers:** Test-Time Augmentation, TTA, test-time ensembling, multi-crop evaluation

**What it does:** Applies several label-preserving transformations to each test input, runs the model on all of them, and combines the predictions.

**Improves:** Reduces prediction variance, often improves accuracy and robustness to small shifts, and gives a simple uncertainty signal from disagreement.

**Makes worse:** Multiplies inference time and compute by the number of views. It can also amplify a shared model bias because all views use the same weights.

**Pros:**
- Requires no retraining and can help immediately on vision and audio tasks.
- Predicted disagreement across views is a useful diagnostic.

**Cons:**
- Serving cost scales linearly with the number of augmentations.
- Gains disappear or reverse if transformations change the label or test inputs are far from the training distribution.

**Full description:** Test-time augmentation runs the model on several transformed versions of the same input, such as original, flipped, cropped, or lightly shifted views, then averages logits or votes. It was developed for vision and also appears in audio and time-series validation. The method is related to ensembling but varies the input rather than the parameters. It can improve accuracy on small datasets and exposes cases where predictions are unstable under harmless changes. The obvious cost is inference throughput, and the approach is most useful when latency is less important than accuracy. It does not add new information; if every view shares the same fatal blind spot, averaging will not fix it. Choose transforms that preserve semantics, average in probability or logit space, and calibrate the combined output rather than assuming it is well calibrated.

**Use it when:** You need a small accuracy or robustness boost at inference and can afford several forward passes.

**Avoid it when:** Latency is strict, transformations can alter semantics, or the base model is already unstable in ways TTA would hide.

**See also:** [Data Augmentation](#data-augmentation), [Snapshot Ensemble](#snapshot-ensemble), [Noise Injection](#noise-injection).

**Sources:** Moshkov et al., *Test-time augmentation for deep learning-based cell segmentation on microscopy images* (2020); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 7.

## Pretraining, fine-tuning, adaptation, and alignment

<a id="pretraining"></a>
### Pretraining

**Family:** Training › Training stages  
**Maturity:** Established  
**Covers:** pretraining, base-model pretraining, self-supervised pretraining, foundation-model pretraining

**What it does:** Trains a model on a large, broad corpus with a self-supervised or weakly supervised objective before any task-specific adaptation.

**Improves:** Learns general representations, language, visual, or multimodal structure that transfer to many downstream tasks with much less labeled data.

**Makes worse:** Costs enormous compute and data, bakes in corpus noise and bias, and creates a model that is hard to inspect, steer, or evaluate before adaptation.

**Pros:**
- Produces a reusable foundation that can be fine-tuned or prompted for many tasks.
- Amortizes data and compute cost across many downstream applications.

**Cons:**
- The pretraining objective is only a proxy for useful behavior.
- Data quality, licensing, duplication, and safety problems become expensive to fix later.

**Full description:** Pretraining optimizes a model on a broad objective such as next-token prediction, masked-token prediction, contrastive matching, or image reconstruction. The model learns statistical structure from far more data than a single downstream task could supply. Pretraining is usually the largest training stage by compute, and its results depend on data mixture, tokenizer, architecture, optimizer, and scale. After pretraining, the model is a base model: it can complete patterns but does not reliably follow instructions or respect safety policy. The objective shapes what is easy to learn. For example, a causal language-model objective teaches next-token prediction, not truthfulness or tool use. Pretraining data should be deduplicated, filtered, documented, and checked against evaluation sets. Adaptation stages such as instruction tuning and preference learning are needed to turn the base model into a useful assistant.

**Use it when:** You need broad capabilities that transfer across tasks, or you are building a foundation model for many downstream uses.

**Avoid it when:** A single narrow task has enough labeled data for supervised training, or you cannot curate and operate a very large training pipeline.

**See also:** [Continued Pretraining](#continued-pretraining), [Supervised Fine-Tuning (SFT)](#supervised-fine-tuning), [Full Fine-Tuning](#full-fine-tuning).

**Sources:** Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapter 8; Bommasani et al., *On the Opportunities and Risks of Foundation Models* (2021).

<a id="continued-pretraining"></a>
### Continued Pretraining

**Family:** Training › Training stages  
**Maturity:** Established  
**Covers:** continued pretraining, continual pretraining, domain-adaptive pretraining, mid-training

**What it does:** Resumes pretraining on additional domain, language, or updated data before task-specific fine-tuning.

**Improves:** Adds domain knowledge, new vocabulary or languages, and fresher information at much lower cost than training from scratch.

**Makes worse:** Can cause catastrophic forgetting, shift the model away from its original safety tuning, and introduce new data contamination or licensing problems.

**Pros:**
- Reuses an existing base model and its general capabilities.
- Can adapt style, vocabulary, and domain facts before supervised fine-tuning.

**Cons:**
- Requires careful mixing of old and new data to avoid regressions.
- Needs a new evaluation pass because prior safety and quality guarantees may no longer hold.

**Full description:** Continued pretraining takes a trained model and runs more self-supervised optimization on a targeted corpus, such as clinical notes, code, a new language, or a fresh snapshot of a knowledge base. It is often called domain-adaptive pretraining; when used between pretraining and final tuning, it is also called mid-training. The extra stage can be far cheaper than pretraining from random initialization and can improve domain accuracy and tokenization coverage. The risk is drift: the model may forget general capabilities, overfit narrow text, or lose the instruction-following and refusal behavior installed earlier. Mix in a replay sample of original data, monitor both target-domain and general benchmarks, and re-run safety evaluations. Record the data cutoff, mixture, and optimizer settings so future audits can reproduce the change.

**Use it when:** You have a large unlabeled domain corpus and need knowledge or vocabulary that the base model lacks.

**Avoid it when:** The corpus is small, noisy, or legally unclear, or when a small retrieval or adapter update would solve the problem.

**See also:** [Pretraining](#pretraining), [Domain Adaptation and Transfer Learning](#domain-adaptation-and-transfer-learning), [Full Fine-Tuning](#full-fine-tuning).

**Sources:** Gururangan et al., *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks* (ACL 2020); Bommasani et al., *On the Opportunities and Risks of Foundation Models* (2021).

<a id="supervised-fine-tuning"></a>
### Supervised Fine-Tuning (SFT)

**Family:** Training › Fine-tuning  
**Maturity:** Established  
**Covers:** Supervised Fine-Tuning, SFT, supervised finetuning, behavior cloning on demonstrations, response fine-tuning

**What it does:** Continues training a pretrained model on input-output demonstrations with a supervised loss, usually next-token cross-entropy for language models.

**Improves:** Teaches task formats, response style, tool syntax, and specific input-output behavior with far fewer examples than pretraining.

**Makes worse:** Narrows the model toward demonstration patterns, can overfit small datasets, and can erase some general ability or safety behavior from the base model.

**Pros:**
- Direct and reliable way to teach a format or task using examples.
- Requires much less compute than pretraining and works with modest datasets.

**Cons:**
- The model imitates surface patterns and may fail outside the demonstration distribution.
- Loss is measured on teacher-forced tokens, not on the model's own multi-step generations.

**Full description:** SFT trains the model to predict each target token given the input and previous target tokens. For an instruction-following model, the training example might contain a system prompt, user message, and desired assistant reply; loss is usually applied only to the reply tokens. This lets a pretrained base model learn when to answer, refuse, call a tool, or follow a format. SFT is simple but has limits. If the training data is narrow, the model can become narrow. If demonstrations contain errors or a single house style, those are learned too. The teacher-forcing objective also differs from generation, where the model consumes its own earlier outputs and mistakes can accumulate. Use high-quality, diverse examples, hold out realistic prompts, and combine SFT with preference or verifier feedback when correctness matters beyond imitation.

**Use it when:** You need to teach a task, response format, or tool protocol from demonstration data.

**Avoid it when:** You only have a tiny set of low-quality examples, or you need skills that demonstrations do not show.

**See also:** [Instruction Tuning](#instruction-tuning), [Full Fine-Tuning](#full-fine-tuning), [Reward Modeling](#reward-modeling).

**Sources:** Ouyang et al., *Training language models to follow instructions with human feedback* (NeurIPS 2022); Devlin, Chang, Lee & Toutanova, *BERT* (NAACL 2019).

<a id="instruction-tuning"></a>
### Instruction Tuning

**Family:** Training › Alignment and adaptation  
**Maturity:** Established  
**Covers:** instruction tuning, instruction finetuning, instruction-following tuning, multi-task prompted fine-tuning, FLAN-style tuning

**What it does:** Fine-tunes a pretrained model on many tasks phrased as natural-language instructions and desired responses.

**Improves:** Zero-shot and few-shot instruction following, multi-task generalization, and the ability to use a single conversational interface across tasks.

**Makes worse:** Can homogenize output style, amplify annotator preferences, and degrade performance on tasks that are under-represented in the instruction mix.

**Pros:**
- Turns a raw next-token model into a usable assistant with thousands rather than millions of examples.
- Can mix many tasks and formats in one model.

**Cons:**
- Data quality and diversity dominate results, and synthetic instruction data can magnify errors.
- A model may learn to sound helpful while still being wrong, which is harder to detect.

**Full description:** Instruction tuning trains on examples such as "Summarize this text" followed by a summary, or "Classify the sentiment" followed by a label. FLAN showed that fine-tuning on many tasks rephrased as instructions improves zero-shot generalization to unseen tasks. Later systems added large synthetic datasets, chat templates, and multi-turn conversations. The method teaches the mapping from an instruction to a response format and task family, but it does not reliably teach truthfulness or safety. Poorly balanced mixtures can make the model overuse one style or answer every prompt as a chat reply. Evaluate by task family, check for benchmark contamination in the instruction set, and combine with preference optimization, retrieval, and tooling when factual accuracy or complex behavior matters.

**Use it when:** You want a model to follow natural-language instructions across several tasks or to operate as a chat assistant.

**Avoid it when:** Your task is narrow and a direct task-specific fine-tune is cheaper, or the instruction data cannot be audited.

**See also:** [Supervised Fine-Tuning (SFT)](#supervised-fine-tuning), [RLHF](#rlhf), [Constitutional AI](#constitutional-ai).

**Sources:** Wei et al., *Finetuned Language Models Are Zero-Shot Learners* (ICLR 2022); Ouyang et al., *Training language models to follow instructions with human feedback* (NeurIPS 2022); Wang et al., *Self-Instruct* (2023).

<a id="domain-adaptation-and-transfer-learning"></a>
### Domain Adaptation and Transfer Learning

**Family:** Training › Adaptation  
**Maturity:** Established  
**Covers:** domain adaptation, transfer learning, domain shift adaptation, source-to-target transfer, fine-tuning transfer

**What it does:** Reuses knowledge from a source model or dataset to improve performance on a related target domain or task.

**Improves:** Reduces labeled-data needs, speeds up training, and lets a general model handle specialized data with modest additional data.

**Makes worse:** Can cause negative transfer when source and target conflict, carry source biases into the target, and fail when the real shift is not represented in the adaptation data.

**Pros:**
- Often the cheapest route from a general model to a practical domain model.
- Works with fine-tuning, feature reuse, adapters, and data reweighting.

**Cons:**
- Similar-looking domains can differ in labels or costs, so visual similarity is not enough.
- Evaluation on the target distribution is essential and often harder than training.

**Full description:** Transfer learning carries representations or parameters from a source task to a target task. Domain adaptation is the special case where the task is similar but the input distribution changes, such as different hospitals, cameras, dialects, or seasons. Methods include fine-tuning all or some layers, training adapters, reweighting source examples, aligning feature distributions, and adding target-domain data. Transfer is not automatic: if the source task learns shortcuts that do not hold in the target, adaptation can make the model worse. That failure is called negative transfer. Before adapting, measure the source model on target data, inspect label and covariate shift, and keep a target validation set that reflects deployment. Cheap adaptation such as LoRA or last-layer tuning is a good first step; escalate to full fine-tuning only when the gap justifies the cost.

**Use it when:** You have a pretrained or source-domain model and a related target task with limited labels.

**Avoid it when:** Source and target labels conflict, target data is unavailable, or the model is already trained on the target distribution.

**See also:** [Continued Pretraining](#continued-pretraining), [Supervised Fine-Tuning (SFT)](#supervised-fine-tuning), [Parameter-Efficient Fine-Tuning (PEFT)](#parameter-efficient-fine-tuning).

**Sources:** Pan & Yang, *A Survey on Transfer Learning* (IEEE TKDE 2010); Zhuang et al., *A Comprehensive Survey on Transfer Learning* (2020).

<a id="full-fine-tuning"></a>
### Full Fine-Tuning

**Family:** Training › Fine-tuning  
**Maturity:** Established  
**Covers:** full fine-tuning, full-parameter fine-tuning, end-to-end fine-tuning, complete model tuning

**What it does:** Updates all or nearly all parameters of a pretrained model on a target dataset with a supervised or preference objective.

**Improves:** Gives the model the most capacity to adapt to a new domain, task, or behavior, and often reaches the best target accuracy when data and compute are sufficient.

**Makes worse:** Uses large amounts of accelerator memory for weights, gradients, and optimizer state, creates a full model copy per task, and risks forgetting general capabilities or overfitting small data.

**Pros:**
- No low-rank or adapter bottleneck limits what the model can learn.
- Simple to deploy because the result is one ordinary set of weights.

**Cons:**
- Training and storage costs grow with every parameter and every fine-tuned copy.
- Small or narrow datasets can erode general ability and safety behavior.

**Full description:** Full fine-tuning continues backpropagation through every layer. For a language model with billions of parameters, the optimizer state and gradients can make training memory several times the size of the stored weights. Mixed precision, gradient checkpointing, sharding, and offloading reduce that burden but do not remove it. Full tuning is appropriate when the target behavior requires broad change, when enough high-quality data exists, and when serving only one specialized model. It is often compared with parameter-efficient methods, which freeze most weights. Full tuning can win on hard domain shifts, but it is easier to catastrophically forget and harder to serve many variants. Use a low learning rate, monitor general benchmarks, and keep a replay set or strong regularization when preserving prior abilities matters.

**Use it when:** You need maximum adaptation capacity, have sufficient data and compute, and can keep a full copy of the model.

**Avoid it when:** You must serve many tasks from one base model, train on a single GPU, or adapt from a small dataset that risks overfitting.

**See also:** [Parameter-Efficient Fine-Tuning (PEFT)](#parameter-efficient-fine-tuning), [LoRA](#lora), [Continued Pretraining](#continued-pretraining).

**Sources:** Devlin, Chang, Lee & Toutanova, *BERT* (NAACL 2019); Howard & Ruder, *Universal Language Model Fine-tuning for Text Classification* (ACL 2018).

<a id="parameter-efficient-fine-tuning"></a>
### Parameter-Efficient Fine-Tuning (PEFT)

**Family:** Training › Fine-tuning  
**Maturity:** Established  
**Covers:** Parameter-Efficient Fine-Tuning, PEFT, parameter-efficient adaptation, selective fine-tuning, additive fine-tuning, reparameterized fine-tuning

**What it does:** Adapts a frozen or mostly frozen pretrained model by training a small set of new weights, selected parameters, or learned prompts.

**Improves:** Cuts training memory and storage, allows many task-specific adapters for one base model, and reduces catastrophic forgetting compared with updating every weight.

**Makes worse:** Limits adaptation capacity, can add inference latency unless adapters are merged, and introduces more variants and hyperparameters to manage.

**Pros:**
- Makes fine-tuning feasible on consumer hardware and for many tasks at once.
- Keeps one shared base model and small, swappable task artifacts.

**Cons:**
- Low-rank, prompt, or bias-only methods may not close the gap on large domain shifts.
- Serving many adapters requires batching, routing, or merging support and careful version control.

**Full description:** PEFT is an umbrella for methods that avoid updating every parameter. Selective methods train a subset of existing weights, such as biases or normalization terms. Additive methods insert small trainable modules, such as adapters or LoRA matrices, while freezing the base. Reparameterized and prompt methods learn compact vectors or prefixes that steer the frozen model. The main benefits are memory, storage, and modularity. The main limits are capacity and deployment complexity: an adapter that helps one task may interfere with another, and an unmerged adapter adds operations during inference. Choose the smallest method that meets the quality target, measure both target and general performance, and verify that adapters can be merged, batched, or swapped cleanly in the serving stack.

**Use it when:** You need many task variants, have limited training memory, or want to preserve a shared base model.

**Avoid it when:** The target behavior needs deep representation change and a low-rank or prompt method cannot reach the required quality.

**See also:** [Adapter Layers](#adapter-layers), [LoRA](#lora), [Prefix Tuning](#prefix-tuning), [Full Fine-Tuning](#full-fine-tuning).

**Sources:** Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (ICML 2019); Ding et al., *Parameter-Efficient Fine-Tuning of Large-Scale Pre-trained Language Models* (2023).

<a id="adapter-layers"></a>
### Adapter Layers

**Family:** Training › Parameter-efficient adaptation  
**Maturity:** Established  
**Covers:** Adapter Layer, bottleneck adapter, adapter modules, task adapters, AdapterFusion, adapter composition

**What it does:** Inserts small trainable bottleneck modules after selected Transformer sublayers while keeping the pretrained backbone frozen.

**Improves:** Adds task-specific capacity with far fewer parameters than full fine-tuning, and supports modular task adapters that can be composed or selected at inference.

**Makes worse:** Adds extra layers and latency to the forward pass, adds adapter-management complexity, and offers less capacity than full tuning on large domain shifts.

**Pros:**
- One frozen backbone can support many independently stored task adapters.
- Adapters are straightforward to add to Transformer blocks and easy to isolate per task.

**Cons:**
- Sequential depth increases inference time unless adapters are merged or batched efficiently.
- Multiple adapters can interfere, requiring fusion or routing logic such as AdapterFusion.

**Full description:** A classic adapter projects the hidden state down to a small bottleneck, applies a non-linearity, and projects back to the original width. A residual connection keeps the frozen model's signal intact. Adapters can be placed after attention and feed-forward sublayers, and only their parameters are trained. AdapterFusion adds a learned composition step that combines several task adapters without retraining the backbone. The approach is modular and storage-efficient, and it can reduce forgetting because the backbone stays fixed. The main engineering cost is the extra depth per forward pass and the need to store, version, load, and sometimes combine many small modules. For high-throughput serving, adapters may be merged into the base or served through multi-adapter batching. Measure target quality, latency, and interference between adapters before choosing them over LoRA or full tuning.

**Use it when:** You want modular task adaptation on a frozen Transformer and can handle a small inference overhead or merge adapters later.

**Avoid it when:** Latency is strict and adapters cannot be merged, or the domain shift needs broader weight updates.

**See also:** [Parameter-Efficient Fine-Tuning (PEFT)](#parameter-efficient-fine-tuning), [LoRA](#lora), [BitFit](#bitfit).

**Sources:** Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (ICML 2019); Pfeiffer et al., *AdapterFusion: Non-Destructive Task Composition for Transfer Learning* (EACL 2021).

<a id="lora"></a>
### LoRA

**Family:** Training › Parameter-efficient adaptation  
**Maturity:** Established  
**Covers:** LoRA, Low-Rank Adaptation, low-rank adaptation, rank-decomposed weight updates, LoRA scaling

**What it does:** Freezes the base weight matrix and learns a low-rank update made from two smaller matrices whose product is added to the weight.

**Improves:** Greatly reduces trainable parameters and optimizer memory, allows many adapters to share one base model, and can be merged into the base for zero added inference latency.

**Makes worse:** Limits updates to a low-rank subspace, can lag full fine-tuning on tasks that need broad weight changes, and complicates merging, quantization, and multi-adapter serving.

**Pros:**
- Trains only a small fraction of parameters while often matching full fine-tuning on common tasks.
- The learned update can be folded into the frozen weights for normal inference.

**Cons:**
- Rank and scaling are sensitive hyperparameters, and gains vary by layer and task.
- Merging several adapters can cause interference or precision loss, especially with quantized bases.

**Full description:** For a frozen weight `W`, LoRA learns `ΔW = (α / r) * B A`, where `A` and `B` have a small inner rank `r`. During training, gradients flow through the low-rank path; at inference, the update can be added to `W` so the architecture is unchanged. Applying LoRA to attention query and value projections is common, and many implementations also adapt key, output, and feed-forward matrices. The method is attractive because storage per task is small and the pretrained model remains untouched. However, a low-rank update cannot express every possible weight change, and results depend on rank, target modules, learning rate, and data. Serving many LoRAs through one base requires batched kernels or adapter routing. Multi-task serving also needs tests for interference. Use LoRA as a strong default for limited-memory adaptation, then compare against full tuning on the actual task.

**Use it when:** You want cheap, modular fine-tuning and the target task does not require a complete rewrite of the base model.

**Avoid it when:** Very large behavior change is needed, the serving stack cannot merge or batch adapters, or strict numerical parity with full tuning is required.

**See also:** [QLoRA](#qlora), [DoRA](#dora), [AdaLoRA](#adalora), [Adapter Layers](#adapter-layers).

**Sources:** Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021; ICLR 2022); Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (ICML 2019).

<a id="qlora"></a>
### QLoRA

**Family:** Training › Parameter-efficient adaptation  
**Maturity:** Established  
**Covers:** QLoRA, quantized LoRA, 4-bit LoRA fine-tuning, NF4-base LoRA

**What it does:** Keeps the frozen base model in low-bit quantized storage, typically 4-bit NormalFloat, and trains LoRA adapters on top of dequantized computations.

**Improves:** Slashes memory use enough to fine-tune large models on a single GPU, while retaining much of LoRA's parameter efficiency and quality.

**Makes worse:** Adds quantization error, introduces dequantization overhead, and can lose more quality on small models or tasks that are sensitive to weight precision.

**Pros:**
- Makes large-model fine-tuning accessible on much smaller hardware budgets.
- Combines 4-bit base storage, double quantization, and paged optimizer state in one recipe.

**Cons:**
- The adapter is trained against quantized weights, so merging and later inference need careful format handling.
- Speed and quality depend heavily on kernel and framework support.

**Full description:** QLoRA stores the frozen base weights in 4-bit NormalFloat (NF4), a format designed for roughly normally distributed weights. Double quantization compresses the quantization constants themselves, and paged optimizers move optimizer state to CPU memory when GPU memory spikes. During forward and backward passes, blocks are dequantized for computation while the LoRA adapters remain in higher precision. This made fine-tuning very large language models practical on a single high-memory GPU. The trade-off is accuracy: 4-bit storage introduces error, and the effective quality depends on model size, calibration, and the task. It also complicates deployment because the merged result may not match a full-precision base exactly. Evaluate target quality against a full-precision LoRA baseline, use the intended kernel stack, and document the base quantization format alongside the adapter.

**Use it when:** You must fine-tune a large model with a small memory budget and can accept small quantization trade-offs.

**Avoid it when:** The task is precision-sensitive, the serving stack cannot reproduce the quantized base, or a small model already fits in memory with standard LoRA.

**See also:** [LoRA](#lora), [Parameter-Efficient Fine-Tuning (PEFT)](#parameter-efficient-fine-tuning), [Full Fine-Tuning](#full-fine-tuning).

**Sources:** Dettmers, Pagnoni, Holtzman & Zettlemoyer, *QLoRA: Efficient Finetuning of Quantized LLMs* (NeurIPS 2023); Hu et al., *LoRA* (2021).

<a id="dora"></a>
### DoRA

**Family:** Training › Parameter-efficient adaptation  
**Maturity:** Specialized  
**Covers:** DoRA, Weight-Decomposed Low-Rank Adaptation, magnitude-direction decomposition

**What it does:** Splits each weight matrix into a learnable magnitude vector and a direction matrix, then applies a LoRA-style low-rank update to the direction.

**Improves:** Gives low-rank fine-tuning more freedom than plain LoRA, often improving accuracy at small ranks while keeping parameter counts low.

**Makes worse:** Adds computation and implementation complexity during training, and the decomposition and merge steps add more room for configuration mistakes.

**Pros:**
- Improves the quality-versus-rank trade-off in many LoRA-style fine-tuning tasks.
- Still produces a compact adapter that can be stored and shared.

**Cons:**
- Training is somewhat more expensive than LoRA because of the magnitude and normalization operations.
- Tooling and quantized-serving support can lag behind plain LoRA.

**Full description:** Weight decomposition observes that full fine-tuning changes weight magnitude and direction in patterns that standard LoRA struggles to reproduce. DoRA represents a frozen base weight as a magnitude vector times a normalized direction matrix, then trains both the magnitude and a low-rank directional update. The method was introduced as an improvement to LoRA and reported better results across several language and vision tasks, especially at low rank. It does not remove the fundamental capacity limit of low-rank adaptation; it changes how the budget is spent. The practical costs are extra operations during training, additional hyperparameters, and more complicated merging or quantization. Use DoRA when plain LoRA underfits at the rank you can afford, and compare on target tasks rather than assuming the improvement transfers to every model.

**Use it when:** Plain LoRA underperforms at a small rank and you can afford a modest increase in training complexity.

**Avoid it when:** Your tooling only supports standard LoRA, or training throughput is the dominant constraint.

**See also:** [LoRA](#lora), [QLoRA](#qlora), [AdaLoRA](#adalora).

**Sources:** Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation* (ICML 2024); Hu et al., *LoRA* (2021).

<a id="adalora"></a>
### AdaLoRA

**Family:** Training › Parameter-efficient adaptation  
**Maturity:** Specialized  
**Covers:** AdaLoRA, Adaptive Budget Allocation for LoRA, adaptive-rank adaptation, SVD-based rank allocation

**What it does:** Gives different Transformer modules different LoRA ranks and reallocates the rank budget during training based on estimated importance.

**Improves:** Uses a fixed parameter budget more efficiently, often improving quality over uniform-rank LoRA on tasks where some layers matter more than others.

**Makes worse:** Adds a more complex training procedure, importance-estimation overhead, and irregular adapter shapes that can complicate batching and deployment.

**Pros:**
- Avoids spending the same rank on every projection when modules have unequal importance.
- Can prune unnecessary rank during training instead of fixing it in advance.

**Cons:**
- Rank-allocation heuristics add hyperparameters and can be sensitive to calibration data.
- Non-uniform adapter shapes are harder to pack and optimize than standard LoRA.

**Full description:** Standard LoRA uses the same rank for every adapted weight matrix. AdaLoRA starts with a larger budget and scores the importance of singular directions using a sensitivity-aware measure, then prunes low-importance directions and reallocates the budget to modules that need it. The parameterization is close to a singular-value decomposition, with a penalty that pushes some singular values toward zero. This can improve performance under a fixed parameter count and gives insight into which layers are most sensitive to adaptation. The costs are algorithmic complexity, sensitivity to the calibration objective, and practical serving issues when every layer has a different adapter shape. Use it when parameter budget is tight and you can retune, or when layer-wise adaptation patterns are part of the research question. Otherwise, plain LoRA with a reasonable rank is easier to operate.

**Use it when:** You need better quality at a fixed adapter budget and can manage adaptive-rank training and deployment.

**Avoid it when:** You want the simplest serving format or your framework cannot efficiently handle layer-varying ranks.

**See also:** [LoRA](#lora), [DoRA](#dora), [Parameter-Efficient Fine-Tuning (PEFT)](#parameter-efficient-fine-tuning).

**Sources:** Zhang et al., *AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning* (ICLR 2023); Hu et al., *LoRA* (2021).

<a id="ia3"></a>
### IA3

**Family:** Training › Parameter-efficient adaptation  
**Maturity:** Specialized  
**Covers:** IA3, Infused Adapter by Inhibiting and Amplifying Inner Activations, learned rescaling vectors, activation rescaling

**What it does:** Learns small vectors that rescale keys, values, and feed-forward activations inside a frozen Transformer.

**Improves:** Adapts a model with very few parameters, adds almost no inference latency, and can be strong for few-shot or modest domain adaptation.

**Makes worse:** Offers less expressive power than LoRA or full tuning, can underfit large domain shifts, and depends on where the scaling vectors are inserted.

**Pros:**
- Extremely compact, with one vector per targeted activation rather than a matrix update.
- Easily merged into the base computation by rescaling weights or activations.

**Cons:**
- Rescaling existing features cannot create wholly new feature directions.
- Fewer knobs means less capacity when the target task differs strongly from pretraining.

**Full description:** IA3 multiplies selected activations by learned vectors. In the original formulation, separate vectors rescale the keys and values in self-attention and the intermediate activations of the feed-forward network. Because these are elementwise scales, the method introduces far fewer trainable parameters than LoRA and does not add a sequential bottleneck. The original paper presented it as a cheap, strong alternative to in-context learning and other PEFT methods for few-shot tasks. The limitation follows directly from the mechanism: it can amplify or suppress existing features, but it cannot easily learn a new transformation. Performance varies by model and task. Use it when memory, storage, or latency budgets are extremely tight and the adaptation is mostly a change in emphasis; compare with LoRA and full tuning when the domain shift is large.

**Use it when:** You need an extremely small, low-latency adapter for modest task or style adaptation.

**Avoid it when:** The model must learn substantially new features or behavior, or when simple rescaling cannot fix the mismatch.

**See also:** [LoRA](#lora), [BitFit](#bitfit), [Prefix Tuning](#prefix-tuning).

**Sources:** Liu et al., *Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning* (NeurIPS 2022); Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (ICML 2019).

<a id="prefix-tuning"></a>
### Prefix Tuning

**Family:** Training › Parameter-efficient adaptation  
**Maturity:** Specialized  
**Covers:** Prefix Tuning, prefix-tuning, learned prefixes, layer-wise prefix vectors

**What it does:** Prepends a short sequence of trainable vectors to the keys and values at each Transformer layer while keeping the model weights frozen.

**Improves:** Steers generation with far fewer trainable parameters than full fine-tuning and can adapt style, task behavior, or control signals more deeply than an input-only prompt.

**Makes worse:** Consumes context and KV-cache space, can be harder to optimize than LoRA, and may not be supported by every serving stack or cache-sharing setup.

**Pros:**
- Conditions every layer, not just the input embedding.
- Very small task-specific parameter files can be stored separately from the base model.

**Cons:**
- Prefix tokens occupy sequence capacity and can reduce room for the actual user context.
- Serving many prefixes requires custom batching or caching and can hurt prefix-cache reuse.

**Full description:** Prefix tuning learns a sequence of continuous vectors and prepends them to the keys and values in each attention layer. The base model stays frozen, and only the prefix parameters are optimized for the target task. This differs from prompt tuning, which learns vectors only at the input layer: a prefix changes attention at every layer and can therefore steer computation more strongly. Prefixes can be trained with a small reparameterization network that is discarded after training. The method was introduced for natural-language generation and later applied to vision-language models. The practical cost is that prefix positions behave like extra tokens. They consume context length and must be present in the KV cache, and many different prefixes can fragment cache reuse. Use prefix tuning when you control the serving stack or need deeper control than simple soft prompts provide.

**Use it when:** You want lightweight, layer-wise control of a frozen generative model and can reserve context space for the prefix.

**Avoid it when:** Context length is tight, prefix caching is essential, or the serving framework has no clean prefix support.

**See also:** [Prompt Tuning and P-Tuning](#prompt-tuning-and-p-tuning), [LoRA](#lora), [Adapter Layers](#adapter-layers).

**Sources:** Li & Liang, *Prefix-Tuning: Optimizing Continuous Prompts for Generation* (ACL 2021); Lester, Al-Rfou & Constant, *The Power of Scale for Parameter-Efficient Prompt Tuning* (EMNLP 2021).

<a id="prompt-tuning-and-p-tuning"></a>
### Prompt Tuning and P-Tuning

**Family:** Training › Parameter-efficient adaptation  
**Maturity:** Established  
**Covers:** Prompt Tuning, P-Tuning, P-Tuning v2, soft prompts, continuous prompts, learned prompt embeddings

**What it does:** Learns continuous input embeddings or prompts that are prepended to text while the pretrained model remains frozen.

**Improves:** Provides a very small and simple adaptation mechanism, avoids adding new architecture modules, and can scale well when the base model is large enough.

**Makes worse:** Limited capacity at small model sizes, consumes input context, and can be brittle compared with weight-space methods on complex tasks.

**Pros:**
- Tiny trainable parameter counts and no change to model architecture.
- Easy to store a soft prompt per task or per user without copying the model.

**Cons:**
- Shallow input-only prompts can be weak on smaller models and hard tasks.
- Soft prompts are not readable text, and serving them requires embedding-level injection.

**Full description:** Prompt tuning replaces part of the input with trainable embeddings and optimizes only those embeddings. The original prompt-tuning work showed that with sufficiently large frozen language models, this can approach full fine-tuning on many tasks. P-Tuning uses a small trainable encoder or reparameterization to produce continuous prompts, and P-Tuning v2 adds learned prompts at multiple layers to improve performance across model sizes and tasks. The main appeal is simplicity: a task artifact is tiny and the base model stays shared. The limits are capacity and deployment. An input-only prompt cannot reshape internal weights, and it occupies context positions. Multi-prompt serving may need embedding injection, custom masking, or prefix caching. Use prompt tuning for large frozen models with simple task adaptation; use LoRA or adapters when you need more capacity or standard serving.

**Use it when:** You can freeze a large model and need a tiny, low-effort adapter for a style or task.

**Avoid it when:** The base model is small, the task needs broad behavioral change, or context length is scarce.

**See also:** [Prefix Tuning](#prefix-tuning), [LoRA](#lora), [Parameter-Efficient Fine-Tuning (PEFT)](#parameter-efficient-fine-tuning).

**Sources:** Lester, Al-Rfou & Constant, *The Power of Scale for Parameter-Efficient Prompt Tuning* (EMNLP 2021); Liu et al., *P-Tuning v2* (2021); Li & Liang, *Prefix-Tuning* (ACL 2021).

<a id="bitfit"></a>
### BitFit

**Family:** Training › Parameter-efficient adaptation  
**Maturity:** Specialized  
**Covers:** BitFit, bias-only fine-tuning, bias term tuning, bias-only adaptation

**What it does:** Fine-tunes only the bias terms in a pretrained Transformer and freezes every weight matrix and normalization parameter.

**Improves:** Cuts trainable parameters dramatically, reduces optimizer memory, and can match more complex adaptation on small or medium datasets when the task is close to pretraining.

**Makes worse:** Has very limited capacity for large domain shifts, depends on the architecture having bias terms, and cannot easily add new feature interactions.

**Pros:**
- Exceptionally simple to implement because it only changes which parameters receive gradients.
- Very small checkpoints and little extra inference cost once merged.

**Cons:**
- Many modern architectures omit biases or use RMSNorm, which limits what BitFit can tune.
- Gains do not scale well to tasks that require substantial new knowledge or style.

**Full description:** BitFit observes that fine-tuning only the bias vector of each linear layer and the bias-like parameters in layer normalization can be surprisingly effective for masked language models on smaller datasets. The method trains a tiny fraction of parameters and leaves the representational weights untouched. That makes it attractive for low-resource settings, quick experiments, and scenarios where storing many full adapters is wasteful. The limitation is capacity. A bias shift can adjust thresholds and preferences, but it cannot reshape how features are combined. Performance also depends on architecture: models with bias-free linear layers have fewer tunable terms. Use BitFit as a very cheap baseline, especially for classification tasks with modest distribution shift. Compare it with LoRA, adapters, and full fine-tuning on tasks that need deeper change.

**Use it when:** You need an extremely cheap adaptation baseline and the target task stays close to pretraining.

**Avoid it when:** The base architecture lacks biases, or the task requires new features, knowledge, or a large style change.

**See also:** [IA3](#ia3), [Adapter Layers](#adapter-layers), [Parameter-Efficient Fine-Tuning (PEFT)](#parameter-efficient-fine-tuning).

**Sources:** Ben Zaken, Goldberg & Ravfogel, *BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models* (ACL 2022); Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (ICML 2019).

<a id="side-tuning"></a>
### Side-Tuning

**Family:** Training › Parameter-efficient adaptation  
**Maturity:** Specialized  
**Covers:** Side-Tuning, side network, additive side networks, side-tuning adaptation

**What it does:** Keeps the main pretrained network fixed and trains a parallel side network whose features are fused into the main network's predictions.

**Improves:** Avoids storing gradients for the frozen backbone, supports cheap incremental adaptation, and can be combined with other adaptation methods.

**Makes worse:** Adds a second forward path and inference cost, and the side network's capacity and fusion design need tuning.

**Pros:**
- Training memory is lower because the large backbone does not need parameter gradients or optimizer state.
- The frozen model can be shared across many side networks without copying its weights.

**Cons:**
- Two-path inference is more complex and slower unless the side output can be folded in.
- The side path may not interact deeply enough with the backbone for large domain shifts.

**Full description:** Side-tuning attaches a small trainable network to a frozen backbone. The side network receives the input, produces its own hidden features, and combines them with the backbone's features at one or more points; the original backbone is not updated. This makes training memory low and lets a system keep a single frozen model while adding small task-specific side networks. The original paper framed side-tuning as a baseline for network adaptation, and related methods use side paths for continual learning and incremental tasks. The cost is a second computation path, which can increase latency and complicate batching. The side network also has to be designed with enough capacity to help. Use side-tuning when memory during training is tight or when the frozen backbone must remain bit-for-bit unchanged; otherwise LoRA or adapters are usually simpler.

**Use it when:** You want to adapt a frozen backbone with low training memory and do not mind a side inference path.

**Avoid it when:** Inference latency is critical, or the side network would be too small to learn the target behavior.

**See also:** [Adapter Layers](#adapter-layers), [BitFit](#bitfit), [Model Merging](#model-merging).

**Sources:** Zhang, Sax, Zamir, Guibas & Malik, *Side-Tuning: A Baseline for Network Adaptation via Additive Side Networks* (ECCV 2020); Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (ICML 2019).

<a id="model-merging"></a>
### Model Merging

**Family:** Training › Model reuse  
**Maturity:** Specialized  
**Covers:** model merging, weight averaging, model soups, SLERP merging, TIES merging, DARE merging, checkpoint merging

**What it does:** Combines the weights of several fine-tuned models, often from the same base, into one model without further training.

**Improves:** Reuses existing fine-tunes, can combine skills or improve robustness at no extra training cost, and avoids storing and serving every source model.

**Makes worse:** Can cause task interference, degrade accuracy or calibration, and fails when architectures, tokenizers, or pretraining differ.

**Pros:**
- No gradient computation and no new training data needed.
- Simple averages and model soups often improve robustness over a single fine-tune.

**Cons:**
- Merging rules are heuristics and can silently erase important task-specific behavior.
- Safety, truthfulness, and calibration must be re-evaluated because the merged model is a new model.

**Full description:** Model merging operates on parameters rather than data. The simplest approach averages weights from several fine-tuned checkpoints; model soups do this for models fine-tuned with different hyperparameters. More advanced rules interpolate between two models (SLERP), resolve sign conflicts and trim redundant parameters (TIES), or drop and rescale small task updates (DARE). Merging can combine capabilities when the updates are compatible, and it is popular for creating multi-task models from shared bases. The difficulty is interference: fine-tunes for different tasks may push the same weights in opposite directions. Merging also assumes compatible architectures and tokenizers. Treat a merged model as a new artifact: evaluate all target tasks, held-out capabilities, safety behavior, and calibration, and keep the source models and merge recipe for reproduction. Test interpolation weights rather than assuming full strength is best.

**Use it when:** You already have compatible fine-tunes from one base and want a cheap multi-skill or more robust model.

**Avoid it when:** Models use different bases, tokenizers, architectures, or safety tuning, or when tasks strongly conflict.

**See also:** [Task Arithmetic](#task-arithmetic), [LoRA](#lora), [Full Fine-Tuning](#full-fine-tuning).

**Sources:** Wortsman et al., *Model soups* (ICML 2022); Yadav, Tam, Choshen, Raffel & Bansal, *TIES-Merging* (NeurIPS 2023); Ilharco et al., *Editing Models with Task Arithmetic* (ICLR 2023).

<a id="task-arithmetic"></a>
### Task Arithmetic

**Family:** Training › Model editing and reuse  
**Maturity:** Research  
**Covers:** Task Arithmetic, task vectors, task vector negation, task addition and subtraction, weight arithmetic

**What it does:** Treats the difference between a fine-tuned weight and its pretrained base as a task vector that can be added, subtracted, or scaled.

**Improves:** Offers a simple way to combine skills, remove a behavior, or study how fine-tuning changes a model without retraining.

**Makes worse:** Task vectors interfere when tasks conflict, magnitudes vary across models, and arithmetic on weights has no guarantee of predictable behavior.

**Pros:**
- Very cheap model editing once the fine-tuned weights exist.
- Makes it possible to analyze forgetting and task similarity in weight space.

**Cons:**
- Negating a task vector may remove a capability unevenly or damage related capabilities.
- Results are sensitive to scaling coefficients and model family.

**Full description:** If `θ_pre` is a pretrained model and `θ_task` is a fine-tune, the task vector is `τ = θ_task - θ_pre`. Adding `τ` to the pretrained model or to another fine-tune can improve the corresponding task, and subtracting it can weaken that behavior. Ilharco and colleagues showed that these operations work for several vision and language models and can support multi-task merging. Task arithmetic is appealing because it is training-free and interpretable as a direction in weight space. It is not a reliable programming language for models. Task vectors from different tasks may conflict, negation can spill into related abilities, and the right scale depends on weight norms and model architecture. Use it for experiments and controlled model editing, then validate all affected and unaffected behaviors with targeted evaluations.

**Use it when:** You want a quick training-free edit or want to study task-specific weight directions in a controlled setting.

**Avoid it when:** You need guaranteed capability removal, precise safety changes, or predictable behavior across arbitrary models.

**See also:** [Model Merging](#model-merging), [LoRA](#lora), [Full Fine-Tuning](#full-fine-tuning).

**Sources:** Ilharco, Ribeiro, Ahuja, Xu, Ho & Schmidt, *Editing Models with Task Arithmetic* (ICLR 2023); Wortsman et al., *Model soups* (ICML 2022).

<a id="reward-modeling"></a>
### Reward Modeling

**Family:** Alignment › Preference learning  
**Maturity:** Established  
**Covers:** reward modeling, reward model, preference model, preference reward model, Bradley-Terry reward model

**What it does:** Trains a model to assign a scalar score to an output using human or AI comparisons between better and worse responses.

**Improves:** Turns expensive pairwise judgments into a reusable scoring signal for RLHF, candidate reranking, rejection sampling, and evaluation.

**Makes worse:** Compresses complex preferences into one number, inherits annotator bias and noise, and creates a target that policies can game.

**Pros:**
- Can be queried many times after the original annotation is finished.
- Provides a dense learning signal that is cheaper than asking a human for every candidate.

**Cons:**
- Reward models are sensitive to distribution shift and often break under strong optimization pressure.
- Scalar scores hide trade-offs among helpfulness, harmlessness, style, and factual accuracy.

**Full description:** A reward model is usually trained on pairs `(chosen, rejected)` for the same prompt. Under the Bradley-Terry model, the probability that the chosen response is preferred is a function of the difference between their scalar rewards, so training maximizes that likelihood. The reward model can then score new responses during reinforcement learning or select the best of several samples. This is the core signal in RLHF and a common reranker in agent systems. The central risk is reward hacking: optimization finds outputs that score well without being genuinely better. Annotator disagreement, position bias, length bias, and missing context all enter the reward model. Use diverse prompts and comparisons, calibrate and monitor the reward, keep humans or verifiers in the loop for high-stakes decisions, and evaluate the policy against independent criteria rather than the reward model alone.

**Use it when:** You have preference comparisons and need a reusable scoring signal for alignment or candidate selection.

**Avoid it when:** The preference data is narrow or noisy, or when the reward will be optimized aggressively without independent evaluation.

**See also:** [RLHF](#rlhf), [RLAIF](#rlaif), [Direct Preference Optimization (DPO)](#direct-preference-optimization).

**Sources:** Christiano et al., *Deep Reinforcement Learning from Human Preferences* (NeurIPS 2017); Stiennon et al., *Learning to summarize from human feedback* (NeurIPS 2020).

<a id="rlhf"></a>
### RLHF

**Family:** Alignment › Preference optimization  
**Maturity:** Established  
**Covers:** RLHF, Reinforcement Learning from Human Feedback, human feedback alignment, PPO-based RLHF, reward-model policy optimization

**What it does:** Trains a policy to produce outputs that score highly under a reward model learned from human preferences, usually after supervised fine-tuning.

**Improves:** Aligns instruction-following, helpfulness, and harmlessness with human judgments, and can shape subtle behaviors that are hard to specify as rules.

**Makes worse:** Introduces a complex multi-model training loop, is vulnerable to reward hacking, and can add verbosity, sycophancy, or other artifacts that the reward model prefers.

**Pros:**
- Learns from relative human judgments, which are often easier to collect than expert demonstrations.
- Can improve subjective qualities such as tone, refusal behavior, and response structure.

**Cons:**
- Requires policy, reference, reward, and sometimes value models, so training and memory costs are high.
- Human labelers and reward models encode bias; optimizing against them can drift from real user interests.

**Full description:** The standard RLHF pipeline has three stages: supervised fine-tuning on demonstrations, reward-model training on comparisons, and reinforcement learning against the reward model. The policy generates responses, the reward model scores them, and an algorithm such as PPO updates the policy while a KL penalty keeps it near the supervised model. InstructGPT popularized this recipe for instruction following. RLHF is powerful because it learns from preferences rather than a single correct answer, which suits open-ended tasks. It is also fragile. The policy searches for high-scoring outputs, so errors in the reward model become exploitable. Reward models may favor longer, more confident, or more agreeable answers. Annotation guidelines and labeler diversity matter, and the loop is expensive enough that many teams use offline preference methods instead. Evaluate the final policy with independent human and automated tests, not only the reward score.

**Use it when:** You have high-quality preference data and need to optimize open-ended behavior beyond supervised imitation.

**Avoid it when:** You lack reliable preference data or the engineering budget for multi-model RL, or a simpler DPO or SFT baseline is sufficient.

**See also:** [Reward Modeling](#reward-modeling), [RLAIF](#rlaif), [Direct Preference Optimization (DPO)](#direct-preference-optimization), [PPO](#ppo).

**Sources:** Christiano et al., *Deep Reinforcement Learning from Human Preferences* (NeurIPS 2017); Ouyang et al., *Training language models to follow instructions with human feedback* (NeurIPS 2022).

<a id="rlaif"></a>
### RLAIF

**Family:** Alignment › Preference optimization  
**Maturity:** Established  
**Covers:** RLAIF, Reinforcement Learning from AI Feedback, synthetic preference feedback, AI-generated preferences

**What it does:** Replaces or supplements human preference labels with judgments from an AI model, then uses those labels in reward modeling or preference optimization.

**Improves:** Scales preference data collection, lowers annotation cost and time, and can apply explicit rubrics consistently across many examples.

**Makes worse:** Inherits judge-model bias and errors, creates circular dependence on another model, and can reward outputs that appeal to the judge rather than to users.

**Pros:**
- Much cheaper and faster than collecting fresh human comparisons for every iteration.
- Can reduce human exposure to harmful content during labeling.

**Cons:**
- The judge may share the same blind spots as the policy, producing confident but wrong feedback.
- AI labels need auditing, calibration, and protection against prompt injection or position bias.

**Full description:** RLAIF uses a language model as an annotator. For each prompt, candidate responses are compared or scored against a rubric, and the resulting preferences train a reward model or directly update the policy. The approach gained attention as a way to scale alignment beyond human labeling budgets, and it underlies Constitutional AI. It is not automatically objective: the judge is a learned model with biases, limited knowledge, and sensitivity to response order and style. If the policy learns to please the judge, it may produce sycophantic, verbose, or exploit-like outputs. RLAIF works best when the judge is strong, the rubric is clear, labels are spot-checked, and random humans or independent verifiers check a sample. Use it to augment human feedback, not as an excuse to remove evaluation by people who understand the domain.

**Use it when:** You need scalable feedback, have a strong judge model, and can audit the resulting labels and policy behavior.

**Avoid it when:** The task requires expert ground truth that no model reliably knows, or when there is no independent check on judge bias.

**See also:** [RLHF](#rlhf), [Constitutional AI](#constitutional-ai), [Reward Modeling](#reward-modeling).

**Sources:** Lee et al., *RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback* (2023); Bai et al., *Constitutional AI: Harmlessness from AI Feedback* (2022).

<a id="constitutional-ai"></a>
### Constitutional AI

**Family:** Alignment › Preference optimization  
**Maturity:** Established  
**Covers:** Constitutional AI, CAI, constitution-based alignment, critique and revision, AI feedback with principles

**What it does:** Uses a written set of principles to guide a model to critique and revise its outputs, then trains on those AI-generated judgments.

**Improves:** Makes values explicit in a document, reduces reliance on human labels for harmlessness, and can scale feedback generation.

**Makes worse:** Depends on who writes the principles and how conflicts are resolved, can produce shallow rule-following, and can inherit judge errors or loopholes.

**Pros:**
- The constitution is inspectable and can be updated as policy changes.
- AI critique and revision can reduce harmful outputs without human labelers reading every bad sample.

**Cons:**
- Principles can conflict, be vague, or be gamed by literal interpretations.
- The method does not guarantee that the model believes or understands the principles.

**Full description:** Constitutional AI, developed by Anthropic, has two main stages. First, the model critiques and revises its own responses according to a constitution of principles, producing revised answers for supervised learning. Second, preference pairs generated with AI feedback are used in reinforcement learning from AI feedback. The constitution can combine general values such as helpfulness, honesty, and harmlessness with more specific rules. The advantage is transparency and scale: the principles are readable, and AI feedback can cover many examples. The limits are equally important. A short list of principles cannot resolve every moral conflict, and a model may learn the wording of the rules rather than their purpose. The judge can be wrong. Evaluate behavior under adversarial prompts, rule conflicts, and multilingual contexts, and keep humans involved in deciding what the constitution should contain.

**Use it when:** You want explicit, documented principles and scalable AI-generated feedback for harmlessness.

**Avoid it when:** The value choices are contested and cannot be written down in advance, or when no human review exists to catch rule pathologies.

**See also:** [RLAIF](#rlaif), [RLHF](#rlhf), [Instruction Tuning](#instruction-tuning).

**Sources:** Bai et al., *Constitutional AI: Harmlessness from AI Feedback* (2022); Anthropic, *Constitutional AI* research report (2022).

<a id="direct-preference-optimization"></a>
### Direct Preference Optimization (DPO)

**Family:** Alignment › Preference optimization  
**Maturity:** Established  
**Covers:** Direct Preference Optimization, DPO, direct preference optimization objective, DPO loss, preference optimization without a reward model

**What it does:** Trains a policy directly on chosen and rejected response pairs using a loss derived from the preference objective, without an explicit reward model or online RL loop.

**Improves:** Simplifies preference alignment to a supervised-style objective, reduces engineering complexity, and can match RLHF on many tasks at lower cost.

**Makes worse:** Limited to the offline preference data, can overfit preferences or length, and still needs a reference model and careful tuning.

**Pros:**
- Stable and much simpler to implement than a full PPO-based RLHF pipeline.
- Can reuse existing preference datasets without generating fresh rollouts during training.

**Cons:**
- Performs poorly when the policy drifts away from the preference data's distribution or when data coverage is narrow.
- The reference-model term adds memory cost, and the strength of the preference constraint must be tuned.

**Full description:** DPO rewrites the RLHF objective so that the optimal policy can be expressed directly in terms of the reward, then substitutes that relation into the preference loss. The training signal increases the relative log-probability of chosen responses over rejected ones, compared with a frozen reference model. There is no reward model to train and no live generation rollout, so DPO is easier to reproduce than RLHF. The trade-off is that learning is offline: the model never explores responses outside the preference dataset. This can make it sensitive to distribution shift and can lead to overly long or stylistic answers if the preference data has those biases. Use a clean chosen/rejected set from the target distribution, tune the reference weight, monitor length and diversity, and test against reasoning or safety regressions. Some teams later add online sampling or a verifier on top of DPO.

**Use it when:** You have a good offline preference dataset and want a simpler, stable alternative to PPO-based RLHF.

**Avoid it when:** You need exploration beyond the preference data, or when no high-quality reference model can be kept in memory.

**See also:** [RLHF](#rlhf), [Reward Modeling](#reward-modeling), [Online RL Fine-Tuning](#online-rl-fine-tuning).

**Sources:** Rafailov, Sharma, Mitchell, Ermon, Manning & Finn, *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (NeurIPS 2023).

<a id="online-rl-fine-tuning"></a>
### Online RL Fine-Tuning

**Family:** Alignment › Preference optimization  
**Maturity:** Established  
**Covers:** online RL fine-tuning, online RLHF, online preference optimization, iterative RLHF, sampling-current-policy RL

**What it does:** Generates responses from the current policy, scores them with a reward model, verifier, or human feedback, and updates the policy on those fresh samples.

**Improves:** Can correct errors that appear in the current policy's own outputs, supports exploration, and reduces the distribution mismatch of purely offline preference methods.

**Makes worse:** Requires expensive generation and reward infrastructure, can become unstable, and increases exposure to reward hacking as the policy chases the scorer.

**Pros:**
- Trains on the outputs the deployed policy actually produces.
- Can discover better behaviors than fixed demonstration or preference datasets contain.

**Cons:**
- Rollout generation, reward scoring, and policy updates need significant compute and orchestration.
- Online optimization can drift into weird high-reward regions and needs close monitoring.

**Full description:** Online RL fine-tuning repeatedly samples responses from the policy being trained, evaluates them, and updates the policy. The feedback can come from a learned reward model, a programmatic verifier, a rubric-based judge, or people. This is the standard online part of RLHF and also appears in reasoning training with verifiable rewards. Fresh samples keep the training distribution close to the policy and allow exploration, which is why online methods can surpass offline preference tuning on hard tasks. The engineering burden is higher: serving the policy, batching generation, scoring, and training all compete for memory and schedulers. It also gives the policy more opportunity to exploit weaknesses in the scorer. Keep a reference model or KL constraint, evaluate on independent tasks, track reward versus true quality, and stop when the reward rises without corresponding real gains.

**Use it when:** You have a reliable automatic scorer or human loop and need the policy to improve beyond fixed data.

**Avoid it when:** Rollout compute is unavailable, the scorer can be gamed easily, or an offline method already meets the quality target.

**See also:** [RLHF](#rlhf), [Direct Preference Optimization (DPO)](#direct-preference-optimization), [PPO](#ppo), [Reward Modeling](#reward-modeling).

**Sources:** Ouyang et al., *Training language models to follow instructions with human feedback* (NeurIPS 2022); Stiennon et al., *Learning to summarize from human feedback* (NeurIPS 2020).

<a id="offline-rl"></a>
### Offline RL

**Family:** Reinforcement learning › Data-driven learning  
**Maturity:** Established  
**Covers:** Offline RL, offline reinforcement learning, batch RL, offline RL fine-tuning, fixed-dataset RL

**What it does:** Learns a policy from a fixed dataset of logged state-action-reward transitions without interacting with the environment during training.

**Improves:** Reuses existing logs, avoids unsafe or expensive exploration, and suits domains where live interaction is slow, costly, or dangerous.

**Makes worse:** Suffers from distribution shift when the learned policy chooses actions not present in the data, and value estimates can become badly overestimated.

**Pros:**
- Enables learning from historical data such as logs, simulations, or expert demonstrations.
- Separates data collection from policy optimization, which is useful for safety and reproducibility.

**Cons:**
- Performance is bounded by dataset coverage, and rare important actions may never be learned.
- Requires conservative value estimation or behavior constraints to avoid exploiting model errors.

**Full description:** In offline RL, the agent never queries the environment. It receives a dataset of transitions collected by some behavior policy and tries to find a better policy within that data. The central difficulty is off-policy evaluation: the learner's policy may prefer actions that were rarely or never taken, and the value function may assign them unrealistically high scores. Methods address this with behavior constraints, conservative value penalties, importance weighting, or sequence modeling. Offline RL is attractive for robotics, healthcare, recommendation, and industrial control, where online exploration carries risk or cost. It is also common as a pretraining stage before limited online fine-tuning. Always inspect dataset coverage, hold out trajectories by time or user rather than randomly, and test the learned policy under a simulator or controlled rollout before deployment.

**Use it when:** You have useful logged interaction data but cannot safely or cheaply explore online.

**Avoid it when:** The dataset has poor coverage of the decisions the policy needs, or you can run a reliable simulator for online learning.

**See also:** [Offline-to-Online RL](#offline-to-online-rl), [Reinforcement Learning](#reinforcement-learning), [Online RL Fine-Tuning](#online-rl-fine-tuning).

**Sources:** Levine, Kumar, Tucker & Fu, *Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems* (2020); Fujimoto, Meger & Precup, *Off-Policy Deep Reinforcement Learning without Exploration* (ICML 2019).

<a id="distillation-objectives"></a>
### Distillation Objectives

**Family:** Training › Knowledge transfer  
**Maturity:** Established  
**Covers:** Distillation, logit distillation, feature distillation, sequence-level distillation, teacher-student objectives, knowledge distillation

**What it does:** Trains a student model to match a teacher model's softened outputs, intermediate features, or generated sequences instead of relying only on hard labels.

**Improves:** Transfers useful knowledge from a larger or stronger teacher, improves data efficiency, and can compress a model or combine multiple teacher signals.

**Makes worse:** Copies the teacher's biases and mistakes, can fail when the capacity gap is too large, and adds extra memory and alignment work during training.

**Pros:**
- Soft probability targets carry information about similarity between classes that one-hot labels hide.
- Different variants can match outputs, internal representations, or full sequences depending on what is available.

**Cons:**
- Teacher quality becomes a ceiling, and the student may inherit confident errors.
- Objective weights and feature alignment layers must be tuned and can make training fragile.

**Full description:** In logit distillation, the teacher's logits are softened with a temperature, and the student minimizes a divergence between its softened predictions and the teacher's. Feature distillation matches intermediate hidden representations, often through a learned projection that bridges different widths. Sequence-level distillation trains the student on full outputs generated by the teacher, which can expose the student to realistic long-form behavior. These objectives can be combined with ordinary supervised loss. Distillation is widely used for compression and for transferring behavior from a larger model to a smaller one; compression-focused variants are covered with model compression. It is not a way to create knowledge the teacher lacks. Use a strong, well-calibrated teacher, verify on a held-out set, and monitor whether the student has learned the teacher's failure modes as well as its strengths.

**Use it when:** You have a strong teacher and want to improve a smaller or cheaper student's quality, speed, or data efficiency.

**Avoid it when:** The teacher is unreliable on the target distribution, the capacity gap is extreme, or hard labels already give the best result.

**See also:** [Self-Distillation](#self-distillation), [Supervised Fine-Tuning (SFT)](#supervised-fine-tuning), [Pretraining](#pretraining).

**Sources:** Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network* (2015); Romero et al., *FitNets: Hints for Thin Deep Nets* (ICLR 2015); Kim & Rush, *Sequence-Level Knowledge Distillation* (EMNLP 2016).

<a id="self-distillation"></a>
### Self-Distillation

**Family:** Training › Knowledge transfer  
**Maturity:** Specialized  
**Covers:** self-distillation, born-again networks, self-generated targets, self-teaching, model-as-its-own-teacher

**What it does:** Trains a model to imitate its own earlier predictions, a previous checkpoint, or an ensemble of its own views rather than an external teacher.

**Improves:** Can regularize training, improve calibration or accuracy, and refine a model through iterative passes without a separate teacher model.

**Makes worse:** Has no external source of new knowledge, can amplify its own mistakes, and adds extra training passes and compute.

**Pros:**
- Requires no external teacher and fits naturally into iterative training pipelines.
- Can transfer knowledge from a more expensive view, such as an ensemble or longer reasoning trace, back into a cheaper model.

**Cons:**
- Confirmation bias can turn early errors into reinforced targets.
- Gains are often modest and depend on temperature, data, and the stopping point.

**Full description:** Self-distillation uses the model's own outputs as teaching signals. Born-again networks train a student on a teacher's soft outputs, where the teacher and student share an architecture and the teacher may itself be a trained copy. Other forms train on predictions from an exponential moving average of the weights, use multiple augmented views, or iteratively refine generated reasoning traces. The appeal is that no external teacher is needed and the student sees richer soft targets than one-hot labels. The danger is self-reinforcement: if the early model is confidently wrong, the student is trained to reproduce that error. This is especially risky for factual or reasoning tasks where the model has no verifier. Use independent checks, keep real labels in the loss, and stop before the self-generated labels become narrower than the original data. Compression-oriented self-distillation is also discussed with model compression.

**Use it when:** You want to regularize a model or distill an ensemble or expensive inference mode into a cheaper one using its own outputs.

**Avoid it when:** There is no independent quality signal, the model is already underfitting, or a stronger external teacher is available.

**See also:** [Distillation Objectives](#distillation-objectives), [Reward Modeling](#reward-modeling), [Instruction Tuning](#instruction-tuning).

**Sources:** Furlanello, Li, Dietterich & Anandkumar, *Born Again Neural Networks* (ICML 2018); Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network* (2015).

## Reinforcement learning and decision-making

<a id="reinforcement-learning"></a>
### Reinforcement Learning

**Family:** Reinforcement learning › Foundations  
**Maturity:** Established  
**Covers:** Reinforcement Learning, RL, agent-environment interaction, trial-and-error learning, sequential decision-making

**What it does:** Trains an agent to choose actions that maximize cumulative reward through experience with an environment.

**Improves:** Handles sequential decisions where actions affect future states, such as games, robotics, control, and tool-using agents, and can learn behavior that is hard to label directly.

**Makes worse:** Needs many interactions or an accurate simulator, depends on a well-designed reward, and can be unstable or unsafe while exploring.

**Pros:**
- Learns from outcomes and delayed feedback rather than only one-step labels.
- Can optimize long-horizon behavior and adapt to an environment's dynamics.

**Cons:**
- Reward misspecification can produce unintended behavior even when scores improve.
- Sample inefficiency, exploration risk, and evaluation difficulty grow with horizon length.

**Full description:** In reinforcement learning, an agent observes a state, chooses an action, receives a reward, and transitions to a new state. Its goal is to learn a policy that maximizes expected discounted return. Unlike supervised learning, the training data depends on the agent's own choices, so exploration, credit assignment, and stability all interact. Value-based methods learn action values, policy-gradient methods optimize the policy directly, and actor-critic methods combine both. Model-based methods learn or use a model of the environment for planning. RL is the basis of game-playing systems, robot control, and the alignment stages of language models. The main risk is that the agent optimizes the reward, not the designer's intent. Test in realistic conditions, constrain exploration, monitor for reward hacking, and keep a reliable baseline before trusting an RL-trained policy.

**Use it when:** Decisions are sequential, feedback arrives after actions, and the objective can be measured or simulated reliably.

**Avoid it when:** A supervised or heuristic solution works, exploration is unsafe, or the reward cannot be specified without serious loopholes.

**See also:** [Markov Decision Process (MDP)](#markov-decision-process), [Policy and Value Functions](#policy-and-value-functions), [Actor-Critic](#actor-critic).

**Sources:** Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018); Mnih et al., *Human-level control through deep reinforcement learning* (Nature 2015).

<a id="markov-decision-process"></a>
### Markov Decision Process (MDP)

**Family:** Reinforcement learning › Formal models  
**Maturity:** Established  
**Covers:** Markov Decision Process, MDP, states, actions, transition model, reward function, discount factor

**What it does:** Formalizes a sequential decision problem as states, actions, transition probabilities, rewards, and a discount factor.

**Improves:** Gives a precise foundation for dynamic programming, value functions, planning, and convergence analysis.

**Makes worse:** Assumes the current state contains all information needed for the future and that the model is known or learnable, which often fails in partially observed or non-stationary environments.

**Pros:**
- Makes objectives and assumptions explicit, which helps debug reward and environment design.
- Supports standard algorithms with established theory and evaluation tools.

**Cons:**
- Real environments are often partially observable, so a full MDP is a simplification.
- The discount factor and reward scale strongly shape what policy is learned.

**Full description:** A finite MDP is a tuple `(S, A, P, R, γ)`: states `S`, actions `A`, transition probabilities `P(s' | s, a)`, expected rewards `R(s, a)`, and discount `γ`. The Markov property says that the next state depends only on the current state and action, not on the earlier history. If the agent cannot observe the full state, the problem becomes a partially observable MDP and the agent must reason over beliefs. Most RL algorithms assume an MDP or a good state representation. When applying the framework, check whether the observation is sufficient, whether the reward is measured at the right time, and whether the environment changes while the agent learns. A clear MDP diagram exposes reward design and horizon issues before training begins.

**Use it when:** You need to formalize a sequential decision problem or reason about an RL algorithm's assumptions.

**Avoid it when:** The environment is strongly partially observable or history-dependent and cannot be summarized by a compact state.

**See also:** [Reinforcement Learning](#reinforcement-learning), [Policy and Value Functions](#policy-and-value-functions), [PPO](#ppo).

**Sources:** Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018); Puterman, *Markov Decision Processes* (1994).

<a id="policy-and-value-functions"></a>
### Policy and Value Functions

**Family:** Reinforcement learning › Core objects  
**Maturity:** Established  
**Covers:** Policy, Value Function, state value, action value, Q-function, advantage function, Bellman equations

**What it does:** Defines the policy as a mapping from states to actions and value functions as estimates of expected future return from a state or state-action pair.

**Improves:** Provides the targets and baselines that let RL algorithms reduce variance, compare actions, and assign credit over time.

**Makes worse:** Learned value estimates can be biased, noisy, or overestimated, and approximation errors can destabilize the policy that relies on them.

**Pros:**
- Value baselines reduce the variance of policy-gradient estimates.
- Action values and advantages make it possible to compare choices without waiting for full Monte Carlo returns.

**Cons:**
- Bootstrap targets combine current estimates with rewards and can drift.
- Value functions are hard to learn with off-policy data or sparse rewards.

**Full description:** A policy `π(a | s)` gives a distribution over actions for each state; a deterministic policy chooses one action. The state-value function `Vπ(s)` is the expected discounted return starting from `s` under `π`. The action-value function `Qπ(s, a)` is the return after taking action `a` and then following `π`. The advantage `Aπ(s, a) = Qπ(s, a) - Vπ(s)` measures how much better an action is than the policy's average. The Bellman equations relate these values recursively. Policy-gradient methods often use `V` as a baseline, while actor-critic and Q-learning methods train value functions explicitly. Temporal-difference learning bootstraps from estimated future values, which lowers variance but adds bias. Monitor value estimates, especially in off-policy settings, where they can diverge.

**Use it when:** You design or debug an RL method and need a clear target for policy improvement or variance reduction.

**Avoid it when:** You rely on value estimates far outside the data distribution without conservatism or verification.

**See also:** [Markov Decision Process (MDP)](#markov-decision-process), [Actor-Critic](#actor-critic), [REINFORCE](#reinforce).

**Sources:** Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018); Mnih et al., *Human-level control through deep reinforcement learning* (Nature 2015).

<a id="actor-critic"></a>
### Actor-Critic

**Family:** Reinforcement learning › Policy optimization  
**Maturity:** Established  
**Covers:** Actor-Critic, A2C, A3C, Advantage Actor-Critic, synchronous and asynchronous actor-critic

**What it does:** Trains an actor policy and a critic value function together, using the critic's estimate as a baseline or target for the actor update.

**Improves:** Reduces the variance of policy gradients, supports online updates without full episode returns, and works for both discrete and continuous actions.

**Makes worse:** Adds a second model and loss to tune, and critic errors can bias the actor. Asynchronous workers can add stale-gradient complexity.

**Pros:**
- More sample-efficient and lower-variance than pure Monte Carlo policy gradients.
- Forms the basis of PPO, A3C, SAC, and many modern RL systems.

**Cons:**
- Actor and critic can chase each other into instability without careful learning rates and clipping.
- A3C's asynchronous updates save infrastructure but introduce off-policy staleness; A2C simplifies this at the cost of synchronization.

**Full description:** An actor-critic method has two components. The actor chooses actions, and the critic estimates value from the current state. The advantage actor-critic objective uses the critic's value as a baseline, so the actor receives a lower-variance estimate of whether an action was better than expected. A2C runs several environments synchronously and averages updates, while A3C uses asynchronous worker threads with their own environment copies. Later methods add generalized advantage estimation, clipping, entropy bonuses, and target networks. The critic is not a separate source of truth; it is learned from the same noisy data and can be wrong. Stabilizing a modern actor-critic system usually means controlling the critic's targets, limiting policy step size, and normalizing advantages. Use actor-critic when you need online or continuous control and can afford a second network; start from a well-tested PPO or SAC implementation rather than writing the loop from scratch.

**Use it when:** You need a lower-variance policy-gradient method for control or RL fine-tuning.

**Avoid it when:** You cannot tune or monitor two learning processes, or simple Monte Carlo or supervised learning already works.

**See also:** [REINFORCE](#reinforce), [PPO](#ppo), [Soft Actor-Critic (SAC)](#soft-actor-critic).

**Sources:** Mnih et al., *Asynchronous Methods for Deep Reinforcement Learning* (ICML 2016); Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018).

<a id="reinforce"></a>
### REINFORCE

**Family:** Reinforcement learning › Policy gradient  
**Maturity:** Established  
**Covers:** REINFORCE, Monte Carlo policy gradient, likelihood-ratio policy gradient, score-function estimator

**What it does:** Estimates the policy gradient by weighting the log probability of sampled actions by the observed return, optionally after subtracting a baseline.

**Improves:** Provides a simple, unbiased gradient estimator for stochastic policies and works without learning a value function.

**Makes worse:** Has high variance, requires complete episodes, and learns slowly because every action is credited with the same eventual return.

**Pros:**
- Easy to derive and implement for episodic tasks.
- Forms the theoretical starting point for actor-critic and modern policy-gradient methods.

**Cons:**
- High-variance updates need many samples or strong baselines.
- On-policy data cannot be reused easily, making it sample-inefficient.

**Full description:** The REINFORCE update increases the probability of actions that were followed by higher-than-expected returns and decreases the probability of actions followed by lower returns. In the basic form, after an episode ends and return `G_t` is known, the gradient estimate is `G_t * ∇ log π(a_t | s_t)`. Subtracting a baseline `b(s_t)`, often the value function, leaves the gradient unbiased while reducing variance. The algorithm is conceptually clean, but high variance makes it a weak choice for long or noisy tasks. Modern policy-gradient methods add critics, compatibility functions, trust regions, clipping, and parallel environments. REINFORCE is still useful for teaching, for simple bandit-like settings, and as a component in leave-one-out estimators. If you use it, normalize returns, add a learned or moving-average baseline, and run many seeds.

**Use it when:** You have short episodic tasks and want a simple unbiased policy-gradient baseline.

**Avoid it when:** Rewards are sparse, episodes are long, or sample efficiency matters.

**See also:** [Policy and Value Functions](#policy-and-value-functions), [Actor-Critic](#actor-critic), [PPO](#ppo).

**Sources:** Williams, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning* (1992); Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018).

<a id="deep-q-networks"></a>
### Deep Q-Networks (DQN Family)

**Family:** Reinforcement learning › Value-based methods  
**Maturity:** Established  
**Covers:** DQN, Deep Q-Network, Double DQN, Dueling DQN, Prioritized Experience Replay, Rainbow DQN

**What it does:** Trains a neural network to estimate the value of each action from raw observations, and selects actions from those predicted values.

**Improves:** Learns control from pixels or high-dimensional states, reuses past experience through replay, and provides strong performance on discrete-action tasks such as Atari games.

**Makes worse:** Q-learning tends to overestimate action values, replay memory is large, and the method does not directly handle continuous action spaces or stochastic environments cleanly.

**Pros:**
- Off-policy learning lets the agent reuse stored transitions many times.
- Target networks and replay stabilize neural value estimation enough to learn from images.

**Cons:**
- Discrete action enumeration becomes impractical when the action set is large or continuous.
- Bootstrapped targets and function approximation can diverge or produce optimistic value estimates.

**Full description:** DQN approximates `Q(s, a)` with a convolutional or other neural network. It stores transitions in a replay buffer, samples mini-batches, and regresses toward a target built from the reward plus the discounted value of the best next action. A periodically copied target network reduces the moving-target problem. Double DQN separates action selection from action evaluation to reduce overestimation. Dueling DQN splits the output into a state value and an action advantage. Prioritized Experience Replay samples transitions with large TD error more often, with importance weights to correct bias. Rainbow combines these and other improvements. DQN is a good fit for discrete control with observable states, but continuous control needs actor-critic methods such as SAC or TD3. Monitor value scales, exploration schedules, and replay coverage.

**Use it when:** You have a discrete action set, a simulator or replay dataset, and a state representation a network can learn.

**Avoid it when:** Actions are continuous, horizons are very long with sparse rewards, or the environment is strongly partially observable.

**See also:** [Policy and Value Functions](#policy-and-value-functions), [DDPG and TD3](#ddpg-and-td3), [PPO](#ppo).

**Sources:** Mnih et al., *Human-level control through deep reinforcement learning* (Nature 2015); van Hasselt, Guez & Silver, *Deep Reinforcement Learning with Double Q-learning* (AAAI 2016); Wang et al., *Dueling Network Architectures* (ICML 2016); Schaul et al., *Prioritized Experience Replay* (ICLR 2016); Hessel et al., *Rainbow* (AAAI 2018).

<a id="trpo"></a>
### TRPO

**Family:** Reinforcement learning › Policy optimization  
**Maturity:** Established  
**Covers:** TRPO, Trust Region Policy Optimization, trust-region policy update, KL-constrained policy optimization

**What it does:** Updates a policy inside a trust region that limits how far the new policy can move from the old one, measured by KL divergence.

**Improves:** Gives more reliable policy improvement than unconstrained policy gradients and reduces destructive updates on sensitive control tasks.

**Makes worse:** Requires approximations to the Fisher matrix or conjugate-gradient solves, a line search, and significant implementation complexity, making it hard to scale to large networks.

**Pros:**
- Clear optimization principle: improve the objective while staying close to the old policy.
- Motivated PPO and other practical trust-region approximations.

**Cons:**
- Second-order or conjugate-gradient steps are expensive and complex to debug.
- The constraint can be conservative, slowing learning when the step size is small.

**Full description:** TRPO optimizes a surrogate objective for policy improvement subject to a KL-divergence constraint between the old and new policies. It approximates the constraint with a quadratic form involving the Fisher information matrix, then uses conjugate gradient to compute a search direction and a line search to ensure the surrogate improves. The theoretical motivation is that a bounded policy change gives predictable performance change, at least approximately. In practice, TRPO is demanding: Fisher-vector products, damping, step-size selection, and line search all need careful implementation. PPO simplified the same intuition with a clipped objective and first-order optimization, which is why PPO dominates modern applications. TRPO remains useful for understanding trust regions, for small control benchmarks, and as a reference when diagnosing whether clipping in PPO is too weak or too aggressive.

**Use it when:** You want an explicit KL trust region and work on a small-to-medium policy where the optimization cost is acceptable.

**Avoid it when:** You need simple large-scale training, fast iteration, or an easily distributed RLHF pipeline.

**See also:** [PPO](#ppo), [Policy and Value Functions](#policy-and-value-functions), [Actor-Critic](#actor-critic).

**Sources:** Schulman, Levine, Abbeel, Jordan & Moritz, *Trust Region Policy Optimization* (ICML 2015); Schulman et al., *Proximal Policy Optimization Algorithms* (2017).

<a id="ppo"></a>
### PPO

**Family:** Reinforcement learning › Policy optimization  
**Maturity:** Established  
**Covers:** PPO, Proximal Policy Optimization, PPO-Clip, PPO-KL, clipped policy objective

**What it does:** Optimizes a clipped surrogate objective that limits the incentive to move the policy probability ratio far from one in a single update.

**Improves:** Is simpler and more stable than TRPO, supports multiple epochs of optimization on sampled data, and scales to large neural policies and language-model RLHF.

**Makes worse:** The clip is not a hard trust region, so policies can still drift or collapse. Results are sensitive to advantage normalization, clipping range, batch size, and critic quality.

**Pros:**
- First-order optimization makes it easy to combine with standard neural-network tooling.
- Works across games, continuous control, and preference-based language-model tuning.

**Cons:**
- Requires many hyperparameters and careful advantage and value normalization.
- On-policy rollouts are costly, and clipped objectives can waste data or become too conservative.

**Full description:** PPO maximizes a surrogate objective containing the probability ratio `r_t(θ) = π_θ(a_t | s_t) / π_old(a_t | s_t)` multiplied by an advantage estimate. If an action has positive advantage, the objective stops increasing once the ratio exceeds `1 + ε`; if the advantage is negative, it stops decreasing once the ratio falls below `1 - ε`. This discourages large updates without solving a constrained optimization problem. PPO usually runs several gradient epochs on a batch of on-policy trajectories, with a critic and generalized advantage estimation. In RLHF, the reward comes from a learned reward model and a KL penalty keeps the policy near a reference model. PPO is robust when tuned but not magic: monitor approximate KL, clip fraction, entropy, value loss, and true task reward. Evaluate beyond the reward model and watch for reward hacking.

**Use it when:** You need a practical, well-supported policy-gradient method for control or RLHF.

**Avoid it when:** You cannot obtain on-policy samples, cannot tune a critic and advantage pipeline, or a simpler offline method meets the need.

**See also:** [TRPO](#trpo), [Actor-Critic](#actor-critic), [RLHF](#rlhf), [Online RL Fine-Tuning](#online-rl-fine-tuning).

**Sources:** Schulman, Wolski, Dhariwal, Radford & Klimov, *Proximal Policy Optimization Algorithms* (2017); Ouyang et al., *Training language models to follow instructions with human feedback* (NeurIPS 2022).

<a id="ddpg-and-td3"></a>
### DDPG and TD3

**Family:** Reinforcement learning › Continuous control  
**Maturity:** Established  
**Covers:** DDPG, Deep Deterministic Policy Gradient, TD3, Twin Delayed DDPG, deterministic actor-critic

**What it does:** Learns a deterministic actor for continuous actions together with a critic that estimates action values, using replay data and target networks.

**Improves:** Handles continuous action spaces directly, is off-policy and sample-reusing, and can solve continuous-control tasks with relatively few environment steps.

**Makes worse:** DDPG is sensitive to hyperparameters and tends to overestimate Q-values. TD3 reduces that bias but adds critics, delay logic, and target smoothing.

**Pros:**
- Deterministic policies are simple at inference and fit continuous motor or control outputs.
- Replay and target networks make the methods more sample-efficient than on-policy policy gradients.

**Cons:**
- Exploration must be added as external noise, and poorly scaled noise can dominate learning.
- Replay data and function approximation can still produce brittle or unsafe policies.

**Full description:** DDPG combines ideas from DQN and deterministic policy gradients. The actor outputs a continuous action, and the critic estimates `Q(s, a)`; the actor is updated to move toward higher Q-values. Target networks and a replay buffer stabilize training. TD3 addresses DDPG's overestimation bias by using two critics and taking the smaller target, delaying actor and target updates, and smoothing the target action with small noise. These changes often make TD3 more stable and competitive on continuous-control benchmarks. Both methods require careful reward scaling, exploration noise, and critic regularization. They are good choices for deterministic continuous control in simulation, but for stochastic environments or maximum-entropy objectives, SAC is often stronger. Always test policies under perturbations and action limits before using them on physical hardware.

**Use it when:** You have a continuous-control simulator and want an off-policy deterministic actor-critic with a simple inference path.

**Avoid it when:** The environment is highly stochastic, actions need a multimodal stochastic policy, or safety constraints during exploration are hard to enforce.

**See also:** [Soft Actor-Critic (SAC)](#soft-actor-critic), [Deep Q-Networks (DQN Family)](#deep-q-networks), [PPO](#ppo).

**Sources:** Lillicrap et al., *Continuous Control with Deep Reinforcement Learning* (2015; ICLR 2016); Fujimoto, van Hoof & Meger, *Addressing Function Approximation Error in Actor-Critic Methods* (ICML 2018).

<a id="soft-actor-critic"></a>
### Soft Actor-Critic (SAC)

**Family:** Reinforcement learning › Continuous control  
**Maturity:** Established  
**Covers:** SAC, Soft Actor-Critic, maximum-entropy RL, entropy-regularized actor-critic

**What it does:** Maximizes expected reward plus an entropy bonus, learning a stochastic policy with twin critics and, in common variants, an automatically tuned temperature.

**Improves:** Balances exploration and exploitation, is stable and sample-efficient on many continuous-control tasks, and handles stochastic or multimodal action distributions better than deterministic methods.

**Makes worse:** Adds temperature tuning and a stochastic policy, can be more complex than DDPG or TD3, and entropy objectives are not always what deployment cares about.

**Pros:**
- Gets strong results on continuous-control benchmarks with relatively little tuning.
- The entropy term keeps exploring and makes the policy less brittle than a deterministic actor.

**Cons:**
- Off-policy twin critics still need careful tuning and replay-buffer design.
- An entropy-weighted objective can trade away precision or reward when the temperature is wrong.

**Full description:** SAC extends actor-critic learning with a maximum-entropy objective: at each state, the policy maximizes expected return plus the entropy of its action distribution. The actor is stochastic, the critic estimates a soft Q-value, and two critics reduce overestimation. An automatically adjusted temperature keeps entropy near a target, which removes some manual tuning. The original formulation was developed for continuous control, where a stochastic policy avoids premature convergence and improves exploration. SAC is often a strong default for simulated robot control and benchmark tasks. It is not a universal choice: the entropy objective can reward unnecessary randomness, the twin-critic setup is more complex, and replay-based learning still suffers under distribution shift. Tune the target entropy, check action saturation, and evaluate the deterministic mean action as well as the stochastic policy.

**Use it when:** You need robust, sample-efficient continuous control in a simulator where stochastic exploration helps.

**Avoid it when:** Actions must be deterministic and precise, or you cannot support the extra critic and temperature machinery.

**See also:** [DDPG and TD3](#ddpg-and-td3), [Actor-Critic](#actor-critic), [PPO](#ppo).

**Sources:** Haarnoja, Zhou, Abbeel & Levine, *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor* (ICML 2018).

<a id="v-trace"></a>
### V-trace

**Family:** Reinforcement learning › Off-policy actor-critic  
**Maturity:** Established  
**Covers:** V-trace, truncated importance sampling, IMPALA off-policy correction, V-trace target

**What it does:** Corrects value and policy targets for the lag between actors and a learner using truncated importance-sampling weights.

**Improves:** Enables many parallel actors to train one learner without requiring strictly on-policy data, while controlling the variance of importance weights.

**Makes worse:** Truncation introduces bias, and the clipping thresholds and stale-policy gap need tuning. It still relies on a value function and careful distributed infrastructure.

**Pros:**
- Makes large-scale distributed actor-learner training practical.
- Provides a principled bias-variance control knob for off-policy corrections.

**Cons:**
- The theoretical guarantee no longer holds once importance weights are clipped.
- Very stale trajectories or large policy changes can still degrade learning.

**Full description:** V-trace was introduced with IMPALA, an architecture where many actors generate trajectories and a central learner updates the policy. Each actor may be running an older policy, so straightforward on-policy updates are biased. V-trace computes a corrected value target using importance ratios between the learner policy and the behavior policy, clipped at a threshold. A second threshold controls how much bootstrapped value is allowed to influence the target. This keeps variance from exploding when the policies diverge while preserving useful off-policy information. The result is a practical target for the critic, and the actor is updated with an advantage computed from that target. V-trace is useful when you want parallel data collection and a learner that is not perfectly synchronized. Tune the thresholds, monitor policy lag, and compare against a synchronized on-policy baseline.

**Use it when:** You run distributed RL with asynchronous actors and need a stable way to learn from slightly stale trajectories.

**Avoid it when:** You can train synchronously on-policy, or the actors differ so much from the learner that truncation bias dominates.

**See also:** [Actor-Critic](#actor-critic), [PPO](#ppo), [Policy and Value Functions](#policy-and-value-functions).

**Sources:** Espeholt et al., *IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures* (ICML 2018); Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018).

<a id="muzero"></a>
### MuZero

**Family:** Reinforcement learning › Model-based planning  
**Maturity:** Established  
**Covers:** MuZero, learned latent planning, learned dynamics model with MCTS, value-equivalent model

**What it does:** Learns a latent dynamics model, reward model, policy prior, and value function, then plans with Monte Carlo tree search inside the learned model.

**Improves:** Achieves strong game-playing performance without being given the game rules, and combines learned representation with lookahead planning.

**Makes worse:** Is complex to train and tune, planning adds inference cost, and errors in the learned model can compound over long search horizons.

**Pros:**
- Shows that planning can improve a learned policy without a hand-built simulator.
- Learns a compact latent state that is sufficient for predicting reward, value, and policy.

**Cons:**
- Requires many interacting losses and a replay pipeline, making debugging difficult.
- The learned model has no guarantee of physical consistency or calibrated uncertainty.

**Full description:** MuZero extends AlphaZero-style planning to settings where the rules are unknown. A representation function maps observations and action history to a latent state; a dynamics function predicts the next latent state and reward; a prediction function outputs policy and value. Training uses unrolled latent trajectories so that the model's predictions match observed rewards, values, and visit counts from search. At acting time, Monte Carlo tree search explores simulated trajectories in the learned model and chooses a move from the root visit counts. The approach is powerful for games such as Go, chess, shogi, and Atari, but it is not a general-purpose world simulator. Model errors can be exploited by search, and the system is expensive to tune. Use MuZero when reliable planning is possible in a learned latent model and when search compute is available; verify robustness under model error.

**Use it when:** You have a well-defined environment with a clear reward and can afford model-based search at decision time.

**Avoid it when:** Training resources are limited, the environment is noisy or non-stationary, or real-time latency rules out deep search.

**See also:** [Dreamer](#dreamer), [TD-MPC](#td-mpc), [Reinforcement Learning](#reinforcement-learning).

**Sources:** Schrittwieser et al., *Mastering Atari, Go, chess and shogi by planning with a learned model* (Nature 2020); Silver et al., *Mastering the game of Go without human knowledge* (Nature 2017).

<a id="dreamer"></a>
### Dreamer

**Family:** Reinforcement learning › Model-based learning  
**Maturity:** Established  
**Covers:** Dreamer, DreamerV2, DreamerV3, latent imagination, world-model actor-critic

**What it does:** Learns a latent world model from experience and trains an actor and critic on imagined trajectories inside that model.

**Improves:** Reaches strong sample efficiency on many control and game tasks, learns from imagined rollouts, and can handle pixels through a compact latent state.

**Makes worse:** Biases from the learned world model can be exploited by the imagined policy, and reconstruction or representation losses add complexity and tuning burden.

**Pros:**
- Uses each real environment step for many imagined learning steps.
- Learns a reusable world model that supports planning and representation learning.

**Cons:**
- Long imagination horizons compound model errors and can create unrealistic training data.
- Requires balancing reconstruction, reward, continuation, and dynamics losses.

**Full description:** Dreamer, developed by Hafner and colleagues, learns a recurrent state-space world model from real trajectories. The model predicts latent states, rewards, and episode continuation; an actor-critic is then trained on trajectories imagined in that latent space. Because the policy is optimized on imagined rollouts, the agent can learn from far fewer real interactions than model-free methods. DreamerV2 improved discrete and continuous control, and DreamerV3 targeted broad domain coverage with robust default hyperparameters. The central risk is model exploitation: the policy finds actions that look excellent under the learned model but fail in the real environment. Use a short enough imagination horizon, validate on real rollouts, and monitor whether simulated and real returns agree. Dreamer is attractive when environment interaction is expensive and a good latent model can be learned, but it is more complex than PPO or SAC.

**Use it when:** Real environment steps are expensive and you want a sample-efficient model-based agent.

**Avoid it when:** The environment is simple enough for model-free RL, or model errors are hard to detect and could cause unsafe actions.

**See also:** [MuZero](#muzero), [TD-MPC](#td-mpc), [Reinforcement Learning](#reinforcement-learning).

**Sources:** Hafner, Lillicrap, Fischer, Villegas, Ha, Lee & Davidson, *Dream to Control: Learning Behaviors by Latent Imagination* (2019; ICLR 2020); Hafner, Pasukonis, Ba & Lillicrap, *Mastering Diverse Domains through World Models* (2023).

<a id="td-mpc"></a>
### TD-MPC

**Family:** Reinforcement learning › Model-based control  
**Maturity:** Specialized  
**Covers:** TD-MPC, TD-MPC2, temporal difference learning for model predictive control, MPC in RL, model-predictive control for RL

**What it does:** Learns a latent dynamics model and a terminal value function, then uses short-horizon trajectory optimization to choose each action.

**Improves:** Combines the sample efficiency of model-based planning with the long-horizon guidance of a learned value function, and performs well on continuous-control benchmarks.

**Makes worse:** Planning at every step adds compute, and planner performance is limited by model error. It needs careful tuning of horizon, sampling, and value targets.

**Pros:**
- Uses planning for immediate actions and a value estimate beyond the planning horizon.
- Can outperform pure model-free methods in low-data continuous-control regimes.

**Cons:**
- Trajectory sampling at inference is more expensive than a single policy forward pass.
- The learned latent model may be inaccurate in regions the planner wants to visit.

**Full description:** TD-MPC combines model predictive control with temporal-difference learning. It learns a latent state representation, a dynamics model, a reward predictor, and a terminal value function. To act, it samples action sequences over a short horizon, rolls them out in the latent model, scores them by predicted reward plus terminal value, and executes the first action. TD-MPC2 scales the idea across tasks and includes improvements for robustness and data efficiency. General model predictive control is covered with robotics and control; this entry focuses on the RL variant that learns the model and value from data. The main attraction is sample efficiency in continuous control. The main costs are planner latency and sensitivity to model bias. Use it when real interaction is expensive and you can afford planning compute; validate the planner's chosen actions in simulation or under safety constraints.

**Use it when:** You have a continuous-control task where sample efficiency matters and short-horizon planning is affordable.

**Avoid it when:** Inference must be a single fast forward pass, or the latent model cannot be trusted near planned actions.

**See also:** [Dreamer](#dreamer), [MuZero](#muzero), [Soft Actor-Critic (SAC)](#soft-actor-critic).

**Sources:** Hansen, Su & Wang, *Temporal Difference Learning for Model Predictive Control* (ICML 2022); Hansen, Su & Wang, *TD-MPC2: Scalable, Robust World Models for Continuous Control* (ICLR 2024).

<a id="intrinsic-curiosity-module"></a>
### Intrinsic Curiosity Module (ICM)

**Family:** Reinforcement learning › Exploration  
**Maturity:** Specialized  
**Covers:** Intrinsic Curiosity Module, ICM, curiosity-driven exploration, prediction-error curiosity, self-supervised exploration bonus

**What it does:** Adds an exploration reward based on how poorly a learned model predicts the consequences of the agent's actions in a feature space.

**Improves:** Encourages exploration when external rewards are sparse, and gives the agent a dense signal before it discovers goal rewards.

**Makes worse:** Can become obsessed with stochastic or uncontrollable noise, and the curiosity bonus can overwhelm the real task reward if not decayed.

**Pros:**
- Works with self-supervised learning and does not need expert demonstrations.
- Separates controllable environment dynamics from irrelevant observation features using an inverse model.

**Cons:**
- The "noisy TV" problem: unpredictable random events generate endless curiosity.
- Adds extra networks and hyperparameters, and the bonus must be scaled against task reward.

**Full description:** ICM trains two small models: an inverse model that predicts the agent's action from consecutive feature encodings, and a forward model that predicts the next feature encoding from the current encoding and action. The prediction error of the forward model becomes an intrinsic reward. Because the features are learned through the inverse model, the agent is encouraged to focus on changes it can control rather than every pixel. This helps in sparse-reward mazes and exploration tasks. However, stochastic distractors such as flickering screens produce high prediction error forever, so curiosity alone can trap the agent. Scale and decay the intrinsic bonus, clip errors, and evaluate whether exploration actually helps find task reward. ICM is best viewed as one exploration tool among others, not a general solution to hard exploration.

**Use it when:** Rewards are sparse but the environment has rich, controllable dynamics the agent can learn about.

**Avoid it when:** Observations contain random distractors, or the task reward is dense enough without extra incentives.

**See also:** [Random Network Distillation (RND)](#random-network-distillation), [Reinforcement Learning](#reinforcement-learning), [Policy and Value Functions](#policy-and-value-functions).

**Sources:** Pathak, Agrawal, Efros & Darrell, *Curiosity-driven Exploration by Self-supervised Prediction* (ICML 2017); Burda, Edwards, Storkey & Klimov, *Exploration by Random Network Distillation* (ICLR 2019).

<a id="random-network-distillation"></a>
### Random Network Distillation (RND)

**Family:** Reinforcement learning › Exploration  
**Maturity:** Specialized  
**Covers:** Random Network Distillation, RND, fixed random target network exploration, novelty bonus via prediction error

**What it does:** Trains a predictor to imitate a fixed randomly initialized network on visited states, and uses the prediction error as a novelty bonus.

**Improves:** Encourages exploration of new states in sparse-reward environments and is simpler than learning a forward dynamics model for curiosity.

**Makes worse:** Novelty fades as states become familiar, can be distracted by stochastic transitions, and depends on how observation novelty is normalized across episodes.

**Pros:**
- No inverse model is needed, and the random target network is fixed.
- Works well as an exploration bonus in hard-exploration games and simulated environments.

**Cons:**
- In stochastic environments, random noise keeps prediction error high and looks novel forever.
- The bonus must be normalized and decayed so it does not dominate task reward.

**Full description:** RND uses two networks with the same architecture: a fixed target network with random weights and a predictor network trained online. For each visited observation, the predictor learns to match the target network's output, and the squared prediction error becomes an intrinsic reward. States the agent has seen many times produce low error, while new states produce high error, so the agent is pushed toward unexplored regions. Normalizing the intrinsic reward with running statistics helps keep it on a useful scale across episodes. RND was used in Montezuma's Revenge and other hard-exploration tasks, and it is a common baseline for exploration research. Its weakness is stochasticity: random visual noise is always unpredictable and therefore always "novel." Combine it with task reward, control the bonus scale, and evaluate whether exploration improves real performance rather than just state coverage.

**Use it when:** You need a simple novelty bonus in a deterministic or mostly deterministic environment with sparse rewards.

**Avoid it when:** Observations contain random distractors, or task reward is dense enough that exploration bonuses only add noise.

**See also:** [Intrinsic Curiosity Module (ICM)](#intrinsic-curiosity-module), [Reinforcement Learning](#reinforcement-learning), [Deep Q-Networks (DQN Family)](#deep-q-networks).

**Sources:** Burda, Edwards, Storkey & Klimov, *Exploration by Random Network Distillation* (ICLR 2019); Pathak, Agrawal, Efros & Darrell, *Curiosity-driven Exploration by Self-supervised Prediction* (ICML 2017).

<a id="gail"></a>
### Generative Adversarial Imitation Learning (GAIL)

**Family:** Reinforcement learning › Imitation learning  
**Maturity:** Specialized  
**Covers:** Generative Adversarial Imitation Learning, GAIL, adversarial imitation learning, occupancy-measure matching

**What it does:** Trains a policy to imitate expert behavior by using a discriminator to distinguish expert state-action pairs from those generated by the learner.

**Improves:** Learns behavior from expert trajectories without hand-designing a reward function, and can reproduce complex sequential actions.

**Makes worse:** Inherits the instability of adversarial training, can suffer from discriminator exploitation, and needs many expert trajectories and environment interactions.

**Pros:**
- Avoids the difficult task of specifying a reward for imitation.
- Can match behavior beyond simple supervised cloning because it compares visited state-action distributions.

**Cons:**
- Adversarial training is noisy and requires careful balancing of policy and discriminator updates.
- The discriminator reward can be gamed, and the method offers weak guarantees of expert-level performance.

**Full description:** GAIL frames imitation as a two-player game. A generator policy produces trajectories, and a discriminator tries to tell policy state-action pairs from expert state-action pairs. The discriminator's score becomes a reward that the policy tries to maximize. In theory, the policy matches the expert's occupancy measure, not just the next action given expert states. This is useful because small errors in behavior cloning can compound when the learner visits states that were never in the expert data. In practice, GAIL is a GAN in an RL loop: it is unstable, needs regularization, and can reward policies that fool the discriminator rather than behave correctly. Compare it with behavior cloning, inverse reinforcement learning, and diffusion policies. Use a strong expert dataset, monitor discriminator accuracy and task metrics, and keep a supervised imitation baseline.

**Use it when:** You have expert trajectories but no reliable reward function and need sequential imitation that goes beyond supervised cloning.

**Avoid it when:** Expert data is limited, training stability is critical, or a supervised policy already performs well.

**See also:** [DAgger](#dagger), [Offline RL](#offline-rl), [Reinforcement Learning](#reinforcement-learning).

**Sources:** Ho & Ermon, *Generative Adversarial Imitation Learning* (NeurIPS 2016); Ross, Gordon & Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (AISTATS 2011).

<a id="dagger"></a>
### DAgger

**Family:** Reinforcement learning › Imitation learning  
**Maturity:** Established  
**Covers:** DAgger, Dataset Aggregation, iterative imitation learning, on-policy expert labeling

**What it does:** Iteratively runs the current learner, asks an expert to label the states the learner visits, adds those labels to the dataset, and retrains.

**Improves:** Reduces the distribution shift of behavior cloning, where small errors lead the learner into unseen states, and can provide strong imitation guarantees under no-regret assumptions.

**Makes worse:** Requires an expert available to label learner-generated states, which can be expensive, slow, or unsafe during real-world rollouts.

**Pros:**
- Trains on the states the learner actually reaches instead of only expert states.
- Simple in concept and compatible with many policy classes.

**Cons:**
- Repeated data collection and expert querying can be costly.
- Early learner rollouts can be poor or unsafe, requiring simulation or a human supervisor.

**Full description:** Behavior cloning trains on expert state-action pairs, but at deployment the policy sees states caused by its own mistakes. DAgger addresses this by aggregating data from the learner's state distribution. At each round, the current policy rolls out in the environment, an expert labels the visited states with the correct action, and the new labeled data is merged with the existing dataset. The policy is then retrained. This on-policy data collection reduces compounding error and comes with a classic no-regret bound in the imitation setting. The main constraint is expert access: labeling every rollout state is expensive, and letting an early policy control a robot or live system can be unsafe. Practical versions use a simulator, a safety monitor, or a mixture of expert and learner actions. Use DAgger when interactive expert labeling is feasible and distribution shift is hurting imitation.

**Use it when:** An expert can label learner-generated states safely and behavior cloning suffers from compounding errors.

**Avoid it when:** Expert time is unavailable, learner rollouts are unsafe, or offline expert data already covers the deployment distribution.

**See also:** [GAIL](#gail), [Offline RL](#offline-rl), [Reinforcement Learning](#reinforcement-learning).

**Sources:** Ross, Gordon & Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (AISTATS 2011); Ross & Bagnell, *Efficient Reductions for Imitation Learning* (AISTATS 2010).

<a id="offline-to-online-rl"></a>
### Offline-to-Online RL

**Family:** Reinforcement learning › Training regimes  
**Maturity:** Specialized  
**Covers:** Offline-to-Online RL, offline pretraining then online fine-tuning, batch-to-online RL, data-efficient online adaptation

**What it does:** Pretrains a policy or value function on a fixed offline dataset, then continues learning with limited online interaction in the environment.

**Improves:** Uses logged data to reduce unsafe or expensive exploration, then lets online interaction correct the distribution shift and improve beyond the dataset.

**Makes worse:** A conservative offline initialization can slow online adaptation, while an aggressive one can make early online updates unstable. Transition design is delicate.

**Pros:**
- Combines the safety of offline data with the improvement potential of online feedback.
- Often reaches good policies with far fewer live environment steps than pure online RL.

**Cons:**
- Algorithm design must handle the change in data distribution between phases.
- Online exploration still carries risk, and the offline dataset can bias which skills are easy to acquire.

**Full description:** Offline-to-online RL starts with a dataset of transitions, trains a policy or value function under conservatism, and then switches to online interaction. Early online updates often fail because conservative methods suppress actions outside the dataset, while less conservative methods overestimate those actions. Methods such as advantage-weighted actor-critic and calibrated value updates try to bridge this gap. The approach is attractive when a simulator or logged system provides useful prior data but final performance needs real feedback. It is also used in recommendation and robotics pipelines. Evaluate both the offline starting point and the online learning curve, and keep a safety filter or human approval step during the online phase. Define a clear stopping rule so the policy does not drift into harmful behavior after the initial improvement.

**Use it when:** You have useful logged experience and limited, costly, or risky access to the live environment.

**Avoid it when:** The offline dataset is irrelevant or biased, or online interaction cannot be made safe.

**See also:** [Offline RL](#offline-rl), [Reinforcement Learning](#reinforcement-learning), [PPO](#ppo).

**Sources:** Nair, Dalal, Gupta & Levine, *Accelerating Online Reinforcement Learning with Offline Datasets* (2020); Levine, Kumar, Tucker & Fu, *Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems* (2020).

<a id="hierarchical-rl-and-options"></a>
### Hierarchical RL and Options

**Family:** Reinforcement learning › Temporal abstraction  
**Maturity:** Specialized  
**Covers:** Hierarchical RL, options framework, semi-MDP, skills, temporal abstraction, option termination

**What it does:** Lets a high-level policy choose temporally extended skills or options while lower-level policies execute them over several steps.

**Improves:** Handles long-horizon tasks by reducing the effective planning horizon, encourages reusable skills, and can help exploration and transfer.

**Makes worse:** Adds the problem of discovering or designing options, introduces non-stationary learning between levels, and makes credit assignment and debugging harder.

**Pros:**
- Reuses learned skills across tasks and shortens the horizon for high-level decisions.
- Provides a formal framework through semi-MDPs for reasoning about duration and termination.

**Cons:**
- Poorly designed options can trap the agent or terminate too early or too late.
- Hierarchical training often needs careful staged objectives or off-policy corrections.

**Full description:** The options framework models a temporally extended action with three parts: an initiation set, an option policy, and a termination condition. A high-level policy selects an option; the low-level option executes primitive actions until it terminates. This creates a semi-Markov decision process, where decisions occur at variable time intervals. Hierarchical RL can discover options, learn them from demonstrations, or define them by hand. The promise is better scaling to long horizons and reuse of skills such as walking, grasping, or navigating to a room. The difficulty is that two levels learn at once: low-level options change while the high-level policy relies on them. Use hierarchical structures when tasks naturally decompose into reusable skills, define clear termination conditions, and evaluate both levels; for short-horizon tasks, flat RL is simpler and often stronger.

**Use it when:** A task decomposes into reusable multi-step skills and the horizon is too long for flat RL.

**Avoid it when:** The task is short, skills are unknown and cannot be discovered reliably, or two-level non-stationarity cannot be managed.

**See also:** [Reinforcement Learning](#reinforcement-learning), [Offline-to-Online RL](#offline-to-online-rl), [PPO](#ppo).

**Sources:** Sutton, Precup & Singh, *Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning* (Artificial Intelligence 1999); Nachum et al., *Data-Efficient Hierarchical Reinforcement Learning* (NeurIPS 2018).

<a id="q-learning-and-sarsa"></a>
### Q-Learning and SARSA

**Family:** Reinforcement learning › Value-based control  
**Maturity:** Established  
**Covers:** Q-learning, SARSA, tabular Q-learning, on-policy and off-policy value learning, temporal-difference control, TD control

**What it does:** Learns an action-value function `Q(s, a)` from temporal-difference errors. Q-learning bootstraps from the best next action, while SARSA bootstraps from the action the behavior policy actually takes next.

**Improves:** Gives model-free control without learning environment dynamics. Q-learning can learn an optimal policy from off-policy data, while SARSA accounts for the exploration policy and can behave more conservatively near risky states.

**Makes worse:** Tabular tables and linear approximations do not scale to large or continuous state spaces. Q-learning's max operator tends to overestimate values with function approximation, and both methods need good exploration and reward design.

**Pros:**
- Simple, well-understood algorithms and useful baselines for small or discrete problems.
- Q-learning is off-policy, so it can reuse old transitions and supports experience replay.
- SARSA's on-policy target can be safer when exploration itself is dangerous.

**Cons:**
- No direct handling of high-dimensional observations or continuous actions.
- Function approximation can be unstable or diverge, motivating DQN and actor-critic methods.
- Sparse or mis-specified rewards expose both methods to slow learning or reward hacking.

**Full description:** Q-learning updates `Q(s, a)` toward `r + gamma * max_a' Q(s', a')`. SARSA updates toward the reward plus the value of the next action actually selected, `r + gamma * Q(s', a')`. The classic cliff-walking example shows the difference: Q-learning learns the shortest path along the cliff but may fall during exploratory moves, while SARSA learns a safer route under the same epsilon-greedy exploration. With neural networks, deep Q-networks add experience replay, target networks, and gradient clipping to stabilize training. Use tabular Q-learning and SARSA to teach value bootstrapping or solve small discrete problems. For images, continuous control, or language-action spaces, move to deep Q-networks, actor-critic methods, or policy-gradient methods. Evaluate true episode return under the deployed policy, not only the temporal-difference error, and decay exploration with the task's risk tolerance in mind.

**Use it when:** You have a small discrete action space, a reliable simulator, and want a simple model-free control baseline.

**Avoid it when:** States are high-dimensional, actions are continuous, or exploration is expensive and unsafe.

**See also:** [Deep Q-Networks (DQN Family)](#deep-q-networks), [Policy and Value Functions](#policy-and-value-functions), [Actor-Critic](#actor-critic)

**Sources:** Watkins & Dayan, *Q-learning* (Machine Learning, 1992); Rummery & Niranjan, *On-line Q-learning using connectionist systems* (1994); Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018).

<a id="generalized-advantage-estimation"></a>
### Generalized Advantage Estimation (GAE)

**Family:** Reinforcement learning › Actor-critic  
**Maturity:** Established  
**Covers:** GAE, generalized advantage estimation, lambda return, advantage estimation, TD(lambda) advantage

**What it does:** Computes advantage targets for a policy-gradient method by exponentially averaging temporal-difference errors with a parameter `lambda`, balancing bias from the learned value function against the variance of Monte Carlo returns.

**Improves:** Reduces gradient variance in actor-critic methods such as PPO and A2C. One parameter gives a smooth trade-off between one-step TD targets and full Monte Carlo returns, and the estimate is easy to compute alongside a rollout.

**Makes worse:** Adds a critic and value loss to train and tune. High `lambda` raises variance, low `lambda` relies more on an inaccurate critic, and masks, truncation, and reward scaling can distort the targets if handled carelessly.

**Pros:**
- Widely implemented and well understood in PPO, A2C, and RLHF pipelines.
- Offers a single bias-variance control that is easy to sweep.
- Uses rollout data efficiently compared with pure Monte Carlo returns.

**Cons:**
- Depends on a learned value function that can be wrong or unstable.
- Terminal states, time limits, and variable-length trajectories need careful masking.
- Advantage normalization and reward scaling change behavior across tasks and model sizes.

**Full description:** Define the temporal-difference error `delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)`. GAE sums these errors as `A_t = sum_l (gamma * lambda)^l * delta_{t+l}`. With `lambda = 0`, the advantage is a one-step TD error: low variance but biased by the critic. With `lambda = 1`, it becomes a Monte Carlo advantage: unbiased for the true value but high variance. PPO commonly uses an intermediate value such as 0.95. In language-model RL, token rewards are often zero until a final answer or per-token KL penalty, so masks and sequence-level reward assignment matter. GAE also interacts with rollout truncation: do not treat a time-limit cutoff as a true terminal state unless the bootstrap is handled correctly. Monitor explained variance, value loss, policy entropy, approximate KL, and true task reward. Use GAE when you already have a critic and want lower-variance policy gradients; if rewards are extremely sparse, the critic and credit assignment need more attention than the lambda value itself.

**Use it when:** You train an actor-critic or PPO policy with a value network and want stable, tunable advantage estimates.

**Avoid it when:** You cannot train a reliable critic or use a pure Monte Carlo or group-relative method that does not need one.

**See also:** [PPO](#ppo), [Actor-Critic](#actor-critic), [Policy and Value Functions](#policy-and-value-functions)

**Sources:** Schulman, Moritz, Levine, Jordan & Abbeel, *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (ICLR 2016); Schulman et al., *Proximal Policy Optimization Algorithms* (2017).

<a id="model-editing"></a>
### Model Editing

**Family:** Training › Model editing and reuse  
**Maturity:** Research  
**Covers:** model editing, knowledge editing, locate-and-edit, ROME, MEMIT, rank-one model editing, factual editing, direct weight edits

**What it does:** Changes a small set of model weights, or attaches a localized update, so the model gives a new answer for a specific fact or behavior without full fine-tuning. Locate-and-edit methods first identify weights linked to a subject-relation fact, then apply a targeted update.

**Improves:** Makes narrow factual corrections cheap compared with retraining or full fine-tuning. It can update stale knowledge while leaving most parameters unchanged, and an edit record can support audit and rollback.

**Makes worse:** Updates can ripple into related facts, conflict with later edits, or degrade unrelated abilities. It is hard to prove that an old fact is gone, so model editing is not reliable unlearning or privacy deletion.

**Pros:**
- Targeted updates cost far less than full fine-tuning or retraining from scratch.
- Edit records can be versioned, inspected, and rolled back in a managed deployment.

**Cons:**
- Sequential edits can interfere, and effects on nearby facts are difficult to predict.
- Benchmarks often cover narrow fact triples and may miss broad capability regressions.

**Full description:** Model editing aims to change what a model knows at the parameter level. Early locate-and-edit work, such as ROME, finds the feed-forward weights that mediate a subject-relation association and applies a rank-one update. MEMIT extends the idea to many facts at once. Other methods add external memory or small adapters rather than editing the base weights. This is different from model merging and task arithmetic, which combine existing fine-tunes without targeting one fact. Evaluate edits on four axes: edit success on paraphrases, locality on unrelated facts, generation quality, and robustness after many sequential edits. Use model editing only for narrow corrections where you can test side effects and keep a fallback. Prefer fixing the source data or retraining when a fact is private, contested, or widely connected.

**Use it when:** You need a narrow, testable factual correction and can audit side effects on nearby knowledge.

**Avoid it when:** The goal is broad capability change, reliable privacy deletion, or high-stakes knowledge that needs strong guarantees.

**See also:** [Model Merging](#model-merging), [Task Arithmetic](#task-arithmetic), [LoRA](#lora)

**Sources:** Meng et al., *Locating and Editing Factual Associations in GPT* (ROME, 2022); Meng et al., *Mass-Editing Memory in a Transformer* (MEMIT, 2023); Yao et al., *Editing Large Language Models: Problems, Methods, and Opportunities* (2023).

<a id="multi-task-learning"></a>
### Multi-Task Learning

**Family:** Training › Learning regimes  
**Maturity:** Established  
**Covers:** multi-task learning, MTL, joint training, shared trunk, task heads, auxiliary tasks, negative transfer, task interference

**What it does:** Trains one shared network on several tasks at the same time, with shared parameters and task-specific heads or losses. Each task provides a learning signal that can shape the shared representation.

**Improves:** Improves data efficiency and representation reuse when tasks are related. Auxiliary tasks can regularize the shared model, and one model can serve several outputs with lower serving cost than separate models.

**Makes worse:** Tasks can interfere, causing negative transfer where adding a task hurts another. Conflicting gradients, imbalanced data, and poorly weighted losses can let one task dominate or stall training.

**Pros:**
- Shares computation and representation across related tasks.
- Auxiliary tasks can improve a low-resource target task through shared structure.

**Cons:**
- Negative transfer and gradient conflict require tuning and monitoring.
- Per-task metrics and loss weights become another source of operational complexity.

**Full description:** Multi-task learning usually shares a trunk and splits into task-specific heads, though soft parameter sharing and cross-task attention are also used. A combined loss is a weighted sum of task losses, sometimes with task sampling weights or gradient-balancing methods. The main risk is that tasks pull the shared representation in different directions. A task with more data or a larger loss scale can dominate unless weights, sampling, or gradient projections correct it. Evaluate every task, the worst task, and slices within each task; a strong average can hide a regression in a small task. Use multi-task learning when tasks share structure, data, and deployment constraints, such as several extraction labels or multiple instruction skills. Avoid it when tasks conflict, need different input pipelines, or require independent release cycles. In large-model training, the same issues appear in multi-task instruction tuning and mixed-objective post-training.

**Use it when:** Related tasks can share a model and you can measure per-task effects and tune task balance.

**Avoid it when:** Tasks conflict strongly, need separate data pipelines, or must be updated and evaluated independently.

**See also:** [Pretraining](#pretraining), [Adapter Layers](#adapter-layers), [Full Fine-Tuning](#full-fine-tuning), [Model Merging](#model-merging)

**Sources:** Caruana, *Multitask Learning* (1997); Ruder, *An Overview of Multi-Task Learning in Deep Neural Networks* (2017).


