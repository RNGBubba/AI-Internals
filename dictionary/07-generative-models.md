# Generative Model Families

This file covers the main ways a model learns and samples from a data distribution: autoregressive factorization, latent-variable models, adversarial games, and diffusion, score, flow, consistency, and invertible-flow generators. Entries focus on the mechanism, where the family helps, what it makes harder, and how to choose between families. Aliases and close variants are grouped under one canonical entry.

<a id="autoregressive-model"></a>
### Autoregressive Model

**Family:** Generative models › Likelihood factorization  
**Maturity:** Established  
**Covers:** Autoregressive Model, autoregressive generator, autoregressive factorization, causal factorization, WaveNet (audio autoregression; full entry in the audio section)

**What it does:** Factorizes the probability of a data sequence into a product of conditional probabilities, so each output is predicted from the outputs that came before it.

**Improves:** Gives an exact likelihood objective, supports streaming generation, and turns a hard joint prediction problem into a sequence of simpler next-step predictions.

**Makes worse:** Sampling is sequential because every new element waits for the previous one. Errors can accumulate, and the model cannot easily revise earlier choices.

**Pros:**
- Trains with a stable, tractable likelihood such as cross-entropy.
- Scales well to very large datasets and long training runs.

**Cons:**
- Generation latency grows with output length and resists naive parallel sampling.
- A fixed ordering can be unnatural for images, sets, or other unordered data.

**Full description:** An autoregressive model writes `p(x) = p(x_1) p(x_2 | x_1) ... p(x_T | x_<T)`. Training uses teacher forcing: the model sees real earlier elements and predicts the next one. At sampling time it feeds its own predictions back in, one step at a time. The pattern covers language models, PixelCNN-style image generators, and WaveNet-style audio generators. Teacher forcing makes training parallel, but it creates a mismatch with inference, where mistakes become inputs. Techniques such as scheduled sampling, beam search, and better decoding reduce this exposure bias but do not remove it. Use autoregression when exact likelihood, streaming output, and variable-length generation matter. Consider diffusion or non-autoregressive alternatives when parallel generation and global revision matter more.

**Use it when:** You need a tractable likelihood, natural streaming output, or a proven design for text, code, audio waveforms, or other ordered data.

**Avoid it when:** Latency must be low for long outputs and the data can be refined globally, or when the chosen ordering imposes a harmful bias.

**See also:** [Language Model](#language-model), [Non-Autoregressive Generator](#non-autoregressive-generator), [PixelCNN and PixelRNN](#pixelcnn-and-pixelrnn); WaveNet in the audio file

**Sources:** Bengio et al., *Neural Probabilistic Language Models* (2003); Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapters on sequence modeling and deep generative models.

<a id="language-model"></a>
### Language Model

**Family:** Generative models › Sequence models  
**Maturity:** Established  
**Covers:** Language Model, neural language model, autoregressive language model, next-token predictor, causal language model

**What it does:** Assigns probabilities to token sequences and usually predicts a distribution over the next token given the tokens already seen.

**Improves:** Enables open-ended text generation, prompting, in-context learning, summarization, translation, and many tasks that can be written as a continuation.

**Makes worse:** A fluent continuation can still be false, unsafe, or inconsistent. Probabilistic fit rewards likely text, not truth or careful reasoning.

**Pros:**
- One training objective supports a very wide range of downstream tasks.
- Scales predictably with data, parameters, and compute over broad ranges.

**Cons:**
- Hallucination and memorization are difficult to separate from useful knowledge.
- Serving long contexts and long outputs is expensive.

**Full description:** A neural language model represents context as vectors and outputs a score for every token in a vocabulary, usually with a softmax over logits. Modern large language models are mostly decoder-only Transformers trained on next-token prediction, often followed by instruction tuning and preference learning. The objective is simple, but it produces rich behavior: the model learns syntax, facts, style, and some reasoning-like procedures from the statistics of text. Perplexity measures how well the model predicts held-out text, not whether it reasons correctly or follows instructions. Evaluation therefore needs task-specific tests and checks for contamination. When using a language model as a component, define the interface, context budget, and failure behavior explicitly instead of treating fluent output as verified truth.

**Use it when:** You need flexible text or code generation, understanding, or a general-purpose interface that can be adapted to many tasks.

**Avoid it when:** You need deterministic, auditable symbolic answers and cannot check the model's output; use a solver, database, or verified pipeline instead.

**See also:** [Autoregressive Model](#autoregressive-model), [Denoising Language Model](#denoising-language-model), [Masked Autoregressive Model](#masked-autoregressive-model)

**Sources:** Jurafsky & Martin, *Speech and Language Processing* (3rd edition draft), chapters on language modeling; Bengio et al., *Neural Probabilistic Language Models* (2003); Brown et al., *Language Models are Few-Shot Learners* (2020).

<a id="masked-autoregressive-model"></a>
### Masked Autoregressive Model

**Family:** Generative models › Density estimation  
**Maturity:** Specialized  
**Covers:** Masked Autoregressive Model, masked autoregressive density estimator, MADE, masked autoregressive network, autoregressive density estimator

**What it does:** Uses masked weight connections so that each output depends only on a permitted subset of inputs, giving an autoregressive factorization while computing all conditionals in one forward pass.

**Improves:** Evaluates many conditional distributions in parallel during training and density estimation, with an exact likelihood and little extra machinery.

**Makes worse:** The chosen variable ordering limits which dependencies the model can express directly. Masked layers add implementation constraints, and fast sequential sampling is not automatic.

**Pros:**
- Exact tractable likelihood with one pass over the inputs.
- Useful for tabular, continuous, and other non-sequence data.

**Cons:**
- Ordering is a design choice that changes the model's inductive bias.
- Not a natural fit for large free-running sequence generators.

**Full description:** A masked autoregressive model applies binary masks to weight matrices so that output `i` can see only inputs `1 ... i-1` for a fixed ordering. The MADE architecture showed how ordinary feed-forward layers can implement this pattern efficiently. The same idea drives Masked Autoregressive Flow, which stacks autoregressive transformations for flexible density estimation. Because the conditionals are computed together, training is parallel, but generating a sample still requires a sequential pass unless the model is combined with an inverse or flow design. Use masked autoregression when you need exact likelihoods for continuous or tabular data and can choose a reasonable ordering. For high-dimensional images or language, other generators usually offer better sampling or stronger inductive bias.

**Use it when:** You need exact density estimation for tabular or continuous data and parallel evaluation of the conditionals matters.

**Avoid it when:** The variables have no sensible ordering, or you need fast parallel sampling from a high-dimensional sequence.

**See also:** [Autoregressive Model](#autoregressive-model), [Autoregressive Normalizing Flows](#autoregressive-normalizing-flows), [Variational Autoencoder (VAE)](#variational-autoencoder-vae)

**Sources:** Germain et al., *MADE: Masked Autoencoder for Distribution Estimation* (2015); Papamakarios, Pavlakou & Murray, *Masked Autoregressive Flow for Density Estimation* (2017).

<a id="pixelcnn-and-pixelrnn"></a>
### PixelCNN and PixelRNN

**Family:** Generative models › Image autoregression  
**Maturity:** Established  
**Covers:** PixelCNN, PixelRNN, masked convolution, pixel autoregressive model, PixelCNN++ family

**What it does:** Generates an image pixel by pixel in a fixed raster order. PixelRNN uses recurrent layers, while PixelCNN uses convolutions with causal masks so each pixel sees only pixels already generated.

**Improves:** Provides an exact likelihood for images, stable training, and useful density estimates for compression and anomaly detection.

**Makes worse:** Sampling a high-resolution image requires one network evaluation per pixel or per small group, so generation is slow. The raster order is arbitrary and can make global structure harder to capture.

**Pros:**
- Tractable likelihood and straightforward training objective.
- PixelCNN training parallelizes across pixel positions better than a plain recurrent model.

**Cons:**
- Sequential sampling is expensive for large images.
- Fixed scan order can create directional artifacts and awkward long-range dependencies.

**Full description:** PixelRNN models the image as a sequence of pixels and carries a recurrent state from one pixel to the next. PixelCNN replaces recurrence with masked convolutions, including masked or gated variants that keep the receptive field causal. Both models assign a likelihood to every pixel given its predecessors. Training is more parallel than sampling because the true prefix is known, but generation must proceed in order. PixelCNN++ improved the output distribution and architecture, and these models remain useful when a tractable image likelihood is needed. They are usually not the best choice for fast high-resolution synthesis; diffusion and latent-variable models became more common for that role. Use PixelCNN or PixelRNN for density estimation, compression research, or small images where exact likelihood matters.

**Use it when:** You need an explicit image likelihood or work at modest resolution and sequential sampling is acceptable.

**Avoid it when:** You need fast generation of large images or strong global coherence across many pixels.

**See also:** [Autoregressive Model](#autoregressive-model), [Diffusion Model](#diffusion-model), [Variational Autoencoder (VAE)](#variational-autoencoder-vae)

**Sources:** van den Oord, Kalchbrenner & Kavukcuoglu, *Pixel Recurrent Neural Networks* (2016); van den Oord et al., *Conditional Image Generation with PixelCNN Decoders* (2016); Salimans et al., *PixelCNN++* (2017).

<a id="non-autoregressive-generator"></a>
### Non-Autoregressive Generator

**Family:** Generative models › Parallel generation  
**Maturity:** Specialized  
**Covers:** Non-Autoregressive Generator, non-autoregressive model, NAT, non-autoregressive translation, iterative refinement generator

**What it does:** Predicts many output positions in parallel instead of conditioning each new token on a generated prefix. Many systems first predict a length or a rough draft, then refine the sequence over a few passes.

**Improves:** Sampling latency and hardware use, because positions can be produced together rather than one after another.

**Makes worse:** Output quality can drop because positions are predicted without observing each other. The model must handle multiple plausible alignments or answers, which often causes averaged or repetitive output.

**Pros:**
- Much lower latency than sequential generation at the same model size.
- Fits well on accelerators that are underused during single-token decoding.

**Cons:**
- Conditional-independence assumptions hurt coherence and accuracy.
- Often needs distillation, iterative refinement, or a separate length model to work well.

**Full description:** A non-autoregressive generator removes the left-to-right dependency chain. Early machine translation models predicted every target token from the source alone; later work added iterative refinement, masking, and latent variables to recover dependencies. The main obstacle is the multimodality problem: the same source can have several valid translations, and independent per-position likelihood training tends to spread probability across them. Distillation from an autoregressive teacher reduces this problem but adds a teacher and training stage. The same idea appears in masked generative models and diffusion language models, which generate or revise groups of tokens in parallel. Use non-autoregressive generation when latency dominates and you can measure quality carefully. Do not assume it preserves the exact distribution of an autoregressive model unless the design proves it.

**Use it when:** You need fast parallel generation and can accept a separate refinement stage or distillation pipeline.

**Avoid it when:** Every token depends strongly on earlier choices, or the task has no cheap way to verify and refine the parallel draft.

**See also:** [Autoregressive Model](#autoregressive-model), [Masked Diffusion Language Model](#masked-diffusion-language-model), [Autoregressive Diffusion Hybrid](#autoregressive-diffusion-hybrid)

**Sources:** Gu et al., *Non-Autoregressive Neural Machine Translation* (2018); Ghazvininejad et al., *Mask-Predict: Parallel Decoding of Conditional Masked Language Models* (2019).

<a id="denoising-language-model"></a>
### Denoising Language Model

**Family:** Generative models › Corrupted-text generation  
**Maturity:** Established  
**Covers:** Denoising Language Model, Masked Language Model (MLM), masked-token prediction, sequence-to-sequence denoising, span corruption, BART-style denoising, T5-style denoising

**What it does:** Corrupts text by masking, deleting, permuting, or replacing tokens, then trains a model to reconstruct the clean text or the missing spans.

**Improves:** Lets the model use context from both sides during training, produces strong representations for understanding and editing, and supports tasks such as fill-in-the-blank and text restoration.

**Makes worse:** A model trained only to denoise fixed-length corrupted input is not automatically a fluent open-ended generator. The corruption process also creates a mismatch with clean text at use time.

**Pros:**
- Uses bidirectional context and can exploit unlabeled text efficiently.
- Adapts naturally to editing, retrieval, and encoder-decoder generation.

**Cons:**
- Needs explicit conditioning or an encoder-decoder design for free generation.
- The choice of corruption and mask rate strongly affects what is learned.

**Full description:** Masked language modeling hides selected tokens and asks the model to recover them from the remaining context, as in BERT. Denoising autoencoding corrupts a whole sequence and reconstructs it, as in BART. Span corruption replaces contiguous spans with sentinel tokens and asks an encoder-decoder model to regenerate them, as in T5. These objectives teach useful bidirectional or sequence-to-sequence representations, but they are not the same as causal generation. When the goal is classification, retrieval, or editing, a denoising objective can be more sample-efficient than next-token prediction. When the goal is open-ended generation, combine denoising pretraining with a decoder or an autoregressive objective. Always report the corruption process, because it defines what the model has actually learned.

**Use it when:** You need strong representations, text editing, or an encoder-decoder model that reconstructs or transforms sequences.

**Avoid it when:** You need a simple autoregressive generator, or your corruption process does not match the errors the deployed system will see.

**See also:** [Language Model](#language-model), [Masked Autoregressive Model](#masked-autoregressive-model), [Non-Autoregressive Generator](#non-autoregressive-generator)

**Sources:** Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (2019); Lewis et al., *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension* (2020); Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (2020).

<a id="variational-autoencoder-vae"></a>
### Variational Autoencoder (VAE)

**Family:** Generative models › Latent-variable models  
**Maturity:** Established  
**Covers:** Variational Autoencoder (VAE), VAE, autoencoding variational Bayes, VAE prior, learned latent prior, latent-variable autoencoder

**What it does:** An encoder maps each input to the parameters of an approximate posterior over a latent vector. A decoder reconstructs the input from a latent sample, and training maximizes a lower bound on the data log-likelihood.

**Improves:** Gives a principled latent-variable model with a smooth latent space, fast sampling, and a useful compressed representation for generation and downstream tasks.

**Makes worse:** Reconstructions are often blurry because the likelihood and KL terms favor averaged explanations. The bound is loose, and parts of the latent code can stop carrying information, a failure called posterior collapse.

**Pros:**
- Provides a clean probabilistic framework with a tractable training objective.
- Sampling and latent interpolation are fast compared with iterative generators.

**Cons:**
- The reconstruction quality can lag behind GANs or diffusion on rich images.
- Balancing reconstruction, KL regularization, and posterior capacity takes care.

**Full description:** The VAE objective is the evidence lower bound: reconstruct the data while keeping the approximate posterior `q(z | x)` close to a prior `p(z)`. The reparameterization trick writes a latent sample as a deterministic function of noise, which lets gradients flow through the sampling step. The prior is usually a standard Gaussian, though learned priors such as a mixture prior can be used. VAEs are strong when a compact continuous latent space matters: they support interpolation, compression, and latent-variable control. They are weaker when pixel-perfect samples matter, unless paired with a powerful decoder, perceptual loss, discrete latents, or diffusion in the latent space. When a VAE is used only as the encoder for another generator, state that role clearly rather than evaluating it as a standalone image generator.

**Use it when:** You need a fast probabilistic encoder-decoder, a smooth latent space, or a compact representation for another generative model.

**Avoid it when:** You need sharp high-resolution samples from a standalone model and cannot afford a stronger decoder or latent diffusion stage.

**See also:** [β-VAE](#beta-vae), [VQ-VAE](#vq-vae), [Latent Diffusion](#latent-diffusion)

**Sources:** Kingma & Welling, *Auto-Encoding Variational Bayes* (2014); Rezende, Mohamed & Wierstra, *Stochastic Backpropagation and Approximate Inference in Deep Generative Models* (2014).

<a id="beta-vae"></a>
### β-VAE

**Family:** Generative models › Disentangled latent variables  
**Maturity:** Research  
**Covers:** β-VAE, beta-VAE, disentangled VAE, β-weighted VAE

**What it does:** Adds a coefficient β to the KL term of the VAE objective, usually greater than one, to put more pressure on the latent code and encourage separate factors of variation.

**Improves:** Can produce more disentangled and interpretable latent directions, which makes controlled generation and analysis easier in suitable datasets.

**Makes worse:** Stronger KL pressure usually lowers reconstruction quality and can discard useful information. Disentanglement is not guaranteed by the objective alone.

**Pros:**
- A one-line change to a standard VAE objective.
- Offers an explicit knob for the reconstruction-versus-regularization trade-off.

**Cons:**
- Good disentanglement often depends on the dataset, architecture, and careful tuning of β.
- Results are hard to compare across papers because disentanglement metrics differ.

**Full description:** A standard VAE uses an unweighted KL term. β-VAE scales it by β, so the model pays more for carrying information about the input in the latent code. Higher β tends to produce latents that vary along fewer independent factors, which can make each factor easier to interpret. The cost is reconstruction fidelity: if β is too large, the decoder loses details or the posterior collapses. Later work adds total-correlation penalties or other decompositions to target disentanglement more directly. Treat "disentangled" as an empirical claim that needs a stated dataset and metric, not as a property of every β-VAE. Use β-VAE in representation learning or controlled generation experiments where the latent structure is the goal.

**Use it when:** You care about interpretable latent factors and can measure reconstruction quality and disentanglement together.

**Avoid it when:** You need maximum sample fidelity, or your data does not have independent factors that a simple KL pressure can recover.

**See also:** [Variational Autoencoder (VAE)](#variational-autoencoder-vae), [VQ-VAE](#vq-vae)

**Sources:** Higgins et al., *β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework* (2017); Chen et al., *Isolating Sources of Disentanglement in Variational Autoencoders* (2018).

<a id="vq-vae"></a>
### VQ-VAE

**Family:** Generative models › Discrete latent variables  
**Maturity:** Established  
**Covers:** VQ-VAE, Vector Quantized Variational Autoencoder, VQ-VAE-2, hierarchical VQ-VAE, Residual VQ (RVQ), Grouped Residual VQ, codebook collapse, straight-through estimator

**What it does:** Maps each encoder output to the nearest vector in a learned codebook, sends the code indices to a decoder, and passes gradients through the selection with a straight-through estimator.

**Improves:** Produces compact discrete representations without the usual VAE posterior-collapse problem, and gives tokens that a Transformer or diffusion model can model with sharper reconstructions.

**Makes worse:** Codebook entries can collapse or go unused, quantization adds error, and training a two-stage encode-then-generate pipeline adds complexity and latency.

**Pros:**
- Discrete codes are a natural interface for autoregressive and masked generative models.
- Strong compression with a simple reconstruction objective.

**Cons:**
- Codebook utilization is hard to keep balanced.
- Reconstruction quality depends heavily on codebook size and auxiliary losses.

**Full description:** An encoder produces a continuous vector, and a vector quantizer replaces it with the closest codebook entry. The decoder reconstructs from those entries. Because nearest-neighbor selection is not differentiable, training uses straight-through gradients plus a commitment loss that keeps encoder outputs near their assigned codes. VQ-VAE-2 stacks two levels of discrete codes so a coarse level captures global structure and a fine level adds detail. Residual VQ applies several quantizers in sequence to encode a vector with increasing precision; grouped residual VQ splits channels into groups before residual coding. These methods are widely used for image and audio tokenization, including latent diffusion and neural audio codecs. Watch for codebook collapse, unused entries, and the cost of training a separate prior over the resulting tokens.

**Use it when:** You need discrete compressed tokens for another generator, or a high-fidelity autoencoder for images or audio.

**Avoid it when:** You only need a continuous latent and do not want codebook tuning, or the extra quantization error would hurt a precision-sensitive task.

**See also:** [VQGAN](#vqgan), [Latent Diffusion](#latent-diffusion), [Autoregressive Model](#autoregressive-model); Residual Vector Quantization in the audio file

**Sources:** van den Oord, Vinyals & Kavukcuoglu, *Neural Discrete Representation Learning* (2017); Razavi, van den Oord & Vinyals, *Generating Diverse High-Fidelity Images with VQ-VAE-2* (2019); Zeghidour et al., *SoundStream* (2021).

<a id="vqgan"></a>
### VQGAN

**Family:** Generative models › Discrete image tokenizers  
**Maturity:** Established  
**Covers:** VQGAN, VQ-GAN, vector-quantized GAN, Taming Transformers, perceptual and adversarial codebook training

**What it does:** Trains a discrete VQ-VAE-style autoencoder with a discriminator and perceptual losses, then models the resulting image tokens with an autoregressive or other sequence model.

**Improves:** Gives sharper high-resolution reconstructions than a plain VQ-VAE and compresses images enough for Transformers to model them at practical cost.

**Makes worse:** Adds the instability and tuning burden of adversarial training. The two-stage pipeline also couples tokenizer quality to the generator's quality, so errors can hide in either stage.

**Pros:**
- Strong compression and reconstruction quality for image-token generation.
- Turns image synthesis into a sequence-modeling problem that benefits from Transformer scaling.

**Cons:**
- Adversarial and perceptual losses need careful balancing.
- Token count still grows with resolution, so long-sequence cost remains.

**Full description:** VQGAN combines a vector-quantized autoencoder with a patch-based discriminator and a perceptual feature loss. The discriminator pushes reconstructions toward realistic local texture, while the perceptual loss preserves structure that pixel-level losses miss. After training, the encoder turns an image into a grid of codebook indices, and a Transformer models those indices as a sequence. This design made high-resolution image synthesis practical with language-model-style architectures. It also introduced a new failure mode: the tokenizer can drop details, so the generator is judged partly on artifacts it did not create. Modern systems often replace the autoregressive prior with a diffusion or flow model over continuous latents, but the VQGAN encoder-discriminator recipe remains a useful building block for discrete visual tokens.

**Use it when:** You want compressed discrete image tokens or a strong autoencoder for a sequence-model-based image generator.

**Avoid it when:** You cannot tune adversarial training, or you need a simple end-to-end model with no separate tokenizer.

**See also:** [VQ-VAE](#vq-vae), [Generative Adversarial Network (GAN)](#generative-adversarial-network-gan), [Diffusion Transformer (DiT)](#diffusion-transformer-dit)

**Sources:** Esser, Rombach & Ommer, *Taming Transformers for High-Resolution Image Synthesis* (2021); van den Oord et al., *Neural Discrete Representation Learning* (2017).

<a id="latent-diffusion"></a>
### Latent Diffusion

**Family:** Generative models › Latent-space generators  
**Maturity:** Established  
**Covers:** Latent Diffusion, Latent Diffusion Model (LDM), latent diffusion model, Stable Diffusion-style latent diffusion, autoencoder-compressed diffusion

**What it does:** First trains an autoencoder to compress images or other inputs into a smaller latent space. A diffusion model then generates in that latent space, and the decoder turns the result back into pixels or another output.

**Improves:** Cuts the cost of iterative generation because denoising runs at lower spatial resolution than raw pixels. It makes high-resolution conditional image synthesis practical on much smaller compute budgets.

**Makes worse:** The autoencoder becomes a bottleneck that can lose fine text, faces, or small objects. Errors and artifacts can come from either the latent generator or the decoder, which makes debugging and evaluation harder.

**Pros:**
- Much lower memory and compute cost than pixel-space diffusion with a comparable output size.
- Cleanly separates perceptual compression from the generative model, so either stage can be improved independently.

**Cons:**
- Reconstruction limits cap the achievable output detail no matter how strong the generator becomes.
- Adds a two-stage training pipeline, more checkpoints, and more ways for distribution shift to enter.

**Full description:** Latent diffusion uses an encoder such as a VAE or a vector-quantized autoencoder to map an image into a compact spatial latent. The forward process adds noise to that latent, and a denoiser learns to reverse it. The denoiser is often a U-Net or a Diffusion Transformer and is conditioned on text, class labels, depth maps, or other signals. At sampling time, the model starts from noise in latent space, denoises, and decodes the final latent. Because the denoiser sees a smaller field, long-range structure can be modeled with less compute than at pixel resolution. The design is now the basis of many text-to-image systems and is also used for audio and video. Evaluate the autoencoder separately from the denoiser, and test for small-text, counting, and identity failures that compression can cause.

**Use it when:** You need efficient high-resolution generation and can train or reuse a strong autoencoder for the data type.

**Avoid it when:** Fine details must survive exactly, or a single-stage model is required for simplicity or end-to-end training.

**See also:** [Variational Autoencoder (VAE)](#variational-autoencoder-vae), [VQ-VAE](#vq-vae), [Diffusion Model](#diffusion-model), [Diffusion Transformer (DiT)](#diffusion-transformer-dit)

**Sources:** Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models* (2022); Vahdat & Kautz, *NVAE: A Deep Hierarchical Variational Autoencoder* (2020).

<a id="generative-adversarial-network-gan"></a>
### Generative Adversarial Network (GAN)

**Family:** Generative models › Adversarial games  
**Maturity:** Established  
**Covers:** Generative Adversarial Network (GAN), GAN, adversarial generator-discriminator game, minimax GAN objective, mode collapse

**What it does:** A generator maps random noise to samples, and a discriminator tries to tell generated samples from real data. Both networks train against each other until samples become hard to distinguish.

**Improves:** Produces sharp samples in one generator pass, learns an implicit data distribution without an explicit likelihood, and works well for images, audio, and image-to-image translation.

**Makes worse:** Training is unstable and sensitive to architecture and learning rates. The generator can cover only a few modes of the data, a failure called mode collapse, and no tractable likelihood is available.

**Pros:**
- Sampling is fast because it needs one forward pass through the generator.
- Can produce crisp, realistic details that pixel-averaging likelihood models often blur.

**Cons:**
- Minimax optimization has no guaranteed convergence and often needs careful balancing.
- Evaluation is indirect; realism scores do not fully measure diversity, memorization, or correctness.

**Full description:** A GAN trains two networks: `G` turns a noise vector into a fake sample, and `D` outputs a probability or score for whether a sample is real. In the original minimax game, `G` tries to make `D` wrong while `D` tries to separate real from fake. In practice, the non-saturating generator loss is often used because it gives stronger gradients early in training. The adversarial setup avoids an explicit density, which lets the generator learn sharp perceptual detail, but it also creates instability. Mode collapse happens when `G` finds a few samples that fool `D` and stops covering the rest of the distribution. Techniques such as minibatch discrimination, spectral normalization, Wasserstein objectives, and stronger architectures reduce these failures without eliminating them. A GAN should be judged on sample quality, coverage, and robustness to the exact data and operating conditions it will see.

**Use it when:** You need fast, sharp sampling for images or other perceptual data, or the task is naturally framed as learning a realistic simulator.

**Avoid it when:** You need calibrated likelihoods, reliable coverage of all data modes, or an easy training run with limited tuning resources.

**See also:** [Conditional GAN (cGAN)](#conditional-gan-cgan), [DCGAN](#dcgan), [Wasserstein and Least-Squares GANs](#wasserstein-and-least-squares-gans), [StyleGAN](#stylegan)

**Sources:** Goodfellow et al., *Generative Adversarial Networks* (2014); Arjovsky & Bottou, *Towards Principled Methods for Training Generative Adversarial Networks* (2017).

<a id="conditional-gan-cgan"></a>
### Conditional GAN (cGAN)

**Family:** Generative models › Conditional adversarial generation  
**Maturity:** Established  
**Covers:** Conditional GAN (cGAN), conditional generative adversarial network, class-conditional GAN, conditioning discriminator and generator

**What it does:** Feeds extra information, such as a class label, text embedding, map, or image, to both generator and discriminator so generated samples must match the condition.

**Improves:** Enables controlled generation, one model for many classes or tasks, and conditional image-to-image translation.

**Makes worse:** The discriminator may ignore the condition and judge only realism, letting the generator produce mismatched outputs. Coverage per condition can be uneven, and conditioning makes evaluation harder.

**Pros:**
- Directly conditions the data distribution instead of filtering after generation.
- Shared weights make one model serve many labels or tasks without a separate generator per condition.

**Cons:**
- Weak conditioning can lead to condition collapse or label leakage.
- Requires balanced conditional data and per-condition quality checks.

**Full description:** A conditional GAN appends or injects conditioning information into both networks. The discriminator sees a sample together with its claimed condition and must learn whether the pair is realistic and consistent. The generator receives the condition plus noise and must produce a sample that satisfies it. Conditioning can be a discrete class, a sentence embedding, an image, or a structured map. When the discriminator has an auxiliary classifier head, the model is often called an auxiliary classifier GAN or ACGAN. The design underlies image-to-image translators and class-conditional image generators. The main risk is that the conditional signal is weak relative to realism, so the generator ignores it. Check accuracy for each condition, not just average sample quality. Use a cGAN when control is part of the task definition and you can verify that the condition is actually used.

**Use it when:** You need class- or input-conditioned generation and can test condition adherence separately from realism.

**Avoid it when:** The condition is rare or noisy, or you only need unconditional samples and want a simpler training target.

**See also:** [Generative Adversarial Network (GAN)](#generative-adversarial-network-gan), [Pix2Pix](#pix2pix), [CycleGAN](#cyclegan)

**Sources:** Mirza & Osindero, *Conditional Generative Adversarial Nets* (2014); Odena, Olah & Shankar, *Conditional Image Synthesis with Auxiliary Classifier GANs* (2017).

<a id="dcgan"></a>
### DCGAN

**Family:** Generative models › Convolutional GANs  
**Maturity:** Established  
**Covers:** DCGAN, Deep Convolutional GAN, convolutional GAN guidelines, strided-convolution discriminator, transposed-convolution generator

**What it does:** Replaces dense layers in a GAN with convolutional generator and discriminator stacks, using strided convolutions, transposed convolutions, batch normalization, and specific activation choices.

**Improves:** Gives image GANs a strong convolutional inductive bias and a practical set of architecture guidelines that made training more stable than earlier fully connected GANs.

**Makes worse:** Transposed convolutions can create checkerboard artifacts, batch normalization is awkward with small batches or some conditional and incremental settings, and these architectures are now weak compared with modern residual or style-based generators.

**Pros:**
- Simple, reproducible image-generation baseline.
- Keeps spatial locality and learns useful latent directions for interpolation.

**Cons:**
- Still unstable; architecture rules are heuristics rather than guarantees.
- Not competitive for high-resolution or state-of-the-art image quality.

**Full description:** DCGAN showed that a carefully structured convolutional GAN can learn from images with little tuning. The generator upsamples noise through transposed convolutions, while the discriminator uses strided convolutions instead of pooling. Batch normalization, ReLU in the generator, LeakyReLU in the discriminator, and a tanh output became common defaults. The paper's design choices made training far more reliable than a fully connected GAN and established convolutional layers as the standard image prior. Two cautions matter. First, transposed convolution can deposit uneven overlap and create checkerboard patterns; interpolation or resize-convolution can reduce this. Second, batch normalization couples samples in a batch and can hurt small-batch or incremental training; group or instance normalization is often better. Treat DCGAN as a baseline or teaching model, not as the final architecture for serious high-resolution work.

**Use it when:** You need a simple convolutional GAN baseline, a teaching example, or a small image-generation experiment.

**Avoid it when:** You need high-resolution quality, small-batch stability, or modern conditional control.

**See also:** [Generative Adversarial Network (GAN)](#generative-adversarial-network-gan), [StyleGAN](#stylegan), [Progressive GAN](#progressive-gan)

**Sources:** Radford, Metz & Chintala, *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks* (2016); Odena, Dumoulin & Olah, *Deconvolution and Checkerboard Artifacts* (2016).

<a id="wasserstein-and-least-squares-gans"></a>
### Wasserstein and Least-Squares GANs

**Family:** Generative models › Adversarial objectives  
**Maturity:** Established  
**Covers:** WGAN, Wasserstein GAN, WGAN-GP, Wasserstein GAN with Gradient Penalty, LSGAN, Least-Squares GAN, Earth Mover distance GAN, gradient penalty, Lipschitz constraint

**What it does:** Replaces the standard GAN classification loss with a Wasserstein distance estimated by a critic, or with a least-squares loss on real and fake scores, to give the generator smoother gradients.

**Improves:** Often stabilizes training and reduces discriminator saturation. WGAN-GP adds a gradient penalty that enforces a soft Lipschitz constraint without the harsh weight clipping of the original WGAN.

**Makes worse:** Wasserstein objectives need a constrained critic. Weight clipping can distort learning, while the gradient penalty adds extra backward passes and compute. Neither loss removes mode collapse or the need to tune the balance between networks.

**Pros:**
- More informative gradients when the discriminator would otherwise saturate.
- WGAN-GP became a common stable default for many image GANs.

**Cons:**
- Higher training cost, especially when the gradient penalty is applied.
- Theoretical distance does not guarantee visual quality or coverage.

**Full description:** The original GAN loss can saturate when the discriminator easily separates real from fake. WGAN instead trains a critic to estimate the Wasserstein-1 distance, which is meaningful even when distributions do not overlap. The critic must be Lipschitz; the first WGAN enforced this by clipping weights, which often reduced capacity. WGAN-GP penalizes the squared difference between the gradient norm and one at interpolated points, giving a smoother constraint and usually better samples. LSGAN replaces the binary cross-entropy game with squared errors on a target score for real and fake data; it behaves like a least-squares objective and can reduce vanishing gradients. These objectives are alternatives at the loss-function level, not complete architectures. Use them when a vanilla GAN diverges, but measure sample quality, diversity, and training time against a strong baseline.

**Use it when:** A standard GAN objective is unstable or saturates, and you can afford the extra critic regularization.

**Avoid it when:** Training budget is tight or the base GAN already trains reliably; do not assume a different loss fixes data or architecture problems.

**See also:** [Generative Adversarial Network (GAN)](#generative-adversarial-network-gan), [DCGAN](#dcgan), [BigGAN](#biggan)

**Sources:** Arjovsky, Chintala & Bottou, *Wasserstein GAN* (2017); Gulrajani et al., *Improved Training of Wasserstein GANs* (2017); Mao et al., *Least Squares Generative Adversarial Networks* (2017).

<a id="pix2pix"></a>
### Pix2Pix

**Family:** Generative models › Paired image translation  
**Maturity:** Established  
**Covers:** Pix2Pix, paired image-to-image translation, conditional image translation, PatchGAN, U-Net generator for images

**What it does:** Conditions a generator on an input image to produce a translated output image. A PatchGAN discriminator classifies local patches as real or fake, and an L1 loss keeps the output close to the target.

**Improves:** Produces sharp, locally realistic results for paired tasks such as label maps to photos, edge maps to images, and grayscale to color, using one general framework.

**Makes worse:** Requires paired input-output data. When several outputs are plausible, L1 and adversarial training tend to average or blur them, reducing diversity. Patch-based judging also misses some global inconsistencies.

**Pros:**
- Strong local texture and detail from the PatchGAN discriminator.
- Simple conditional framework that works across many paired tasks.

**Cons:**
- Paired datasets are expensive or impossible to obtain in many domains.
- Output diversity is limited; the generator can ignore the input if the discriminator is too weak.

**Full description:** Pix2Pix trains a U-Net generator `G(x)` conditioned on an input image `x`, with a conditional discriminator that sees `(x, y)` or `(x, G(x))`. The PatchGAN discriminator outputs a grid of realism scores, so it focuses on local texture and uses fewer parameters than a fully connected image classifier. The generator loss combines adversarial loss with L1 distance to the target. The L1 term stabilizes training and preserves coarse structure, while the adversarial term adds crisp detail. This combination is effective for paired translation, but it inherits the limits of supervised pairs and conditional GANs. If the mapping is one-to-many, the model can produce only a limited set of outputs unless noise or a multimodal objective is added. Use Pix2Pix when paired data exists and the goal is a controlled mapping, not open-ended creative diversity.

**Use it when:** You have aligned input-output pairs and want sharp image-to-image translation.

**Avoid it when:** You lack paired data, or many plausible outputs exist and diversity is a primary requirement.

**See also:** [Conditional GAN (cGAN)](#conditional-gan-cgan), [CycleGAN](#cyclegan), [VQGAN](#vqgan)

**Sources:** Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks* (2017).

<a id="cyclegan"></a>
### CycleGAN

**Family:** Generative models › Unpaired image translation  
**Maturity:** Established  
**Covers:** CycleGAN, unpaired image-to-image translation, cycle consistency loss, identity loss

**What it does:** Learns two generators, one for each direction between two image domains, plus discriminators in both domains and a cycle-consistency loss that reconstructs the original image after a round trip.

**Improves:** Translates between domains without paired examples, such as photo to painting or summer to winter, by using only sets of images from each domain.

**Makes worse:** Cycle consistency can force the model to preserve content when the true mapping requires large geometric changes. The model may hide content or hallucinate details to satisfy the cycle, and it can learn an overly simple many-to-one style mapping.

**Pros:**
- Works without aligned pairs, which are often unavailable.
- Cycle and identity losses provide strong supervision from unlabeled images.

**Cons:**
- Fails or struggles when the domains differ in shape or structure, not just style.
- Ambiguous mappings allow steganographic or hallucinated content.

**Full description:** CycleGAN uses two generators, `G: A -> B` and `F: B -> A`, and two discriminators that judge whether samples look like they belong to each domain. The adversarial loss pushes outputs into the target style, while the cycle-consistency loss `F(G(a)) ≈ a` and `G(F(b)) ≈ b` keeps content tied to the input. An optional identity loss helps preserve color and structure when an image is already in the target domain. This lets the model learn from unpaired collections, a major practical advantage. The cycle objective is also a limitation: it assumes the mapping is nearly invertible. Large shape changes violate that assumption, and the generator may encode information in small high-frequency patterns to reconstruct the input, a phenomenon sometimes called steganography. Use CycleGAN for style and appearance shifts with roughly preserved structure, and inspect outputs for hidden or lost content.

**Use it when:** You have unpaired images from two domains and need a style or appearance translation that preserves layout.

**Avoid it when:** The domains need large structural or geometric change, or you need a guaranteed mapping without hallucination.

**See also:** [Pix2Pix](#pix2pix), [Generative Adversarial Network (GAN)](#generative-adversarial-network-gan), [Conditional GAN (cGAN)](#conditional-gan-cgan)

**Sources:** Zhu et al., *Unpaired Image-to-Image Translation Using Cycle-Consistent Adversarial Networks* (2017).

<a id="stylegan"></a>
### StyleGAN

**Family:** Generative models › Style-based GANs  
**Maturity:** Established  
**Covers:** StyleGAN, StyleGAN2, StyleGAN2/3, StyleGAN3, style-based generator, mapping network, adaptive instance normalization (AdaIN), noise injection, truncation trick, alias-free GAN

**What it does:** Maps a latent code through a mapping network to intermediate style vectors, then injects those styles into synthesis layers at different resolutions. Per-layer noise adds stochastic detail.

**Improves:** Produces high-fidelity images with controllable coarse and fine attributes, makes latent interpolation smoother, and improves disentanglement between scale and appearance.

**Makes worse:** Training needs large datasets and substantial compute. The style control can reflect dataset biases, inversion and editing remain difficult, and quality metrics do not ensure broad coverage. StyleGAN3 also adds significant architectural and kernel complexity to remove aliasing.

**Pros:**
- Strong photorealistic image quality and fine-grained style control.
- Mapping and synthesis networks allow meaningful latent editing and interpolation.

**Cons:**
- Unstable and expensive to train; sensitive to data and hyperparameters.
- Hard to invert real images or guarantee edits follow semantic intent.

**Full description:** StyleGAN separates a mapping network from a synthesis network. The mapping network turns the input latent into a style vector, and synthesis layers use adaptive instance normalization or modulation to apply that style. Coarse layers control pose and structure, while finer layers control color and texture. Noise injection adds random detail per layer. StyleGAN2 improved normalization and regularization, reduced characteristic artifacts, and made generator progress measurable. StyleGAN3 redesigned the architecture to be alias-free and more translation-equivariant, improving consistency under shifts and rotation at the cost of extra complexity. The truncation trick averages styles toward the mean to improve fidelity at the expense of diversity. StyleGAN remains a strong baseline for static image synthesis, but latent editing can be unpredictable, and generative models must be checked for data memorization and bias.

**Use it when:** You need top-tier image synthesis with style control and have the compute and data to train or fine-tune a large GAN.

**Avoid it when:** Resources are limited, your data are scarce or highly multimodal, or you need calibrated diversity over a long tail.

**See also:** [Generative Adversarial Network (GAN)](#generative-adversarial-network-gan), [Progressive GAN](#progressive-gan), [BigGAN](#biggan)

**Sources:** Karras, Laine & Aila, *A Style-Based Generator Architecture for Generative Adversarial Networks* (2019); Karras et al., *Analyzing and Improving the Image Quality of StyleGAN* (2020); Karras et al., *Alias-Free Generative Adversarial Networks* (2021).

<a id="biggan"></a>
### BigGAN

**Family:** Generative models › Large-scale conditional GANs  
**Maturity:** Specialized  
**Covers:** BigGAN, large-scale class-conditional GAN, truncation trick, shared class embedding, spectral normalization

**What it does:** Scales class-conditional GAN training with large batches, class embeddings shared between generator and discriminator, spectral normalization in the discriminator, and a truncation trick at sampling time.

**Improves:** Produces high-fidelity conditional images at large scale and provides a clear fidelity-versus-diversity control through truncation.

**Makes worse:** Requires huge data and compute, is difficult to stabilize, and can under-cover rare classes. Truncation improves individual sample quality but lowers diversity.

**Pros:**
- Strong high-resolution class-conditional generation baseline.
- Truncation gives an explicit knob for quality versus variety.

**Cons:**
- Expensive to train and reproduce; sensitive to batch size and architecture.
- Uneven class coverage and mode collapse remain possible.

**Full description:** BigGAN showed that GANs benefit strongly from scale when paired with the right stabilization. It uses a class embedding shared by generator and discriminator, spectral normalization in the discriminator to control its Lipschitz constant, and a larger generator with residual blocks. Training uses very large batches, which improves both stability and inception-style quality metrics. At sampling time, the truncation trick samples latent vectors from a narrower distribution and mixes them toward a learned mean; smaller truncation gives cleaner but less varied outputs. The model is a landmark in image generation, but it is not a general-purpose solution for small data or rare classes. Evaluate per-class recall and diversity, not only aggregate realism scores, and treat truncation as a deployment trade-off rather than a harmless default.

**Use it when:** You have large class-conditional datasets and compute, and need a strong conditional image GAN baseline.

**Avoid it when:** Data or compute is limited, class balance is poor, or rare-class coverage matters.

**See also:** [Conditional GAN (cGAN)](#conditional-gan-cgan), [StyleGAN](#stylegan), [Progressive GAN](#progressive-gan)

**Sources:** Brock, Donahue & Simonyan, *Large Scale GAN Training for High Fidelity Natural Image Synthesis* (2019).

<a id="progressive-gan"></a>
### Progressive GAN

**Family:** Generative models › GAN training schemes  
**Maturity:** Established  
**Covers:** Progressive GAN, Progressive Growing of GANs, ProGAN, progressive growing, minibatch standard deviation, pixel normalization, equalized learning rate

**What it does:** Starts training at low resolution with shallow generator and discriminator stacks, then smoothly adds layers to both networks as resolution grows.

**Improves:** Stabilizes high-resolution GAN training, speeds convergence, and lets the model learn coarse structure before fine detail.

**Makes worse:** Adds a schedule, fade-in phases, and architecture bookkeeping. The method is tied to image-style generators and can be awkward for conditional models, non-grid data, or systems that need a fixed architecture.

**Pros:**
- Makes high-resolution training substantially easier than starting at full resolution.
- Coarse-to-fine growth matches the natural structure of images.

**Cons:**
- More schedule hyperparameters and implementation complexity.
- Gains do not automatically transfer to other data types or modern architectures.

**Full description:** Progressive GAN begins with a low-resolution generator and discriminator. After a phase of training, new layers are added to both networks, and the new layers are faded in so they do not disrupt existing features. The recipe also introduces equalized learning rates, pixel-wise normalization in the generator, and minibatch standard deviation in the discriminator to improve stability and sample variety. Growing resolution lets early training focus on global layout while later layers add texture. This idea influenced StyleGAN and other high-resolution systems. Today, some models still use progressive schedules, while others start directly at high resolution with stronger normalization and architectural improvements. If you use it, keep the fade-in schedule reproducible and evaluate intermediate resolutions; a good low-resolution model does not guarantee the final full-resolution result.

**Use it when:** You train a style-based image GAN and want a stable path to high resolution.

**Avoid it when:** You need a simple fixed architecture or your data are not images where coarse-to-fine resolution growth makes sense.

**See also:** [StyleGAN](#stylegan), [BigGAN](#biggan), [DCGAN](#dcgan)

**Sources:** Karras et al., *Progressive Growing of GANs for Improved Quality, Stability, and Variation* (2018); Karras et al., *A Style-Based Generator Architecture for Generative Adversarial Networks* (2019).

<a id="adversarial-distillation"></a>
### Adversarial Distillation

**Family:** Generative models › Distillation methods  
**Maturity:** Research  
**Covers:** Adversarial Distillation, adversarial knowledge distillation, discriminator-guided distillation, GAN-based distillation

**What it does:** Trains a student network to imitate a teacher's outputs while a discriminator judges whether student outputs are indistinguishable from teacher outputs, sometimes without access to the original training data.

**Improves:** Can transfer complex generative or predictive behavior to a smaller, faster student and can preserve perceptual realism better than pure regression on teacher outputs.

**Makes worse:** Adds a second unstable adversarial game on top of distillation. It can amplify teacher errors or biases, and training is harder to evaluate and reproduce.

**Pros:**
- Can produce compact students with realistic, teacher-like outputs.
- May work in data-free or limited-data settings when teacher outputs can be queried.

**Cons:**
- Adversarial training adds instability and compute overhead.
- Fidelity to the teacher does not guarantee correctness or fairness on new inputs.

**Full description:** Distillation usually trains a student to match a teacher's logits, features, or generated samples. Adversarial distillation adds a discriminator that compares student outputs with teacher outputs, so the student is pushed toward the teacher's distribution rather than only matching a per-sample target. This can help when the teacher generates images, audio, or trajectories and no single correct output exists. The discriminator supplies a learned perceptual or distributional loss. The downside is that GAN-style training can diverge, and the student may imitate artifacts or biases that the teacher has. Evaluate the student on both agreement with the teacher and independent task quality, and keep a non-adversarial distillation baseline. Adversarial distillation is related to, but not the same as, diffusion consistency distillation or progressive distillation, which reduce the number of sampling steps from a diffusion model.

**Use it when:** You need to compress a generative or complex teacher and care about perceptual or distributional similarity.

**Avoid it when:** Simple supervised distillation meets the need, or the teacher itself is unreliable and you cannot check the student independently.

**See also:** [Generative Adversarial Network (GAN)](#generative-adversarial-network-gan), [Consistency Distillation](#consistency-distillation), [Progressive Distillation](#progressive-distillation)

**Sources:** Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network* (2015); Micaelli & Storkey, *Zero-Shot Knowledge Transfer via Adversarial Belief Matching* (2019).

<a id="diffusion-model"></a>
### Diffusion Model

**Family:** Generative models › Iterative denoising  
**Maturity:** Established  
**Covers:** Diffusion Model, diffusion probabilistic model, denoising diffusion, generative diffusion overview, Diffusion Policy (application; full entry in the robotics file)

**What it does:** Gradually corrupts training data with noise, then trains a network to reverse that corruption. To generate, it starts from noise and applies learned denoising steps until a sample appears.

**Improves:** Gives stable, non-adversarial training and high-quality, diverse samples across images, audio, video, and actions. It supports many conditioning and guidance methods.

**Makes worse:** Sampling needs many network evaluations, so generation is slower than a one-pass GAN. Noise schedules, samplers, and guidance scales add tuning burden and can cause artifacts or reduced diversity.

**Pros:**
- Regression-style training is far more stable than adversarial training.
- Flexible conditioning and guidance make it easy to control outputs.

**Cons:**
- Iterative sampling is compute-heavy and adds latency.
- No simple closed-form likelihood; evaluation and sampling-step choices matter.

**Full description:** A diffusion model defines a forward process that turns data into noise, typically by adding small Gaussian perturbations over many steps, and learns a reverse process that removes the noise. DDPM, score-based models, and flow matching are closely related ways to describe this idea. Sampling starts from pure noise and repeatedly applies the denoiser, optionally with guidance, a faster solver, or a compressed latent representation. The main strengths are training stability and strong sample quality, which made diffusion the dominant family for image and video generation. The main cost is inference time: each sample needs many passes unless a consistency model, distillation, or a better ODE solver reduces the step count. Diffusion Policy applies the same idea to robot action trajectories; its full entry is in the robotics file.

**Use it when:** You need high-quality, diverse generation with stable training and flexible conditioning, and iterative sampling cost is acceptable.

**Avoid it when:** You need single-pass or very low-latency generation, or the data are better handled by a direct likelihood model.

**See also:** [Denoising Diffusion Probabilistic Model (DDPM)](#denoising-diffusion-probabilistic-model-ddpm), [Score-Based Generative Model](#score-based-generative-model), [Latent Diffusion](#latent-diffusion)

**Sources:** Sohl-Dickstein et al., *Deep Unsupervised Learning using Nonequilibrium Thermodynamics* (2015); Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models* (2020); Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations* (2021).

<a id="denoising-diffusion-probabilistic-model-ddpm"></a>
### Denoising Diffusion Probabilistic Model (DDPM)

**Family:** Generative models › Diffusion formulations  
**Maturity:** Established  
**Covers:** DDPM, Denoising Diffusion Probabilistic Model, forward and reverse diffusion, noise schedule, variational diffusion bound, noise prediction

**What it does:** Uses a fixed Markov chain to add Gaussian noise to data and trains a denoiser to predict the noise or the previous state, optimizing a variational lower bound on the data likelihood.

**Improves:** Provides a simple and stable image-generation objective that produces strong samples without a discriminator or an explicit density model.

**Makes worse:** Standard ancestral sampling takes hundreds or thousands of denoising steps and is slow. Pixel-space DDPM is expensive at high resolution, and the noise schedule strongly affects quality.

**Pros:**
- Simple noise-prediction loss with stable gradients.
- Well-understood probabilistic derivation and strong empirical results.

**Cons:**
- Many sampling steps are required for good results.
- Likelihood is only loosely related to perceptual quality, and schedules need tuning.

**Full description:** DDPM defines a forward chain that slowly adds Gaussian noise according to a variance schedule. A neat property lets training sample a noisy image at any timestep directly from the clean image and noise, so the network only needs to predict the added noise. The reverse process starts from Gaussian noise and removes noise one step at a time, optionally using a learned variance. Improved DDPM introduced a cosine schedule and learned variances that improved log-likelihood and sample quality. DDPM made diffusion practical and set the foundation for later latent diffusion, classifier-free guidance, and fast samplers. Use it when you want a clean, stable baseline or need a tractable diffusion formulation. For production, combine it with DDIM or a stronger sampler, or move generation into a latent space to reduce cost.

**Use it when:** You need a stable diffusion baseline or want a simple formulation for images and other continuous data.

**Avoid it when:** Sampling latency is critical, or you need high-resolution outputs without a latent compression stage.

**See also:** [Diffusion Model](#diffusion-model), [Denoising Diffusion Implicit Model (DDIM)](#denoising-diffusion-implicit-model-ddim), [U-Net Denoiser](#u-net-denoiser)

**Sources:** Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models* (2020); Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models* (2021).

<a id="denoising-diffusion-implicit-model-ddim"></a>
### Denoising Diffusion Implicit Model (DDIM)

**Family:** Generative models › Diffusion samplers  
**Maturity:** Established  
**Covers:** DDIM, Denoising Diffusion Implicit Model, deterministic diffusion sampling, non-Markovian sampling, fewer-step sampling

**What it does:** Defines a non-Markovian reverse process that can use the same trained denoiser as DDPM but sample with a shorter, often deterministic trajectory.

**Improves:** Cuts sampling steps substantially, gives reproducible noise-to-sample mappings, and supports interpolation and approximate inversion in latent space.

**Makes worse:** Fewer steps can lose detail or diversity, and the deterministic setting removes the stochastic variation that ancestral DDPM sampling provides. The method changes the sampler, not the training objective.

**Pros:**
- Often delivers good samples with far fewer network evaluations.
- The deterministic path is useful for interpolation, editing, and inversion.

**Cons:**
- Quality degrades if the step count is reduced too far.
- It is still iterative and inherits the denoiser's biases.

**Full description:** DDIM shows that diffusion models do not need a Markov chain at sampling time. It defines a family of inference processes that share DDPM's training objective but can skip timesteps. With the stochasticity parameter set to zero, the mapping from initial noise to final sample becomes deterministic. That makes DDIM attractive for fast generation, comparing samples from the same seed, and interpolating between noise vectors. It also makes it possible to approximate the reverse of the sampling path, which helps with image editing and inversion. The trade-off is that extreme step reduction can blur details or reduce variety. DDIM is often paired with classifier-free guidance and remains a core sampler in many diffusion libraries, even when newer solvers or distillation methods are available.

**Use it when:** You need faster sampling from a trained DDPM-style model or want a deterministic noise-to-image mapping.

**Avoid it when:** Sampling step count is already very small and a consistency or distilled model would give better quality, or when stochastic diversity is essential.

**See also:** [Denoising Diffusion Probabilistic Model (DDPM)](#denoising-diffusion-probabilistic-model-ddpm), [EDM (Elucidated Diffusion Models)](#edm-elucidated-diffusion-models), [Classifier-Free Guidance (CFG)](#classifier-free-guidance-cfg)

**Sources:** Song, Meng & Ermon, *Denoising Diffusion Implicit Models* (2020).

<a id="score-based-generative-model"></a>
### Score-Based Generative Model

**Family:** Generative models › Score and noise-conditioned models  
**Maturity:** Established  
**Covers:** Score-Based Generative Model, score matching, score function, Langevin dynamics, annealed Langevin dynamics, diffusion SDE perspective

**What it does:** Learns the score, the gradient of the log data density with respect to the input, at several noise levels. Sampling moves random points toward higher-density regions using Langevin dynamics or a reverse stochastic differential equation.

**Improves:** Provides a unified view of diffusion models, avoids computing the normalizing constant of an explicit density, and supports flexible continuous noise processes and high-quality generation.

**Makes worse:** Score errors accumulate over sampling steps, especially in low-density regions. The stochastic differential equation and discretization add mathematical and tuning complexity, and sampling is still iterative and slow.

**Pros:**
- Principled framework that connects denoising diffusion, score matching, and continuous-time flows.
- Flexible enough to cover many noise schedules and data types.

**Cons:**
- Requires careful noise scheduling and numerical integration.
- Harder to implement and debug than a standard DDPM.

**Full description:** The score is `nabla_x log p(x)`, a vector field pointing toward higher data density. Direct score matching is hard because the data density is unknown, but denoising score matching provides a tractable objective: add noise to data and predict the score of the noisy distribution. NCSN used this idea with a geometric sequence of noise levels and annealed Langevin dynamics. Song et al. then formulated diffusion as a stochastic differential equation with a corresponding probability-flow ODE, linking DDPM and score models into one continuous-time picture. Sampling can be deterministic with the probability-flow ODE or stochastic with a reverse SDE. Use score-based thinking when you need a principled way to design new noising processes or samplers; for most applications, a well-supported DDPM or flow-matching implementation is simpler.

**Use it when:** You need to understand or design diffusion processes, or work with continuous-time score models and flexible noise levels.

**Avoid it when:** A standard discrete diffusion implementation already works and your team does not need the extra theoretical and numerical control.

**See also:** [Noise-Conditional Score Networks](#noise-conditional-score-networks), [Denoising Diffusion Probabilistic Model (DDPM)](#denoising-diffusion-probabilistic-model-ddpm), [Flow Matching](#flow-matching)

**Sources:** Song & Ermon, *Generative Modeling by Estimating Gradients of the Data Distribution* (2019); Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations* (2021).

<a id="noise-conditional-score-networks"></a>
### Noise-Conditional Score Networks

**Family:** Generative models › Score models  
**Maturity:** Established  
**Covers:** Noise-Conditional Score Network (NCSN), NCSN, NCSNv2, Variance Exploding (VE) SDE, Variance Preserving (VP) SDE, VE SDE, VP SDE, noise-conditioned score network, annealed Langevin dynamics

**What it does:** Trains a network to estimate the score of data corrupted at many noise levels, then runs annealed Langevin dynamics that move from high noise to low noise. The VE and VP stochastic differential equations describe continuous versions of these noising processes.

**Improves:** Handles multimodal data across scales, gives a clean link between denoising and score matching, and supports either stochastic samplers or deterministic probability-flow samplers.

**Makes worse:** Sampling across many noise levels is slow and sensitive to schedule and step size. Score estimates become unreliable in low-density regions, and VE versus VP choices change numerical behavior and scaling.

**Pros:**
- Multi-scale noise conditioning captures both coarse and fine data structure.
- Provides the theoretical bridge from NCSN to modern diffusion SDEs.

**Cons:**
- Many noise levels and Langevin iterations increase cost and tuning burden.
- Numerical integration and scaling require care, especially for high-dimensional data.

**Full description:** NCSN learns `s_theta(x, sigma)`, an estimate of the score at noise level `sigma`. A geometric schedule of noise levels lets the sampler start with large steps at high noise and refine with small steps at low noise. Noise-conditioned training uses denoising score matching, so the target for a noisy sample is the direction back toward its clean source. The SDE formulation writes the forward noising process as a stochastic differential equation. A variance-exploding SDE adds increasing noise with unbounded variance, while a variance-preserving SDE keeps total variance bounded and resembles DDPM. Each has a probability-flow ODE that gives deterministic sampling. Use the SDE view for principled design and analysis; practical systems often choose the simpler DDPM or EDM implementation while keeping the same ideas.

**Use it when:** You need a multi-scale score model, are designing continuous noising processes, or want to compare stochastic and deterministic diffusion samplers.

**Avoid it when:** A straightforward DDPM or flow-matching pipeline already meets the need and you do not want the extra numerical tuning.

**See also:** [Score-Based Generative Model](#score-based-generative-model), [Denoising Diffusion Probabilistic Model (DDPM)](#denoising-diffusion-probabilistic-model-ddpm), [EDM (Elucidated Diffusion Models)](#edm-elucidated-diffusion-models)

**Sources:** Song & Ermon, *Generative Modeling by Estimating Gradients of the Data Distribution* (2019); Song & Ermon, *Improved Techniques for Training Score-Based Generative Models* (2020); Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations* (2021).

<a id="edm-elucidated-diffusion-models"></a>
### EDM (Elucidated Diffusion Models)

**Family:** Generative models › Diffusion design frameworks  
**Maturity:** Established  
**Covers:** EDM, Elucidated Diffusion Models, EDM framework, preconditioning, Heun sampler, Karras noise schedule, stochastic sampler

**What it does:** Reframes diffusion design around four choices: a noise distribution, a denoiser preconditioning and training loss, and a deterministic or stochastic sampler. It then supplies strong default choices for each.

**Improves:** Makes design comparisons clearer, improves sample quality and training across resolutions, and provides strong results with modest numbers of sampling steps.

**Makes worse:** The framework has many symbols and hyperparameters that must be matched to the dataset and compute budget. Deterministic Heun sampling costs two denoiser evaluations per step, and stochastic sampling can add cost and variance.

**Pros:**
- Systematic, well-ablated baseline for diffusion research and production.
- Good quality per sampling step when tuned properly.

**Cons:**
- More complex to configure than a basic DDPM.
- No single schedule is optimal for every resolution, model, or data distribution.

**Full description:** EDM analyzes diffusion as a denoising problem with a specific noise level distribution and loss weighting. It introduces preconditioning that keeps network inputs and outputs well scaled across noise levels, so training is stable without fragile manual scaling. The training objective uses a weighted denoising loss, and sampling can be deterministic with a Heun ODE solver or stochastic with added noise. The Karras noise schedule places more training weight where it matters for perceptual quality. In practice, EDM is often used as a reference recipe for pixel-space diffusion and as a source of design principles for latent diffusion. If you adopt it, track function evaluations, not only sampling steps, and evaluate both fidelity and diversity because sampler settings change their balance.

**Use it when:** You want a strong, well-understood diffusion baseline or need to compare loss weightings, noise schedules, and samplers on equal terms.

**Avoid it when:** You need a drop-in, heavily optimized library path and cannot tune the preconditioning and sampler details.

**See also:** [Denoising Diffusion Implicit Model (DDIM)](#denoising-diffusion-implicit-model-ddim), [Consistency Model](#consistency-model), [Noise-Conditional Score Networks](#noise-conditional-score-networks)

**Sources:** Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (2022).

<a id="diffusion-transformer-dit"></a>
### Diffusion Transformer (DiT)

**Family:** Generative models › Transformer denoisers  
**Maturity:** Established  
**Covers:** Diffusion Transformer (DiT), Diffusion Transformer, DiT, transformer denoiser, adaLN-Zero, timestamp conditioning

**What it does:** Replaces the convolutional U-Net denoiser with a Transformer over image or latent patches. Timestep and class or text conditioning are injected through adaptive normalization or cross-attention.

**Improves:** Scales cleanly with model size, patch count, and training compute, and reuses optimized Transformer kernels and infrastructure. It produces strong high-resolution results when paired with latent diffusion.

**Makes worse:** Attention cost grows with the square of the number of patches, so high-resolution inputs are expensive. Transformers also lack the strong local image prior of a CNN and usually need more data or compute to reach the same quality.

**Pros:**
- Simple, scalable architecture that benefits directly from Transformer hardware and tooling.
- Supports flexible conditioning and multimodal extensions.

**Cons:**
- High memory and compute at large token counts or high resolutions.
- Less sample-efficient than convolutional denoisers in low-data settings.

**Full description:** A DiT splits a latent image into patches, projects them into tokens, and processes them with Transformer blocks. The timestep embedding is combined with a class or text embedding and used to modulate normalization layers. The adaLN-Zero variant initializes modulation gates at zero so each block starts as an identity, which stabilizes deep training. DiT models scale well when width, depth, and patch count grow together, and they are easy to combine with classifier-free guidance and latent autoencoders. They are now common in image and video generation, often replacing U-Nets in large systems. The key engineering trade-off is token count: smaller patches improve detail but raise attention cost quickly. Use a DiT when you have enough data and compute to exploit Transformer scaling; otherwise a U-Net or hybrid may be more efficient.

**Use it when:** You train a large latent diffusion model and can benefit from Transformer scaling, optimized kernels, and flexible conditioning.

**Avoid it when:** You work at very high resolution without an efficient attention kernel, or you have a small dataset where convolutional priors matter.

**See also:** [Latent Diffusion](#latent-diffusion), [U-Net Denoiser](#u-net-denoiser), [Diffusion Model](#diffusion-model)

**Sources:** Peebles & Xie, *Scalable Diffusion Models with Transformers* (2023).

<a id="u-net-denoiser"></a>
### U-Net Denoiser

**Family:** Generative models › Convolutional denoisers  
**Maturity:** Established  
**Covers:** U-Net Denoiser, diffusion U-Net, convolutional denoiser, multi-scale denoising network, attention-augmented U-Net

**What it does:** Uses a multi-scale convolutional encoder-decoder with skip connections to predict noise or clean data at a given timestep. Timestep embeddings modulate blocks, and self-attention is often added at low resolutions.

**Improves:** Captures local texture and multi-scale structure efficiently, making it a strong denoiser for pixel-space and latent image diffusion.

**Makes worse:** Convolutional locality can limit very long-range interactions, and scaling to large token counts or arbitrary modalities needs architectural changes. Skip connections and attention blocks also consume significant activation memory.

**Pros:**
- Proven image inductive bias with strong quality at practical cost.
- Works across resolutions and adapts well to inpainting, super-resolution, and conditioning.

**Cons:**
- More hand-designed than a plain Transformer and harder to scale uniformly.
- Memory-heavy at high resolution because skip tensors are kept for decoding.

**Full description:** A diffusion U-Net downsamples the noisy input through encoder blocks, processes a bottleneck, and upsamples through decoder blocks while concatenating encoder features at each scale. Skip connections preserve high-frequency spatial information that would otherwise be lost. Each block receives a timestep embedding, often through scale-and-shift modulation, so the same network can represent different noise levels. Class, text, or image conditioning may enter through cross-attention, concatenation, or adaptive normalization. Attention augmentation at low resolutions improves global coherence without the cost of full-resolution attention. U-Nets powered early DDPM and latent diffusion systems and remain widely deployed. Choose a U-Net when image quality per parameter and per training example matters; choose a Diffusion Transformer when scale and infrastructure favor a more uniform architecture.

**Use it when:** You train image or latent diffusion with limited data or want a proven denoiser with strong local detail.

**Avoid it when:** You need one architecture to scale across many modalities and token lengths, or high-resolution attention dominates the design.

**See also:** [Diffusion Transformer (DiT)](#diffusion-transformer-dit), [Denoising Diffusion Probabilistic Model (DDPM)](#denoising-diffusion-probabilistic-model-ddpm), [Latent Diffusion](#latent-diffusion)

**Sources:** Ronneberger, Fischer & Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation* (2015); Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models* (2020); Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis* (2021).

<a id="classifier-guidance"></a>
### Classifier Guidance

**Family:** Generative models › Guided sampling  
**Maturity:** Established  
**Covers:** Classifier Guidance, guided diffusion, classifier gradients, conditional sampling with a classifier, diversity-fidelity trade-off

**What it does:** Trains a separate classifier on noisy inputs and adds its gradient with respect to the sample to the denoiser's score during each sampling step, steering generation toward a target class.

**Improves:** Strengthens class conditioning and can raise sample fidelity by trading away diversity. It requires no change to the generative model's training objective.

**Makes worse:** The method needs a classifier that works on noisy inputs. Classifier errors and biases propagate into samples, and adversarial gradients can create artifacts. Each step also needs an extra gradient computation.

**Pros:**
- Modular: a classifier can be attached to an existing diffusion model.
- Provides a direct knob for the fidelity-versus-diversity trade-off.

**Cons:**
- Noisy-input classifier training is difficult and condition-specific.
- Gradient-based guidance can produce unnatural, adversarial-looking samples.

**Full description:** In classifier guidance, the conditional score is approximated as the unconditional score plus a term proportional to the gradient of a classifier's log probability for the target class. During sampling, the denoiser proposes a step and the classifier gradient pushes the sample toward the desired condition. Stronger guidance improves class consistency and image quality up to a point, after which diversity and realism fall. The approach was important because it improved diffusion samples enough to rival GANs. Its main limitation is practical: the classifier must be trained on noisy images at every noise level and must be robust to gradient optimization. Classifier-free guidance later removed the need for a separate classifier by training the generator with condition dropout, which is why it became the more common default.

**Use it when:** You already have a strong noise-aware classifier, need guidance for a narrow condition, or want a simple way to test guided sampling.

**Avoid it when:** You need text or open-ended conditioning, cannot train a robust noisy-input classifier, or want to avoid adversarial gradient artifacts.

**See also:** [Classifier-Free Guidance (CFG)](#classifier-free-guidance-cfg), [Denoising Diffusion Probabilistic Model (DDPM)](#denoising-diffusion-probabilistic-model-ddpm), [Diffusion Transformer (DiT)](#diffusion-transformer-dit)

**Sources:** Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis* (2021); Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations* (2021).

<a id="classifier-free-guidance-cfg"></a>
### Classifier-Free Guidance (CFG)

**Family:** Generative models › Guided sampling  
**Maturity:** Established  
**Covers:** Classifier-Free Guidance (CFG), CFG, guidance scale, unconditional-conditioned interpolation, null conditioning, negative prompting

**What it does:** Trains one conditional denoiser with random condition dropout. At sampling time it computes both a conditional and an unconditional prediction and extrapolates away from the unconditional one with a guidance scale.

**Improves:** Gives strong conditioning without a separate classifier and works for text, class labels, audio tags, and other conditions. It is simple to add to most conditional diffusion and flow models.

**Makes worse:** High guidance scales reduce diversity and can cause oversaturation, harsh contrast, artifacts, and overfitting to the prompt. CFG also needs two denoiser evaluations per step unless the conditional and unconditional batch is fused.

**Pros:**
- No extra classifier; the generative model learns guidance from its own training data.
- A single scalar provides direct control over condition strength.

**Cons:**
- Strong guidance harms diversity and can amplify model biases or prompt errors.
- The optimal scale depends on model, data, resolution, and sampler.

**Full description:** Classifier-free guidance trains a conditional model `epsilon_theta(x_t, t, c)` and randomly replaces the condition `c` with a null condition during training. At sampling time it forms `epsilon = epsilon_uncond + w * (epsilon_cond - epsilon_uncond)`, where `w` is the guidance scale. With `w = 1` the result matches ordinary conditional sampling; with `w > 1` the model moves farther in the direction that distinguishes the condition from no condition. This strengthens prompt or class adherence without a classifier. Negative prompts can be expressed by contrasting a positive condition with a negative one, though that is an application-level extension. CFG is powerful but not a free quality boost: excessive guidance is a common source of oversaturated images, repeated objects, and reduced variety. Tune it with both fidelity and diversity checks.

**Use it when:** You want strong, flexible conditioning for diffusion or flow models without training a separate classifier.

**Avoid it when:** You need maximum diversity or calibrated coverage, or inference cost cannot absorb the second condition pass.

**See also:** [Classifier Guidance](#classifier-guidance), [Latent Diffusion](#latent-diffusion), [Diffusion Model](#diffusion-model)

**Sources:** Ho & Salimans, *Classifier-Free Diffusion Guidance* (2022); Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis* (2021).

<a id="rectified-flow"></a>
### Rectified Flow

**Family:** Generative models › Flow-based generators  
**Maturity:** Established  
**Covers:** Rectified Flow, rectified flow, reflow, straight-path ODE, flow straightening

**What it does:** Learns an ordinary differential equation that transports noise to data by regressing velocity along straight interpolation paths. A reflow step retrains on the learned trajectories to make them straighter.

**Improves:** Gives a simple, simulation-free training objective and can reduce the number of sampling steps needed after rectification. It is a strong base for image, audio, and video generators.

**Makes worse:** The initial interpolation paths are not actually straight, so the first model may need many steps. Reflow adds training stages, and straightening can change the induced coupling and sample distribution if not controlled.

**Pros:**
- Simple regression loss and fast ODE sampling.
- Supports few-step generation after one or more rectification rounds.

**Cons:**
- Multi-stage training and extra memory cost for reflow.
- Quality depends on the noise-data coupling and ODE solver.

**Full description:** Rectified flow starts with pairs of noise and data points and trains a velocity field to follow the straight line between them. Because independent pairings create crossing paths, the learned flow is not truly straight; solving its ODE still requires multiple steps. The reflow procedure generates new noise-data pairs by following the learned flow and retrains on those pairs, which reduces curvature and allows fewer sampling steps. This resembles distillation but stays within the flow-matching framework. The method is appealing because it uses a simple regression objective and can be integrated into existing flow-based systems. When evaluating it, report the number of function evaluations, the solver, and whether reflow was used; otherwise comparisons against diffusion models are misleading.

**Use it when:** You want a simple flow-based generator with a path to fewer-step sampling and can afford a rectification stage.

**Avoid it when:** You cannot train multiple stages or need a guaranteed one-step sampler without extra distillation.

**See also:** [Flow Matching](#flow-matching), [Consistency Model](#consistency-model), [Denoising Diffusion Implicit Model (DDIM)](#denoising-diffusion-implicit-model-ddim)

**Sources:** Liu, Gong & Liu, *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow* (2022); Liu, *Rectified Flow: A Marginal Preserving Approach to Optimal Transport* (2022).

<a id="flow-matching"></a>
### Flow Matching

**Family:** Generative models › Continuous flow generators  
**Maturity:** Established  
**Covers:** Flow Matching, Conditional Flow Matching, Stochastic Interpolant, continuous normalizing flow training, optimal-transport conditional flow matching, average-velocity flow

**What it does:** Defines a probability path from a noise distribution to the data distribution and trains a neural vector field to match the path's velocity. Conditional flow matching builds simple per-sample paths, such as linear interpolation, and stochastic interpolants generalize the construction.

**Improves:** Trains continuous normalizing flows without simulating an ODE inside the loss, gives a stable regression objective, and supports high-quality sampling with relatively few steps.

**Makes worse:** Sample quality depends on the path design, coupling, and numerical solver. Curved trajectories still require many function evaluations, and few-step generation usually needs rectification, distillation, or careful solver tuning.

**Pros:**
- Simulation-free training with a simple velocity-regression loss.
- Flexible enough to cover diffusion, optimal-transport, and stochastic-interpolant methods.

**Cons:**
- Path and coupling choices add design complexity.
- Solver accuracy and step count strongly affect outputs.

**Full description:** Flow matching learns a time-dependent vector field `v_theta(x, t)` whose ODE moves samples from a simple base distribution to data. Directly regressing on the marginal velocity is hard, so conditional flow matching regresses on a conditional velocity whose expectation equals the marginal field. With Gaussian conditional paths and linear interpolation, this reduces to a simple noise-prediction-like loss. Optimal-transport couplings reduce path crossing and curvature; stochastic interpolants connect flows and diffusions by allowing both deterministic and stochastic sampling. Rectified flow is a closely related construction with an explicit reflow step. Flow matching is now widely used for image generation and robot action generation because it is stable, flexible, and compatible with fast ODE solvers. Always report the path, coupling, solver, and number of function evaluations.

**Use it when:** You want a stable continuous-time generator with flexible paths and good sampling efficiency.

**Avoid it when:** You need a single fixed-step sampler without tuning, or your team cannot evaluate ODE solvers and path choices.

**See also:** [Rectified Flow](#rectified-flow), [Diffusion Model](#diffusion-model), [Consistency Model](#consistency-model)

**Sources:** Lipman et al., *Flow Matching for Generative Modeling* (2023); Tong et al., *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport* (2024); Albergo, Boffi & Vanden-Eijnden, *Stochastic Interpolants: A Unifying Framework for Flows and Diffusions* (2023).

<a id="consistency-model"></a>
### Consistency Model

**Family:** Generative models › Few-step diffusion  
**Maturity:** Established  
**Covers:** Consistency Model, consistency mapping, consistency training, one-step diffusion, few-step diffusion, self-consistency mapping

**What it does:** Learns a function that maps any noisy point on a diffusion trajectory to the same clean endpoint. Training enforces agreement between outputs at neighboring points along the trajectory.

**Improves:** Enables one-step or few-step generation without adversarial training and supports interpolation and editing in the learned latent or image space.

**Makes worse:** Aggressive step reduction can reduce diversity and fine detail. Training is sensitive to the noise schedule, distance metric, and teacher or discretization choices.

**Pros:**
- Very fast sampling, down to a single network evaluation.
- Can be trained from scratch or distilled from an existing diffusion model.

**Cons:**
- Best quality often needs multiple sampling steps despite the one-step claim.
- Training is more delicate than standard diffusion, and quality can trail the teacher.

**Full description:** A consistency model learns `f_theta(x_t, t)` that should return the trajectory's starting point `x_0` for every point on the same probability-flow ODE path. The consistency loss compares outputs at adjacent points on the path and pushes them toward the same target. At sampling time, one network call gives a rough image; two or more calls alternate denoising and re-noising to refine it. This avoids the adversarial instability of GAN distillation and can cut sampling cost dramatically. The method works with a pretrained diffusion model through consistency distillation, or from scratch through consistency training. Its weaknesses are practical: the one-step output is not always as good as multi-step output, and the training schedule needs careful tuning. Use consistency models when latency dominates and you can measure quality at the exact step count you will deploy.

**Use it when:** You need very low-latency diffusion generation and can validate the quality of a one-step or few-step student.

**Avoid it when:** Maximum sample fidelity and diversity are required, or you cannot train and tune a second model.

**See also:** [Consistency Distillation](#consistency-distillation), [Progressive Distillation](#progressive-distillation), [EDM (Elucidated Diffusion Models)](#edm-elucidated-diffusion-models)

**Sources:** Song et al., *Consistency Models* (2023); Song & Dhariwal, *Improved Techniques for Training Consistency Models* (2024).

<a id="consistency-distillation"></a>
### Consistency Distillation

**Family:** Generative models › Distilled diffusion  
**Maturity:** Established  
**Covers:** Consistency Distillation, CD, consistency distillation from diffusion teacher, latent consistency distillation, LCM

**What it does:** Trains a consistency student by using a pretrained diffusion teacher to estimate endpoints along the teacher's sampling trajectory, then forcing the student's outputs at neighboring points to agree.

**Improves:** Turns a slow diffusion model into a fast one- or few-step generator without a discriminator and preserves much of the teacher's behavior.

**Makes worse:** The student inherits the teacher's biases and errors. Aggressive step reduction can blur details or lower diversity, and the training objective is sensitive to the distance metric and trajectory discretization.

**Pros:**
- Uses an existing diffusion checkpoint, so it does not need to learn a model from scratch.
- No adversarial training and strong speedups when tuned well.

**Cons:**
- Teacher-student quality gap; cannot exceed the teacher's coverage.
- Adds a full distillation stage and more hyperparameters to maintain.

**Full description:** Consistency distillation starts with a pretrained diffusion model. For a noisy input at time `t_{n+1}`, the teacher takes one ODE step to produce a point at `t_n`, and the student is trained so its prediction at both points matches. The teacher supplies the target endpoint, so the student learns to skip many steps while staying consistent with the teacher's trajectory. Latent consistency distillation applies the same idea inside the latent space of a latent diffusion model. The approach is closely related to consistency training, which does not require a teacher. Its main risk is silent degradation: the student can look good on average while losing rare details or becoming less diverse. Evaluate the student at the exact number of function evaluations used in production and compare it with the teacher on the same prompts.

**Use it when:** You have a strong pretrained diffusion model and need a faster student without adversarial training.

**Avoid it when:** The teacher is not reliable, or you need a guaranteed lower bound on quality without extra validation.

**See also:** [Consistency Model](#consistency-model), [Progressive Distillation](#progressive-distillation), [Latent Diffusion](#latent-diffusion)

**Sources:** Song et al., *Consistency Models* (2023); Luo et al., *Latent Consistency Models* (2023).

<a id="progressive-distillation"></a>
### Progressive Distillation

**Family:** Generative models › Distilled diffusion  
**Maturity:** Established  
**Covers:** Progressive Distillation, progressive distillation for diffusion, step halving, distilled diffusion sampler

**What it does:** Repeatedly distills a diffusion sampler into a student that takes half as many steps, initializing each round from the previous student until only a few steps remain.

**Improves:** Reduces sampling steps by a large factor while approximating the teacher's deterministic trajectory, without an adversarial objective.

**Makes worse:** Each round accumulates approximation error, so quality drops at very low step counts. It requires several training stages and works most naturally with deterministic samplers such as DDIM.

**Pros:**
- Large sampling speedups from an existing model.
- Reuses the same objective across rounds, which makes the method conceptually simple.

**Cons:**
- Repeated training cost and error compounding.
- Few-step outputs can lose texture, diversity, or rare details.

**Full description:** Progressive distillation trains a student to imitate two consecutive steps of a teacher sampler in one step. The student is initialized from the teacher, and each round halves the number of steps: for example, 1024 to 512, then 256, and so on down to a handful. For deterministic ODE samplers, two teacher steps define a target; the student learns to predict the result of the pair from the earlier noise level. Repeating this lets the model absorb the integration work into its weights. The result is attractive because it can turn an expensive diffusion model into a fast generator with a standard regression loss. The limit is error accumulation: after several rounds, artifacts and missing variation build up. Combine progressive distillation with quality checks at the final step count, and compare it with consistency distillation or better ODE solvers before choosing.

**Use it when:** You have a pretrained diffusion model and want a deterministic few-step student without adversarial training.

**Avoid it when:** You need one-step sampling with minimal degradation, or your diffusion pipeline relies on stochastic sampling.

**See also:** [Consistency Distillation](#consistency-distillation), [Denoising Diffusion Implicit Model (DDIM)](#denoising-diffusion-implicit-model-ddim), [EDM (Elucidated Diffusion Models)](#edm-elucidated-diffusion-models)

**Sources:** Salimans & Ho, *Progressive Distillation for Fast Sampling of Diffusion Models* (2022).

<a id="meanflow"></a>
### MeanFlow

**Family:** Generative models › One-step flow models  
**Maturity:** Research  
**Covers:** MeanFlow, average-velocity flow, one-step flow generation, mean velocity field

**What it does:** Learns the average velocity of a flow over a time interval rather than only its instantaneous velocity. This lets a single network evaluation map noise directly to data in the reported formulation.

**Improves:** Targets one-step generation without a separate multi-round distillation pipeline, and builds directly on flow-matching ideas.

**Makes worse:** The training objective is more complex than standard flow matching, and one-step outputs can miss fine variation. The method is new and has less production tooling and independent validation than diffusion.

**Pros:**
- Single function evaluation at sampling time.
- Keeps the continuous-flow framework and can be combined with guidance or conditioning.

**Cons:**
- Research-stage method with limited implementation support.
- Needs careful evaluation of diversity and detail versus multi-step flow models.

**Full description:** Standard flow matching trains an instantaneous velocity field and integrates it with a numerical ODE solver. MeanFlow instead learns the mean velocity over an interval from one time to another. A consistency identity connects the average velocity to the instantaneous field so the model can be trained at sampled time pairs. At generation time, the mean velocity over the full interval can move noise to data in one network call. This is conceptually similar to consistency and rectified-flow distillation, but MeanFlow aims to learn the average-velocity field directly. Because one-step generation removes the solver's ability to correct errors, output quality and diversity need careful checks. Treat MeanFlow as a research method: reproduce its reported setup, compare against tuned multi-step flow matching, and report the number of function evaluations exactly.

**Use it when:** You are researching one-step flow generation and can reproduce experiments with careful ablations.

**Avoid it when:** You need a proven production sampler with broad library support and predictable quality.

**See also:** [Flow Matching](#flow-matching), [Rectified Flow](#rectified-flow), [Consistency Model](#consistency-model)

**Sources:** Geng et al., *MeanFlow* (2025); Lipman et al., *Flow Matching for Generative Modeling* (2023).

<a id="energy-based-generator"></a>
### Energy-Based Generator

**Family:** Generative models › Energy-based models  
**Maturity:** Research  
**Covers:** Energy-Based Generator, EBM generative model, energy-based model sampling, Langevin sampling, implicit generation, MCMC generation

**What it does:** Learns a scalar energy function that is low for data and high elsewhere. New samples are produced by searching for or sampling low-energy configurations, often with Langevin dynamics or Markov chain Monte Carlo.

**Improves:** Offers a flexible, single-network generative model that can compose energies, enforce constraints, and represent uncertainty without an adversarial game.

**Makes worse:** Sampling is slow and can mix poorly in high dimensions. The partition function is intractable, likelihood evaluation is difficult, and training can be unstable or create spurious low-energy samples.

**Pros:**
- One energy function can be reused, composed, or adapted to new constraints.
- No generator network or minimax game is required.

**Cons:**
- MCMC sampling is expensive and often unreliable for complex data.
- Training and evaluation lack the simple stability and metrics of likelihood models.

**Full description:** An energy-based model defines `p(x) = exp(-E_theta(x)) / Z`, where `Z` is an intractable normalizing constant. Training often uses contrastive divergence or related methods: lower the energy of real data and raise it for samples from the model. Generation uses a sampler such as Langevin dynamics, which follows the negative energy gradient with added noise, or a more complex MCMC scheme. Energy-based ideas appear in generative modeling, structured prediction, and hybrid models that combine neural energy terms with constraints. They are attractive because a single function can score compatibility and support composition. They are difficult because high-dimensional sampling rarely mixes quickly, and a model with low energy on training data can still assign low energy to bad off-data points. Use energy-based generators when the energy itself is useful, such as scoring or constrained generation, and budget heavily for sampling and diagnostics.

**Use it when:** You need a flexible energy model, constraint composition, or a sampler-friendly scoring function for structured data.

**Avoid it when:** You need fast one-pass sampling, calibrated likelihoods, or stable training with limited tuning.

**See also:** [Diffusion Model](#diffusion-model), [Normalizing Flow](#normalizing-flow), [Generative Adversarial Network (GAN)](#generative-adversarial-network-gan)

**Sources:** LeCun et al., *A Tutorial on Energy-Based Learning* (2006); Du & Mordatch, *Implicit Generation and Modeling with Energy Based Models* (2019); Song & Kingma, *How to Train Your Energy-Based Models* (2021).

<a id="normalizing-flow"></a>
### Normalizing Flow

**Family:** Generative models › Invertible generators  
**Maturity:** Established  
**Covers:** Normalizing Flow, invertible generative model, change of variables, exact-likelihood flow, continuous normalizing flow

**What it does:** Maps a simple base distribution through a chain of invertible transformations to produce data. The change-of-variables formula gives an exact likelihood, and running the transformations backward gives sampling and latent inference.

**Improves:** Provides exact density evaluation, exact latent inversion, and one-pass sampling, which is valuable for density estimation, anomaly detection, and variational inference.

**Makes worse:** Every layer must be invertible and have a tractable Jacobian determinant, which restricts the architecture. High-dimensional image modeling needs careful coupling designs, many layers, and significant memory.

**Pros:**
- Exact likelihood and exact latent-variable inference in one model.
- Sampling and evaluation are fast compared with iterative generators.

**Cons:**
- Architectural constraints can reduce expressiveness or sample quality.
- Deep flows can be memory-heavy and numerically delicate.

**Full description:** A normalizing flow starts from a simple density such as a Gaussian and applies a sequence of bijections `f_1, ..., f_K`. The log-likelihood of a data point follows from the base log-density plus the log absolute determinant of each transformation's Jacobian. Sampling draws from the base and runs the inverse transformations. For images, coupling layers keep the Jacobian triangular so its determinant is cheap; invertible convolutions and spline layers add expressiveness. Continuous normalizing flows define the transformation by an ODE, which removes some invertibility constraints but usually makes training and sampling more expensive unless a simulation-free objective such as flow matching is used. Flows remain strong for tabular density estimation, uncertainty, and anomaly detection. For high-fidelity image synthesis they often trail diffusion and GANs in sample quality per parameter, so choose them when exact density matters.

**Use it when:** You need exact likelihoods, exact inversion, or fast one-pass sampling for moderate-dimensional data.

**Avoid it when:** You need state-of-the-art high-resolution image quality and can accept an iterative sampler instead.

**See also:** [RealNVP](#realnvp), [Glow](#glow), [Autoregressive Normalizing Flows](#autoregressive-normalizing-flows), [Neural Spline Flow](#neural-spline-flow)

**Sources:** Rezende & Mohamed, *Variational Inference with Normalizing Flows* (2015); Papamakarios et al., *Normalizing Flows for Probabilistic Modeling and Inference* (2021).

<a id="realnvp"></a>
### RealNVP

**Family:** Generative models › Coupling-layer flows  
**Maturity:** Established  
**Covers:** RealNVP, Real-valued Non-Volume Preserving flows, affine coupling layer, additive coupling layer, alternating coupling masks

**What it does:** Uses affine coupling layers that split a vector into two parts. One part is left unchanged while the other is transformed by scale and translation functions of the first part; masks alternate between layers.

**Improves:** Gives an invertible transformation with a triangular Jacobian whose determinant is cheap to compute, enabling exact likelihood and efficient sampling.

**Makes worse:** Each coupling layer transforms only part of the vector, so many layers are needed for complex dependencies. Unbounded scales can cause numerical instability, and image samples lag behind stronger generative families.

**Pros:**
- Simple, numerically stable invertible layer with exact likelihood.
- Easy to sample and invert, with no iterative solver.

**Cons:**
- Expressiveness per layer is limited by the split-and-transform design.
- Deep image flows need many parameters and still produce modest sample quality.

**Full description:** RealNVP builds a normalizing flow from affine coupling layers. For an input split into `x_1` and `x_2`, the layer outputs `y_1 = x_1` and `y_2 = x_2 * exp(s(x_1)) + t(x_1)`. The inverse recovers `x_2` from `y_2` and `x_1` without inverting the scale or translation networks. The Jacobian is triangular, so its log-determinant is just the sum of the scale outputs. Alternating binary masks let information mix across dimensions over several layers. Multi-scale architectures factor out part of the latent at each resolution. RealNVP made exact-likelihood image modeling practical and remains a clear teaching example for flows. Use it for density estimation or as a baseline; for high-resolution synthesis, diffusion, GANs, and autoregressive models are usually stronger.

**Use it when:** You want a simple exact-likelihood flow for tabular data, density estimation, or a teaching baseline.

**Avoid it when:** You need top-tier image sample quality or very shallow models with complex dependencies.

**See also:** [Normalizing Flow](#normalizing-flow), [Glow](#glow), [Autoregressive Normalizing Flows](#autoregressive-normalizing-flows)

**Sources:** Dinh, Sohl-Dickstein & Bengio, *Density Estimation Using Real NVP* (2017); Dinh, Krueger & Bengio, *NICE: Non-linear Independent Components Estimation* (2015).

<a id="glow"></a>
### Glow

**Family:** Generative models › Coupling-layer flows  
**Maturity:** Established  
**Covers:** Glow, invertible 1x1 convolution, ActNorm, affine coupling layer, generative flow with invertible 1x1 convolutions

**What it does:** Extends coupling-layer flows with ActNorm, invertible 1×1 convolutions for learned channel mixing, and multi-scale affine coupling layers.

**Improves:** Increases flow expressiveness and reaches stronger image log-likelihoods than earlier coupling flows while keeping exact likelihood and fast sampling.

**Makes worse:** Invertible 1×1 convolutions and multi-scale activations are memory-heavy. Better likelihood does not guarantee better perceptual samples, which can remain noisy or blurry compared with GANs or diffusion.

**Pros:**
- Exact likelihood with fast one-pass sampling and inversion.
- ActNorm and invertible convolutions are simple, reusable flow building blocks.

**Cons:**
- Large memory and compute at high resolution.
- Sample quality can lag behind other families despite strong likelihood.

**Full description:** Glow adds two ideas to RealNVP-style flows. ActNorm applies a data-dependent per-channel scale and bias that is initialized from the first batch, so activations start with stable statistics. An invertible 1×1 convolution mixes channels and learns a permutation-like transform without fixing the channel order by hand. Affine coupling layers then model nonlinear dependencies. Multi-scale levels split off part of the latent at each resolution. The resulting likelihood is exact, and sampling runs backward in one pass. Glow showed that flows could produce reasonable high-resolution images with exact densities, but its sample quality is below modern diffusion and GAN systems and its training costs are high. Use Glow when exact density or inversion matters, or as a component in likelihood-based analysis; do not expect it to match a tuned diffusion model on image fidelity.

**Use it when:** You need exact image likelihood, inversion, or a fast flow sampler and can afford the memory cost.

**Avoid it when:** Perceptual sample quality is the main goal and the best available generative model can be iterative.

**See also:** [RealNVP](#realnvp), [Normalizing Flow](#normalizing-flow), [Neural Spline Flow](#neural-spline-flow)

**Sources:** Kingma & Dhariwal, *Glow: Generative Flow with Invertible 1×1 Convolutions* (2018).

<a id="autoregressive-normalizing-flows"></a>
### Autoregressive Normalizing Flows

**Family:** Generative models › Autoregressive flows  
**Maturity:** Established  
**Covers:** Masked Autoregressive Flow (MAF), MAF, Inverse Autoregressive Flow (IAF), IAF, autoregressive flow, sequential density versus parallel sampling

**What it does:** Uses autoregressive transformations with masked networks. MAF makes each data dimension depend on earlier dimensions, so density evaluation is parallel but sampling is sequential. IAF reverses the direction, so sampling from noise is parallel but density evaluation is sequential.

**Improves:** Gives expressive, exact-likelihood transformations and lets you choose the faster direction for either density estimation or sampling.

**Makes worse:** One of the two core operations is inherently sequential. You cannot get both fast density evaluation and fast sampling from the same autoregressive flow without extra structure.

**Pros:**
- Exact likelihood and flexible transformations.
- MAF is strong for density estimation; IAF is useful for fast variational sampling.

**Cons:**
- Sequential dependency limits throughput in one direction.
- Less attractive than diffusion or GANs for large image generation.

**Full description:** Autoregressive flows transform one dimension at a time using functions of earlier dimensions. In MAF, the transformation for each data coordinate can be computed in parallel from the observed vector, so log-density is fast; generating a sample requires feeding each generated coordinate into the next, which is sequential. IAF flips this: it generates all latent-dependent outputs in parallel from noise, which is why it was introduced for fast variational inference, but evaluating a data point's likelihood requires sequential inversion. Both use masked networks to enforce the dependency pattern and have triangular Jacobians. Stacking such layers yields expressive densities. The practical rule is simple: choose MAF when density evaluation dominates, and choose IAF when sampling dominates. If you need fast performance in both directions, consider coupling flows, spline flows, or simulation-free continuous flows.

**Use it when:** You need exact density estimation (MAF) or fast approximate posterior sampling (IAF) in a reasonable dimension.

**Avoid it when:** Both sampling and likelihood must be fast, or you are generating high-resolution images.

**See also:** [Masked Autoregressive Model](#masked-autoregressive-model), [Normalizing Flow](#normalizing-flow), [RealNVP](#realnvp), [Glow](#glow)

**Sources:** Papamakarios, Pavlakou & Murray, *Masked Autoregressive Flow for Density Estimation* (2017); Kingma et al., *Improving Variational Inference with Inverse Autoregressive Flow* (2016).

<a id="neural-spline-flow"></a>
### Neural Spline Flow

**Family:** Generative models › Spline flows  
**Maturity:** Established  
**Covers:** Neural Spline Flow, NSF, rational-quadratic splines, monotonic spline coupling, spline coupling flow

**What it does:** Replaces the affine transformation inside a coupling layer with a learned monotonic rational-quadratic spline, which can represent complex one-dimensional warps while remaining invertible.

**Improves:** Gives much more expressive coupling layers than affine maps, improving density estimation and sample quality for a given depth.

**Makes worse:** Spline evaluation and inversion cost more computation per layer than an affine transform. Bounded spline domains and tail behavior need careful implementation, and image synthesis still trails specialized generators.

**Pros:**
- Flexible monotone transformation with a tractable Jacobian.
- Strong exact-likelihood performance on tabular and low-dimensional data.

**Cons:**
- More compute and numerical care than RealNVP-style affine couplings.
- Still subject to the general limits of coupling flows on high-dimensional images.

**Full description:** A neural spline flow uses a neural network to predict the knot positions, heights, and derivatives of a monotonic rational-quadratic spline. Applying that spline to one part of a coupling split gives a flexible, invertible transform whose derivative is available in closed form. The spline is monotonic by construction, so the transformation never folds or changes dimension. Compared with an affine coupling, splines can capture nonlinear skew and multimodal behavior in one layer. They are particularly useful for tabular density estimation and as flexible variational posteriors. The cost is extra computation and careful handling of the spline's bounded domain and linear tails. A neural spline flow can achieve strong density estimates with fewer layers than an affine flow, but at high resolution the per-layer cost and the general constraints of invertible architectures still make diffusion or GANs more practical for image generation.

**Use it when:** You need a high-quality exact-likelihood flow for tabular or moderate-dimensional data.

**Avoid it when:** Layer cost or implementation complexity is a concern, or you need high-resolution image synthesis.

**See also:** [Normalizing Flow](#normalizing-flow), [RealNVP](#realnvp), [Glow](#glow), [Autoregressive Normalizing Flows](#autoregressive-normalizing-flows)

**Sources:** Durkan et al., *Neural Spline Flows* (2019); Papamakarios et al., *Normalizing Flows for Probabilistic Modeling and Inference* (2021).

<a id="discrete-diffusion"></a>
### Discrete Diffusion

**Family:** Generative models › Discrete-state diffusion  
**Maturity:** Research  
**Covers:** Discrete Diffusion, D3PM, categorical diffusion, multinomial diffusion, masked diffusion, discrete-state diffusion

**What it does:** Defines a forward process that gradually replaces discrete tokens or categories with masks or random categories, then learns reverse transitions over the categorical state space.

**Improves:** Works directly on tokens, graphs, and other discrete data without pretending they are continuous Gaussian variables. It also allows parallel refinement of many positions.

**Makes worse:** Large vocabularies make the categorical output space expensive, and the choice of transition process strongly affects quality. Sampling is usually multi-step and can be slower or less reliable than autoregressive generation for text.

**Pros:**
- Native handling of discrete data with flexible corruption processes.
- Potential for parallel generation and infilling instead of strict left-to-right order.

**Cons:**
- Transition design, training objective, and sampler need careful tuning.
- Less mature than autoregressive language models for long text generation.

**Full description:** Discrete diffusion replaces Gaussian noise with a Markov corruption process on categories. A token can be replaced by a mask token, by another token drawn from a distribution, or by a uniform category. The model learns to reverse one or more steps. D3PM generalized discrete diffusion with transition matrices and auxiliary losses such as a cross-entropy term, while multinomial diffusion and absorbing-state models are common special cases. The forward process can be designed so that the final distribution is pure noise or all masks, and a continuous-time formulation lets training sample corruption levels directly. For language, masked or absorbing diffusion is especially simple: mask tokens and let the model predict them from the remaining context. The main engineering challenge is the large categorical output and the many sampling steps. Use discrete diffusion when parallel refinement or native token modeling matters; compare it against a strong autoregressive baseline on the same data and latency budget.

**Use it when:** You need a native discrete generator, native infilling, or a model that can refine tokens in parallel.

**Avoid it when:** You need mature, efficiently cached autoregressive text generation or a simple exact-likelihood objective.

**See also:** [Masked Diffusion Language Model](#masked-diffusion-language-model), [Autoregressive Diffusion Hybrid](#autoregressive-diffusion-hybrid), [Diffusion Model](#diffusion-model)

**Sources:** Sohl-Dickstein et al., *Deep Unsupervised Learning using Nonequilibrium Thermodynamics* (2015); Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces* (2021); Hoogeboom et al., *Argmax Flows and Multinomial Diffusion* (2021).

<a id="masked-diffusion-language-model"></a>
### Masked Diffusion Language Model

**Family:** Generative models › Diffusion language models  
**Maturity:** Research  
**Covers:** Masked Diffusion Language Model, MDLM, masked diffusion, diffusion LLM, parallel token refinement, absorbing diffusion

**What it does:** Corrupts text by masking tokens and trains a model to predict the masked tokens from context. To generate, it starts with masked positions and iteratively unmasks or remasks positions over several steps in any order.

**Improves:** Generates and edits many tokens in parallel, supports infilling and arbitrary-order generation naturally, and avoids the strict left-to-right error lock of autoregressive decoding.

**Makes worse:** Sampling still takes multiple passes, and decoding is less naturally compatible with the key-value cache that makes autoregressive inference efficient. Output quality depends strongly on the mask schedule, remasking policy, and number of steps.

**Pros:**
- Parallel token generation and native text infilling.
- Bidirectional context during generation, which can help revision.

**Cons:**
- Multi-step latency and weaker serving-cache efficiency than autoregressive models.
- Still less mature than autoregressive language modeling in tooling and evaluation.

**Full description:** A masked diffusion language model defines a forward process that replaces tokens with a mask. The training objective weights masked-token prediction across different mask rates, which can be derived from a continuous-time likelihood bound for absorbing diffusion. At inference, the model begins with a fully or partly masked sequence and predicts logits for masked positions. A sampler chooses which positions to unmask at each step; some positions may be remasked if confidence falls. This makes generation naturally parallel and lets the model fill in the middle of a document or edit existing text. Early systems showed that this approach can be competitive with autoregressive models on some language tasks, but it still faces hard serving questions: how many steps are needed, how to keep generated tokens consistent, and how to reuse computation efficiently. Treat reported speedups carefully, because they depend on sequence length, batch size, hardware, and acceptable quality.

**Use it when:** You need parallel or infilling-heavy text generation, or you are researching diffusion-based language models.

**Avoid it when:** You need mature low-latency serving with optimizations built around autoregressive KV caching and streaming.

**See also:** [Discrete Diffusion](#discrete-diffusion), [Non-Autoregressive Generator](#non-autoregressive-generator), [Autoregressive Diffusion Hybrid](#autoregressive-diffusion-hybrid)

**Sources:** Sahoo et al., *Simple and Effective Masked Diffusion Language Models* (2024); Nie et al., *Large Language Diffusion Models* (2025); Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces* (2021).

<a id="autoregressive-diffusion-hybrid"></a>
### Autoregressive Diffusion Hybrid

**Family:** Generative models › Hybrid language generators  
**Maturity:** Research  
**Covers:** Autoregressive Diffusion Hybrid, block diffusion, AR-diffusion, semi-autoregressive diffusion, block-wise diffusion language model

**What it does:** Splits a sequence into blocks. It generates blocks in order like an autoregressive model, but refines the tokens inside each block with a parallel diffusion or masked-generation process.

**Improves:** Balances autoregressive coherence and cache reuse across blocks with parallel refinement inside a block, reducing the number of sequential decoding steps compared with pure token-by-token generation.

**Makes worse:** Block size creates a new trade-off: larger blocks allow more parallel refinement but weaken long-range conditioning inside the block. Serving is more complex because cache state must be kept consistent across refinement steps.

**Pros:**
- Reuses prefix caches while generating several tokens per block.
- Adds flexibility for editing and fill-in tasks without giving up all autoregressive structure.

**Cons:**
- More complex training and inference than either pure family.
- Gains over autoregressive models are workload-dependent and need careful measurement.

**Full description:** A hybrid model divides a long sequence into blocks. Past blocks are fixed and cached, and the current block is generated with a masked diffusion or discrete diffusion process conditioned on that prefix. Once the block is complete, it becomes part of the prefix for the next block. The idea appears in block diffusion language models and in earlier autoregressive diffusion formulations. The appeal is practical: pure diffusion has no natural key-value cache across sequential text, while pure autoregression generates only one token per step. A hybrid can generate a block in a few refinement passes and still keep a causal prefix cache. The cost is complexity. The model must learn block-conditional distributions, the sampler needs a block-size and step budget, and prefix cache handling is more involved. Compare against a well-tuned autoregressive baseline at equal output quality and hardware settings.

**Use it when:** You are researching faster or more editable language generation and can compare carefully against strong autoregressive baselines.

**Avoid it when:** A production system already depends on mature autoregressive caching, streaming, and tooling, and the quality-latency gain is unproven.

**See also:** [Masked Diffusion Language Model](#masked-diffusion-language-model), [Discrete Diffusion](#discrete-diffusion), [Autoregressive Model](#autoregressive-model)

**Sources:** Hoogeboom et al., *Autoregressive Diffusion Models* (2021); Arriola et al., *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* (2025).

<a id="controlnet"></a>
### ControlNet

**Family:** Generative models › Conditional control  
**Maturity:** Specialized  
**Covers:** ControlNet, conditional control network, zero-convolution adapter, spatial conditioning adapter

**What it does:** Adds a trainable copy of part of a frozen diffusion model and injects a spatial control signal, such as edges, depth, pose, or segmentation, through zero-initialized connection layers.

**Improves:** Gives users fine spatial control over composition and structure while keeping the pretrained generator mostly frozen. It can train on modest paired datasets and be combined with prompts and other adapters.

**Makes worse:** Adds inference memory and latency. Each control type needs suitable conditioning data, controls can conflict with the text prompt or each other, and strong control can reduce diversity or introduce artifacts.

**Pros:**
- Preserves the quality of a pretrained base model with relatively few trainable parameters.
- Supports image, pose, depth, and other structural conditions with a common pattern.
- Often trains on far fewer pairs than retraining a generator from scratch.

**Cons:**
- Extra compute and model state at inference time.
- Depends heavily on the accuracy of the control map and on training-pair coverage.
- Multiple controls require tuning and can overconstrain the image.

**Full description:** ControlNet starts from a pretrained diffusion model, copies its encoder blocks into a trainable branch, and connects the copy to the original with zero-initialized convolutions. The original weights stay frozen, so the base model's prior is preserved, while the trainable branch learns how a control image should steer the denoising process. Training uses conditioning images paired with target images, such as edge maps or depth maps. At inference, a control-strength scale trades prompt freedom for faithfulness to the map, and classifier-free guidance still controls prompt adherence. Later approaches such as T2I-Adapter use lighter adapter branches, while reference-based adapters condition on example images instead of spatial maps. Use ControlNet when layout, pose, or geometry must be controlled. It does not guarantee semantic correctness, so combine it with evaluations of condition alignment, image quality, diversity, and latency, and inspect failures where the prompt contradicts the control map.

**Use it when:** You need reliable spatial or structural control over a diffusion model and can supply or estimate control maps.

**Avoid it when:** Prompt-only generation is enough, control maps are noisy or unavailable, or extra serving cost is unacceptable.

**See also:** [Classifier-Free Guidance (CFG)](#classifier-free-guidance-cfg), [Latent Diffusion](#latent-diffusion), [Denoising Diffusion Probabilistic Model (DDPM)](#denoising-diffusion-probabilistic-model-ddpm)

**Sources:** Zhang, Rao & Agrawala, *Adding Conditional Control to Text-to-Image Diffusion Models* (ICCV 2023); Mou et al., *T2I-Adapter: Learning Adapters to Dig out More Controllable Ability for Text-to-Image Diffusion Models* (2023).

<a id="dreambooth"></a>
### DreamBooth

**Family:** Generative models › Personalization  
**Maturity:** Specialized  
**Covers:** DreamBooth, subject-driven generation, prior-preservation fine-tuning, class prior preservation

**What it does:** Fine-tunes a text-to-image diffusion model on a few images of one subject with a rare identifier token, while generating class-prior images to preserve the model's general knowledge of that class.

**Improves:** High-fidelity personalization of a face, pet, object, or style across new prompts. Binding the subject to a rare token reduces conflicts with ordinary words, and prior preservation reduces language drift.

**Makes worse:** Can overfit training poses and backgrounds, reduce output diversity, or weaken general concept knowledge. Per-subject fine-tuning costs storage and compute, and identity cloning creates privacy, consent, and misuse risks.

**Pros:**
- Strong subject fidelity from only a handful of images.
- Keeps most of the base model's general capability when prior preservation is tuned well.
- Can be combined with low-rank adapters or distilled for lighter deployment.

**Cons:**
- Needs a separate training run and adapter per subject.
- Tends to reproduce training photos, lighting, and composition.
- Raises serious consent, provenance, and impersonation concerns.

**Full description:** DreamBooth frames personalization as binding a unique identifier such as "a photo of sks dog" to a small image set. The loss combines a reconstruction term for the subject images with a prior-preservation term that keeps the model from forgetting the broader class. The prior images are usually generated by the same model from a class prompt. This preserves class semantics while learning the subject. The method is sensitive to the number of images, captions, learning rate, and regularization weight, and can still reproduce the exact training photos. Evaluate identity similarity on unseen prompts, prompt fidelity, diversity, and prior preservation, not only training-image reconstruction. Textual inversion is lighter but has less identity capacity; low-rank adapters offer a middle ground. Any production use needs subject consent, provenance metadata, access controls, and a mechanism for removing a subject's adapter.

**Use it when:** You have consent and need high-fidelity personalization from a few images of one subject.

**Avoid it when:** You need a tiny reusable artifact, cannot retrain per subject, or cannot govern identity-cloning risk.

**See also:** [Textual Inversion](#textual-inversion), [Latent Diffusion](#latent-diffusion), [StyleGAN](#stylegan)

**Sources:** Ruiz et al., *DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation* (CVPR 2023); Gal et al., *An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion* (ICLR 2023).

<a id="textual-inversion"></a>
### Textual Inversion

**Family:** Generative models › Personalization  
**Maturity:** Specialized  
**Covers:** textual inversion, learned text embedding, soft token inversion, concept token, inverted embedding

**What it does:** Freezes the diffusion model and learns new embedding vectors for a special text token so that prompts containing that token reconstruct a small set of concept images.

**Improves:** Produces a tiny personalization artifact that can be loaded like a word, without changing the base model weights. It is well suited to lightweight style and concept tokens and keeps the original model portable.

**Makes worse:** A few embedding vectors have limited capacity, so fine identity, complex objects, and compositional details are hard to capture. Optimization can overfit, struggle with unrelated prompts, and depend on the frozen text encoder and model version.

**Pros:**
- Very small file size and no base-model drift.
- Easy to combine with prompts and guidance settings.
- Fast to share and load compared with a full fine-tune.

**Cons:**
- Lower fidelity than DreamBooth or low-rank fine-tuning on complex subjects.
- Optimization is sensitive to initialization, learning rate, and prompt templates.
- Token embeddings are tied to a specific text encoder and model family.

**Full description:** Textual Inversion adds one or more new token embeddings to a frozen text encoder and optimizes them through the diffusion denoising loss on a small concept set. Because only the embeddings change, the artifact is usually a few kilobytes. The learned token acts like a soft keyword, and its meaning emerges from the frozen model's visual prior. This works best for styles, colors, and simple concepts that a small number of vectors can describe. For a precise face or product, low-rank adapters or DreamBooth usually preserve more detail. Evaluate reconstruction, prompt generalization, compositionality, and whether unrelated prompts drift when the token is present. Because a token can imitate a real person or protected character, treat public embedding libraries with the same consent and provenance checks as other personalization methods.

**Use it when:** You want a small, reusable token for a style or simple concept and can tune the optimization per concept.

**Avoid it when:** You need high-fidelity identity preservation or exact reproduction of complex objects.

**See also:** [DreamBooth](#dreambooth), [Latent Diffusion](#latent-diffusion), [Classifier-Free Guidance (CFG)](#classifier-free-guidance-cfg)

**Sources:** Gal et al., *An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion* (ICLR 2023); Ruiz et al., *DreamBooth* (CVPR 2023).

<a id="diffusion-image-editing-and-inpainting"></a>
### Diffusion Image Editing and Inpainting

**Family:** Generative models › Image editing  
**Maturity:** Established  
**Covers:** image-to-image diffusion, img2img, inpainting, outpainting, SDEdit, RePaint, mask-guided editing, denoising strength

**What it does:** Starts from an existing image or masked region, adds noise up to a chosen level, and denoises it under a text or image condition while preserving the unmasked pixels.

**Improves:** Enables local edits and composition with a pretrained model and no new training. Strength and masks give practical control over how much of the original image survives.

**Makes worse:** Strong editing can drift identity, color, geometry, or text. Seams and texture mismatch appear at mask boundaries, and masked content may conflict with unmasked context. High-resolution edits need tiling or extra care, and generated changes still need provenance and review.

**Pros:**
- Works with pretrained diffusion models and needs little or no task-specific training.
- Masks and denoising strength give direct, intuitive controls.
- Composes with ControlNet, guidance, and reference adapters in one workflow.

**Cons:**
- Boundary seams and context conflicts are common.
- Precise structure, typography, and small details remain unreliable.
- Repeated edits can degrade image quality and make provenance hard to track.

**Full description:** Image-to-image diffusion adds noise to an input image up to a selected timestep and then runs the reverse process with a new prompt; the starting timestep controls fidelity to the original. SDEdit popularized this noise-then-denoise view, and latent diffusion performs the same operation in a VAE latent space. Inpainting masks known pixels during denoising so the model fills only the missing region; RePaint resamples known pixels at each step to improve consistency, and latent inpainting models are trained with masks. Outpainting extends the canvas and fills the new area. Practical quality depends on mask quality, prompt alignment, resolution, and whether the model saw similar inpainting tasks in training. Combine with ControlNet for structure and low-rank adapters for identity, and inspect seams at full resolution. Evaluate masked-region fidelity, context coherence, prompt adherence, text preservation, and unintended changes outside the mask.

**Use it when:** You need local or prompt-guided edits to an existing image and can review the result.

**Avoid it when:** The edit must preserve exact pixels, typography, or identity with no manual review, or the mask cannot be made reliable.

**See also:** [Latent Diffusion](#latent-diffusion), [ControlNet](#controlnet), [Classifier-Free Guidance (CFG)](#classifier-free-guidance-cfg)

**Sources:** Meng et al., *SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations* (ICLR 2022); Lugmayr et al., *RePaint: Inpainting using Denoising Diffusion Probabilistic Models* (CVPR 2022); Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models* (CVPR 2022).

