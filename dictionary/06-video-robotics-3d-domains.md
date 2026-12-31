# Video, Robotics, 3D, Scientific, and Bio-Inspired Internals

This file covers internals that represent time, space, motion, physical dynamics, and biological computation. It includes video and embodied models, 3D scene representations, forecasting and recommendation architectures, scientific machine learning, and alternative computing models. Some groups contain many related variants. The entry lists those variants under **Covers** and explains their differences where the differences matter.

<a id="video-encoder"></a>
### Video Encoder

**Family:** Video and embodied AI › Video representation  
**Maturity:** Established  
**Covers:** video encoder, video backbone, spatiotemporal encoder, video feature extractor

**What it does:** Converts a sequence of video frames into feature maps or token sequences that represent appearance, objects, and motion over time.

**Improves:** Gives downstream models reusable features for action recognition, video retrieval, captioning, tracking, and robot perception.

**Makes worse:** Adds a time dimension to compute and memory, and fixed frame sampling can miss fast events, occluded objects, or brief actions.

**Pros:**
- Can reuse large pretrained vision and video backbones across tasks.
- Separates perception from later temporal reasoning or policy learning.

**Cons:**
- Memory grows with frame count and spatial resolution.
- Frame-rate and sampling choices leak into every downstream result.

**Full description:** A video encoder processes a clip as a stack of frames or as spatiotemporal patches. Early designs used 3D convolutions over frame volumes; modern designs often factor the work into spatial attention and temporal attention, or use a vision backbone per frame followed by a temporal mixer. The encoder may output a pooled vector for classification, a feature map for dense prediction, or a token sequence for a video-language model. Its receptive field, stride, and clip length determine which motions are visible. When designing one, separate appearance from motion if both matter, and test on clips with different speeds and camera motion. A model trained on short clips often fails on long actions, while a model trained only on centered clips can be fragile in robot cameras.

**Use it when:** You need a shared perceptual front end for video understanding, video-language tasks, or robot policies.

**Avoid it when:** A single still image is enough, or when the latency budget cannot support multi-frame processing without a smaller encoder.

**See also:** [Temporal Fusion Module](#temporal-fusion-module); [Vision-Language-Action Model](#vision-language-action-model); [World Model](#world-model)

**Sources:** Tran et al., *Learning Spatiotemporal Features with 3D Convolutional Networks* (ICCV 2015); Bertasius, Wang & Torresani, *Is Space-Time Attention All You Need for Video Understanding?* (ICML 2021); Arnab et al., *ViViT: A Video Vision Transformer* (ICCV 2021).

<a id="temporal-fusion-module"></a>
### Temporal Fusion Module

**Family:** Video and embodied AI › Temporal modeling  
**Maturity:** Established  
**Covers:** temporal fusion module, temporal fusion, temporal mixer, spatiotemporal fusion block

**What it does:** Combines features from different frames or time steps so that a model can represent motion, order, and changes in appearance.

**Improves:** Adds sensitivity to action timing and short events that per-frame encoders cannot see.

**Makes worse:** Adds latency and memory, and aggressive fusion can blur distinct moments or overfit to camera motion instead of object motion.

**Pros:**
- Can be added to strong image backbones with modest changes.
- Supports different trade-offs through convolution, attention, pooling, or recurrence.

**Cons:**
- Temporal attention grows with the clip length.
- Pooling or downsampling can erase the exact timing a task needs.

**Full description:** A temporal fusion module sits after or between spatial feature extractors. It might apply a one-dimensional convolution along time, shift features between neighboring frames, pool across time, or run attention over frame-level tokens. In factored video Transformers, spatial attention runs within each frame and temporal attention runs across frames at the same patch location. In robot models, the module may fuse proprioceptive state with recent camera frames. The main design question is what should be preserved: fast contact events need high temporal resolution and little pooling, while scene-level action recognition can tolerate coarse clips. Evaluate with temporal ablations, such as shuffled frames or shortened clips, to confirm the module uses order and motion rather than static background cues.

**Use it when:** A video or robot task depends on motion, order, or short events that are invisible in a single frame.

**Avoid it when:** The task is static image classification, or the only available clips are too short and sparse for temporal fusion to add information.

**See also:** [Video Encoder](#video-encoder); [Action Chunking](#action-chunking); [Video World Model](#video-world-model)

**Sources:** Feichtenhofer et al., *SlowFast Networks for Video Recognition* (ICCV 2019); Bertasius, Wang & Torresani, *Is Space-Time Attention All You Need for Video Understanding?* (ICML 2021); Lin et al., *Video Swin Transformer* (CVPR 2022).

<a id="action-tokenizer"></a>
### Action Tokenizer

**Family:** Video and embodied AI › Action representation  
**Maturity:** Specialized  
**Covers:** action tokenizer, action quantization, action tokenization, discrete action tokens, chunk tokenization

**What it does:** Converts continuous robot actions, such as joint positions or end-effector motions, into discrete symbols that a sequence model can predict and decode.

**Improves:** Lets language and video models share a next-token training interface, mix action data with other modalities, and reuse a common action vocabulary.

**Makes worse:** Quantization introduces error at fine scales, and naive per-step tokenization creates long sequences that slow planning and rollouts.

**Pros:**
- Fits naturally into autoregressive and multimodal Transformer training.
- Can compress action chunks into a small number of tokens.

**Cons:**
- Precision is bounded by the codebook or bin count.
- Small contact-rich motions can be distorted by coarse quantization.

**Full description:** An action tokenizer maps an action vector, or a short action trajectory, to one or more discrete codes. Simple versions bin each dimension independently. Learned versions use vector quantization or a compression model over action chunks, sometimes reordering dimensions so that least-significant values come first. A decoder maps predicted tokens back to continuous commands. The tokenizer's vocabulary, sequence order, and precision strongly affect policy quality. For example, large end-effector motions need a wider range, while gripper state needs only a few levels. Tokenization error matters most near contact, where a small position error can change the outcome. Check reconstruction error on held-out demonstrations, latency of encode and decode steps, and whether vocabulary tokens align with natural action boundaries.

**Use it when:** You train an autoregressive policy or a vision-language-action model that predicts actions through a token interface.

**Avoid it when:** A continuous regression or flow-matching head can represent the action distribution without discretization and precision is critical.

**See also:** [Vision-Language-Action Model](#vision-language-action-model); [Flow-Matching Action Head](#flow-matching-action-head); [Trajectory Transformer](#trajectory-transformer)

**Sources:** Brohan et al., *RT-1: Robotics Transformer for Real-World Control at Scale* (2022); Pertsch et al., *FAST: Efficient Action Tokenization for Vision-Language-Action Models* (2025); Padalkar et al., *OpenVLA: An Open-Source Vision-Language-Action Model* (2024).

<a id="vision-language-action-model"></a>
### Vision-Language-Action Model

**Family:** Video and embodied AI › Embodied foundation models  
**Maturity:** Research  
**Covers:** vision-language-action model, VLA model, embodied foundation model, robot foundation model

**What it does:** Conditions a robot policy on camera observations and natural-language instructions, often by adapting a vision-language backbone to output actions or action tokens.

**Improves:** Generalizes across language-described tasks and transfers visual and semantic knowledge learned from broad data to robot control.

**Makes worse:** Adds large model latency and training cost, and can be brittle when the embodiment, camera setup, or action space differs from its training data.

**Pros:**
- Supports open-ended instructions without a separate task-specific head.
- Can share representations across robots, tasks, and datasets.

**Cons:**
- Real robot data is expensive, so coverage of failure cases is often thin.
- Failures are hard to diagnose because perception, language grounding, and control are entangled.

**Full description:** A VLA model connects a visual encoder and a language model or multimodal backbone to an action readout. The instruction and recent images become context; the model predicts either discrete action tokens, a continuous action chunk, or parameters for a diffusion or flow head. Early systems fine-tuned a vision-language model on robot demonstrations; later systems combine web-scale pretraining with action data from several embodiments. The core advantage is semantic transfer: a model can use knowledge of objects and language when it has never seen that exact task. The core risk is distribution shift. A new gripper, camera pose, or table height changes the input and action distributions. Evaluate on held-out objects, paraphrased instructions, lighting changes, and recovery from disturbances, not only on the training layout.

**Use it when:** You need one model to follow varied instructions across tasks and can supply diverse robot and multimodal data.

**Avoid it when:** A fixed, narrow automation task is already solved by a small controller, or when control latency cannot absorb a large model.

**See also:** [Robot Policy Network](#robot-policy-network); [Action Tokenizer](#action-tokenizer); [Action Chunking](#action-chunking)

**Sources:** Brohan et al., *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control* (2023); Kim et al., *OpenVLA: An Open-Source Vision-Language-Action Model* (2024); Black et al., *π0: A Vision-Language-Action Flow Model for General Robot Control* (2024).

<a id="robot-policy-network"></a>
### Robot Policy Network

**Family:** Video and embodied AI › Control policies  
**Maturity:** Established  
**Covers:** robot policy network, visuomotor policy, robot control policy, closed-loop policy

**What it does:** Maps robot observations, such as images and joint states, to actions or action distributions that are executed in a closed control loop.

**Improves:** Turns perception into behavior and can learn sensorimotor mappings that are difficult to program by hand.

**Makes worse:** Small observation errors can compound into large trajectory errors, and policies trained in simulation often fail after transfer to a real robot.

**Pros:**
- Applies to manipulation, locomotion, navigation, and manipulation with language goals.
- Can combine imitation learning, reinforcement learning, and classical control components.

**Cons:**
- Needs substantial demonstration or interaction data.
- Closed-loop failures are hard to attribute without careful logging and simulation tests.

**Full description:** A policy network takes a history of observations and optional goals, encodes them into a state representation, and outputs target positions, velocities, torques, or discrete actions. It may run at a low rate and send commands to a faster controller, or run directly at the actuator rate. Policies are trained by behavior cloning from demonstrations, reinforcement learning in simulation, or a hybrid. The deployment loop matters as much as the network: camera latency, action smoothing, safety limits, and controller gains can dominate behavior. A policy should be evaluated for task success, recovery after perturbations, action smoothness, and latency. Always include a safety filter or bounded action space so that an out-of-distribution observation cannot produce a dangerous command.

**Use it when:** You have a well-defined observation and action space and enough data or simulation to learn a controller.

**Avoid it when:** A reliable analytical controller already meets the need, or the actuator limits and safety constraints cannot be enforced around the learned policy.

**See also:** [Behavior Cloning](#behavior-cloning); [Vision-Language-Action Model](#vision-language-action-model); [Diffusion Policy](#diffusion-policy)

**Sources:** Thrun, Burgard & Fox, *Probabilistic Robotics* (2005); Sutton & Barto, *Reinforcement Learning: An Introduction* (2018); Brohan et al., *RT-1: Robotics Transformer for Real-World Control at Scale* (2022).

<a id="behavior-cloning"></a>
### Behavior Cloning

**Family:** Video and embodied AI › Imitation learning  
**Maturity:** Established  
**Covers:** behavior cloning, BC, imitation learning, supervised imitation policy, demonstration learning

**What it does:** Trains a policy by supervised learning on observation-action pairs recorded from an expert, so the policy learns to reproduce the expert's actions.

**Improves:** Avoids reward engineering and turns demonstrations into a usable policy with standard supervised learning.

**Makes worse:** The policy only sees expert states during training, so small mistakes at deployment can move it into unfamiliar states and compound further errors.

**Pros:**
- Simple objective and stable training compared with many reinforcement-learning recipes.
- Works well when demonstrations cover the deployment distribution.

**Cons:**
- Cannot reliably exceed the expert or recover from mistakes absent from the data.
- Sensitive to label noise, idle actions, and inconsistent expert behavior.

**Full description:** Behavior cloning treats each demonstration as a dataset of inputs and target actions. The policy minimizes a regression or classification loss over those pairs. The classic problem is covariate shift: during training the input comes from the expert's trajectory, but during deployment it comes from the policy's own trajectory. A small deviation can lead to a state the expert never visited, where the policy has no good answer and the error grows. DAgger addresses this by collecting expert labels on the learner's own states. Other variants model multimodal action distributions so that averaging over different valid demonstrations does not produce an invalid in-between action. Evaluate not only offline action error but closed-loop success, recovery, and robustness to perturbations.

**Use it when:** High-quality demonstrations cover the task and a simple, predictable training pipeline is valuable.

**Avoid it when:** The robot will encounter many states outside the demonstrations and no interactive correction or recovery data is available.

**See also:** [Robot Policy Network](#robot-policy-network); [Diffusion Policy](#diffusion-policy); [Action Chunking](#action-chunking)

**Sources:** Pomerleau, *ALVINN: An Autonomous Land Vehicle in a Neural Network* (1989); Ross, Gordon & Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (AISTATS 2011); Florence et al., *Implicit Behavioral Cloning* (CoRL 2021).

<a id="diffusion-policy"></a>
### Diffusion Policy

**Family:** Video and embodied AI › Generative control policies  
**Maturity:** Research  
**Covers:** diffusion policy, action diffusion, diffusion-based visuomotor policy, denoising policy

**What it does:** Generates a robot action or short action sequence by iteratively denoising a noisy action sample conditioned on observations and goals.

**Improves:** Represents multimodal action distributions, produces smooth trajectories, and tolerates noisy or inconsistent demonstrations better than a single averaged regression head.

**Makes worse:** Iterative denoising adds inference latency, and unconstrained sampled actions can be jittery or physically infeasible without smoothing or limits.

**Pros:**
- Handles tasks with several valid strategies without averaging them into one invalid action.
- Can predict action chunks and use temporal observations for closed-loop control.

**Cons:**
- Requires multiple network evaluations per action, which complicates real-time control.
- Sensitive to action normalization, horizon length, and observation history.

**Full description:** A diffusion policy treats action generation as conditional denoising. Training adds noise to expert action sequences and trains a network to predict the noise or clean action at a chosen noise level. At inference, the policy starts from noise and runs several reverse steps, conditioned on the current image and state, to produce an action chunk. The predicted chunk may be executed open-loop for a few steps before replanning. The approach is especially useful in manipulation, where demonstrations contain multiple modes such as approaching an object from the left or right. It is less attractive when the control loop is very fast or compute is tightly constrained. Measure success, action smoothness, inference time, and behavior after perturbations; also check whether the policy can respect joint limits and collision constraints.

**Use it when:** A manipulation task has multimodal demonstrations and the control loop can absorb a small denoising budget.

**Avoid it when:** Actuator control needs high-frequency commands, or safety limits cannot be enforced during sampling.

**See also:** [Flow-Matching Action Head](#flow-matching-action-head); [Action Chunking](#action-chunking); [Behavior Cloning](#behavior-cloning)

**Sources:** Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (RSS 2023); Janner et al., *Planning with Diffusion for Flexible Behavior Synthesis* (ICML 2022).

<a id="flow-matching-action-head"></a>
### Flow-Matching Action Head

**Family:** Video and embodied AI › Generative control policies  
**Maturity:** Research  
**Covers:** flow-matching action head, flow policy, flow-matching policy, continuous flow action head, rectified-flow action head

**What it does:** Learns a continuous vector field that transports noise to a distribution of robot actions, usually conditioned on a vision-language backbone's features.

**Improves:** Produces smooth, multimodal continuous actions with fewer sampling steps than many diffusion policies and fits naturally on top of a pretrained multimodal model.

**Makes worse:** Few-step integration introduces discretization error, and the learned field can drift outside safe or reachable action regions without bounds.

**Pros:**
- Keeps continuous action precision without an action token vocabulary.
- Often needs only a small number of integration steps at inference.

**Cons:**
- Adds a separate generative head and training objective to the policy stack.
- Real-time deadlines make step count and numerical integration part of safety.

**Full description:** A flow-matching head defines a path from a simple noise distribution to the action distribution and trains a network to predict the velocity along that path. At inference, the policy starts from noise, conditions on observations and language, and integrates the predicted velocity for a fixed number of steps to obtain an action or action chunk. Compared with discrete action tokens, this preserves continuous precision. Compared with diffusion, a well-chosen path can be straighter, so fewer steps may be needed. Recent vision-language-action systems place such a head on a pretrained multimodal backbone. The trade-off is engineering complexity: action normalization, integration step size, conditioning dropout, and bounds all matter. Build tests for smoothness, action limits, and recovery before using it on hardware.

**Use it when:** You want continuous multimodal actions from a strong multimodal backbone and can integrate a flow head with strict latency checks.

**Avoid it when:** The platform requires deterministic, verifiable control and a smaller policy or direct controller already works.

**See also:** [Diffusion Policy](#diffusion-policy); [Vision-Language-Action Model](#vision-language-action-model); [Action Chunking](#action-chunking)

**Sources:** Lipman et al., *Flow Matching for Generative Modeling* (ICLR 2023); Black et al., *π0: A Vision-Language-Action Flow Model for General Robot Control* (2024).

<a id="action-chunking"></a>
### Action Chunking

**Family:** Video and embodied AI › Policy execution  
**Maturity:** Specialized  
**Covers:** action chunking, action chunking transformer, ACT, chunked policy execution, action chunking with transformers

**What it does:** Predicts a short sequence of future actions at once, then executes some or all of that sequence before asking the policy for a new plan.

**Improves:** Reduces compounding error and jitter, captures temporal correlations in demonstrations, and lowers the number of expensive policy calls.

**Makes worse:** A long chunk slows reactions to unexpected changes, and switching between chunks can create discontinuities if predictions disagree.

**Pros:**
- Makes policies more stable on contact-rich and bimanual tasks.
- Amortizes model inference over several control steps.

**Cons:**
- Introduces an open-loop period during which disturbances go uncorrected.
- Needs careful choice of prediction horizon and execution horizon.

**Full description:** Action chunking changes the prediction target from one action to a block of future actions. A transformer or other policy sees recent observations and outputs a chunk of end-effector poses, joint targets, or gripper commands. The controller may execute the whole chunk or only its first several steps, then replan with a fresh observation. Chunking helps because demonstrations contain slow correlations and because small per-step prediction errors otherwise accumulate. It also makes the action distribution easier to model with diffusion or flow heads. The main risk is responsiveness: if a person moves an object or a grasp slips, a long chunk keeps executing the old plan. Techniques such as temporal ensembling average overlapping chunks to smooth handoffs, at the cost of extra computation and more complex timing.

**Use it when:** Demonstrations have smooth temporally correlated motions and the environment changes slowly enough to tolerate brief open-loop execution.

**Avoid it when:** The task needs immediate feedback to fast disturbances, or chunk boundaries cannot be smoothed without violating action limits.

**See also:** [Diffusion Policy](#diffusion-policy); [Flow-Matching Action Head](#flow-matching-action-head); [Temporal Fusion Module](#temporal-fusion-module)

**Sources:** Zhao, Kumar, Levine & Finn, *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (RSS 2023).

<a id="trajectory-transformer"></a>
### Trajectory Transformer

**Family:** Video and embodied AI › Sequence models for control  
**Maturity:** Research  
**Covers:** trajectory transformer, trajectory sequence model, trajectory-as-tokens model

**What it does:** Tokenizes states, actions, rewards, and returns into one sequence and models the sequence autoregressively for planning or offline reinforcement learning.

**Improves:** Applies sequence-modeling tools to long-horizon decision making and can plan over imagined trajectories without a separate hand-designed planner.

**Makes worse:** Tokenization loses continuous precision, errors compound during long rollouts, and the context grows with the planning horizon.

**Pros:**
- Reuses Transformer training and sampling machinery for control data.
- Can condition on returns or goals to steer behavior at inference.

**Cons:**
- Planning cost grows with trajectory length and token count.
- A model trained on offline data can exploit its own prediction errors.

**Full description:** A trajectory Transformer treats a trajectory as a sequence of tokens, for example discretized state dimensions, actions, and rewards. Training is next-token prediction on offline trajectories. At inference, the model can generate candidate futures and score them, or generate actions conditioned on a desired return. The approach is appealing because it unifies planning and policy learning in one model. However, discretizing every state and action dimension creates long sequences and limits precision, especially for high-frequency robot control. Autoregressive generation also means that an early sampling error changes the rest of the trajectory. Use it with modest horizons, good tokenization, and explicit checks on physical feasibility. For continuous control, compare with diffusion or flow trajectory models and with direct policy learning.

**Use it when:** You have large offline trajectory data and want a single sequence model for planning or return-conditioned behavior.

**Avoid it when:** Fine continuous control precision is needed or planning latency is tightly constrained.

**See also:** [Action Tokenizer](#action-tokenizer); [World Model](#world-model); [Action Chunking](#action-chunking)

**Sources:** Janner, Li & Levine, *Offline Reinforcement Learning as One Big Sequence Modeling Problem* (NeurIPS 2021); Chen et al., *Decision Transformer: Reinforcement Learning via Sequence Modeling* (NeurIPS 2021).

<a id="world-model"></a>
### World Model

**Family:** Video and embodied AI › Predictive models for planning  
**Maturity:** Research  
**Covers:** world model, latent world model, internal simulator, planning with a world model, model-based rollout

**What it does:** Learns to predict how an environment changes after an action, often in a compressed latent space, so an agent can evaluate possible futures before acting.

**Improves:** Increases sample efficiency, supports planning and counterfactual reasoning, and lets a policy train on imagined trajectories.

**Makes worse:** Prediction errors compound over long rollouts, and a policy can learn to exploit the model's inaccuracies instead of solving the real task.

**Pros:**
- Can plan without interacting with the real environment at every step.
- Provides a place to test actions that would be costly or unsafe in reality.

**Cons:**
- Needs broad data to cover rare transitions and contact events.
- Latent representations can discard details that matter for control or safety.

**Full description:** A world model learns a transition function that maps a current state or latent encoding and a candidate action to a predicted next state, often with a reward or termination prediction. In a latent world model, an encoder compresses observations and a dynamics model predicts in that compact space; a decoder or task head reads out what is needed. Planning can then roll out candidate action sequences and choose the one with the best predicted return. Model-based reinforcement learning, such as Dreamer, trains a policy from imagined rollouts. The central difficulty is model bias: predictions are accurate on familiar states and unreliable elsewhere. Keep rollouts short, calibrate uncertainty, refresh the model with real data, and test whether planning improves real-world outcomes rather than only simulated scores.

**Use it when:** Real interaction is expensive or dangerous and the task has enough structured data for a predictive model.

**Avoid it when:** The environment is simple enough for direct control or when model errors can cause unsafe decisions.

**See also:** [Video World Model](#video-world-model); [Trajectory Transformer](#trajectory-transformer); [Robot Policy Network](#robot-policy-network)

**Sources:** Ha & Schmidhuber, *World Models* (2018); Hafner et al., *Dream to Control: Learning Behaviors by Latent Imagination* (ICLR 2020); Sutton & Barto, *Reinforcement Learning: An Introduction* (2018).

<a id="video-world-model"></a>
### Video World Model

**Family:** Video and embodied AI › Predictive video models  
**Maturity:** Research  
**Covers:** video world model, JEPA, joint-embedding predictive architecture, I-JEPA, V-JEPA, V-JEPA 2, VL-JEPA, video prediction model, action-conditioned video model

**What it does:** Learns how a scene changes over time by predicting future video frames or future latent representations, sometimes conditioned on actions or instructions.

**Improves:** Captures physical regularities, supports long-horizon visual planning, and can learn useful representations without labels for every pixel.

**Makes worse:** Pixel prediction wastes capacity on texture and noise, while latent prediction can miss small task-critical details; both accumulate error over long rollouts.

**Pros:**
- Can train on abundant unlabeled video.
- Action-conditioned versions can serve as simulators or planning models for agents.

**Cons:**
- Compute and memory grow quickly with resolution, frame count, and horizon.
- Evaluation is hard because visually plausible futures can still violate physics.

**Full description:** A video world model predicts a future clip or a sequence of latent states from past observations and optional actions. Pixel-space models generate frames or video tokens and can look realistic, but they spend capacity on appearance details irrelevant to control. Joint-embedding predictive architectures such as I-JEPA, V-JEPA, V-JEPA 2, and VL-JEPA predict targets in a learned representation space instead of reconstructing every pixel, which can produce more useful semantic features. See the vision file for dedicated JEPA entries. Action-conditioned video models are closer to simulators: they ask what happens if the robot or agent takes a specific action. Use these models for representation learning, data augmentation, or short-horizon planning, but validate physical consistency, object permanence, and performance under distribution shift.

**Use it when:** You have large video corpora for representation learning or need a learned predictor for short-horizon visual planning.

**Avoid it when:** The task requires reliable long-horizon forecasting, exact contact physics, or small details that a latent representation may drop.

**See also:** [World Model](#world-model); [Video Encoder](#video-encoder); [Temporal Fusion Module](#temporal-fusion-module)

**Sources:** Ha & Schmidhuber, *World Models* (2018); LeCun, *A Path Towards Autonomous Machine Intelligence* (2022); Assran et al., *V-JEPA: Revisiting Feature Prediction for Learning Visual Representations from Video* (2024); Bardes et al., *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* (2025).

<a id="neural-radiance-field"></a>
### Neural Radiance Field

**Family:** 3D vision › Neural fields  
**Maturity:** Specialized  
**Covers:** Neural Radiance Field, NeRF, Mip-NeRF, NeRF in the Wild, NeRF-W

**What it does:** Represents a scene with a neural network that maps a 3D position and viewing direction to density and color, then renders images by integrating along camera rays.

**Improves:** Produces photorealistic novel views from posed images and represents view-dependent effects such as reflections and specular highlights.

**Makes worse:** Optimization and rendering are slow compared with explicit scene formats, and the model needs many well-posed images and accurate camera poses.

**Pros:**
- Captures fine geometry and view-dependent appearance in one continuous model.
- Renders views that were never photographed from a new camera position.

**Cons:**
- Each scene usually needs its own long optimization run.
- Dynamic scenes, sparse views, and large unbounded scenes are difficult.

**Full description:** A NeRF casts rays through image pixels and samples points along each ray. A small coordinate network predicts density and color at every point; volume rendering composites those samples into a pixel value. Training compares rendered pixels with observed images and updates the network. The original formulation uses sinusoidal positional encoding to help the network represent high-frequency detail. Mip-NeRF replaces points with conical frustums and integrated positional encodings to reduce aliasing across scales. NeRF in the Wild adds appearance and transient-object embeddings so that photo collections with different lighting, exposure, and moving people can be reconstructed. The output is a continuous scene model rather than a mesh. Quality depends strongly on camera calibration, ray sampling, and the number of views. Expect slow training unless paired with a fast encoding such as Instant-NGP or an explicit representation such as 3D Gaussian splatting.

**Use it when:** You need high-quality novel-view synthesis of a captured object or scene and can afford per-scene optimization.

**Avoid it when:** You need real-time rendering on weak hardware, dynamic scenes, or reconstruction from very few unposed images without additional priors.

**See also:** [Instant-NGP](#instant-ngp); [3D Gaussian Splatting](#3d-gaussian-splatting); [Fourier Features](#fourier-features)

**Sources:** Mildenhall et al., *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis* (ECCV 2020); Barron et al., *Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields* (ICCV 2021); Martin-Brualla et al., *NeRF in the Wild: Neural Radiance Fields for Unconstrained Photo Collections* (CVPR 2021).

<a id="instant-ngp"></a>
### Instant-NGP

**Family:** 3D vision › Neural fields  
**Maturity:** Hardware-dependent  
**Covers:** Instant-NGP, Instant Neural Graphics Primitives, multiresolution hash encoding, hash-grid encoding

**What it does:** Accelerates coordinate-based neural graphics by storing learned features in multiresolution hash grids and decoding them with a small network using optimized GPU kernels.

**Improves:** Cuts training and rendering time by large factors compared with plain NeRF coordinate networks and keeps memory use practical for many scenes.

**Makes worse:** Relies on custom GPU kernels and cache-friendly access, and hash collisions or insufficient grid resolution can add noise or limit fine detail.

**Pros:**
- Makes per-scene optimization fast enough for interactive capture workflows.
- Uses a compact learned feature structure instead of a very large dense MLP.

**Cons:**
- Portability is limited because the speed depends on specialized implementation.
- Encoding and resolution choices need tuning for each scene scale.

**Full description:** Instant-NGP keeps the volume-rendering structure of NeRF but changes how coordinates are represented. Each spatial resolution level stores trainable features in a hash table, and a query at a 3D point looks up and interpolates features from several levels. A small multilayer perceptron maps the combined feature vector to density and color. Because nearby queries share cache lines, the lookup pattern is efficient on a GPU. The paper also pairs the encoding with compact CUDA kernels for ray marching and network evaluation. The hash table can have collisions, which are usually harmless at practical table sizes but can appear as artifacts when the table is too small. This is a strong default when offline or near-real-time neural capture is the goal, but it is less suitable for platforms without supported kernels.

**Use it when:** You need fast neural-field training or rendering on supported NVIDIA-class GPUs and can tune the hash-grid resolution.

**Avoid it when:** You must deploy on unsupported accelerators, or when exact deterministic memory use and portable code matter more than speed.

**See also:** [Neural Radiance Field](#neural-radiance-field); [Fourier Features](#fourier-features); [Implicit Neural Representation](#implicit-neural-representation)

**Sources:** Müller, Evans, Schied & Keller, *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding* (ACM Transactions on Graphics 2022).

<a id="3d-gaussian-splatting"></a>
### 3D Gaussian Splatting

**Family:** 3D vision › Explicit scene representations  
**Maturity:** Specialized  
**Covers:** 3D Gaussian Splatting, 3DGS, Gaussian splatting, explicit Gaussian scene representation

**What it does:** Represents a scene as many optimized 3D Gaussian blobs with position, shape, color, and opacity, and renders them by splatting them onto the image plane.

**Improves:** Renders novel views in real time and gives an explicit, editable scene representation that can be inspected and manipulated.

**Makes worse:** Uses substantial memory, handles sparse views and specular or transparent surfaces poorly, and often bakes lighting into the appearance of the splats.

**Pros:**
- Very fast rasterized rendering compared with volume-marching neural fields.
- Explicit primitives support editing, culling, and composition.

**Cons:**
- Millions of Gaussians consume significant GPU memory and storage.
- Thin structures and reflective materials can produce artifacts or floaters.

**Full description:** 3D Gaussian splatting initializes a cloud of anisotropic Gaussians from a sparse point cloud. Each Gaussian has a mean position, a covariance that controls its ellipsoidal shape, an opacity, and color represented with spherical harmonics. A differentiable tile-based rasterizer projects and blends the Gaussians for a camera view. Training compares the rendered image with ground-truth photos and uses adaptive density control to split, clone, or remove Gaussians. Because rendering is a rasterization operation rather than a ray-marching loop, it is fast enough for interactive viewers. The trade-off is memory and scene discipline: dense scenes need many primitives, and appearance is tied to the captured lighting. The method is strong for static, bounded scenes and for real-time visualization; it is weaker for relighting, sparse-view reconstruction, and dynamic scenes without additional modeling.

**Use it when:** You need real-time novel-view rendering or an editable 3D scene from many captured images.

**Avoid it when:** Memory is tight, the scene is highly dynamic or reflective, or you need physically based relighting from sparse views.

**See also:** [Neural Radiance Field](#neural-radiance-field); [PointNet Family](#pointnet-family); [Implicit Neural Representation](#implicit-neural-representation)

**Sources:** Kerbl, Kopanas, Leimkühler & Drettakis, *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (ACM Transactions on Graphics 2023).

<a id="signed-distance-function-network"></a>
### Signed Distance Function Network

**Family:** 3D vision › Implicit surfaces  
**Maturity:** Specialized  
**Covers:** Signed Distance Function Network, SDF network, neural SDF, DeepSDF, implicit surface network

**What it does:** Predicts a signed distance from a 3D coordinate to the nearest surface, so the zero level set of the learned function defines a continuous shape.

**Improves:** Represents smooth watertight shapes at arbitrary resolution, supports shape interpolation through latent codes, and provides distance information useful for collision checks.

**Makes worse:** Needs signed-distance supervision or strong geometric regularization, struggles with thin sheets and open surfaces, and extracting a mesh adds a separate meshing step.

**Pros:**
- Compact and continuous compared with dense voxel or mesh grids.
- Distance values are useful for reconstruction, rendering, and robotics.

**Cons:**
- Learning an accurate sign field is difficult without good inside and outside samples.
- Training can collapse to trivial solutions without regularization or careful sampling.

**Full description:** A signed distance function network, such as DeepSDF, maps a 3D coordinate and often a latent shape code to a scalar distance. Points outside the shape have positive values, points inside have negative values, and the surface lies where the value is zero. Training uses point samples with known signed distances or surface points plus regularization such as an eikonal penalty that encourages unit gradient magnitude. A mesh is extracted afterward with marching cubes or a similar method. Because the function is continuous, the same latent space can interpolate between shapes and complete missing scan regions. The main costs are supervision and optimization difficulty. Signed distances near the surface are precise, but far-away values are less important and often noisy. Representing open surfaces is awkward because inside and outside are not well defined. For reconstruction from images, SDF methods are often combined with differentiable rendering.

**Use it when:** You need a continuous watertight surface, shape priors, or signed distance queries for planning and collision avoidance.

**Avoid it when:** Shapes are open, thin, or non-manifold, or when you lack reliable sign supervision and cannot add geometric regularization.

**See also:** [Occupancy Network](#occupancy-network); [Implicit Neural Representation](#implicit-neural-representation); [Mesh Neural Network](#mesh-neural-network)

**Sources:** Park et al., *DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation* (CVPR 2019); Gropp et al., *Implicit Geometric Regularization for Learning Shapes* (ICML 2020).

<a id="occupancy-network"></a>
### Occupancy Network

**Family:** 3D vision › Implicit surfaces  
**Maturity:** Specialized  
**Covers:** Occupancy Network, occupancy field, occupancy grid network, implicit occupancy network

**What it does:** Predicts whether a queried 3D point is inside or outside an object, producing a continuous occupancy field from which a surface can be extracted.

**Improves:** Handles arbitrary topology, including hollow shapes and multiple components, and supports reconstruction from images, point clouds, or latent shape codes.

**Makes worse:** Needs many point queries during training and extraction, provides no distance-to-surface gradient like an SDF, and can be ambiguous for open or thin surfaces.

**Pros:**
- Represents shapes that are difficult for voxel grids or single meshes.
- Queries can be made at any resolution without storing a dense 3D grid.

**Cons:**
- Training and meshing require dense sampling around the surface.
- Occupancy probability alone does not tell a planner how far away an obstacle is.

**Full description:** An occupancy network learns a function that takes a coordinate, often together with a shape or image feature, and returns the probability that the point is occupied. Training samples points inside and outside the ground-truth shape and minimizes binary classification loss. At inference, the field is evaluated on a grid or adaptively near the surface, and a mesh is extracted at a chosen probability threshold, often with marching cubes. Unlike an SDF, occupancy does not require a metric distance or a consistent sign convention beyond inside and outside. That makes it flexible for complex topology and for shape generation, but less directly useful for tasks that need distances. Convolutional occupancy networks condition the field on a 3D feature volume to improve reconstruction. Practical issues include sampling strategy, boundary artifacts, and the cost of extracting a mesh at high resolution.

**Use it when:** You need a flexible implicit shape representation that handles complex topology and can be reconstructed from images or point clouds.

**Avoid it when:** You need exact signed distances for planning, or when the shape is an open surface with no clear inside and outside.

**See also:** [Signed Distance Function Network](#signed-distance-function-network); [Implicit Neural Representation](#implicit-neural-representation); [Voxel Network](#voxel-network)

**Sources:** Mescheder et al., *Occupancy Networks: Learning 3D Reconstruction in Function Space* (CVPR 2019); Peng et al., *Convolutional Occupancy Networks* (ECCV 2020).

<a id="pointnet-family"></a>
### PointNet Family

**Family:** 3D vision › Point-cloud networks  
**Maturity:** Established  
**Covers:** PointNet, PointNet++, point-cloud network, point-set network, hierarchical point-cloud network

**What it does:** Processes an unordered set of 3D points with shared per-point transformations and symmetric pooling, with PointNet++ adding hierarchical local neighborhoods.

**Improves:** Consumes raw point clouds directly, handles permutation invariance, and works with sparse or noisy depth and LiDAR data without voxelizing first.

**Makes worse:** Global pooling discards fine local relationships in basic PointNet, and PointNet++ neighbor grouping is costly and sensitive to point density and sampling.

**Pros:**
- Simple architecture that is invariant to input point ordering.
- PointNet++ captures local geometry across multiple scales.

**Cons:**
- Basic PointNet struggles with fine-grained part relationships and complex scenes.
- Neighborhood search and grouping add memory and latency on dense clouds.

**Full description:** PointNet applies a shared multilayer perceptron to each point, transforms features with learned alignment matrices, and aggregates the set with a symmetric max-pooling operation. This makes the output independent of point order and lets the network handle different cloud sizes. A limitation is that max-pooling keeps only the strongest evidence per feature dimension, so fine interactions between points are lost. PointNet++ addresses this by sampling center points, grouping nearby points into local regions, and applying PointNet-like blocks hierarchically. Set abstraction layers increase the receptive field with depth. Point clouds from depth cameras and LiDAR vary in density with distance and surface angle, so robustness to nonuniform sampling is important. Data augmentation with rotation, jitter, and scaling is common. For semantic segmentation and detection, later models add attention, sparse convolutions, or voxel backbones.

**Use it when:** You have unordered 3D points from LiDAR, depth cameras, or reconstructed scans and want a strong, relatively simple baseline.

**Avoid it when:** You need dense local surface detail or very low-latency processing on millions of points without careful sampling.

**See also:** [Point Transformer](#point-transformer); [Voxel Network](#voxel-network); [Mesh Neural Network](#mesh-neural-network)

**Sources:** Qi et al., *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation* (CVPR 2017); Qi et al., *PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space* (NeurIPS 2017).

<a id="point-transformer"></a>
### Point Transformer

**Family:** 3D vision › Point-cloud networks  
**Maturity:** Specialized  
**Covers:** Point Transformer, point-cloud attention network, vector self-attention on point clouds, point attention network

**What it does:** Applies attention over local point neighborhoods so each point can weight nearby geometric features according to their relative positions.

**Improves:** Models local shape and context better than simple point-wise pooling and gives strong results on point-cloud classification and segmentation.

**Makes worse:** Attention and neighborhood construction are expensive on dense clouds, memory grows with the number of neighbors, and results depend on point density and sampling strategy.

**Pros:**
- Learns richer local geometry than PointNet-style max pooling.
- Neighborhood attention limits cost compared with attending to every point.

**Cons:**
- Building neighborhoods and grouping features can dominate runtime.
- Performance changes when the same scene is scanned at a different point density.

**Full description:** A point Transformer replaces or augments point-wise multilayer perceptrons with attention among neighboring points. To keep cost manageable, it first samples or partitions points into local neighborhoods, then computes attention within each group. Relative position information is injected into attention scores, often through vector attention that modulates each feature channel rather than using only one scalar weight per pair. This lets the block respond to local shape, such as edges, corners, and surface orientation. Hierarchical variants downsample points and group larger regions in deeper layers. The design is strong for segmentation and classification, where local geometry matters. However, k-nearest-neighbor search, grouping, and attention on irregular point sets are less hardware-friendly than dense image convolutions. Test on varying point densities and occlusion patterns; a model trained on uniform, dense synthetic clouds may fail on sparse real scans.

**Use it when:** Fine-grained local geometry matters and the point cloud can be sampled into manageable neighborhoods.

**Avoid it when:** You need low-latency inference on very dense scans or the input density varies too much for the chosen grouping scheme.

**See also:** [PointNet Family](#pointnet-family); [Voxel Network](#voxel-network); [Mesh Neural Network](#mesh-neural-network)

**Sources:** Zhao et al., *Point Transformer* (ICCV 2021); Wu et al., *Point Transformer V2: Grouped Vector Attention and Partition-Based Pooling* (NeurIPS 2022).

<a id="voxel-network"></a>
### Voxel Network

**Family:** 3D vision › Volumetric networks  
**Maturity:** Established  
**Covers:** Voxel Network, 3D CNN, voxel CNN, VoxNet, voxel grid network, sparse voxel network

**What it does:** Places 3D data on a regular voxel grid and processes it with 3D convolutions or sparse convolution operations that skip empty space.

**Improves:** Brings mature convolutional hardware and training recipes to 3D data and handles dense volumetric inputs such as medical scans or reconstructed occupancy grids.

**Makes worse:** Memory and compute grow with the cube of spatial resolution, and voxelization introduces quantization artifacts and sensitivity to rotation.

**Pros:**
- Regular tensors map efficiently to GPU and accelerator kernels.
- Sparse variants reduce the cost of mostly empty outdoor scenes.

**Cons:**
- High resolution quickly exhausts memory.
- Thin objects can disappear inside coarse voxels.

**Full description:** A voxel network converts an input into a 3D occupancy, density, or feature grid. A standard 3D convolution slides a small kernel across width, height, and depth, sharing weights across space. Early models such as VoxNet showed that this works for object recognition, but dense grids scale poorly: doubling resolution multiplies the number of cells by eight. Sparse voxel methods store only active sites and compute convolutions where features exist, which makes LiDAR scenes and reconstructed surfaces more practical. Voxel grids are a natural choice when the data already arrives as CT or MRI volumes, when a dense occupancy map is needed for planning, or when simplicity and hardware efficiency matter more than exact geometry. When choosing resolution, measure whether the smallest task-relevant object survives voxelization, and compare with point-based or implicit methods that avoid the cubic grid.

**Use it when:** Inputs are naturally volumetric or dense, or when a regular grid makes training and deployment much simpler.

**Avoid it when:** You need high resolution over a large scene, thin structures, or rotation-robust object recognition from sparse scans.

**See also:** [PointNet Family](#pointnet-family); [Occupancy Network](#occupancy-network); [Mesh Neural Network](#mesh-neural-network)

**Sources:** Maturana & Scherer, *VoxNet: A 3D Convolutional Neural Network for Real-Time Object Recognition* (IROS 2015); Choy et al., *3D-R2N2: A Unified Approach for Single and Multi-view 3D Object Reconstruction* (ECCV 2016); Graham, Engelcke & van der Maaten, *3D Semantic Segmentation with Submanifold Sparse Convolutional Networks* (CVPR 2018).

<a id="mesh-neural-network"></a>
### Mesh Neural Network

**Family:** 3D vision › Surface and mesh networks  
**Maturity:** Specialized  
**Covers:** Mesh Neural Network, MeshCNN, mesh graph network, surface mesh network, mesh convolutional network

**What it does:** Operates directly on vertices, edges, faces, and connectivity of a surface mesh to classify, segment, denoise, or generate 3D shapes.

**Improves:** Preserves explicit topology and surface structure, works well for CAD-like objects, and avoids the resolution cost of voxel or point sampling.

**Makes worse:** Irregular connectivity makes batching and GPU acceleration difficult, and the approach depends heavily on consistent remeshing and mesh quality.

**Pros:**
- Uses edges and faces as first-class data instead of discarding connectivity.
- Can be much cheaper than volumetric models for clean surface data.

**Cons:**
- Changing topology is hard to handle with fixed graph or convolution operators.
- Real scans are noisy, non-manifold, or inconsistently tessellated.

**Full description:** A mesh neural network treats a 3D surface as a graph with geometric attributes. MeshCNN, for example, defines convolution and pooling on mesh edges: it gathers features from neighboring edges, learns task-specific edge collapse priorities, and coarsens the mesh while preserving important shape boundaries. Other mesh networks use graph attention, spectral filters, or generative mesh decoders that predict vertex positions and faces. Because the input carries connectivity, these models can reason about surface adjacency and topology more directly than point clouds. The cost is engineering friction. Meshes have variable sizes, irregular neighborhoods, and orientation conventions. A pipeline usually needs remeshing, normal estimation, and watertight cleanup. Generative mesh models also face the challenge of predicting valid connectivity when vertex count and topology change. Use mesh networks when the dataset already provides clean, consistent meshes and topology matters, such as CAD, character rigging, or simulation.

**Use it when:** Your inputs are clean, consistently tessellated meshes and topology or surface adjacency is important.

**Avoid it when:** Data comes from raw scans with noisy topology, or when a point-cloud or implicit model fits the task with less preprocessing.

**See also:** [PointNet Family](#pointnet-family); [Signed Distance Function Network](#signed-distance-function-network); [Voxel Network](#voxel-network)

**Sources:** Hanocka et al., *MeshCNN: A Network with an Edge* (ACM Transactions on Graphics 2019); Boscaini et al., *Learning Shape Correspondence with Anisotropic Convolutional Neural Networks* (NeurIPS 2016).

<a id="implicit-neural-representation"></a>
### Implicit Neural Representation

**Family:** 3D vision › Continuous representations  
**Maturity:** Specialized  
**Covers:** Implicit Neural Representation, INR, neural field, coordinate-based neural representation, implicit neural function

**What it does:** Stores a signal such as a 3D shape, radiance field, audio waveform, or image as the weights of a neural network that maps coordinates to values.

**Improves:** Represents continuous signals at arbitrary resolution with compact memory and supports gradients with respect to coordinates.

**Makes worse:** Fitting a new signal often requires many gradient steps, plain coordinate networks fit low frequencies first, and editing or generalization are limited without extra structure.

**Pros:**
- Resolution is not fixed by a pixel or voxel grid.
- Continuous derivatives support rendering, physics, and optimization through the representation.

**Cons:**
- Per-signal optimization can be slow and needs careful initialization and encodings.
- A model trained for one scene does not automatically transfer to another.

**Full description:** An implicit neural representation defines a function from continuous input coordinates to signal values. For a 3D shape, the input might be a point and the output might be occupancy or signed distance. For an image or audio clip, the input might be pixel or time coordinates and the output might be color or amplitude. The weights act as a compressed, continuous description of that one signal. Coordinate networks are often paired with sinusoidal or Fourier feature encodings so they can fit high-frequency detail, and with periodic or specialized activations such as SIREN to improve convergence. They can be conditioned on a latent code to represent a family of shapes or scenes. The trade-off is optimization cost and limited editability: changing a local region may require retraining. They are valuable when a compact continuous model or differentiable query is more important than instant access or simple editing.

**Use it when:** You need a compact, continuous, differentiable representation of a scene or signal and can optimize or condition it for your task.

**Avoid it when:** You need instant random access, frequent local edits, or strong generalization from a small number of examples without meta-learning.

**See also:** [Neural Radiance Field](#neural-radiance-field); [Fourier Features](#fourier-features); [Coordinate Network](#coordinate-network)

**Sources:** Sitzmann et al., *Implicit Neural Representations with Periodic Activation Functions* (NeurIPS 2020); Mildenhall et al., *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis* (ECCV 2020); Goodfellow, Bengio & Courville, *Deep Learning* (2016).

<a id="fourier-features"></a>
### Fourier Features

**Family:** 3D vision › Coordinate encodings  
**Maturity:** Established  
**Covers:** Fourier features, random Fourier features, sinusoidal feature mapping, coordinate positional encoding, axis-aligned positional encoding

**What it does:** Maps low-dimensional coordinates through sine and cosine functions at several frequencies to give a coordinate network access to fine spatial and temporal detail.

**Improves:** Reduces spectral bias, helping multilayer perceptrons fit sharp textures, detailed geometry, and high-frequency signals.

**Makes worse:** The frequency range is a sensitive hyperparameter; frequencies that are too high can add aliasing or noise, and the expanded input increases compute.

**Pros:**
- Simple and effective with almost no change to the network architecture.
- Makes coordinate-based models practical for detailed scenes and signals.

**Cons:**
- Choosing frequencies and whether to learn or randomize them needs tuning.
- Very high-dimensional inputs can make the encoded vector large and slow.

**Full description:** Plain multilayer perceptrons are biased toward smooth, low-frequency functions. Fourier feature encodings counter this by replacing a coordinate `x` with a vector containing `sin(2^l π x)` and `cos(2^l π x)` for a range of frequency levels, sometimes with a random Gaussian projection before the sine and cosine. In NeRF, each 3D coordinate and viewing direction is expanded with axis-aligned sinusoidal bands before the MLP. Mip-NeRF integrates these features over a cone to reduce aliasing. The encoding turns position into a richer input that makes high-frequency variation easier to learn. If the highest frequency is below the detail you need, the model blurs; if it is far above the sampling density, it can fit noise or create artifacts. The choice should match the resolution of the data and the scale of the signal. Learned or annealed encodings can help when no single range is known.

**Use it when:** A coordinate network must represent sharp boundaries, fine texture, or high-frequency signals that plain coordinates fail to fit.

**Avoid it when:** The signal is smooth, the sampling is too sparse to support high frequencies, or the expanded input would make inference too expensive.

**See also:** [Coordinate Network](#coordinate-network); [Neural Radiance Field](#neural-radiance-field); [Instant-NGP](#instant-ngp)

**Sources:** Tancik et al., *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains* (NeurIPS 2020); Rahaman et al., *On the Spectral Bias of Neural Networks* (ICML 2019).

<a id="coordinate-network"></a>
### Coordinate Network

**Family:** 3D vision › Coordinate models  
**Maturity:** Established  
**Covers:** coordinate network, coordinate MLP, coordinate-based MLP, coordinate-based neural network

**What it does:** Uses a multilayer perceptron that takes continuous coordinates, often with an encoding and conditioning, and outputs a value such as color, occupancy, distance, or audio amplitude.

**Improves:** Provides a simple continuous function approximator for neural fields and can be evaluated at any coordinate without an explicit grid.

**Makes worse:** Plain coordinate MLPs learn slowly and prefer smooth functions, and they scale poorly to high-dimensional coordinates without domain structure or encodings.

**Pros:**
- Simple architecture that is easy to combine with physics or rendering losses.
- Can be differentiated with respect to its inputs for normals, ray marching, or control.

**Cons:**
- Needs positional or Fourier encodings to fit high-frequency detail.
- Training is often per-scene or per-signal rather than general-purpose.

**Full description:** A coordinate network is the basic building block behind many neural fields. It accepts a continuous input such as `(x, y, z, view direction, time)` and returns a quantity such as density, color, signed distance, or physical field value. The network is usually a small multilayer perceptron with nonlinearities, sometimes periodic activations as in SIREN. Because the input is a coordinate rather than a pixel index, the learned representation has no fixed resolution. The same idea applies to images, audio, signed distance functions, and PDE solutions. A coordinate network is rarely used raw for detailed signals: sinusoidal features, hash grids, or latent conditioning typically supply the high-frequency information it needs. It is best treated as a function approximator inside a larger system, with the encoding, sampling distribution, loss, and conditioning chosen for the signal at hand. Test extrapolation outside the sampled region explicitly.

**Use it when:** You need a small, continuous, differentiable function of coordinates as part of a neural field or physics-guided model.

**Avoid it when:** The signal has no smooth spatial or temporal structure, or when a conventional grid representation is simpler and faster.

**See also:** [Implicit Neural Representation](#implicit-neural-representation); [Fourier Features](#fourier-features); [Neural Radiance Field](#neural-radiance-field)

**Sources:** Sitzmann et al., *Implicit Neural Representations with Periodic Activation Functions* (NeurIPS 2020); Mildenhall et al., *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis* (ECCV 2020); Stanley, *Compositional Pattern Producing Networks: A Novel Abstraction of Development* (Genetic Programming and Evolvable Machines 2007).

<a id="time-series-transformer"></a>
### Time-Series Transformer

**Family:** Time series › Transformer forecasters  
**Maturity:** Established  
**Covers:** Time-Series Transformer, PatchTST, iTransformer, transformer forecaster, patch-based time-series transformer

**What it does:** Splits a time series into patches or variate tokens and uses self-attention to model temporal and cross-variable dependencies for forecasting or classification.

**Improves:** Captures long-range patterns and interactions across variables, supports pretraining, and often beats older recurrent forecasters on long-horizon benchmarks.

**Makes worse:** Attention costs grow with context length, the models need substantial data, and design choices such as patching and channel handling can matter more than the attention mechanism itself.

**Pros:**
- Flexible enough for univariate, multivariate, and covariate-informed forecasts.
- Patch and variate token designs reuse ideas from language and vision Transformers.

**Cons:**
- Data hungry compared with simple statistical or linear baselines.
- Attention weights are not a reliable explanation of forecast drivers.

**Full description:** A time-series Transformer converts a history window into tokens, then applies attention to predict future values or quantiles. PatchTST divides each series into overlapping patches and processes patches as tokens; its channel-independent design shares weights across series and reduces cross-channel overfitting. iTransformer takes the other view: it treats each variable's whole history as a token and attends across variables, which can capture cross-series structure while keeping temporal processing simple. Other models use point-wise tokens, learned value embeddings, or exogenous covariates. The main design questions are how to tokenize time, whether to share or mix channels, how to encode calendar and holiday effects, and how to produce probabilistic outputs. Evaluate against strong baselines under rolling-origin backtests, not a single random split. Also test on series with different scales and missing values, because patching and normalization choices can make a model look strong on one benchmark and fragile in another domain.

**Use it when:** You have abundant series data or long contexts and need to model interactions across time and variables.

**Avoid it when:** Data is scarce, the series is short, or a simple seasonal or linear baseline already matches the required accuracy.

**See also:** [TSMixer](#tsmixer); [N-BEATS](#n-beats); [Time-Series Foundation Model](#time-series-foundation-model)

**Sources:** Vaswani et al., *Attention Is All You Need* (NeurIPS 2017); Nie et al., *A Time Series is Worth 64 Words: Long-Term Forecasting with Transformers* (ICLR 2023); Liu et al., *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting* (ICLR 2024).

<a id="tsmixer"></a>
### TSMixer

**Family:** Time series › All-MLP forecasters  
**Maturity:** Specialized  
**Covers:** TSMixer, all-MLP time-series forecaster, time-series mixing MLP, temporal mixing network

**What it does:** Alternates multilayer perceptrons across the time dimension and the feature dimension, mixing information without attention or recurrence.

**Improves:** Trains and runs faster than attention-based forecasters and provides a strong, simple baseline for multivariate time series, including cases with exogenous features.

**Makes worse:** The fixed lookback window bounds the temporal receptive field, and simple mixing can underfit complex long-range or event-driven dependencies.

**Pros:**
- No quadratic attention cost, so it scales well with many series and features.
- Easy to implement and tune compared with Transformer forecasters.

**Cons:**
- Needs the lookback and forecast horizon fixed at training time.
- Mixing across channels can overfit when variables are unrelated or noisy.

**Full description:** TSMixer borrows the mixing idea from MLP-Mixer and applies it to forecasting. A block applies a multilayer perceptron across the temporal axis to combine values at different lags, then applies another multilayer perceptron across the feature axis to combine variables. Residual connections and normalization support deep stacks. Variants choose whether features are mixed at all, which is useful when dozens of unrelated series should share a model without leaking information between them. The result is a compact model that can be trained on long windows and many series with much less memory than attention. The main limitation is structural: the model can only see the fixed lookback, and it lacks an explicit mechanism for long-range memory or variable-length context. For many industrial forecasting problems, that is a good trade-off and a strong baseline. Always compare against linear models, gradient-boosted trees, and seasonal baselines before adding complexity.

**Use it when:** You need a fast, strong multivariate forecaster with fixed windows and want to avoid attention cost.

**Avoid it when:** Dependencies span very long or variable histories, or when the relationships between variables are too complex for simple feature mixing.

**See also:** [Time-Series Transformer](#time-series-transformer); [N-BEATS](#n-beats); [DeepAR](#deepar)

**Sources:** Chen et al., *TSMixer: An All-MLP Architecture for Time Series Forecasting* (2023); Tolstikhin et al., *MLP-Mixer: An All-MLP Architecture for Vision* (NeurIPS 2021).

<a id="n-beats"></a>
### N-BEATS

**Family:** Time series › Basis-expansion forecasters  
**Maturity:** Established  
**Covers:** N-BEATS, N-HiTS, neural basis expansion analysis, neural hierarchical interpolation forecasting, doubly residual forecasting

**What it does:** Stacks fully connected blocks that each produce a partial forecast and a backcast, then subtracts the backcast from the history before passing the residual to the next block.

**Improves:** Delivers strong univariate forecasts, offers interpretable trend and seasonality variants, and handles many series with a simple fully connected architecture.

**Makes worse:** Standard N-BEATS is univariate and point-forecast oriented, so it ignores cross-series covariates and lacks native probabilistic output unless extended.

**Pros:**
- Fast to train and deploy, with no recurrence or attention.
- Interpretable basis functions can expose trend and seasonal components.

**Cons:**
- Limited multivariate modeling and uncertainty estimation in the basic form.
- Long-horizon forecasts still drift when the future differs from historical patterns.

**Full description:** N-BEATS treats forecasting as iterative basis expansion. Each block receives the current residual history, produces a backcast that tries to reconstruct part of that history, and produces a forecast for the target horizon. The backcast is subtracted from the history before the next block, creating a doubly residual structure. Blocks can use generic fully connected basis functions or constrained trend and seasonality bases, which makes some variants partially interpretable. The final forecast is the sum of block forecasts. N-HiTS extends the idea with hierarchical interpolation and multi-rate sampling: blocks operate at different temporal resolutions and combine coarse and fine forecasts. N-BEATS remains a useful baseline for univariate series and for cases where each series has enough history. For many related series with covariates or strong cross-series effects, a global model or a multivariate Transformer may do better. Measure error by horizon and inspect residual forecasts for systematic drift.

**Use it when:** You need a fast, strong univariate forecaster and value a simple architecture or interpretable trend-seasonality decomposition.

**Avoid it when:** Forecasts depend on many exogenous variables, cross-series structure, or calibrated uncertainty in the basic N-BEATS setup.

**See also:** [TSMixer](#tsmixer); [Time-Series Transformer](#time-series-transformer); [DeepAR](#deepar)

**Sources:** Oreshkin et al., *N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting* (ICLR 2020); Challu et al., *N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting* (AAAI 2023).

<a id="deepar"></a>
### DeepAR

**Family:** Time series › Probabilistic recurrent forecasters  
**Maturity:** Established  
**Covers:** DeepAR, autoregressive probabilistic RNN forecaster, deep probabilistic forecasting

**What it does:** Runs a recurrent network over past values and covariates and predicts the parameters of a probability distribution for each future value, then samples future trajectories autoregressively.

**Improves:** Produces probabilistic forecasts, shares statistical strength across many related series, and conditions on time-varying covariates such as price or weather.

**Makes worse:** Sequential recurrence makes training and inference slower, a fixed parametric likelihood may be misspecified, and sampling errors accumulate over long horizons.

**Pros:**
- Gives prediction intervals and full forecast distributions rather than only a point estimate.
- Handles series with different scales through scaling and supports cold-start sharing.

**Cons:**
- Needs an appropriate likelihood choice for counts, intermittency, or heavy tails.
- Can struggle with abrupt regime changes and very long contexts.

**Full description:** DeepAR is a global autoregressive model for probabilistic forecasting. At each time step, a recurrent network receives the previous value, covariates, and a series identity embedding, then outputs parameters such as mean and variance of a Gaussian or parameters of a negative-binomial distribution. Training maximizes the likelihood of observed values across many series. At forecast time, the model samples a value, feeds it back as the next input, and repeats; many sampled paths approximate the predictive distribution. The global training setup is the key idea: hundreds or thousands of related series help the network learn temporal patterns even when each series is short. The limitation is the parametric assumption and the recurrent rollout. If the true data has multiple regimes or intermittent spikes, a Gaussian likelihood may be poorly calibrated. Compare probabilistic metrics such as quantile loss and coverage, not just mean error, and inspect sample paths for unrealistic behavior.

**Use it when:** You need probabilistic forecasts for many related series and have useful covariates or hierarchical structure.

**Avoid it when:** Series are very long or irregular, the distribution is highly multimodal, and a Transformer or foundation model can use more context.

**See also:** [Time-Series Transformer](#time-series-transformer); [Time-Series Foundation Model](#time-series-foundation-model); [N-BEATS](#n-beats)

**Sources:** Salinas, Flunkert, Gasthaus & Januschowski, *DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks* (International Journal of Forecasting 2020).

<a id="time-series-foundation-model"></a>
### Time-Series Foundation Model

**Family:** Time series › Pretrained forecasters  
**Maturity:** Research  
**Covers:** time-series foundation model, TimesFM, Chronos, Moirai, MOMENT, Lag-Llama, TimeGPT, Sundial

**What it does:** Pretrains a large model on many time-series datasets so it can forecast new series with little or no task-specific training, sometimes through tokenized values or patched continuous inputs.

**Improves:** Provides zero-shot and few-shot forecasting across domains, reduces the need to train a model per series, and can transfer patterns such as seasonality and level shifts.

**Makes worse:** Cross-domain transfer can fail on unfamiliar frequencies or regimes, benchmark contamination and leakage complicate evaluation, and the models add large inference and storage costs.

**Pros:**
- A single checkpoint can cover many series with different histories and covariates.
- Supports rapid baselines when domain-specific training data is limited.

**Cons:**
- Probabilistic calibration and long-horizon accuracy vary widely by domain.
- Public benchmarks may overlap with pretraining data, inflating apparent skill.

**Full description:** Time-series foundation models apply the pretraining recipe of language and vision to numerical sequences. They differ in tokenization and objective. TimesFM uses a decoder-only patch model trained to forecast future patches. Chronos quantizes values into tokens and trains a language-model-style objective. Moirai uses patch projections and a universal attention design for any number of variates. MOMENT is a masked encoder for forecasting, classification, anomaly detection, and imputation. Lag-Llama uses lagged features in a decoder-only probabilistic model. TimeGPT is offered as a hosted forecasting service, and Sundial explores continuous probabilistic forecasting with flow-based modeling. These are not interchangeable: some are univariate, some accept covariates, and some expose only an API. Evaluate with rolling-origin backtests on data that could not be in pretraining, and compare against seasonal, linear, and gradient-boosted baselines. Report calibration, not only point error.

**Use it when:** You need a fast zero-shot or few-shot forecast baseline across varied series, or lack enough data to train a domain model.

**Avoid it when:** You need guaranteed domain performance, strict latency and privacy constraints, or forecasts where benchmark contamination is hard to rule out.

**See also:** [Time-Series Transformer](#time-series-transformer); [DeepAR](#deepar); [TSMixer](#tsmixer)

**Sources:** Das et al., *A Decoder-Only Foundation Model for Time-Series Forecasting* (2023); Ansari et al., *Chronos: Learning the Language of Time Series* (2024); Woo et al., *Unified Training of Universal Time Series Forecasting Transformers* (ICML 2024); Goswami et al., *MOMENT: A Family of Open Time-Series Foundation Models* (ICML 2024); Rasul et al., *Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting* (2023); Nixtla, *TimeGPT* documentation; *Sundial: A Family of Highly Capable Time Series Foundation Models* (2025).

<a id="two-tower-recommender"></a>
### Two-Tower Recommender

**Family:** Recommendation › Candidate retrieval  
**Maturity:** Established  
**Covers:** Two-Tower Recommender, two-tower retrieval, dual-encoder recommender, candidate retrieval model

**What it does:** Encodes a user and a query with one network and an item with another, then scores candidates by the similarity of their embeddings in a shared space.

**Improves:** Retrieval scales to millions of items because item vectors can be precomputed and searched with an approximate nearest-neighbor index.

**Makes worse:** The dot-product interface cannot express fine feature interactions, and it loses recall when the index is approximate or when item embeddings become stale.

**Pros:**
- Enables low-latency candidate generation for large catalogs.
- Separates item encoding from online user computation.

**Cons:**
- Depends on careful negative sampling and freshness updates.
- Weak for cold-start users or items with little interaction data.

**Full description:** A two-tower recommender has a user tower and an item tower. The user tower combines user identity, context, and history; the item tower combines item features and content. Both output vectors in the same dimension, and a dot product or cosine similarity ranks items. Training often uses a sampled softmax or contrastive objective with in-batch negatives. At serving time, item vectors are stored in an index and queried with the user vector; a separate ranking model can then rescore a shortlist with richer features. This separation is the main strength and the main limitation. It makes large-scale retrieval cheap, but the only user-item interaction is the final similarity, so the model may miss feature crosses that a full ranker can capture. Popularity bias and sampling bias also enter through negatives. Measure recall at the candidate stage, not only final click metrics, and refresh embeddings as item content and user behavior change.

**Use it when:** You need to retrieve a shortlist from a large catalog with tight latency budgets.

**Avoid it when:** The catalog is small enough for full ranking or when nuanced feature interactions dominate relevance.

**See also:** [Matrix Factorization](#matrix-factorization); [Wide & Deep](#wide-and-deep); [Sequential Recommender](#sequential-recommender)

**Sources:** Covington, Adams & Sargin, *Deep Neural Networks for YouTube Recommendations* (RecSys 2016); Yi et al., *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations* (RecSys 2019).

<a id="wide-and-deep"></a>
### Wide & Deep

**Family:** Recommendation › Hybrid feature-interaction models  
**Maturity:** Established  
**Covers:** Wide & Deep, Wide and Deep learning, wide-and-deep recommender, memorization and generalization network

**What it does:** Trains a wide linear model on chosen cross-product features together with a deep network on learned embeddings, then combines both outputs in one prediction.

**Improves:** Balances memorization of specific feature combinations with generalization to unseen combinations, which was valuable for app and content recommendation.

**Makes worse:** The wide side depends on hand-engineered feature crosses, and the large embedding tables and joint training add operational complexity.

**Pros:**
- Keeps an interpretable linear path for selected cross features.
- Lets the deep path generalize across sparse categorical inputs.

**Cons:**
- Feature engineering is still required for the wide branch.
- The joint model can be expensive to train and serve at web scale.

**Full description:** Wide & Deep, introduced for Google Play app recommendations, combines two models. The wide component is a generalized linear model over raw features and manually defined cross features; it memorizes rules such as a specific user action combined with a specific app category. The deep component embeds sparse categorical features and passes them through hidden layers to generalize to combinations not seen together in training. Both components are trained jointly with logistic loss, and their logits are summed. The architecture was influential because it moved recommendation from pure linear models toward deep hybrid systems while keeping a memorization path. In modern systems, the same idea appears inside larger rankers and feature-cross networks. The main caution is that the wide branch's power comes from human-chosen crosses. If the crosses are wrong or too numerous, the model either misses important patterns or overfits. Track feature coverage and retrain embeddings as categories change.

**Use it when:** You have both useful hand-picked feature crosses and high-cardinality categorical features that need learned embeddings.

**Avoid it when:** You cannot maintain feature crosses or the catalog and feature set change too quickly for a huge embedding table.

**See also:** [DeepFM](#deepfm); [Deep & Cross Network](#deep-and-cross-network); [Two-Tower Recommender](#two-tower-recommender)

**Sources:** Cheng et al., *Wide & Deep Learning for Recommender Systems* (DLRS 2016).

<a id="deepfm"></a>
### DeepFM

**Family:** Recommendation › Hybrid feature-interaction models  
**Maturity:** Established  
**Covers:** DeepFM, Deep Factorization Machine, factorization-machine neural network

**What it does:** Combines a factorization-machine branch for low-order feature interactions with a deep neural branch for high-order interactions, sharing the same embedding table.

**Improves:** Learns pairwise feature crosses automatically and combines them with nonlinear patterns, reducing the manual feature crossing needed by Wide & Deep.

**Makes worse:** Embedding design and field definitions still matter, sparse or noisy features can overfit, and the combined model adds serving latency and memory.

**Pros:**
- End-to-end training without hand-building the wide branch's crosses.
- Shared embeddings reduce duplicate parameters compared with separate models.

**Cons:**
- The FM branch represents only pairwise interactions explicitly.
- Dense embedding tables for high-cardinality features dominate memory.

**Full description:** DeepFM replaces the wide linear component of Wide & Deep with a factorization machine. A sparse input of user, item, and context fields is mapped to embeddings. The FM part sums first-order weights and pairwise inner products between field embeddings, which captures low-order interactions efficiently. The deep part concatenates the same embeddings and passes them through fully connected layers to learn higher-order interactions. The two outputs are added and trained with a recommendation or click loss. The shared embedding table is important: gradients from both branches shape one representation. DeepFM is a solid baseline for click-through prediction with sparse categorical data. However, it requires tuning embedding dimensions, regularization, and dropout. It can overfit rare feature combinations and can be costly when many fields have huge vocabularies. Compare with tuned gradient-boosted trees for tabular data and with newer feature-cross architectures for web-scale ranking.

**Use it when:** You need a strong, relatively simple deep CTR baseline with sparse categorical features and automatic pairwise crosses.

**Avoid it when:** The feature set is small and tabular trees are easier, or when embedding memory and latency cannot be controlled.

**See also:** [Factorization Machine](#factorization-machine); [Wide & Deep](#wide-and-deep); [Deep & Cross Network](#deep-and-cross-network)

**Sources:** Guo, Tang, Ye, Li & He, *DeepFM: A Factorization-Machine Based Neural Network for CTR Prediction* (IJCAI 2017); Rendle, *Factorization Machines* (ICDM 2010).

<a id="neural-collaborative-filtering"></a>
### Neural Collaborative Filtering

**Family:** Recommendation › Collaborative filtering  
**Maturity:** Established  
**Covers:** Neural Collaborative Filtering, NCF, neural matrix factorization, neural collaborative filtering network

**What it does:** Replaces the fixed inner product in matrix factorization with a learned neural interaction function over user and item embeddings.

**Improves:** Models nonlinear user-item interactions and works well for implicit feedback data such as clicks, views, and purchases.

**Makes worse:** Negative sampling and loss choices strongly affect results, and the model overfits or underperforms tuned matrix factorization on small or sparse datasets.

**Pros:**
- Flexible interaction function can capture patterns a dot product misses.
- Integrates with implicit-feedback training and neural feature inputs.

**Cons:**
- Training is more sensitive to sampling and regularization than classic matrix factorization.
- Neural complexity can make serving slower without a clear accuracy gain.

**Full description:** Neural Collaborative Filtering represents each user and item with an embedding. A generalized matrix factorization path computes their element-wise product, while a multilayer perceptron path concatenates the embeddings and learns a nonlinear interaction. The outputs are combined to predict a score. Training usually treats observed interactions as positives and samples unobserved pairs as negatives, using binary cross-entropy. The paper showed that learned interaction functions can outperform plain matrix factorization on several benchmarks. In practice, the gain depends on data density and tuning. Implicit feedback is noisy: a missing click can mean dislike or simply no exposure. Sampling strategy therefore shapes what the model learns, and popularity bias can be amplified. For large-scale retrieval, a two-tower model is usually more efficient; NCF is more useful when the candidate set is small or when rich user-item features are available for ranking. Evaluate with ranking metrics and exposure-aware splits.

**Use it when:** You have dense implicit-feedback data and need a flexible collaborative filtering model for a manageable item set.

**Avoid it when:** Interactions are very sparse, or when you need scalable candidate retrieval from millions of items.

**See also:** [Matrix Factorization](#matrix-factorization); [Two-Tower Recommender](#two-tower-recommender); [DeepFM](#deepfm)

**Sources:** He, Liao, Zhang, Nie, Hu & Chua, *Neural Collaborative Filtering* (WWW 2017).

<a id="sequential-recommender"></a>
### Sequential Recommender

**Family:** Recommendation › Sequence-aware models  
**Maturity:** Established  
**Covers:** Sequential Recommender, session-based recommender, sequence-aware recommender, next-item recommender

**What it does:** Models a user's ordered history of interactions, or the clicks in one session, to predict the next item or the intent behind the current visit.

**Improves:** Captures short-term intent and order effects that static matrix factorization misses, and supports anonymous session-based personalization.

**Makes worse:** Training data reflects past exposure policies, so the model can reinforce popularity loops and struggle with brand-new items or users.

**Pros:**
- Uses order and recency, which matter for news, media, e-commerce, and short sessions.
- Can adapt to changing intent within a single visit.

**Cons:**
- Hard to evaluate without accounting for which items were even shown.
- Long histories raise context cost and can drown out the current intent.

**Full description:** Sequential recommenders take a sequence of item IDs, timestamps, and context and predict the next interaction. Early session-based models used recurrent networks over item embeddings; later models used convolutional filters, Transformers, or Markov-style transitions. Self-attention models such as SASRec and BERT4Rec mask or predict items across a history and learn position-dependent patterns. Session-based recommenders focus on one short visit, which is useful when user identity is unknown. The central challenge is feedback bias: clicks are both a signal of preference and a result of the previous recommender's choices. A model trained on logged data can become more popular and less exploratory over time. Cold-start items need content features or forced exploration. Evaluate with time-based splits, popularity-stratified metrics, and off-policy methods where possible. Also include diversity and novelty metrics so that accuracy gains do not collapse the catalog into a few popular items.

**Use it when:** Order, recency, or within-session intent strongly affects the next interaction.

**Avoid it when:** Interactions are static preferences with little sequence signal, or when exposure bias cannot be measured or corrected.

**See also:** [Two-Tower Recommender](#two-tower-recommender); [Matrix Factorization](#matrix-factorization); [Wide & Deep](#wide-and-deep)

**Sources:** Hidasi et al., *Session-Based Recommendations with Recurrent Neural Networks* (ICLR 2016); Kang & McAuley, *Self-Attentive Sequential Recommendation* (ICDM 2018); Sun et al., *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer* (CIKM 2019).

<a id="matrix-factorization"></a>
### Matrix Factorization

**Family:** Recommendation › Collaborative filtering  
**Maturity:** Established  
**Covers:** Matrix Factorization, latent factor model, collaborative filtering factorization, low-rank recommender

**What it does:** Approximates a sparse user-item interaction matrix as the product of low-dimensional user and item factor matrices, so preferences are predicted by factor dot products.

**Improves:** Learns compact latent preferences from sparse interactions and scales efficiently to large user and item sets with standard optimization.

**Makes worse:** The linear dot product cannot model richer nonlinear interactions, the model depends on observed ratings or interactions, and new users or items have poor predictions.

**Pros:**
- Simple, well-understood, and cheap to serve once factors are learned.
- Works well as a strong collaborative-filtering baseline.

**Cons:**
- Cold-start users and items need content features or fallback rules.
- Ignores sequence, context, and exposure effects unless extended.

**Full description:** Matrix factorization learns a vector for each user and each item so that the dot product approximates a rating or preference. For explicit ratings, training minimizes squared error on observed entries plus L2 regularization. For implicit feedback, weighted regression or ranking losses treat observed interactions as positive signals and unobserved pairs as weak negatives. Alternating least squares and stochastic gradient descent are common optimizers. The latent dimensions can capture taste factors, but the factors are not naturally interpretable without extra analysis. The method is appealing because it is compact and fast: serving a recommendation requires only a lookup and a dot product. It is weak when user-item interactions are highly nonlinear, when contextual features matter, or when the catalog turns over quickly. Use it as a baseline and as a source of embeddings for a deeper model. Evaluate on time-based splits, watch for popularity bias, and add content features to handle cold start.

**Use it when:** You have a stable user and item population with enough interaction data and need an efficient collaborative-filtering baseline.

**Avoid it when:** The catalog or user base changes rapidly, or when context and sequential behavior are essential.

**See also:** [Factorization Machine](#factorization-machine); [Neural Collaborative Filtering](#neural-collaborative-filtering); [Two-Tower Recommender](#two-tower-recommender)

**Sources:** Koren, Bell & Volinsky, *Matrix Factorization Techniques for Recommender Systems* (IEEE Computer 2009); Hu, Koren & Volinsky, *Collaborative Filtering for Implicit Feedback Datasets* (ICDM 2008).

<a id="factorization-machine"></a>
### Factorization Machine

**Family:** Recommendation › Feature-interaction models  
**Maturity:** Established  
**Covers:** Factorization Machine, FM, factorization machines, second-order factorization machine

**What it does:** Models pairwise interactions between sparse features with low-dimensional factor vectors, so every pair of features can interact without learning a separate weight for each pair.

**Improves:** Captures feature crosses efficiently in high-dimensional sparse data and provides a strong baseline for click prediction and ranking.

**Makes worse:** Standard factorization machines represent only pairwise interactions explicitly, and choosing the factor dimension trades off underfitting against overfitting.

**Pros:**
- Number of parameters grows linearly with features and factor size, not quadratically.
- Handles very sparse user, item, and context fields naturally.

**Cons:**
- Higher-order interactions require explicit crosses or a deep model.
- Very sparse rare feature pairs still produce unstable embeddings.

**Full description:** A factorization machine is a general predictor for sparse data. Its second-order form combines a global bias, a linear term for each feature, and a sum of dot products between factor vectors for every pair of active features. Because an inactive feature contributes zero, only present features need lookup. The factor vectors let the model estimate interactions even when a particular feature pair was rarely or never observed together. This made factorization machines popular for recommendation and click-through prediction. The low-rank assumption is both their strength and their limitation: it can generalize across sparse pairs, but it cannot capture arbitrary nonlinear interactions on its own. Field-aware variants use different factor vectors for different fields, and deep models commonly use factorization machines as one branch. Normalize numerical features and tune the factor size. Compare with gradient-boosted trees for purely tabular problems and with DeepFM or DCN when high-order interactions matter.

**Use it when:** Sparse categorical features interact in many possible pairs and you want an efficient low-order interaction model.

**Avoid it when:** Interactions are mostly high-order or nonlinear, or when the data is dense tabular data better served by trees.

**See also:** [DeepFM](#deepfm); [Deep & Cross Network](#deep-and-cross-network); [Matrix Factorization](#matrix-factorization)

**Sources:** Rendle, *Factorization Machines* (ICDM 2010).

<a id="deep-and-cross-network"></a>
### Deep & Cross Network

**Family:** Recommendation › Hybrid feature-interaction models  
**Maturity:** Established  
**Covers:** Deep & Cross Network, DCN, DCN-V2, deep cross network, explicit feature-crossing network

**What it does:** Runs a specialized cross network that explicitly multiplies input features across layers, in parallel with a deep multilayer perceptron, to learn bounded-degree feature interactions.

**Improves:** Models explicit feature crosses with fewer parameters than a fully connected network and performs well on click-through and ranking tasks with sparse features.

**Makes worse:** Cross layers can overfit noisy features, and the model still depends on feature quality, normalization, and a large embedding table for high-cardinality inputs.

**Pros:**
- Explicitly controls interaction order through the number of cross layers.
- Efficient compared with approximating every cross with dense hidden units.

**Cons:**
- Adding cross depth can overfit and complicate tuning.
- Less flexible for sequence or image inputs without adding other encoders.

**Full description:** A Deep & Cross Network processes sparse features through embeddings and then two branches. The cross branch computes an explicit interaction: each layer multiplies the original input by a learned projection of the current layer and adds the current layer, so depth controls the maximum polynomial degree of feature crosses. The deep branch applies standard hidden layers. The two outputs are combined for the final prediction. DCN-V2 replaces the simple cross projection with low-rank or mixture-of-experts forms to improve capacity and efficiency at web scale. The architecture is attractive because it gives feature crosses an explicit structure while letting the deep network learn other nonlinear patterns. The main risks are overfitting rare crosses, unstable embeddings when features are very sparse, and high memory for embedding tables. Use field-aware preprocessing, regularization, and calibrated validation; compare against tuned gradient-boosted trees, which remain strong on many tabular ranking datasets.

**Use it when:** You need explicit, bounded-degree feature crosses alongside a deep ranker and have large sparse categorical features.

**Avoid it when:** The dataset is small, feature sparsity is extreme without good regularization, or a simpler tree model already wins.

**See also:** [Wide & Deep](#wide-and-deep); [DeepFM](#deepfm); [Factorization Machine](#factorization-machine)

**Sources:** Wang et al., *Deep & Cross Network for Ad Click Predictions* (ADKDD 2017); Wang et al., *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-Scale Learning to Rank Systems* (WWW 2021).

<a id="physics-informed-neural-network"></a>
### Physics-Informed Neural Network

**Family:** Scientific machine learning › Physics-constrained learning  
**Maturity:** Research  
**Covers:** Physics-Informed Neural Network, PINN, physics-informed neural networks, physics-constrained neural network

**What it does:** Trains a neural network to approximate a physical field while adding residuals from governing equations, boundary conditions, and initial conditions to the loss.

**Improves:** Uses known physical laws to constrain predictions, reduces dependence on dense labeled data, and supports inverse problems such as estimating unknown material parameters.

**Makes worse:** Optimization is sensitive to loss weighting, and high-frequency, multiscale, or turbulent systems can be very slow to fit and may still violate physical constraints between sample points.

**Pros:**
- Works on irregular domains without a fixed simulation mesh.
- Combines measurement data with equations in one differentiable objective.

**Cons:**
- Training can stall or converge to a trivial solution under poor weights.
- Scaling to three-dimensional, time-dependent, and stiff equations remains difficult.

**Full description:** A physics-informed neural network represents a field such as temperature, pressure, or displacement with a coordinate network. Automatic differentiation gives the derivatives needed to evaluate a partial differential equation at sampled points. The loss combines the equation residual, boundary and initial conditions, and any observed measurements. In a forward problem, the network learns a solution field; in an inverse problem, physical parameters can be trainable variables estimated from data. The appeal is that the network does not need a mesh and can fuse sparse measurements with known laws. The difficulty is optimization. The PDE residual, data term, and boundary terms may have very different scales, and the network tends to fit smooth components first. Use dimensionless variables, adaptive loss weights, causal or curriculum training in time, and validation on held-out points and conservation checks. For complex geometries or many repeated simulations, a neural operator or a classical solver is often more practical.

**Use it when:** You have reliable governing equations, sparse or noisy measurements, and a low-to-moderate-dimensional forward or inverse problem.

**Avoid it when:** You need many fast solves, high-resolution turbulence, or guaranteed constraint satisfaction that the loss alone cannot enforce.

**See also:** [Neural Operator](#neural-operator); [Coordinate Network](#coordinate-network); [Differentiable Simulator](#differentiable-simulator)

**Sources:** Raissi, Perdikaris & Karniadakis, *Physics-Informed Neural Networks: A Deep Learning Framework for Solving Forward and Inverse Problems Involving Nonlinear Partial Differential Equations* (Journal of Computational Physics 2019); Karniadakis et al., *Physics-Informed Machine Learning* (Nature Reviews Physics 2021).

<a id="neural-operator"></a>
### Neural Operator

**Family:** Scientific machine learning › Operator learning  
**Maturity:** Research  
**Covers:** Neural Operator, Fourier Neural Operator, FNO, DeepONet, operator network, operator learning

**What it does:** Learns a mapping from one function, such as an initial condition or boundary field, to another function, such as the solution field of a partial differential equation.

**Improves:** Provides fast surrogates that can be evaluated for many inputs after training and can generalize across discretizations or sensor layouts depending on the design.

**Makes worse:** Requires many simulation examples or a solver in the training loop, can violate conservation laws, and often degrades when asked to extrapolate beyond the training distribution or frequency range.

**Pros:**
- Once trained, a single forward pass replaces a costly numerical solve.
- FNO and DeepONet offer different ways to handle grids, sensors, and geometries.

**Cons:**
- Training data generation can dominate the total cost.
- Error bounds and physical guarantees are hard to provide.

**Full description:** A neural operator learns a map between function spaces rather than between fixed-size vectors. The Fourier Neural Operator performs global convolutions in Fourier space, keeping a limited number of modes, and can be applied on different grid resolutions in some settings. DeepONet uses two subnetworks: a branch network encodes the input function at sensor locations, while a trunk network encodes the output coordinates; their inner product gives the output at a query point. Other variants use graph kernels, wavelet transforms, or attention for irregular geometry. Neural operators are attractive when one PDE family must be solved repeatedly with different initial conditions, coefficients, or boundary conditions. They are not automatically physics-preserving. Training may need PDE residual penalties, conservation-aware architectures, or fine-tuning on high-fidelity data. Evaluate outside the training distribution, measure error against a numerical solver, and report where the surrogate fails, not only average error.

**Use it when:** You need to solve many related PDE instances and can pay the upfront cost of data generation and training.

**Avoid it when:** You need certified accuracy, strict conservation guarantees, or frequent extrapolation to new physical regimes.

**See also:** [Physics-Informed Neural Network](#physics-informed-neural-network); [MeshGraphNet](#meshgraphnet); [Surrogate Model](#surrogate-model)

**Sources:** Li et al., *Fourier Neural Operator for Parametric Partial Differential Equations* (ICLR 2021); Lu et al., *Learning Nonlinear Operators via DeepONet Based on the Universal Approximation Theorem of Operators* (Nature Machine Intelligence 2021).

<a id="graphcast"></a>
### GraphCast

**Family:** Scientific machine learning › Geophysical forecasting  
**Maturity:** Specialized  
**Covers:** GraphCast, learned global weather forecasting, graph neural weather model

**What it does:** Uses a graph neural network on a multi-scale spherical mesh to predict the next global weather state from reanalysis data and rolls predictions forward to produce multi-day forecasts.

**Improves:** Produces global medium-range forecasts much faster than traditional numerical weather prediction and reported stronger accuracy than an operational baseline on most of its verification targets.

**Makes worse:** Depends on expensive training data and compute, inherits the resolution and biases of its reanalysis dataset, and can mishandle rare extremes or drift when rolled out far beyond its training horizon.

**Pros:**
- Forecasts can run in seconds to minutes instead of hours.
- Learns multi-scale spatial interactions directly from historical weather fields.

**Cons:**
- Not a full Earth-system model; ocean, land, and chemistry are simplified or omitted.
- A deterministic forecast gives no native ensemble spread without extra work.

**Full description:** GraphCast encodes the current global atmospheric state onto a multi-scale icosahedral graph. An encoder maps gridded variables to mesh nodes, a graph neural network processor passes messages across edges, and a decoder maps back to the latitude-longitude grid to predict the next six-hour state. Training uses historical reanalysis trajectories and minimizes an autoregressive forecast loss over several steps. At inference, the model is fed its own predictions to roll out a ten-day forecast. The architecture is a strong example of learned simulation: it replaces a hand-built numerical solver with a learned operator on a graph. Its limitations are equally instructive. It is trained on one reanalysis product and evaluated mainly against that product's distribution; extreme events and climate trends may lie outside the training data. Probabilistic versions address ensemble spread. Treat a learned weather model as a fast statistical forecast with known data dependencies, not as a replacement for all physical modeling.

**Use it when:** You need fast global weather forecasts or a learned baseline for atmospheric prediction research.

**Avoid it when:** You need a full coupled Earth-system simulation, rigorous extreme-event guarantees, or operation without large training data.

**See also:** [MeshGraphNet](#meshgraphnet); [Neural Operator](#neural-operator); [Surrogate Model](#surrogate-model)

**Sources:** Lam et al., *Learning Skillful Medium-Range Global Weather Forecasting* (Science 2023); Price et al., *Probabilistic Weather Forecasting with Machine Learning* (Nature 2025).

<a id="meshgraphnet"></a>
### MeshGraphNet

**Family:** Scientific machine learning › Learned mesh simulation  
**Maturity:** Research  
**Covers:** MeshGraphNet, mesh graph network, learned mesh simulation, graph network simulator

**What it does:** Represents a simulation mesh as a graph and uses message passing to predict how node states and mesh geometry evolve over a time step.

**Improves:** Gives fast learned surrogates for mesh-based physics such as cloth, deformable objects, and incompressible fluids, and can adapt to different mesh resolutions in some settings.

**Makes worse:** Errors accumulate during long rollouts, the model needs simulation data for every material and boundary condition, and it does not guarantee conservation of energy, momentum, or mass.

**Pros:**
- Uses the actual simulation mesh instead of flattening it into a fixed grid.
- Can replace many expensive solver steps with one learned step.

**Cons:**
- Generalizing to new topology, boundaries, or materials is difficult.
- Long-horizon stability requires extra constraints or correction steps.

**Full description:** MeshGraphNet encodes a mesh as nodes and edges with features such as position, velocity, material parameters, and boundary flags. An encoder projects these features, a graph neural network processor runs several rounds of edge and node message passing, and a decoder predicts updates such as node accelerations or next-step positions. Training uses trajectories from a traditional physics solver, such as a finite-element or material-point simulation. The graph structure lets the model respect connectivity and irregular geometry, which is hard for grid-based convolutional networks. It is therefore useful as a learned component for cloth, soft bodies, and fluid-like materials where fast approximate rollouts matter. The key risk is rollout drift: small prediction errors change the mesh and push the model into states unlike the training data. Add collision handling, conservation penalties, or periodic solver correction. Validate against the simulator on longer horizons, unseen materials, and altered boundary conditions.

**Use it when:** You need a fast approximate simulator for mesh-based physics and can generate training trajectories with a trusted solver.

**Avoid it when:** You need certified physical accuracy, long stable rollouts, or generalization across many unseen materials and boundary conditions.

**See also:** [GraphCast](#graphcast); [Neural Operator](#neural-operator); [Differentiable Simulator](#differentiable-simulator)

**Sources:** Pfaff, Fortunato, Sanchez-Gonzalez & Battaglia, *Learning Mesh-Based Simulation with Graph Networks* (ICLR 2021).

<a id="neural-ode"></a>
### Neural ODE

**Family:** Scientific machine learning › Continuous-depth models  
**Maturity:** Research  
**Covers:** Neural ODE, neural ordinary differential equation, continuous-depth network, ODE network

**What it does:** Defines the derivative of a hidden state with a neural network and computes the output by integrating that derivative over time with a numerical ODE solver.

**Improves:** Handles continuous time and irregular sampling naturally, allows adaptive computation, and can train with memory-efficient adjoint methods.

**Makes worse:** Integration can be slow or unstable for stiff dynamics, numerical error depends on the solver, and adjoint training can be less reliable than storing states for backpropagation.

**Pros:**
- A continuous-time formulation fits physical trajectories and irregularly sampled data.
- The same model can trade compute for accuracy by changing solver tolerance.

**Cons:**
- Solvers add overhead and can fail on difficult dynamics.
- Training can be unstable or inaccurate without careful solver and error control.

**Full description:** A neural ODE replaces the layers of a discrete network with a continuous evolution equation, `dh(t)/dt = f(h(t), t, θ)`, where `f` is a neural network. Starting from an input state, an ODE solver integrates from the initial time to the target time. The adjoint method can compute gradients by solving a second ODE backward in time, which avoids storing all intermediate solver states, though it can be numerically delicate. Neural ODEs are useful for time-series with irregular observations, continuous normalizing flows, and dynamics learning. They are not automatically stable or accurate. Stiff systems, long horizons, and discontinuous events can force tiny solver steps or large errors. Compare against discrete recurrent or residual models, set solver tolerances explicitly, and check both accuracy and wall-clock cost. For physical systems with known structure, a mechanically informed model such as a Hamiltonian or Lagrangian network may generalize better.

**Use it when:** You need a continuous-time model for irregular data, a flow, or dynamics and can tolerate numerical integration overhead.

**Avoid it when:** Stiff or discontinuous dynamics make solvers unreliable, or when low-latency fixed-step inference is required.

**See also:** [Hamiltonian Neural Network](#hamiltonian-neural-network); [Lagrangian Neural Network](#lagrangian-neural-network); [Coordinate Network](#coordinate-network)

**Sources:** Chen, Rubanova, Bettencourt & Duvenaud, *Neural Ordinary Differential Equations* (NeurIPS 2018); Massaroli et al., *Dissecting Neural ODEs* (NeurIPS 2020).

<a id="hamiltonian-neural-network"></a>
### Hamiltonian Neural Network

**Family:** Scientific machine learning › Structure-preserving dynamics  
**Maturity:** Research  
**Covers:** Hamiltonian Neural Network, HNN, energy-conserving learned dynamics, Hamiltonian dynamics network

**What it does:** Learns a scalar Hamiltonian energy function from state trajectories and uses Hamilton's equations to derive time derivatives that conserve that energy.

**Improves:** Learns conservative dynamics from data, often generalizes to longer horizons than an unconstrained black-box model, and exposes an energy-like quantity.

**Makes worse:** Assumes the system is conservative and expressed in suitable coordinates, so friction, control inputs, noise, and dissipation break the core assumption unless modeled explicitly.

**Pros:**
- Builds a physical conservation law into the learned dynamics.
- Can recover recognizable motion such as orbits or oscillations from observations.

**Cons:**
- Needs position and momentum or canonical coordinates that may not be measured.
- Derivative computations and symplectic integration add complexity.

**Full description:** A Hamiltonian neural network learns a scalar function `H(q, p)` of generalized position `q` and momentum `p`. The predicted dynamics are given by the partial derivatives of `H`: `dq/dt = ∂H/∂p` and `dp/dt = -∂H/∂q`. These derivatives can be computed with automatic differentiation, and a symplectic integrator can preserve the geometric structure over long rollouts. Training compares predicted state changes with observed trajectories. Because the flow is generated by a Hamiltonian, energy is conserved by construction, which is a strong prior for celestial mechanics, undamped oscillators, and similar systems. The assumption is also the main limitation: real robots and fluids have friction, actuators, and energy injection. Extensions add damping or control terms, or learn a port-Hamiltonian form. It also needs phase-space coordinates; if only images are available, positions and velocities must be estimated first. Use it when conservation is a real property of the data, not as a generic sequence model.

**Use it when:** The underlying system is conservative or nearly conservative and state trajectories are clean enough to estimate phase-space derivatives.

**Avoid it when:** Friction, control, impacts, or partial observations dominate, or when generic learned dynamics already meet the need.

**See also:** [Lagrangian Neural Network](#lagrangian-neural-network); [Neural ODE](#neural-ode); [World Model](#world-model)

**Sources:** Greydanus, Dzamba & Yosinski, *Hamiltonian Neural Networks* (NeurIPS 2019).

<a id="lagrangian-neural-network"></a>
### Lagrangian Neural Network

**Family:** Scientific machine learning › Structure-preserving dynamics  
**Maturity:** Research  
**Covers:** Lagrangian Neural Network, LNN, Lagrangian neural network, Lagrangian mechanics network

**What it does:** Learns a Lagrangian function of generalized coordinates and velocities, then derives accelerations through the Euler-Lagrange equations.

**Improves:** Works in generalized coordinates without requiring canonical momenta, respects energy conservation for conservative systems, and can learn mechanical dynamics from relatively little data.

**Makes worse:** Requires estimating time derivatives and second derivatives from data, is sensitive to noise, and becomes complex when constraints, friction, or external forces are present.

**Pros:**
- Natural fit for articulated robots and mechanical systems described by joint angles.
- Conservation properties improve long-horizon rollouts on ideal systems.

**Cons:**
- Differentiating noisy trajectories can amplify measurement error.
- Solving the Euler-Lagrange equations adds computation and numerical care.

**Full description:** A Lagrangian neural network learns `L(q, q̇)`, a scalar function of generalized coordinates and velocities. The Euler-Lagrange equations convert `L` into acceleration equations, usually by forming a mass matrix from second derivatives of `L` and solving a linear system for `q̈`. This makes the model suitable for systems naturally described by angles or joint coordinates, such as pendulums and linked robots. Because the equations come from a Lagrangian, total energy is conserved for an isolated conservative system. The model is trained by comparing integrated or predicted accelerations with observed trajectories. In practice, observed positions must be differentiated to estimate velocities and accelerations, which amplifies noise. Constraints and contacts need additional machinery, and damping or actuation must be modeled as external generalized forces. Use it for clean mechanical data where physical structure is a real advantage. Validate against energy drift, noise sensitivity, and performance when the system is driven or dissipative.

**Use it when:** The system is well described by generalized coordinates and a conservative Lagrangian, and trajectories are clean enough for derivative estimation.

**Avoid it when:** Contacts, friction, actuator dynamics, or noisy observations dominate, or when a simpler regressor meets the accuracy target.

**See also:** [Hamiltonian Neural Network](#hamiltonian-neural-network); [Neural ODE](#neural-ode); [World Model](#world-model)

**Sources:** Cranmer, Greydanus, Hoyer, Battaglia & Tenenbaum, *Lagrangian Neural Networks* (ICLR 2020).

<a id="equivariant-neural-network"></a>
### Equivariant Neural Network

**Family:** Scientific machine learning › Geometric deep learning  
**Maturity:** Specialized  
**Covers:** Equivariant Neural Network, E(3)-Equivariant Network, SE(3)-Transformer, group-equivariant network, geometric equivariant network

**What it does:** Restricts network layers so that rotating, translating, or otherwise transforming the input changes the internal features and outputs in a predictable, symmetry-respecting way.

**Improves:** Improves sample efficiency and generalization on 3D structures, point clouds, and molecules because the model does not need to relearn the same pattern in every orientation.

**Makes worse:** Adds mathematical and implementation complexity, increases compute and memory for steerable features, and only helps when the data truly follows the chosen symmetry group.

**Pros:**
- Builds known physical symmetries into the architecture instead of forcing augmentation to teach them.
- Works well for molecular property prediction, protein geometry, and robotic manipulation.

**Cons:**
- Not every task is invariant or equivariant to the chosen group.
- Specialized layers can be hard to combine with standard pretrained backbones.

**Full description:** An equivariant network chooses a symmetry group, such as rotations, translations, reflections, or permutations, and constrains each layer to commute with that group's action. For example, an E(3)-equivariant graph neural network updates node features with messages that depend on relative distances and orientations, so rotating the whole molecule rotates vector features and leaves scalar predictions unchanged. SE(3)-Transformers use attention with geometric features that transform as vectors and higher-order tensors. Invariant networks discard orientation entirely, which is useful when only rotation-invariant properties matter; equivariant networks preserve orientation information so that outputs such as forces or directions can transform correctly. Augmentation is a simpler alternative, but it only approximates symmetry and can be costly. Use equivariant models when geometry and symmetry are central, the dataset is limited, and a clean group action exists. Test with transformed inputs to confirm the claimed symmetry holds numerically.

**Use it when:** The task has a clear geometric symmetry and you need data-efficient learning of 3D structure, forces, or directions.

**Avoid it when:** The relevant differences are not described by the group, or the engineering budget favors augmentation with conventional architectures.

**See also:** [Molecular Message-Passing Network](#molecular-message-passing-network); [Point Transformer](#point-transformer); [Neural Operator](#neural-operator)

**Sources:** Cohen & Welling, *Group Equivariant Convolutional Networks* (ICML 2016); Fuchs et al., *SE(3)-Transformers: 3D Roto-Translation Equivariant Attention Networks* (NeurIPS 2020); Satorras, Hoogeboom & Welling, *E(n) Equivariant Graph Neural Networks* (ICML 2021).

<a id="molecular-message-passing-network"></a>
### Molecular Message-Passing Network

**Family:** Scientific machine learning › Molecular graph models  
**Maturity:** Specialized  
**Covers:** Molecular Message Passing, SchNet, DimeNet, molecular graph neural network, molecular GNN, molecular property network

**What it does:** Treats atoms as nodes and bonds or spatial neighborhoods as edges, then passes learned messages between atoms to predict molecular properties or energies.

**Improves:** Learns directly from molecular graphs and 3D conformers without hand-crafted descriptors, shares parameters across molecules, and can respect permutation and geometric symmetries.

**Makes worse:** Local message passing needs many layers to capture long-range interactions, predictions depend on conformer quality, and high-level quantum labels are expensive and scarce.

**Pros:**
- SchNet and DimeNet show how continuous distances and directions improve molecular property prediction.
- Can be trained jointly on related properties and molecular sizes.

**Cons:**
- Out-of-distribution molecules and reactions are hard to predict reliably.
- Building neighbor lists and geometry features adds computation for large systems.

**Full description:** A molecular message-passing network represents a molecule as a graph. Nodes hold atom features such as element type and charge; edges hold bond features or pair distances. At each layer, each atom aggregates messages from its neighbors and updates its state. SchNet uses continuous-filter convolutions based on interatomic distances, which makes predictions invariant to rotation and translation. DimeNet adds directional information by passing messages between edges with angles, capturing three-body geometry that matters for many chemical properties. These models can learn energies, forces, dipole moments, and other properties from datasets such as quantum-chemistry calculations. The core limitation is the receptive field: a message-passing layer only sees a local neighborhood, so long-range electrostatic or conjugation effects require many layers, global attention, or explicit long-range terms. Predictions also inherit errors from the training label method and conformer distribution. Validate on a scaffold split and on larger molecules than those in training.

**Use it when:** You have molecular graphs or 3D conformers and need learned property or energy prediction that respects atom permutation and geometry.

**Avoid it when:** The target depends on reactions, electronic states, or long-range effects that local messages cannot capture, or labels are too scarce for reliable learning.

**See also:** [Equivariant Neural Network](#equivariant-neural-network); [GraphCast](#graphcast); [Point Transformer](#point-transformer)

**Sources:** Schütt et al., *SchNet: A Continuous-Filter Convolutional Neural Network for Modeling Quantum Interactions* (NeurIPS 2017); Gasteiger, Groß & Günnemann, *Directional Message Passing for Molecular Graphs* (ICLR 2020); Gilmer et al., *Neural Message Passing for Quantum Chemistry* (ICML 2017).

<a id="surrogate-model"></a>
### Surrogate Model

**Family:** Scientific machine learning › Cheap approximations  
**Maturity:** Established  
**Covers:** Surrogate Model, metamodel, emulator, learned approximation model, response surface model

**What it does:** Learns a cheap approximation of an expensive simulation or experiment that maps design inputs or states to outputs of interest.

**Improves:** Enables many-query tasks such as design optimization, uncertainty quantification, sensitivity analysis, and real-time control that would be too costly with the original simulator.

**Makes worse:** Introduces approximation error, can fail badly outside the training region, and can mislead an optimizer that exploits inaccuracies as if they were real improvements.

**Pros:**
- Can reduce hours of simulation to milliseconds of inference.
- Makes large design-space searches and interactive exploration practical.

**Cons:**
- Valid only inside the distribution and range covered by training runs.
- Error estimates are often missing or poorly calibrated.

**Full description:** A surrogate model replaces a slow function, such as a finite-element simulation, climate model, or physical experiment, with a fast learned or statistical approximation. Training data comes from a design of experiments: sample inputs, run the expensive reference, and fit a model such as a neural network, Gaussian process, polynomial response surface, or gradient-boosted tree. The surrogate is then used to screen candidates, optimize parameters, or estimate uncertainty. The central risk is optimization bias: if the surrogate is wrong in a region the optimizer likes, the search can converge on a false optimum. Good practice keeps a validation set of real simulator runs, adds uncertainty estimates, and uses adaptive sampling to refine regions where the surrogate is uncertain. For high-dimensional or highly nonlinear systems, a neural operator or physics-constrained model may be a better fit. Always report the operating domain and compare surrogate-driven decisions with direct simulation on final candidates.

**Use it when:** The reference simulator is expensive and you need many evaluations for optimization, design, or control.

**Avoid it when:** Decisions require certified accuracy, inputs will range far beyond the training data, or direct simulation is already affordable.

**See also:** [Neural Operator](#neural-operator); [Differentiable Simulator](#differentiable-simulator); [Physics-Informed Neural Network](#physics-informed-neural-network)

**Sources:** Forrester, Sóbester & Keane, *Engineering Design via Surrogate Modelling: A Practical Guide* (2008); Queipo et al., *Surrogate-Based Analysis and Optimization* (Progress in Aerospace Sciences 2005).

<a id="differentiable-simulator"></a>
### Differentiable Simulator

**Family:** Scientific machine learning › Differentiable physics  
**Maturity:** Research  
**Covers:** Differentiable Simulator, differentiable physics, differentiable physics engine, differentiable simulation

**What it does:** Runs a physical simulation whose outputs can be differentiated with respect to states, actions, or parameters, so gradients can be passed through the simulation.

**Improves:** Enables gradient-based controller optimization, system identification, inverse problems, and end-to-end training of perception with dynamics.

**Makes worse:** Contacts and impacts create discontinuities that produce unstable or misleading gradients, and storing or recomputing the computation graph adds memory and runtime cost.

**Pros:**
- Turns simulator parameters and actions into trainable variables.
- Can learn controllers or physical parameters with far fewer samples than black-box search.

**Cons:**
- Naive automatic differentiation through long rollouts is memory hungry.
- Contact gradients can be wrong unless the solver uses smoothing or specialized handling.

**Full description:** A differentiable simulator exposes derivatives of simulation outputs with respect to inputs. For smooth dynamics, automatic differentiation or analytic derivatives can propagate gradients through time steps. For rigid bodies and robotics, contacts introduce non-smooth events such as impact and friction, where the derivative may not exist or may point in a direction that does not improve real performance. Engines handle this with smoothed contact models, implicit differentiation, or finite differences. Taking gradients through many time steps creates a trade-off between memory, compute, and gradient fidelity. Differentiable simulation is most useful for system identification, trajectory optimization, and learning controllers in simulation, not as a guarantee of sim-to-real transfer. Validate optimized actions in the real system or a higher-fidelity simulator, and check whether gradient quality degrades at contact events. Differentiable rendering follows a similar idea for images and 3D scenes.

**Use it when:** You can express a control or identification problem as an optimization through a simulator and the dynamics are smooth enough for useful gradients.

**Avoid it when:** Discontinuous contacts dominate without good smoothing, or when simulation fidelity cannot support transfer to reality.

**See also:** [Surrogate Model](#surrogate-model); [Neural ODE](#neural-ode); [MeshGraphNet](#meshgraphnet)

**Sources:** Degrave et al., *A Differentiable Physics Engine for Deep Learning in Robotics* (Frontiers in Neurorobotics 2019); Hu et al., *DiffTaichi: Differentiable Programming for Physical Simulation* (ICLR 2020).

<a id="spiking-neural-network"></a>
### Spiking Neural Network

**Family:** Bio-inspired computing › Spiking models  
**Maturity:** Research  
**Covers:** Spiking Neural Network, SNN, Leaky Integrate-and-Fire, LIF neuron, Izhikevich neuron, Spike-Timing-Dependent Plasticity, STDP

**What it does:** Uses neurons that accumulate membrane potential and emit discrete spikes when a threshold is reached, with information carried by spike timing and rate rather than continuous activations.

**Improves:** Supports event-driven sparse computation, models temporal dynamics naturally, and can be energy-efficient on neuromorphic hardware that processes spikes directly.

**Makes worse:** Spike events are not differentiable, so training needs surrogate gradients or specialized learning rules, and accuracy on dense tasks often trails conventional networks with the same engineering effort.

**Pros:**
- Sparse events can avoid work when few neurons are active.
- Temporal dynamics and local plasticity offer a different route to online learning.

**Cons:**
- Training methods and software stacks are less mature than for standard deep learning.
- Spike coding adds latency and tuning complexity.

**Full description:** A spiking neural network replaces continuous activations with event-like spikes. The leaky integrate-and-fire neuron is the simplest common model: its membrane potential leaks toward rest, integrates incoming current, and emits a spike when it crosses a threshold, then resets. The Izhikevich model adds richer recovery dynamics and can reproduce several biological firing patterns. Synapses may be trained with backpropagation through surrogate gradients, or with local rules such as spike-timing-dependent plasticity, which strengthens or weakens a connection according to the relative timing of pre- and post-synaptic spikes. Because spikes are discrete, gradient-based training replaces the step with a smooth surrogate during backward passes. SNNs are appealing for event cameras, low-power sensory processing, and temporal tasks. They are not automatically more efficient: dense spike traffic, conversion overhead, and extra time steps can erase the advantage. Measure accuracy, latency, and energy on the actual hardware target.

**Use it when:** You have sparse event-driven input or a neuromorphic platform, and temporal or energy constraints fit spike-based processing.

**Avoid it when:** Dense accuracy is the main goal and standard accelerators already meet the power budget, or when the team lacks spiking training expertise.

**See also:** [Neuromorphic Network](#neuromorphic-network); [Reservoir Computing](#reservoir-computing); [Brain-Inspired Network](#brain-inspired-network)

**Sources:** Maass, *Networks of Spiking Neurons: The Third Generation of Neural Network Models* (Neural Networks 1997); Izhikevich, *Simple Model of Spiking Neurons* (IEEE Transactions on Neural Networks 2003); Bi & Poo, *Synaptic Modifications in Cultured Hippocampal Neurons: Dependence on Spike Timing, Synaptic Strength, and Cell Type* (Journal of Neuroscience 1998); Gerstner et al., *Neuronal Dynamics* (2014).

<a id="neuromorphic-network"></a>
### Neuromorphic Network

**Family:** Bio-inspired computing › Event-driven hardware models  
**Maturity:** Research  
**Covers:** Neuromorphic Network, neuromorphic computing, event-driven neural network, neuromorphic hardware model

**What it does:** Maps a spiking or event-driven model onto hardware that keeps memory and computation close together and processes asynchronous spike events instead of dense clocked tensors.

**Improves:** Can deliver very low power and latency for sparse sensory streams such as event cameras or audio, and supports on-chip learning or local plasticity in some designs.

**Makes worse:** Restricts models to hardware-specific constraints, complicates training and portability, and often needs careful event routing to avoid communication bottlenecks.

**Pros:**
- Designed for sparse, asynchronous workloads where conventional GPUs waste energy on idle data.
- Can process sensor events with minimal buffering and low latency.

**Cons:**
- Toolchains, compilers, and pretrained models are far less mature than GPU software.
- Moving a model between chips requires remapping neurons, spikes, and memory.

**Full description:** Neuromorphic computing is a hardware-software approach inspired by event-driven biological nervous systems. Chips such as Intel's Loihi and the SpiNNaker system distribute many small cores and memories, and communicate through packets representing spikes or events. Computation happens only when events arrive, which can save energy when activity is sparse. Some chips support on-chip learning rules, while others run fixed networks. A neuromorphic network is therefore co-designed: neuron model, connectivity, spike encoding, routing, and learning rule all interact with the hardware. This is powerful for always-on sensing, event cameras, and closed-loop control with tight power limits. It is not a general drop-in replacement for a GPU. Dense layers may run poorly, event encoding adds latency, and limited memory caps network size. Evaluate on the target chip with realistic event rates, not just on a simulator that abstracts away routing and memory costs.

**Use it when:** You have a sparse event-driven workload and a neuromorphic platform whose constraints match the model.

**Avoid it when:** You need broad framework support, rapid iteration, or high-throughput dense computation on standard accelerators.

**See also:** [Spiking Neural Network](#spiking-neural-network); [Cellular Neural Network](#cellular-neural-network); [Brain-Inspired Network](#brain-inspired-network)

**Sources:** Mead, *Neuromorphic Electronic Systems* (Proceedings of the IEEE 1990); Davies et al., *Loihi: A Neuromorphic Manycore Processor with On-Chip Learning* (IEEE Micro 2018); Furber et al., *The SpiNNaker Project* (Proceedings of the IEEE 2014).

<a id="reservoir-computing"></a>
### Reservoir Computing

**Family:** Bio-inspired computing › Fixed recurrent dynamics  
**Maturity:** Specialized  
**Covers:** Reservoir Computing, Liquid State Machine, LSM, reservoir computer, fixed recurrent reservoir

**What it does:** Passes inputs through a fixed, randomly connected recurrent network called a reservoir, then trains only a readout layer to map the resulting high-dimensional dynamics to outputs.

**Improves:** Avoids backpropagation through time, makes training cheap and convex for the readout, and can model nonlinear temporal or chaotic signals with simple training.

**Makes worse:** The random reservoir may not match the task, needs many units for capacity, and is sensitive to scaling and leakage parameters that are hard to tune without trial and error.

**Pros:**
- Training is fast and stable because only the linear readout is learned.
- Can be implemented in physical substrates such as photonics or analog circuits.

**Cons:**
- No deep representation learning in the reservoir itself.
- Memory and capacity are limited compared with trained recurrent or Transformer models.

**Full description:** Reservoir computing separates temporal feature generation from learning. A recurrent network with fixed random weights transforms an input stream into a trajectory of high-dimensional states. Only a readout, often ridge regression, is fitted to predict the target. The liquid state machine is a spiking version in which a recurrent pool of neurons produces a fading memory of recent inputs. Echo-state networks, covered with recurrent architectures, are the continuous-state cousin of the same idea. The reservoir must satisfy a suitable fading-memory regime so that recent inputs remain separable without chaotic explosion. Spectral radius, leak rate, input scaling, and bias are key hyperparameters. Reservoir computing is attractive when training data is limited, online learning must be cheap, or a physical reservoir is available. It is less attractive when a large dataset can train a deep sequence model, because fixed random features eventually hit a capacity ceiling.

**Use it when:** You need a cheap, stable way to learn temporal tasks from limited data or want a physical/analog reservoir.

**Avoid it when:** High accuracy on large, complex sequence tasks matters and you can afford to train recurrent or attention models.

**See also:** [Spiking Neural Network](#spiking-neural-network); [Neuromorphic Network](#neuromorphic-network); [Time-Series Transformer](#time-series-transformer)

**Sources:** Maass, Natschläger & Markram, *Real-Time Computing Without Stable States: A New Framework for Neural Computation Based on Perturbations* (Neural Computation 2002); Jaeger, *The “Echo State” Approach to Analysing and Training Recurrent Neural Networks* (GMD Report 2001).

<a id="capsule-network"></a>
### Capsule Network

**Family:** Bio-inspired computing › Structured representation models  
**Maturity:** Research  
**Covers:** Capsule Network, CapsNet, Dynamic Routing Between Capsules, capsule routing, vector capsule network

**What it does:** Represents entities as vectors or matrices called capsules and uses iterative routing by agreement to send parts toward higher-level capsules that explain them.

**Improves:** Encodes pose and part-whole relationships explicitly and can recognize objects from transformed viewpoints with less data than a conventional convolutional network in some small-scale tasks.

**Makes worse:** Routing is iterative and expensive, training is slower and harder to scale, and the approach has not displaced convolutional or Transformer vision backbones on large benchmarks.

**Pros:**
- Routing coefficients provide a structured, interpretable coupling between parts and wholes.
- Vector outputs preserve more information than a scalar activation.

**Cons:**
- Scaling to high-resolution images and large datasets remains difficult.
- The routing procedure adds computation and can be unstable.

**Full description:** A capsule is a group of neurons whose activity vector encodes both the existence and properties of an entity, such as an object's pose. In the original capsule network, lower-level capsules predict the output of higher-level capsules through learned transformation matrices. Dynamic routing iteratively compares those predictions with each higher capsule's current output; agreement increases the coupling coefficient, so parts that agree send stronger messages. A squashing function keeps vector length between zero and one while preserving direction. The result is a parse-like assignment of parts to wholes. The idea is elegant, but the iterative routing loop is harder to parallelize than standard layers and grows with the number of capsules. Later matrix capsules and expectation-maximization routing tried to improve capacity and stability. Treat capsule networks as a specialized structured model for small vision tasks and research on part-whole reasoning, not as a default vision architecture.

**Use it when:** Part-whole pose relationships are central to a small-scale recognition task and viewpoints vary.

**Avoid it when:** You need state-of-the-art accuracy at large scale, fast training, or simple deployment on standard vision pipelines.

**See also:** [Brain-Inspired Network](#brain-inspired-network); [Cellular Neural Network](#cellular-neural-network); [Point Transformer](#point-transformer)

**Sources:** Sabour, Frosst & Hinton, *Dynamic Routing Between Capsules* (NeurIPS 2017); Hinton, Sabour & Frosst, *Matrix Capsules with EM Routing* (ICLR 2018).

<a id="cellular-neural-network"></a>
### Cellular Neural Network

**Family:** Bio-inspired computing › Local grid models  
**Maturity:** Research  
**Covers:** Cellular Neural Network, Chua cellular neural network, cellular automaton neural model, neural cellular automaton, NCA

**What it does:** Places cells on a grid and updates each cell from its own state and the states of nearby cells, repeating a local rule to produce patterns, segmentation, or self-repairing structures.

**Improves:** Supports massively local parallel updates, can produce complex global patterns from simple repeated rules, and is naturally suited to analog or event-driven grid hardware.

**Makes worse:** Information travels only one neighborhood per step, so long-range coordination is slow, and training through many update steps can be memory-intensive and unstable.

**Pros:**
- Local connectivity maps well to parallel hardware and cellular processors.
- Neural cellular automata can learn to grow, repair, and classify patterns with a shared local rule.

**Cons:**
- Many sequential update steps are needed for global tasks.
- Learned dynamics can be sensitive to perturbations and may not converge reliably.

**Full description:** The cellular neural network introduced by Chua and Yang is a grid of continuous-time cells, each connected only to nearby cells and governed by a local differential equation. This makes it a natural model for analog vision chips and local image processing. A neural cellular automaton is a modern learned version: a small neural network takes a cell's state and its neighbors, predicts an update, and the same rule is applied repeatedly across the grid. Starting from a seed, the automaton can learn to grow a target pattern, repair damage, or perform image transformations. The shared local rule is both the strength and the limit. It is parameter-efficient and parallel, but global coordination requires many steps, and training through those steps uses backpropagation through time. Stability, boundary conditions, and asynchronous versus synchronous updates all affect behavior. Evaluate long rollouts, damage recovery, and sensitivity to grid size before deploying the model.

**Use it when:** The problem is naturally local and grid-structured, or you need a learned pattern-forming or self-repairing rule.

**Avoid it when:** Long-range reasoning or fast global communication is needed, or when the update loop cannot be run stably in the target environment.

**See also:** [Spiking Neural Network](#spiking-neural-network); [Neuromorphic Network](#neuromorphic-network); [Brain-Inspired Network](#brain-inspired-network)

**Sources:** Chua & Yang, *Cellular Neural Networks: Theory* (IEEE Transactions on Circuits and Systems 1988); Mordvintsev et al., *Growing Neural Cellular Automata* (Distill 2020).

<a id="flatiron-unit"></a>
### Flatiron Unit

**Family:** Bio-inspired computing › Research neuron models  
**Maturity:** Research  
**Covers:** Flatiron Unit, Flatiron unit, Flatiron computational unit

**What it does:** Names a research-stage, neuron-inspired computational unit with richer local state and dynamics than a standard point neuron; the exact equations and update rules depend on the primary source rather than a standard specification.

**Improves:** Offers a direction for exploring biological neuron properties such as internal state, timing, and local learning in a computational building block.

**Makes worse:** There is no widely adopted library implementation or shared benchmark, so results are hard to reproduce, compare, and transfer without the original specification.

**Pros:**
- Could motivate more expressive neuron models than a weighted sum plus scalar activation.
- Fits research on temporal dynamics and biologically motivated learning rules.

**Cons:**
- The name is not standardized, so implementations may differ substantially.
- Added unit complexity must be justified against simpler spiking or conventional models.

**Full description:** The Flatiron Unit is best treated as a pointer to primary research, not as a specification. Public descriptions refer to a research proposal for a computational unit inspired by biological neurons. As of this writing, mainstream deep-learning frameworks do not provide a standard "Flatiron Unit" layer, and public descriptions do not establish one universal set of equations. An implementation therefore has to define the state variables, local dynamics, connectivity, learning rule, initialization, and how the unit is read out into a network. Until those details are fixed and compared on shared tasks, the name alone says little about capability or efficiency. If you are investigating it, read the original publication, implement the exact equations, and compare against leaky integrate-and-fire, Izhikevich, and conventional units on accuracy, energy, and training cost. Do not cite the name as evidence that biologically inspired units are better.

**Use it when:** You are doing primary-source research on neuron-like computational units and can reproduce the original equations.

**Avoid it when:** You need a standardized, production-ready component or a baseline that can be compared directly with published work.

**See also:** [Spiking Neural Network](#spiking-neural-network); [Cellular Neural Network](#cellular-neural-network); [Brain-Inspired Network](#brain-inspired-network)

**Sources:** Original Flatiron Institute research proposal or publication for this unit (consult the primary source; no standard architecture is established); Gerstner et al., *Neuronal Dynamics* (2014), for biological neuron background.

<a id="brain-inspired-network"></a>
### Brain-Inspired Network

**Family:** Bio-inspired computing › Broad research category  
**Maturity:** Research  
**Covers:** Brain-Inspired Network, brain-like network, brain-inspired AI, neuro-inspired architecture, brain-like computing

**What it does:** Groups models that borrow design principles from nervous systems, such as spiking events, local plasticity, recurrence, predictive coding, modular memory, or energy-efficient sensing.

**Improves:** Provides a source of architectural hypotheses for continual learning, low-power perception, temporal control, and memory, and connects AI research with neuroscience.

**Makes worse:** The label is broad enough to hide weak evidence, biological similarity does not imply useful capability, and comparisons are hard because each model changes many mechanisms at once.

**Pros:**
- Connects AI research with neuroscience and can inspire new mechanisms.
- Often targets efficiency, online adaptation, or temporal processing where standard models struggle.

**Cons:**
- No single specification, benchmark, or definition of "brain-like" exists.
- Engineering complexity can outweigh gains on standard tasks.

**Full description:** "Brain-inspired" is an umbrella term, not a single architecture. It can describe spiking neural networks, Hebbian or local learning rules, predictive coding, reservoir computing, neural cellular automata, episodic-memory models, and systems that combine learned modules with brain-like control. The useful question is what specific principle is borrowed and what measurable problem it solves. For example, event-driven spikes may reduce energy on sparse sensor streams, while local plasticity might allow on-device adaptation. The weak version of the claim is simply that the system resembles a brain; that resemblance is not evidence of intelligence, efficiency, or robustness. Evaluate brain-inspired designs on standard capability benchmarks, hardware energy, sample efficiency, and continual-learning metrics. Compare against strong engineered baselines and report which biological mechanism is actually responsible for any gain. Treat the category as a research map, not a guarantee of performance.

**Use it when:** You are exploring a specific neuro-inspired mechanism and can isolate its effect against standard baselines.

**Avoid it when:** You need a well-specified, comparable architecture or when "brain-like" is being used as a substitute for evidence.

**See also:** [Spiking Neural Network](#spiking-neural-network); [Neuromorphic Network](#neuromorphic-network); [Reservoir Computing](#reservoir-computing)

**Sources:** Hassabis et al., *Neuroscience-Inspired Artificial Intelligence* (Neuron 2017); Gerstner et al., *Neuronal Dynamics* (2014).

<a id="video-diffusion-model"></a>
### Video Diffusion Model

**Family:** Generative models › Video synthesis  
**Maturity:** Specialized  
**Covers:** video diffusion model, video diffusion, latent video diffusion, text-to-video diffusion, image-to-video diffusion, video generation model

**What it does:** Extends diffusion denoising to sequences of video frames, usually in a compressed latent space. A spatiotemporal denoiser with temporal attention or 3D convolutions removes noise across frames while text, image, or control signals condition the result.

**Improves:** Produces temporally coherent motion and scene evolution instead of generating each frame independently. It supports text-to-video, image-to-video, video editing, and motion-conditioned generation, and it can exploit pretrained image diffusion priors.

**Makes worse:** Computation and memory grow with frame count, resolution, and context window. Long videos drift in identity and physics, may flicker or show impossible motion, and are expensive to train, serve, and evaluate. Data licensing, consent, and harmful-video risks also become harder.

**Pros:**
- Generates realistic motion and strong visual quality on short clips.
- Can be initialized from image diffusion models and adapted with temporal layers.
- Supports several conditioning modes, including text, first frame, pose, depth, and camera paths.

**Cons:**
- High training and inference cost, especially for high resolution and long duration.
- Temporal consistency and physical plausibility are not guaranteed.
- Evaluation is expensive and subjective, and safety and provenance controls lag the image ecosystem.

**Full description:** Early video diffusion models used a 3D U-Net over pixel or latent frames, adding temporal attention and factorized spatial-temporal layers. Later systems moved to latent video diffusion and diffusion Transformers over spatiotemporal patches, often inheriting weights from image models. Training adds noise to video latents and conditions the denoiser on text, an initial frame, or auxiliary maps. Long generation uses sliding windows, hierarchical sampling, autoregressive extension, or memory tokens, each of which can introduce seams or drift. Video autoencoders and tokenizers control how much temporal detail survives compression. Use video diffusion when clip quality and motion matter more than latency or exact controllability. Compare against autoregressive video models and retrieval or simulation baselines, and measure visual quality, prompt adherence, motion coherence, subject consistency, physical plausibility, and safety with human review. Start with short clips and explicit shot boundaries, then test whether extending length actually improves the task rather than only the demo.

**Use it when:** You need short, high-quality generated or edited video and can afford substantial compute and review.

**Avoid it when:** You need real-time, physically exact, or very long video; use simulation, capture, or a different controllability layer.

**See also:** [Video World Model](#video-world-model), [Temporal Fusion Module](#temporal-fusion-module), [Video Encoder](#video-encoder)

**Sources:** Ho et al., *Video Diffusion Models* (2022); Blattmann et al., *Align your Latents: High-Resolution Video Synthesis with Latent Diffusion Models* (2023); Brooks et al., *Video generation models as world simulators* (OpenAI, 2024).

<a id="sim-to-real-transfer"></a>
### Sim-to-Real Transfer

**Family:** Robotics › Simulation training  
**Maturity:** Specialized  
**Covers:** sim-to-real transfer, sim-to-real, simulation-to-reality transfer, reality gap, real-world fine-tuning

**What it does:** Trains a control policy or perception model in simulation and transfers it to a physical robot. It uses domain randomization, system identification, sensor modeling, and small amounts of real-world data to close the difference between simulated and real behavior.

**Improves:** Cuts the cost and risk of collecting robot data, because simulation can run in parallel and can include rare or dangerous events. It also supports rapid iteration before hardware is available.

**Makes worse:** Contact, friction, latency, sensor noise, and lighting differ between simulation and reality. A policy can look strong in simulation and fail on the real robot, and closing the gap needs scarce hardware time.

**Pros:**
- Enables large-scale and parallel training without wearing out physical hardware.
- Makes rare failures, varied scenes, and dangerous events safe to practice.

**Cons:**
- Simulation mismatch can make policies brittle in unfamiliar real conditions.
- Transfer tuning needs real-robot time and careful test coverage.

**Full description:** Sim-to-real transfer treats simulation as a training environment rather than a final model of the world. A simulator generates observations and actions, often with randomized textures, camera positions, lighting, masses, friction, and actuator delays. The policy learns to ignore details that do not matter and to handle variation. System identification measures real parameters and updates the simulator, while a small real-world dataset can fine-tune the final policy. The main risk is a hidden mismatch: the policy exploits a simulator artifact or fails at contact-rich tasks. Use sim-to-real when real data is expensive, slow, or unsafe to gather. Avoid it when the simulator is a poor match and real demonstrations are available. Evaluate on real hardware across conditions, not only in simulation, and report success rates by scene and failure type.

**Use it when:** Real robot data is costly or unsafe and the simulator captures the important dynamics well enough to train useful behavior.

**Avoid it when:** Contact, sensing, or actuation gaps are large and cannot be modeled, or real demonstrations already cover the task.

**See also:** [Domain Randomization](#domain-randomization), [Behavior Cloning](#behavior-cloning), [Differentiable Simulator](#differentiable-simulator)

**Sources:** Tobin et al., *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World* (IROS 2017); Zhao, Queralta & Westerlund, *Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: a Survey* (2020).

<a id="domain-randomization"></a>
### Domain Randomization

**Family:** Robotics › Simulation training  
**Maturity:** Specialized  
**Covers:** domain randomization, visual domain randomization, dynamics randomization, simulator randomization, randomized simulation parameters

**What it does:** Randomizes textures, lighting, camera pose, object placement, dynamics, and physics parameters during simulation training so that a policy sees wide variation and is less likely to depend on narrow simulated conditions.

**Improves:** Reduces manual effort spent matching one exact simulated scene to reality. It can make perception and control policies more robust to visual and physical variation before they reach hardware.

**Makes worse:** The randomization ranges are hard to choose. Too little variation leaves a reality gap; too much creates unrealistic samples and slow learning. It also gives no formal guarantee that a real-world condition is covered.

**Pros:**
- Turns simulator variation into a cheap source of robustness and data diversity.
- Avoids the need to model every real-world detail by hand.

**Cons:**
- Over-randomization can produce unrealistic training data and unstable policies.
- Sensitivity to the chosen ranges makes results hard to reproduce.

**Full description:** Domain randomization changes parameters sampled by the simulator on every episode. Visual randomization varies textures, colors, lights, and camera pose. Dynamics randomization varies mass, friction, damping, motor strength, and latency. The aim is not to imitate one reality exactly, but to cover a distribution wide enough that the real robot falls inside it. That idea works best for perception and rough control, where many details are irrelevant to the task. It works less well for precise contact tasks that depend on exact physics. The main design work is choosing parameter ranges from real measurements, curriculum schedules, and validation on hardware. Use it with sim-to-real training when the simulator is adjustable and real data is limited. Evaluate policies across randomized conditions and on real robots, measuring both mean performance and tail failures rather than averages alone.

**Use it when:** Simulation training needs robustness to visual or physical variation and real-world data is limited.

**Avoid it when:** Precise contact dynamics dominate the task, or the randomization ranges cannot be grounded in real measurements.

**See also:** [Sim-to-Real Transfer](#sim-to-real-transfer), [Diffusion Policy](#diffusion-policy), [Differentiable Simulator](#differentiable-simulator)

**Sources:** Tobin et al., *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World* (IROS 2017); Peng, Andrychowicz, Zaremba & Abbeel, *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization* (ICRA 2018).

<a id="protein-language-model"></a>
### Protein Language Model

**Family:** Scientific ML › Molecular and protein models  
**Maturity:** Research  
**Covers:** protein language model, pLM, protein LM, protein embeddings, masked residue modeling, ESM, protein sequence model

**What it does:** Trains a Transformer on protein amino-acid sequences with a masked-residue or causal objective. The resulting representations capture patterns of structure, function, and evolutionary variation that can be used for prediction, search, or generation.

**Improves:** Learns useful protein representations from large sequence collections without labeled examples for every task. It supports variant-effect prediction, family classification, embedding-based search, and features for structure or binder models.

**Makes worse:** Training is compute-heavy and the data reflect evolutionary and database bias. Long sequences strain context limits, and a strong sequence score does not prove biological function; experimental validation is still needed.

**Pros:**
- Provides transferable representations for many protein prediction tasks.
- Can use unlabeled sequence data at a scale that labeled experiments cannot match.

**Cons:**
- Homology and database bias can inflate benchmark results or hide gaps.
- Sequence models do not directly model physical motion or experimental conditions.

**Full description:** A protein language model treats a protein sequence as text over an amino-acid alphabet. During pretraining, the model masks residues and predicts them from context, or predicts the next residue, often with evolutionary-scale corpora. The learned inner representations can be averaged, pooled, or passed to task heads for tasks such as variant-effect prediction, localization, or structure modeling. These models differ from structure predictors such as AlphaFold, although some combine sequence language-model training with structure modules. Use a protein language model when labeled data is scarce and you need general sequence features, or when the model is a component inside a larger biology pipeline. Avoid treating its output as experimental proof. Measure performance on held-out protein families, not random splits that leak near-duplicates, and validate high-impact predictions in the laboratory.

**Use it when:** You need transferable sequence features for protein property prediction or a component for a larger biological model.

**Avoid it when:** The task depends on precise physical conditions or wet-lab validation, or a homology split shows no reliable gain.

**See also:** [Molecular Message-Passing Network](#molecular-message-passing-network), [Surrogate Model](#surrogate-model), [Equivariant Neural Network](#equivariant-neural-network)

**Sources:** Rives et al., *Biological Structure and Function Emerge from Scaling Unsupervised Learning to 250 Million Protein Sequences* (PNAS 2021); Lin et al., *Evolutionary-scale Prediction of Atomic-level Protein Structure with a Language Model* (Science 2023).

<a id="learning-to-rank"></a>
### Learning to Rank

**Family:** Recommenders and Search › Ranking objectives  
**Maturity:** Established  
**Covers:** learning to rank, LTR, pointwise ranking, pairwise ranking, listwise ranking, ranking loss, NDCG, MAP, MRR, LambdaMART

**What it does:** Trains a model to order items by relevance from labeled query-item lists. Pointwise methods score items independently, pairwise methods compare item pairs, and listwise methods optimize the quality of the whole ranked list.

**Improves:** Directly targets the ordering users see instead of treating every item as an independent classification. It supports search, recommendation, and reranking with metrics such as NDCG, MAP, and MRR.

**Makes worse:** Relevance labels are expensive and can carry position or exposure bias. Training objectives do not always match the business metric, and feedback loops can reinforce items that were already ranked highly.

**Pros:**
- Optimizes the ranked list rather than only per-item accuracy.
- Provides established loss families and metrics for search and recommendation teams.

**Cons:**
- Label quality and bias strongly shape what the model learns.
- Cold-start items and shifting user intent are hard to rank well.

**Full description:** Learning to rank builds a scoring function from examples of queries and item lists with relevance grades or preferences. A pointwise model turns ranking into regression or classification. A pairwise model learns that item A should rank above item B. A listwise model sees several candidates and optimizes a list-level objective. LambdaMART and related methods combine boosted trees with ranking gradients, while neural rankers often share a two-tower or cross-encoder backbone. The hard part is the label and feedback process: clicks reflect position, not only relevance, and a ranker trained on its own exposure can become narrow. Use learning to rank when you have reliable relevance judgments or carefully debiased interaction data and the product cares about list order. Avoid it when labels are absent or the top result alone carries all value. Measure NDCG, recall, diversity, and performance on new items alongside business outcomes.

**Use it when:** Search or recommendation quality depends on ordering a list and you can collect or debias relevance signals.

**Avoid it when:** The task needs only one exact answer, or feedback labels are too sparse or biased to train a ranker.

**See also:** [Two-Tower Recommender](#two-tower-recommender), [Sequential Recommender](#sequential-recommender), [DeepFM](#deepfm)

**Sources:** Liu, *Learning to Rank for Information Retrieval* (2009); Burges, *From RankNet to LambdaRank to LambdaMART: An Overview* (2010).

