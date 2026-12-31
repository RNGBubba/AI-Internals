# Classical Machine Learning, Clustering, and Probabilistic Models

Classical machine learning supplies many of the predictors, similarity indexes, probabilistic models, and uncertainty tools that surround or replace neural networks in real AI systems. These methods are often faster, cheaper, and easier to diagnose than a large model, and they remain strong baselines when data are tabular, scarce, or noisy. This file covers seed sections 42–44: supervised learning, unsupervised learning and dimensionality reduction, and probabilistic models and uncertainty. Related variants are grouped under one canonical entry and listed in **Covers**; each entry follows the repository [entry standard](../docs/entry-standard.md).

## Classical supervised learning

<a id="linear-regression"></a>
### Linear Regression

**Family:** Classical ML › Supervised regression  
**Maturity:** Established  
**Covers:** Linear Regression, Ordinary Least Squares (OLS), OLS, Polynomial Regression

**What it does:** Models a continuous target as a weighted sum of input features plus an intercept. Ordinary least squares fits the weights by minimizing squared residuals, while polynomial regression expands the inputs with powers and interaction terms before fitting the same linear form.

**Improves:** Gives a fast, interpretable baseline whose coefficients show the direction and size of each feature's association with the target. It needs little data preparation beyond encoding categorical variables and scales well to large tabular datasets.

**Makes worse:** Captures only additive linear effects unless features are expanded by hand. Polynomial terms raise variance quickly, and squared-error fitting is sensitive to outliers and correlated inputs, so extrapolation beyond the training range can be badly wrong.

**Pros:**
- Fast to fit and trivial to explain to non-specialists.
- Closed-form solution and strong statistical theory make diagnostics straightforward.

**Cons:**
- Misspecification and omitted interactions produce biased predictions.
- Collinearity makes coefficients unstable even when overall predictions look acceptable.

**Full description:** Linear regression writes a prediction as `y = Xw + b + e`, where `X` holds one row per example, `w` is the coefficient vector, `b` is the intercept, and `e` is the residual. Ordinary least squares chooses the weights that minimize the sum of squared residuals, with the normal equation `w = (XᵀX)⁻¹Xᵀy` when the matrix is invertible; numerical libraries use QR or SVD instead of forming the inverse explicitly. The method assumes the functional form is roughly correct, errors are uncorrelated with constant variance, and features are not nearly redundant. Polynomial regression keeps the model linear in its parameters but adds columns such as `x²`, `x³`, and `x₁x₂`, which lets it bend but also increases variance. Always inspect residual plots, hold out data, and compare against a regularized version. For inference, use robust standard errors or bootstrapping when errors are heteroskedastic.

**Use it when:** You need a transparent baseline, a quick estimate of feature effects, or a low-latency predictor for a roughly linear tabular problem.

**Avoid it when:** The relationship is strongly nonlinear or contains interactions that you cannot engineer, or when outliers and correlated features make coefficient interpretation unsafe without regularization and diagnostics.

**See also:** [Ridge Regression](#ridge-regression); [Logistic Regression](#logistic-regression); [Quantile Regression](#quantile-regression)

**Sources:** Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2009), chapters 3 and 7; scikit-learn User Guide, "Linear Models."

<a id="ridge-regression"></a>
### Ridge Regression

**Family:** Classical ML › Regularized linear models  
**Maturity:** Established  
**Covers:** Ridge Regression, L2-regularized linear regression, Tikhonov regularization

**What it does:** Fits a linear model while adding an L2 penalty on the squared coefficient magnitudes. The penalty shrinks weights toward zero, stabilizing the solution when features are correlated or when there are more features than examples.

**Improves:** Reduces variance and prediction error in ill-conditioned problems. It keeps all features in the model with small weights instead of selecting a sparse subset, which is useful when many features carry weak signal.

**Makes worse:** Does not produce sparse coefficients, so interpretation and feature selection remain difficult. The penalty also biases coefficients toward zero, and performance depends on tuning the regularization strength on held-out data.

**Pros:**
- Stable when features are highly correlated.
- Closed-form solution and cheap cross-validation for a single hyperparameter.

**Cons:**
- Keeps every feature, so the model can remain large and hard to explain.
- Requires scaling features because the penalty treats coefficients unequally.

**Full description:** Ridge regression minimizes `||y − Xw||² + λ||w||²`, where `λ` controls the penalty. The added term makes the normal matrix better conditioned and yields the solution `w = (XᵀX + λI)⁻¹Xᵀy`. As `λ` grows, weights shrink smoothly toward zero; as `λ` approaches zero, the model approaches ordinary least squares. Standardize features before fitting so the penalty applies fairly. Kernel ridge regression replaces the raw inner products with a kernel and can fit nonlinear functions; it is covered separately. Ridge is a good default when many correlated features each contribute a little. Unlike lasso, it rarely sets coefficients exactly to zero. Evaluate `λ` with cross-validation and check whether the intercept should be left unpenalized.

**Use it when:** Features are numerous, correlated, or noisy, and you want stable coefficient estimates without forcing sparsity.

**Avoid it when:** You need a compact model that automatically removes irrelevant features, or when you cannot scale inputs and tune the penalty reliably.

**See also:** [Linear Regression](#linear-regression); [Lasso and Elastic Net](#lasso-and-elastic-net); [Kernel Ridge Regression](#kernel-ridge-regression)

**Sources:** Hoerl & Kennard, "Ridge Regression: Biased Estimation for Nonorthogonal Problems," *Technometrics* (1970); Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2009), chapter 3.

<a id="lasso-and-elastic-net"></a>
### Lasso and Elastic Net

**Family:** Classical ML › Regularized linear models  
**Maturity:** Established  
**Covers:** Lasso Regression, Elastic Net, L1 regularization, L2+L1 regularization

**What it does:** Lasso adds an L1 penalty on absolute coefficient values, which can drive some coefficients exactly to zero. Elastic net combines the L1 penalty with an L2 penalty, balancing feature selection against stability among correlated features.

**Improves:** Produces sparse models that are easier to interpret and cheaper to deploy. Elastic net keeps the selection behavior of lasso while sharing weight among groups of correlated variables instead of picking one arbitrarily.

**Makes worse:** The bias from strong penalties can hurt prediction when many small effects are real. Lasso is unstable when features are highly correlated, and both methods require feature scaling plus careful tuning of one or two hyperparameters.

**Pros:**
- Performs automatic feature selection for linear and generalized linear models.
- Elastic net handles correlated predictors better than pure lasso.

**Cons:**
- Selected feature sets can change sharply with small changes in data.
- L1 optimization is less straightforward than ridge's closed-form solution.

**Full description:** Lasso minimizes the residual sum of squares plus `λ Σ|wⱼ|`. The absolute-value penalty creates a diamond-shaped constraint whose corners lie on coordinate axes, so some weights become exactly zero. Elastic net minimizes `||y − Xw||² + λ(α||w||₁ + (1 − α)||w||₂²)`, where `α` controls the mix. Coordinate descent is the usual solver. Standardize columns first, and use cross-validation to choose `λ` and `α`. Lasso is useful for high-dimensional tabular problems where a short list of features matters. Pure lasso tends to select one variable from a correlated group and ignore the rest; elastic net spreads weight across the group. Neither method solves confounding: a selected feature is predictive, not automatically causal.

**Use it when:** You want a sparse linear baseline or a compact set of candidate features from many measured variables.

**Avoid it when:** Features are highly correlated and you need stable group-level interpretation, or when prediction matters more than sparsity and ridge already performs well.

**See also:** [Ridge Regression](#ridge-regression); [Feature Selection](#feature-selection); [Generalized Linear Model (GLM)](#generalized-linear-model)

**Sources:** Tibshirani, "Regression Shrinkage and Selection via the Lasso," *Journal of the Royal Statistical Society: Series B* (1996); Zou & Hastie, "Regularization and Variable Selection via the Elastic Net," *Journal of the Royal Statistical Society: Series B* (2005).

<a id="logistic-regression"></a>
### Logistic Regression

**Family:** Classical ML › Supervised classification  
**Maturity:** Established  
**Covers:** Logistic Regression, binary logistic regression, multinomial logistic regression, softmax regression

**What it does:** Predicts class probabilities by passing a linear score through a logistic sigmoid for two classes or a softmax over several classes. It is trained by maximizing the likelihood of the observed labels, which is equivalent to minimizing cross-entropy loss.

**Improves:** Provides well-understood probabilistic classification with interpretable log-odds coefficients. It trains quickly, needs comparatively little data, and gives a strong baseline for sparse text and tabular tasks.

**Makes worse:** Learns only a linear decision boundary in the input features, so it misses nonlinear interactions unless they are engineered. It is sensitive to outliers and class imbalance, and its probabilities can be miscalibrated when the model is misspecified or heavily regularized.

**Pros:**
- Fast training and inference with reliable convex optimization.
- Outputs probabilities and per-feature odds ratios that are easy to audit.

**Cons:**
- Cannot represent complex feature interactions without manual expansion.
- Decision threshold must be chosen for the actual cost of false positives and false negatives.

**Full description:** For binary labels, logistic regression models `P(y = 1 | x) = σ(wᵀx + b)`, where `σ(z) = 1 / (1 + e⁻ᶻ)`. For `K` classes, softmax regression uses `P(y = k | x) = exp(wₖᵀx) / Σⱼ exp(wⱼᵀx)`. Training minimizes negative log-likelihood, optionally with L1 or L2 regularization. Coefficients describe change in log-odds per unit change in a feature, holding the others fixed. Scale features and encode categories before fitting. Evaluate log loss, calibration, and the confusion matrix at the chosen threshold, not only accuracy. With many features, regularized logistic regression remains a practical baseline alongside gradient-boosted trees. The linear score can be replaced by a nonlinear basis or a neural encoder when interactions matter.

**Use it when:** You need a fast, interpretable probabilistic classifier for linearly separable or high-dimensional sparse features.

**Avoid it when:** The decision boundary is strongly nonlinear and feature engineering is impractical, or when probability calibration and threshold costs require a more flexible model.

**See also:** [Generalized Linear Model (GLM)](#generalized-linear-model); [Linear Discriminant Analysis (LDA)](#linear-discriminant-analysis); [Probability Calibration](#probability-calibration)

**Sources:** Cox, "The Regression Analysis of Binary Sequences," *Journal of the Royal Statistical Society: Series B* (1958); Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2009), chapter 4.

<a id="generalized-linear-model"></a>
### Generalized Linear Model (GLM)

**Family:** Classical ML › Exponential-family models  
**Maturity:** Established  
**Covers:** Generalized Linear Model, GLM, link function models, Poisson regression, logistic regression family

**What it does:** Extends linear regression by connecting a linear predictor to the mean of a response distribution through a link function. Common choices include identity for Gaussian targets, logit for binary targets, and log for count targets.

**Improves:** Lets one modeling framework handle counts, binary outcomes, positive continuous values, and proportions while preserving interpretable linear effects. It gives appropriate likelihood-based uncertainty estimates and deviance-based model comparisons.

**Makes worse:** Still assumes the linear predictor is correct in the chosen link scale, so nonlinearity and interactions need explicit terms. Choosing the wrong response distribution or link produces biased estimates, and separation or overdispersion can destabilize fitting.

**Pros:**
- Unifies many classical models under one estimation and diagnostic framework.
- Coefficients and standard errors have clear statistical meaning.

**Cons:**
- More distributional assumptions than ordinary least squares.
- Model checking and link selection require statistical care.

**Full description:** A GLM specifies a linear predictor `η = Xw`, a link `g` such that `E[y | x] = μ = g⁻¹(η)`, and a response distribution from the exponential family. For example, Poisson regression uses a log link, `log μ = Xw`, for counts, while logistic regression uses a logit link for binary outcomes. Parameters are estimated by maximum likelihood, often with iteratively reweighted least squares. Deviance and Pearson residuals measure fit, and dispersion checks reveal whether a Poisson model is too narrow for overdispersed counts. Regularization can be added for high-dimensional features. Use GLMs when the response distribution is clearly not Gaussian and interpretable fixed effects matter. Check for separation, influential points, and missing interactions before trusting coefficients.

**Use it when:** Your outcome is a count, binary, proportion, or positive value and you want a principled linear-in-parameters model.

**Avoid it when:** The mean or variance structure is wrong, there are strong nonlinearities, or predictions rather than inference are the only goal.

**See also:** [Logistic Regression](#logistic-regression); [Quantile Regression](#quantile-regression); [Linear Regression](#linear-regression)

**Sources:** Nelder & Wedderburn, "Generalized Linear Models," *Journal of the Royal Statistical Society: Series A* (1972); McCullagh & Nelder, *Generalized Linear Models* (1989).

<a id="linear-discriminant-analysis"></a>
### Linear Discriminant Analysis (LDA)

**Family:** Classical ML › Linear classification and dimensionality reduction  
**Maturity:** Established  
**Covers:** Linear Discriminant Analysis, LDA, Fisher discriminant analysis, discriminant projection

**What it does:** Models each class with a Gaussian distribution that shares one pooled covariance matrix, then assigns new examples by posterior probability. It also yields a linear projection that maximizes separation between class means relative to within-class variance.

**Improves:** Gives a low-variance classifier when classes are roughly Gaussian with similar covariance, and often works well with small samples. The projection step reduces dimensions for visualization or preprocessing before another classifier.

**Makes worse:** The shared-covariance and Gaussian assumptions can be badly wrong. It collapses classes that differ mainly in variance rather than mean, and it can overfit when the number of features approaches the number of examples.

**Pros:**
- Closed-form training with no iterative optimization.
- Provides both a classifier and a supervised linear embedding.

**Cons:**
- Assumes equal covariance and Gaussian class conditionals.
- Sensitive to outliers and to features with very different scales.

**Full description:** LDA estimates a class mean `μₖ`, a pooled within-class covariance `Σ`, and class priors. The posterior score for class `k` is linear in `x`, so decision boundaries are hyperplanes. In the two-class case the direction is proportional to `Σ⁻¹(μ₁ − μ₀)`, which is Fisher's discriminant direction. For dimensionality reduction, project data onto the leading discriminant directions while preserving class separation. Because it uses only first- and second-order statistics, LDA is efficient with limited data. Unrelated or noisy features can distort the pooled covariance; use shrinkage covariance estimation or select features first. If classes have very different covariances, quadratic discriminant analysis is the closer model. Note that "LDA" also abbreviates latent Dirichlet allocation, a different topic model covered later in this file.

**Use it when:** You need a simple probabilistic linear classifier or supervised projection and classes have similar covariance structure.

**Avoid it when:** Classes differ strongly in variance, distributions are multimodal, or features are highly non-Gaussian and numerous.

**See also:** [Quadratic Discriminant Analysis (QDA)](#quadratic-discriminant-analysis); [Principal Component Analysis (PCA)](#principal-component-analysis); [Support Vector Machine (SVM)](#support-vector-machine)

**Sources:** Fisher, "The Use of Multiple Measurements in Taxonomic Problems," *Annals of Eugenics* (1936); Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2009), chapter 4.

<a id="quadratic-discriminant-analysis"></a>
### Quadratic Discriminant Analysis (QDA)

**Family:** Classical ML › Probabilistic classification  
**Maturity:** Established  
**Covers:** Quadratic Discriminant Analysis, QDA, class-specific covariance Gaussian classifier

**What it does:** Models each class as a Gaussian with its own mean and covariance matrix. Because the covariance differs by class, the log posterior becomes quadratic in the input, producing curved decision boundaries.

**Improves:** Captures classes that differ in spread or correlation as well as center. It is less restrictive than LDA when the equal-covariance assumption fails.

**Makes worse:** Each class covariance has many parameters, so QDA needs substantially more examples per class and becomes unstable when features are numerous. It also produces less stable probability estimates for rare classes.

**Pros:**
- Handles class-specific covariance and nonlinear boundaries with a closed-form fit.
- A natural probabilistic model when classes look like separate Gaussian clouds.

**Cons:**
- High parameter count and prone to overfitting with small samples.
- Requires enough data per class to estimate each covariance reliably.

**Full description:** QDA assigns an input to the class with the largest discriminant `log πₖ − ½ log|Σₖ| − ½(x − μₖ)ᵀΣₖ⁻¹(x − μₖ)`. Each class has its own covariance `Σₖ`, so the quadratic term does not cancel as it does in LDA. Fitting uses class means, class covariances, and class priors. Regularized or shrinkage versions help when covariances are poorly estimated. QDA can fit curved, ellipsoidal class regions and represents a useful middle ground between linear methods and flexible nonlinear classifiers. However, it still assumes each class is a single Gaussian, so it cannot represent clusters with multiple modes. Inspect per-class covariance conditioning and validate on held-out data before choosing QDA over logistic regression or a tree ensemble.

**Use it when:** Classes appear to be separate Gaussian clusters with different spreads and you have enough examples to estimate each covariance.

**Avoid it when:** Data are high-dimensional or sparse per class, or when classes are multimodal and a single Gaussian per class is unrealistic.

**See also:** [Linear Discriminant Analysis (LDA)](#linear-discriminant-analysis); [Gaussian Mixture Model (GMM)](#gaussian-mixture-model); [Naive Bayes](#naive-bayes)

**Sources:** Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2009), chapter 4; Murphy, *Machine Learning: A Probabilistic Perspective* (2012), chapter 4.

<a id="support-vector-machine"></a>
### Support Vector Machine (SVM)

**Family:** Classical ML › Margin-based classification  
**Maturity:** Established  
**Covers:** Support Vector Machine, SVM, kernel SVM, maximum-margin classifier, kernel trick

**What it does:** Finds a decision boundary that separates classes with the largest margin while penalizing examples that violate the margin. The kernel trick replaces explicit coordinates with similarity values, letting the same optimization produce nonlinear boundaries.

**Improves:** Works well on small and medium-sized datasets with many features, including text and bioinformatics data. Margins provide regularization and the dual formulation depends only on support vectors, giving a compact decision function.

**Makes worse:** Training cost grows badly with large datasets and can require quadratic memory. Probabilistic outputs are not native, multiclass problems need extra machinery, and kernel choice and hyperparameter tuning strongly affect results.

**Pros:**
- Strong performance when the number of features is large relative to the number of examples.
- Kernel trick gives flexible nonlinear boundaries without explicit feature expansion.

**Cons:**
- Standard training scales poorly to millions of examples.
- Uncalibrated scores and sensitivity to kernel and penalty settings.

**Full description:** A soft-margin SVM minimizes a trade-off between a large geometric margin and hinge-loss penalties for misclassified or margin-violating points. The dual problem expresses the solution through inner products `⟨xᵢ, xⱼ⟩`; replacing these with a kernel `K(xᵢ, xⱼ)` produces a nonlinear classifier without computing the high-dimensional feature map. Common kernels include linear, polynomial, and radial basis functions. The regularization parameter `C` controls how strongly violations are punished, and the kernel's bandwidth controls local flexibility. Use feature scaling and tune `C` and kernel parameters with cross-validation. SVMs are typically trained with sequential minimal optimization or a similar QP solver. For probability estimates, apply Platt scaling or another calibrator rather than treating raw margin scores as probabilities. For very large or streaming datasets, linear SVM or tree ensembles are often more practical.

**Use it when:** You have a small or medium dataset with many informative features and want a strong, well-regularized classifier.

**Avoid it when:** The dataset is huge, you need native calibrated probabilities, or training time and memory budgets are tight.

**See also:** [Support Vector Regression (SVR)](#support-vector-regression); [One-Class SVM](#one-class-svm); [Platt Scaling and Isotonic Regression Calibration](#platt-scaling-and-isotonic-regression)

**Sources:** Cortes & Vapnik, "Support-Vector Networks," *Machine Learning* (1995); Schölkopf & Smola, *Learning with Kernels* (2002); Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2009), chapter 12.

<a id="support-vector-regression"></a>
### Support Vector Regression (SVR)

**Family:** Classical ML › Margin-based regression  
**Maturity:** Established  
**Covers:** Support Vector Regression, SVR, epsilon-SVR, kernel SVR

**What it does:** Fits a regression function inside a tube of width ε around the training targets. Errors inside the tube are ignored, while points outside it incur a linear penalty, and a kernel can make the fitted function nonlinear.

**Improves:** Gives robust regression when many residuals are small and only a subset of points should influence the fit. The ε-insensitive tube and support-vector expansion make the model relatively sparse compared with kernel ridge regression.

**Makes worse:** Results depend heavily on the tube width ε, the penalty parameter, and the kernel bandwidth. Training scales poorly on large datasets, and the raw prediction has no native uncertainty estimate.

**Pros:**
- Ignores small errors while controlling the influence of large outliers.
- Kernel form can capture smooth nonlinear relationships.

**Cons:**
- Several sensitive hyperparameters must be tuned together.
- Large datasets make kernel training slow and memory-hungry.

**Full description:** SVR minimizes `½||w||² + C Σ max(0, |yᵢ − f(xᵢ)| − ε)` in its linear form. The first term controls smoothness, `C` sets the cost of errors outside the tube, and `ε` defines how wide the insensitive zone is. The dual solution uses kernel evaluations and yields predictions of the form `f(x) = Σ αᵢK(xᵢ, x) + b`, where many αᵢ are zero. A larger ε produces a wider tube and a simpler fit; a large `C` punishes violations more strongly. Standardize features and tune all three hyperparameters with cross-validation. Because SVR has no probabilistic likelihood, quantify uncertainty with conformal prediction, bootstrapping, or a separate residual model. For very large datasets, consider kernel approximation, gradient-boosted trees, or a small neural network instead.

**Use it when:** You have a modest-sized dataset, expect smooth nonlinearity, and want a margin-based regressor that tolerates small residuals.

**Avoid it when:** Data are large or noisy with heavy tails and you cannot tune hyperparameters, or when calibrated predictive intervals are required directly.

**See also:** [Support Vector Machine (SVM)](#support-vector-machine); [Kernel Ridge Regression](#kernel-ridge-regression); [Conformal Prediction](#conformal-prediction)

**Sources:** Drucker, Burges, Kaufman, Smola & Vapnik, "Support Vector Regression Machines," *Advances in Neural Information Processing Systems* (1997); Smola & Schölkopf, "A Tutorial on Support Vector Regression," *Statistics and Computing* (2004).

<a id="kernel-ridge-regression"></a>
### Kernel Ridge Regression

**Family:** Classical ML › Kernel methods  
**Maturity:** Established  
**Covers:** Kernel Ridge Regression, kernelized ridge regression, KRR

**What it does:** Applies ridge regression in a feature space defined implicitly by a kernel. The dual solution uses kernel similarities between training examples, so it fits nonlinear functions without constructing the high-dimensional features explicitly.

**Improves:** Combines ridge's stability with nonlinear flexibility, and it has a closed-form solution for a given kernel and penalty. It is often accurate on small datasets where smooth functions are plausible.

**Makes worse:** Memory and computation grow with the square or cube of dataset size because the kernel matrix must be formed and solved. Predictions are not sparse, so evaluation cost grows with all training examples, and the kernel and penalty need tuning.

**Pros:**
- Closed-form nonlinear regression without iterative gradient training.
- Effective on small and medium datasets with smooth structure.

**Cons:**
- Kernel matrix memory and cubic solve time limit scale.
- Full training set is needed at prediction time unless approximated.

**Full description:** Kernel ridge regression minimizes the residual sum of squares plus `λ||f||²` in a reproducing-kernel Hilbert space. By the representer theorem, the solution is `f(x) = Σ αᵢK(xᵢ, x)`, and the coefficients solve `(K + λI)α = y`, where `K` is the `n × n` kernel matrix. For a linear kernel this reduces to ridge regression. Gaussian or Laplacian kernels allow smooth nonlinear fits; the kernel controls which notions of similarity are relevant. The penalty `λ` trades training fit against smoothness. KRR is attractive when `n` is at most in the thousands and the input dimension is modest. For larger data, use random Fourier features, Nyström approximations, or a sparse kernel model such as SVR. Standardize inputs and check kernel length scales with cross-validation.

**Use it when:** You have a small or medium dataset, want a smooth nonlinear predictor, and can afford the kernel solve.

**Avoid it when:** Dataset size is large, predictions must be extremely cheap, or the relationship is not well described by a simple kernel.

**See also:** [Ridge Regression](#ridge-regression); [Support Vector Regression (SVR)](#support-vector-regression); [Gaussian Process (GP)](#gaussian-process)

**Sources:** Saunders, Gammerman & Vovk, "Ridge Regression Learning Algorithm in Dual Variables," *ICML* (1998); Schölkopf & Smola, *Learning with Kernels* (2002).

<a id="k-nearest-neighbors"></a>
### k-Nearest Neighbors (kNN)

**Family:** Classical ML › Instance-based learning  
**Maturity:** Established  
**Covers:** k-Nearest Neighbors, kNN, nearest-neighbor classifier, nearest-neighbor regression

**What it does:** Stores the training examples and predicts a new example's label or value from the `k` closest stored examples under a chosen distance metric. Classification uses a vote or weighted vote; regression averages the neighbor values.

**Improves:** Requires no parametric training phase and can represent arbitrarily complex local decision boundaries. Its predictions are easy to explain by showing the actual neighbors that drove them.

**Makes worse:** Prediction cost and memory grow with the dataset, and distance metrics degrade in high-dimensional or poorly scaled spaces. A small `k` makes predictions noisy, while a large `k` smooths away local structure; irrelevant features distort every distance.

**Pros:**
- Very simple to implement and update with new examples.
- Naturally handles multiclass classification and nonlinear local structure.

**Cons:**
- Slow nearest-neighbor search on large datasets unless an index is used.
- No compact learned model and poor behavior in high dimensions.

**Full description:** For a query `x`, kNN computes a distance such as Euclidean or cosine distance to stored points, selects the `k` smallest distances, and aggregates their targets. Standardize features so one large-scale column does not dominate the metric. In classification, uniform voting can let a dense class win; distance weighting often helps. As `k` grows the estimator has lower variance but higher bias, approaching a global constant for very large `k`. Curse-of-dimensionality effects make distances concentrate, so feature selection, metric learning, or dimensionality reduction is often necessary. Exact search compares against every stored point; KD-trees, ball trees, or approximate nearest-neighbor indexes speed up large collections. Store preprocessing statistics with the model so query transformations match training.

**Use it when:** You need a simple local baseline, have a modest amount of well-scaled data, or want example-based explanations.

**Avoid it when:** Data are high-dimensional or huge and low-latency predictions matter, or when irrelevant features would dominate the distance measure.

**See also:** [Nearest-Centroid Classifier](#nearest-centroid-classifier); [Anomaly Detection](#anomaly-detection); [UMAP](#umap)

**Sources:** Fix & Hodges, "Discriminatory Analysis: Nonparametric Discrimination" (1951); Cover & Hart, "Nearest Neighbor Pattern Classification," *IEEE Transactions on Information Theory* (1967).

<a id="nearest-centroid-classifier"></a>
### Nearest-Centroid Classifier

**Family:** Classical ML › Prototype classification  
**Maturity:** Established  
**Covers:** Nearest-Centroid Classifier, nearest centroid, Rocchio classifier, prototype classifier

**What it does:** Computes one mean vector, or prototype, for each class and assigns a new example to the class whose prototype is closest under a chosen distance or similarity measure.

**Improves:** Provides a very cheap classifier with one stored vector per class and fast training. It is a useful baseline for text classification and speaker or image retrieval when class regions are roughly convex around their centers.

**Makes worse:** Cannot represent multimodal or ring-shaped classes where examples of one class surround another. It ignores class spread and covariance, so a broad class and a narrow class are treated symmetrically unless the distance is adjusted.

**Pros:**
- Extremely small model and low inference cost.
- Easy to update incrementally as new examples arrive.

**Cons:**
- Misses classes that are not well summarized by one center.
- Distances depend on feature scaling and have no built-in uncertainty.

**Full description:** Training computes `μₖ = (1/nₖ) Σ xᵢ` for each class `k`, optionally normalizing vectors first. Prediction selects `argminₖ distance(x, μₖ)`. With Euclidean distance this is equivalent to comparing linear discriminant scores with identity covariance and equal class priors; with cosine similarity after L2 normalization, it becomes a nearest-prototype cosine classifier. The Rocchio method used similar prototype updates for relevance feedback. Nearest centroid is attractive when each class has a coherent average profile and storage is limited. It fails when class distributions are multimodal, strongly anisotropic, or heavily overlapping. Before dismissing it, compare it with logistic regression and kNN: if the simple prototype matches them, a more complex model may not be justified.

**Use it when:** You need a tiny, fast baseline and believe each class is concentrated near a single average profile.

**Avoid it when:** Classes have multiple modes or very different variances, or when margins and probabilities matter.

**See also:** [k-Nearest Neighbors (kNN)](#k-nearest-neighbors); [Linear Discriminant Analysis (LDA)](#linear-discriminant-analysis); [k-Means](#k-means)

**Sources:** Rocchio, "Relevance Feedback in Information Retrieval," in *The SMART Retrieval System* (1971); Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (2008).

<a id="naive-bayes"></a>
### Naive Bayes

**Family:** Classical ML › Probabilistic classification  
**Maturity:** Established  
**Covers:** Naive Bayes, Gaussian Naive Bayes, Multinomial Naive Bayes, Bernoulli Naive Bayes, Bayes classifier

**What it does:** Applies Bayes' rule to class labels and assumes that features are conditionally independent given the class. The class prior and per-feature likelihoods are estimated from training data, and the class with the largest posterior is chosen.

**Improves:** Trains very quickly, needs little data, and handles high-dimensional sparse inputs such as word counts well. It is a strong baseline for spam filtering, document classification, and online learning.

**Makes worse:** The independence assumption ignores correlated features, so probability estimates can be overconfident even when ranking is good. Zero counts can wipe out a likelihood unless smoothing is used, and continuous features are forced into a simple Gaussian shape.

**Pros:**
- Extremely fast training and prediction with closed-form counts.
- Works well with many features and small datasets.

**Cons:**
- Strong independence assumption makes probabilities unreliable.
- Feature model choice matters for mixed data types.

**Full description:** Naive Bayes computes `P(y | x) ∝ P(y) Πⱼ P(xⱼ | y)`. Gaussian Naive Bayes uses a per-class Gaussian for each continuous feature, Multinomial Naive Bayes models count features such as word frequencies, and Bernoulli Naive Bayes models presence or absence. Parameter estimation is just counting or taking means and variances. Add Laplace or Lidstone smoothing to avoid zero likelihoods, and work in log space to prevent underflow. Because the posterior normalization constant is the same across classes, only relative scores matter for ranking. For text, multinomial and Bernoulli models often produce useful rankings even though their probability calibrations are poor. If calibrated probabilities matter, apply Platt scaling or another calibrator on held-out data. The conditional-independence assumption is a model choice, not a claim about reality.

**Use it when:** You need a very fast probabilistic baseline for high-dimensional counts or presence/absence features.

**Avoid it when:** Strongly correlated features and calibrated probabilities are required, or when complex feature interactions drive the label.

**See also:** [Logistic Regression](#logistic-regression); [Probability Calibration](#probability-calibration); [Bayesian Network](#bayesian-network)

**Sources:** McCallum & Nigam, "A Comparison of Event Models for Naive Bayes Text Classification," *AAAI Workshop on Learning for Text Categorization* (1998); Murphy, *Machine Learning: A Probabilistic Perspective* (2012), chapter 3.

<a id="decision-tree"></a>
### Decision Tree

**Family:** Classical ML › Tree-based models  
**Maturity:** Established  
**Covers:** Decision Tree, CART, ID3, C4.5, classification tree, regression tree

**What it does:** Recursively splits the feature space into regions by choosing tests that make child nodes purer for classification or lower in squared error for regression. Each leaf stores a class distribution or predicted value.

**Improves:** Captures nonlinear interactions and mixed feature types without manual scaling, and produces human-readable if-then rules. A single tree is fast to train and to evaluate.

**Makes worse:** Deep trees overfit noise and have high variance, while shallow trees underfit. Axis-aligned splits approximate diagonal boundaries poorly, and small data changes can produce very different tree structures.

**Pros:**
- Interpretable rules and native handling of feature thresholds.
- Captures nonlinear interactions automatically.

**Cons:**
- High variance and weak generalization as a stand-alone model.
- Unstable structure makes explanations sensitive to sampling noise.

**Full description:** A decision tree grows greedily by selecting the split that most reduces an impurity criterion. Classification uses Gini impurity or entropy in CART, ID3, and C4.5-style trees; regression uses squared error or another leaf loss. Splitting stops at a maximum depth, minimum leaf size, or impurity threshold, or the tree is grown and then cost-complexity pruned. Predictions follow a path from root to leaf. A single tree divides the input space into axis-aligned boxes, so it models thresholds and interactions but needs many splits to approximate a smooth diagonal function. Regularize depth and leaf size, and treat a single tree's structure as unstable evidence. Random forests and boosting fix much of the variance problem and are usually better predictive defaults; the single tree remains valuable for rules and as the building block of those ensembles.

**Use it when:** You need transparent decision rules, mixed tabular features, or an interpretable baseline before trying an ensemble.

**Avoid it when:** You need maximum predictive accuracy on noisy data, smooth functions, or stable structure across resamples.

**See also:** [Random Forest](#random-forest); [Boosting](#boosting); [Feature Selection](#feature-selection)

**Sources:** Breiman, Friedman, Olshen & Stone, *Classification and Regression Trees* (1984); Quinlan, "Induction of Decision Trees," *Machine Learning* (1986).

<a id="random-forest"></a>
### Random Forest

**Family:** Classical ML › Tree ensembles  
**Maturity:** Established  
**Covers:** Random Forest, Extra Trees (Extremely Randomized Trees), randomized tree ensemble

**What it does:** Trains many decision trees on bootstrap samples and at each split considers only a random subset of features. Predictions average the trees or take a majority vote. Extra Trees adds more randomness by choosing random split thresholds.

**Improves:** Reduces the high variance of a single decision tree and works well on tabular data with little hyperparameter tuning. Out-of-bag samples provide a built-in validation estimate, and feature-importance diagnostics are readily available.

**Makes worse:** Models become large and slow at prediction when many deep trees are used, and they lose the simple interpretability of one tree. They extrapolate poorly on regression trends, can be biased toward high-cardinality features in impurity importance, and struggle when the signal is concentrated in a few smooth features.

**Pros:**
- Strong, robust tabular baseline with minimal preprocessing.
- Parallel training and out-of-bag error estimates.

**Cons:**
- Large memory footprint and higher latency than a single tree.
- Impurity importance can mislead when features differ in cardinality or correlation.

**Full description:** Random forest fits `T` trees, each on a bootstrap sample of rows. At every node, a random subset of `m` features is considered for splitting; this decorrelates the trees so their average has lower variance than any individual tree. Classification aggregates class probabilities, while regression averages leaf means. Extra Trees skips bootstrap sampling and chooses random thresholds for candidate splits, which can reduce variance further and train faster but may increase bias. Tune the number of trees, maximum depth, minimum leaf size, and number of candidate features per split. For imbalanced tasks, use class weights and evaluate precision-recall rather than accuracy. Prefer permutation importance on held-out data over impurity importance for decisions about feature relevance. Random forests are a strong default for tabular data before trying boosted trees or deep models.

**Use it when:** You have tabular data with nonlinear interactions and want a reliable model with little feature engineering.

**Avoid it when:** You need smooth extrapolation, very low latency, compact models, or interpretable rules per prediction.

**See also:** [Bagging](#bagging); [Decision Tree](#decision-tree); [Gradient-Boosted Decision Trees (GBDT)](#gradient-boosted-decision-trees)

**Sources:** Breiman, "Random Forests," *Machine Learning* (2001); Geurts, Ernst & Wehenkel, "Extremely Randomized Trees," *Machine Learning* (2006).

<a id="bagging"></a>
### Bagging

**Family:** Classical ML › Ensemble learning  
**Maturity:** Established  
**Covers:** Bagging, bootstrap aggregating, Bagged Trees, bagged ensembles

**What it does:** Trains the same base learner many times on bootstrap resamples of the training set and averages their predictions. For classification it can vote or average probabilities; for regression it averages numeric outputs.

**Improves:** Reduces variance for unstable learners such as deep decision trees without materially increasing bias. Each model trains independently, so bagging parallelizes well and is simple to implement.

**Makes worse:** Does little for stable, high-bias learners such as linear models or shallow trees. It multiplies training and inference cost, and correlated base learners limit the variance reduction; noisy labels are replicated across many resamples rather than corrected.

**Pros:**
- Simple variance reduction with strong theory and easy parallelization.
- Works naturally with out-of-bag validation samples.

**Cons:**
- Multiplies computation and model storage by the ensemble size.
- Gives limited benefit when base models are already stable or highly correlated.

**Full description:** Bagging draws `B` bootstrap datasets by sampling `n` rows with replacement, trains a copy of the base learner on each, and aggregates predictions. Each bootstrap sample contains about 63% of the unique rows on average, so the remaining out-of-bag rows give a nearly free estimate of generalization error. The method works because averaging many roughly independent, low-bias learners cuts variance. Random forests add feature subsampling at splits to make the trees less correlated and usually outperform plain bagged trees. Bagging is less helpful for linear models, where the bias is often the dominant error, and for very stable learners. Tune the number of estimators and base-learner complexity; more trees mainly reduce Monte Carlo noise after a point. Consider grouped or time-aware resampling when rows are not exchangeable.

**Use it when:** Your base learner is unstable and prone to variance, such as a deep decision tree, and you can afford several copies.

**Avoid it when:** The base learner is high-bias and stable, data are ordered or grouped, or prediction latency and storage are tight.

**See also:** [Random Forest](#random-forest); [Boosting](#boosting); [Ensemble Learning](#ensemble-learning)

**Sources:** Breiman, "Bagging Predictors," *Machine Learning* (1996); Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2009), chapter 15.

<a id="boosting"></a>
### Boosting

**Family:** Classical ML › Ensemble learning  
**Maturity:** Established  
**Covers:** Boosting, AdaBoost, Gradient Boosting, stagewise additive modeling

**What it does:** Builds a strong predictor by adding weak learners one at a time. AdaBoost reweights misclassified examples so later learners focus on them; gradient boosting fits each new learner to the negative gradient of the loss, reducing bias step by step.

**Improves:** Turns shallow, high-bias learners such as decision stumps into accurate models with low bias. It often outperforms bagging on structured data and can optimize many differentiable losses through gradient boosting.

**Makes worse:** Sequential fitting is hard to parallelize within one model, and boosting can overfit noisy labels if too many rounds are run. AdaBoost is especially sensitive to label noise and outliers because misclassified points receive ever-larger weights.

**Pros:**
- Achieves high accuracy with weak base learners.
- Gradient boosting supports custom differentiable losses and robust objectives.

**Cons:**
- Sequential training limits parallelism and complicates distributed scaling.
- Sensitive to noise, learning rate, and the number of boosting rounds.

**Full description:** AdaBoost maintains a weight for each training example. After each weak classifier, weights rise for misclassified examples and fall for correct ones, and the final prediction is a weighted vote. Gradient boosting views the ensemble as a function updated in small steps: at round `m`, it fits a base learner to the negative gradient of the loss at current predictions and adds it with a shrinkage factor. For squared error, this residual is the ordinary residual; for logistic loss, it resembles the gradient of cross-entropy. Shallow trees are the usual base learners because they capture interactions while remaining weak enough to regularize. Use a small learning rate, early stopping on a validation set, and subsampling of rows or columns to control overfitting. Boosting is the foundation of the gradient-boosted tree systems covered in the next entry.

**Use it when:** You have tabular data and want high accuracy from weak learners, especially when bias rather than variance is the main limitation.

**Avoid it when:** Labels are very noisy, data arrive in a streaming or parallel-only setting, or you cannot run validation-based early stopping.

**See also:** [Gradient-Boosted Decision Trees (GBDT)](#gradient-boosted-decision-trees); [Bagging](#bagging); [Decision Tree](#decision-tree)

**Sources:** Freund & Schapire, "A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting," *Journal of Computer and System Sciences* (1997); Friedman, "Greedy Function Approximation: A Gradient Boosting Machine," *Annals of Statistics* (2001).

<a id="gradient-boosted-decision-trees"></a>
### Gradient-Boosted Decision Trees (GBDT)

**Family:** Classical ML › Tree ensembles  
**Maturity:** Established  
**Covers:** Gradient-Boosted Decision Trees, GBDT, XGBoost, LightGBM, CatBoost, HistGradientBoosting, histogram gradient boosting

**What it does:** Builds an additive model of decision trees, with each tree fitted to reduce the loss left by earlier trees. Modern implementations add regularization, second-order approximations, histogram binning, and specialized handling for categorical features and sparse data.

**Improves:** Delivers state-of-the-art accuracy on many tabular tasks, handles mixed feature types and missing values, and trains efficiently on datasets with millions of rows. Regularized objectives and shrinkage make the ensemble more controllable than a single tree.

**Makes worse:** Models are harder to interpret and tune than linear models, and training can be sensitive to hyperparameters such as depth, learning rate, and leaf size. They do not extrapolate smoothly beyond the training range, and categorical encoding or leakage can seriously distort results.

**Pros:**
- Excellent tabular accuracy with strong handling of nonlinear interactions.
- Efficient, mature implementations with GPU and distributed support.

**Cons:**
- Many interacting hyperparameters and a large tuning cost.
- Poor extrapolation and limited transparency per prediction.

**Full description:** Gradient boosting fits an additive model `Fₘ(x) = Fₘ₋₁(x) + ν hₘ(x)`, where `hₘ` is a regression tree fitted to the current negative gradient and `ν` is a learning-rate shrinkage. XGBoost adds a regularized second-order objective and efficient split finding; LightGBM uses histogram binning and leaf-wise growth for speed, CatBoost uses ordered target statistics and ordered boosting for categorical features, and scikit-learn's HistGradientBoosting uses binned features and native missing-value handling. Control complexity with tree depth or number of leaves, minimum child weight, L1/L2 penalties, row and column subsampling, and early stopping. For categorical variables, use native categorical handling or out-of-fold target encoding to avoid leakage. Inspect permutation importance and partial dependence on held-out data with caution, because correlated features share credit.

**Use it when:** You need a strong tabular predictor and can afford hyperparameter search and model-explanation tooling.

**Avoid it when:** The task needs smooth extrapolation, very low-latency tiny models, or strict per-decision interpretability.

**See also:** [Boosting](#boosting); [Random Forest](#random-forest); [Decision Tree](#decision-tree)

**Sources:** Chen & Guestrin, "XGBoost: A Scalable Tree Boosting System," *KDD* (2016); Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," *NeurIPS* (2017); Prokhorenkova et al., "CatBoost: Unbiased Boosting with Categorical Features," *NeurIPS* (2018); scikit-learn User Guide, "Hist-Gradient Boosting."

<a id="ensemble-learning"></a>
### Ensemble Learning

**Family:** Classical ML › Model combination  
**Maturity:** Established  
**Covers:** Ensemble Learning, Voting Ensemble, Stacking, Blending, stacked generalization

**What it does:** Combines predictions from several models to make a final decision. Voting averages or takes a majority; stacking trains a meta-model on out-of-fold base predictions; blending uses a separate held-out split to fit combination weights.

**Improves:** Reduces variance and can reduce bias when base models make different kinds of errors. Ensembles often deliver a meaningful accuracy gain without changing the base algorithms, and they let different model families contribute complementary strengths.

**Makes worse:** Training and serving costs multiply, and the final model becomes harder to explain. Naive stacking can leak target information if meta-features are generated on the same rows used to fit base models; adding weak or correlated members can also add cost without improving accuracy.

**Pros:**
- Often improves accuracy and robustness over any single base model.
- Flexible enough to combine heterogeneous model families.

**Cons:**
- Higher inference latency, memory, and operational complexity.
- Gains depend on diverse, individually competent base models.

**Full description:** Voting combines class probabilities or labels with fixed or tuned weights. Soft voting averages probabilities and usually works better than hard voting when members are calibrated; rank averaging is common for retrieval and ranking. Stacking generates out-of-fold predictions for each base model, then trains a meta-learner such as logistic regression or a small tree on those predictions plus optional original features. Blending is a simpler hold-out approach: fit base models on one split, then fit the combiner on a disjoint validation split. Keep the combiner simple to avoid overfitting. Diversity matters more than the number of members; base models should have comparable quality and make different errors. Weighted ensembles based on validation performance can degrade under distribution shift, so monitor them after deployment.

**Use it when:** You have several competent, diverse models and the accuracy gain justifies extra serving cost.

**Avoid it when:** Base models are highly correlated or weak, latency and memory budgets are strict, or you cannot generate leak-free out-of-fold predictions.

**See also:** [Bagging](#bagging); [Boosting](#boosting); [Deep Ensembles](#deep-ensembles)

**Sources:** Wolpert, "Stacked Generalization," *Neural Networks* (1992); Dietterich, "Ensemble Methods in Machine Learning," *Multiple Classifier Systems* (2000); Zhou, *Ensemble Methods: Foundations and Algorithms* (2012).

<a id="isolation-forest"></a>
### Isolation Forest

**Family:** Classical ML › Anomaly detection  
**Maturity:** Established  
**Covers:** Isolation Forest, iForest, isolation-based anomaly detection

**What it does:** Builds an ensemble of random binary trees that repeatedly split features at random thresholds. Anomalies tend to be isolated by fewer splits, so their average path length is shorter than that of normal points.

**Improves:** Detects anomalies without needing labeled anomalies and scales to large datasets with low memory. It handles high-dimensional numeric data and is easy to train with subsampling.

**Makes worse:** Anomaly scores are unsupervised and have no universal threshold; performance drops when anomalies are dense or local. Axis-aligned random splits struggle with rotated or categorical structure, and the original method does not model normal density precisely.

**Pros:**
- Unsupervised training with no anomaly labels needed.
- Fast, scalable, and robust to irrelevant features when subsampling is used.

**Cons:**
- Score thresholds must be tuned to the operational false-alarm budget.
- Struggles with local anomalies and categorical or highly correlated features.

**Full description:** An isolation tree picks a random feature and a random split value between that feature's minimum and maximum in the current node, then recurses until points are isolated or a depth limit is reached. Across many trees, the path length to isolate a point measures how unusual it is; shorter paths indicate anomalies. The anomaly score is an exponential function of the expected path length, calibrated against the average path length of a random binary tree. Train on a random subsample to reduce masking and swamping effects. Choose contamination and threshold from validation data or a target false-positive rate, not from defaults. Isolation forests are strong tabular anomaly baselines, but they are not density models and do not provide calibrated probabilities. For sequential, graph, or image anomalies, choose a domain-specific detector.

**Use it when:** You need a fast unsupervised anomaly baseline for tabular numeric data.

**Avoid it when:** You have labels and can train a supervised detector, anomalies are local or relational, or calibrated anomaly probabilities are required.

**See also:** [One-Class SVM](#one-class-svm); [Anomaly Detection](#anomaly-detection); [Random Forest](#random-forest)

**Sources:** Liu, Ting & Zhou, "Isolation Forest," *IEEE International Conference on Data Mining* (2008); scikit-learn User Guide, "Novelty and Outlier Detection."

<a id="one-class-svm"></a>
### One-Class SVM

**Family:** Classical ML › Anomaly detection  
**Maturity:** Established  
**Covers:** One-Class SVM, OCSVM, support-vector novelty detection

**What it does:** Learns a boundary around a training set of normal examples in a kernel feature space. New points outside the learned region are flagged as novel or anomalous.

**Improves:** Can model a nonlinear normal region using kernels when only normal data are available. It has a clear geometric objective and works on small to medium datasets.

**Makes worse:** Requires careful kernel and hyperparameter choices, and training scales poorly with large datasets. It is sensitive to anomalies in the training set and usually poor in high-dimensional raw feature spaces without scaling or feature learning.

**Pros:**
- Flexible nonlinear boundary via kernels.
- Uses only normal examples and has a principled margin objective.

**Cons:**
- Sensitive tuning and poor scaling on large datasets.
- Raw high-dimensional data often produce a boundary that generalizes badly.

**Full description:** One-Class SVM finds a function that is positive on most training examples and negative elsewhere, maximizing the margin from the origin in a kernel feature space. The parameter `ν` gives an upper bound on the fraction of training outliers and a lower bound on the fraction of support vectors. With a Gaussian kernel, the boundary is a flexible contour around the normal data. Standardize features and tune `ν` and the kernel width with labeled validation anomalies if available. The model only sees normal data, so if the training set accidentally contains anomalies, the boundary expands to include them. Deep one-class methods learn representations jointly, whereas classical One-Class SVM operates on predefined features. For tabular data with no labels, compare it with Isolation Forest and a density model.

**Use it when:** You have a small, clean set of normal examples and expect a compact nonlinear normal region.

**Avoid it when:** Datasets are large, training data are contaminated, or raw features are high-dimensional and unstructured.

**See also:** [Support Vector Machine (SVM)](#support-vector-machine); [Isolation Forest](#isolation-forest); [Anomaly Detection](#anomaly-detection)

**Sources:** Schölkopf, Platt, Shawe-Taylor, Smola & Williamson, "Estimating the Support of a High-Dimensional Distribution," *Neural Computation* (2001); scikit-learn User Guide, "Novelty and Outlier Detection."

<a id="robust-regression"></a>
### Robust Regression

**Family:** Classical ML › Supervised regression  
**Maturity:** Established  
**Covers:** Robust Regression, Huber regression, M-estimation, RANSAC regression, outlier-resistant regression

**What it does:** Fits a regression model with a loss that grows more slowly than squared error for large residuals, or with an estimator that tolerates a fraction of gross outliers. Huber loss, M-estimators, and RANSAC are common examples.

**Improves:** Prevents a few extreme targets or leveraged feature values from pulling the fitted line or model far away from the majority pattern. Estimates remain stable when data contain measurement errors or contaminated records.

**Makes worse:** When outliers are actually valid rare events, robust fitting can underweight the very cases that matter. The extra tuning parameter that separates inliers from outliers is problem-specific, and robust estimates can be less efficient than ordinary least squares under clean Gaussian noise.

**Pros:**
- Resistant to contamination and heavy-tailed residuals.
- Often produces more stable coefficients on messy real-world data.

**Cons:**
- Requires choosing a robust loss or outlier threshold.
- Can hide genuine tail behavior that should be modeled explicitly.

**Full description:** Ordinary least squares minimizes squared residuals, so one large residual can dominate the fit. Huber regression uses squared loss for small residuals and linear loss for large residuals, with threshold `δ` controlling the transition. M-estimators generalize this idea; RANSAC repeatedly fits a model to random minimal subsets and keeps the fit with the most inliers, which helps with gross outliers and leveraged points. Iteratively reweighted least squares is a common solver for M-estimators. Inspect residual diagnostics before and after fitting, and decide whether "outliers" are data errors or real tail observations. For heavy-tailed but valid outcomes, quantile regression or a suitable parametric distribution may be better. Robust regression protects the main trend; it does not fix missing confounding or nonlinear model misspecification.

**Use it when:** You believe a minority of records are corrupted, mismeasured, or otherwise should not dominate the trend.

**Avoid it when:** Extreme values are valid and important, or when the model's functional form rather than contamination is the main problem.

**See also:** [Linear Regression](#linear-regression); [Quantile Regression](#quantile-regression); [Ridge Regression](#ridge-regression)

**Sources:** Huber, "Robust Estimation of a Location Parameter," *Annals of Mathematical Statistics* (1964); Rousseeuw & Leroy, *Robust Regression and Outlier Detection* (1987); scikit-learn User Guide, "Robust Regression."

<a id="quantile-regression"></a>
### Quantile Regression

**Family:** Classical ML › Supervised regression  
**Maturity:** Established  
**Covers:** Quantile Regression, median regression, pinball loss regression, prediction-interval regression

**What it does:** Fits a model for a chosen conditional quantile of the target, such as the median or the 90th percentile, by minimizing the asymmetric pinball loss instead of squared error.

**Improves:** Describes the full conditional distribution rather than only its mean, and the median version is resistant to outliers in the target. Fitting low and high quantiles gives asymmetric prediction intervals and exposes heteroskedasticity.

**Makes worse:** Quantile estimates are noisier than mean estimates, especially in the tails and with small samples. Separate quantile models can cross unless they are fitted jointly, and linear quantile regression still cannot capture nonlinearities without basis expansion.

**Pros:**
- Models tail risk and asymmetric uncertainty directly.
- Median regression is robust to extreme target values.

**Cons:**
- Tail quantiles need more data for stable estimates.
- Independent quantile fits may violate monotonicity and need rearrangement or joint fitting.

**Full description:** For quantile level `τ`, quantile regression minimizes `Σ ρτ(yᵢ − xᵢᵀw)`, where `ρτ(r) = r(τ − 1[r < 0])` is the pinball loss. When `τ = 0.5`, this is median regression and equivalent to minimizing absolute error. Unlike ordinary least squares, the loss is asymmetric, so a quantile regression slope describes how that quantile of the outcome changes with features. Fit several quantiles to see how spread depends on inputs, for example to model latency tails or demand risk. Check whether fitted quantile curves cross; rearrange them or use a joint model if they do. Conformal methods can add distribution-free coverage on top of quantile point predictions. For nonlinear quantile surfaces, use splines, gradient-boosted quantile trees, or a neural network trained with pinball loss.

**Use it when:** You care about worst-case or tail behavior, cost is asymmetric, or residuals are heavy-tailed and heteroskedastic.

**Avoid it when:** You only need the conditional mean and have little data, or when extreme quantiles would be too noisy to act on.

**See also:** [Linear Regression](#linear-regression); [Robust Regression](#robust-regression); [Prediction Interval](#prediction-interval)

**Sources:** Koenker & Bassett, "Regression Quantiles," *Econometrica* (1978); Meinshausen, "Quantile Regression Forests," *Journal of Machine Learning Research* (2006).

<a id="passive-aggressive-learning"></a>
### Passive-Aggressive Learning

**Family:** Classical ML › Online learning  
**Maturity:** Specialized  
**Covers:** Passive-Aggressive Learning, PA algorithm, passive-aggressive online classifier

**What it does:** An online linear learner that makes no update when a new example is classified with a sufficient margin, and makes the smallest possible update when the margin is violated. It is passive on correct examples and aggressive on mistakes.

**Improves:** Adapts quickly to changing data streams without storing a large training set. The update has a closed form and is easy to run in one pass, which makes it useful for large-scale or streaming classification.

**Makes worse:** It is sensitive to label noise and outliers because every margin violation forces a correction, and the model's parameters can drift or grow unstable without regularization. There is no native probability output, and multiclass versions require extra care.

**Pros:**
- Fast, memory-light online updates with closed-form steps.
- Responds immediately to margin violations and changing distributions.

**Cons:**
- Sensitive to noisy labels and outliers in the stream.
- Raw scores are not calibrated probabilities.

**Full description:** Passive-Aggressive learning maintains a weight vector and updates it only when the hinge margin is violated. For a labeled example, it solves a constrained optimization: stay as close as possible to the current weights while ensuring the violated example meets the desired margin. The closed-form update scales the input direction by a factor that depends on the violation and a regularization parameter `C`. Larger `C` makes updates more aggressive; smaller `C` allows more slack. The method is closely related to online SVMs and perceptron-style updates. Because every violation moves the boundary, noisy labels can cause large swings; cap update size, average weights, or use a margin threshold. Evaluate with a time-ordered validation stream, since standard cross-validation does not reflect online deployment. For well-calibrated probabilities, wrap the scores with a held-out calibrator.

**Use it when:** You need a simple online linear classifier that adapts immediately with bounded memory.

**Avoid it when:** Labels are noisy, you need calibrated probabilities, or the stream has no natural ordering for validation.

**See also:** [Support Vector Machine (SVM)](#support-vector-machine); [Logistic Regression](#logistic-regression); [k-Nearest Neighbors (kNN)](#k-nearest-neighbors)

**Sources:** Crammer, Dekel, Keshet, Shalev-Shwartz & Singer, "Online Passive-Aggressive Algorithms," *Journal of Machine Learning Research* (2006).

---

## Unsupervised learning, clustering, and dimensionality reduction

<a id="k-means"></a>
### k-Means

**Family:** Classical ML › Clustering  
**Maturity:** Established  
**Covers:** k-Means, Lloyd's algorithm, Mini-Batch k-Means, mini-batch clustering

**What it does:** Partitions examples into `k` clusters by alternating two steps: assign each point to the nearest centroid, then move each centroid to the mean of its assigned points. Mini-Batch k-Means performs the same updates using small random batches.

**Improves:** Fast, simple clustering that scales to large datasets and produces compact cluster centers for vector quantization or initialization. Mini-batch updates reduce per-iteration cost on large collections.

**Makes worse:** The objective is non-convex, so results depend on initialization and the algorithm can converge to local minima. It assumes roughly spherical clusters of similar size, is sensitive to outliers and feature scaling, and requires choosing `k`; it also struggles with clusters of very different density or elongated shape.

**Pros:**
- Very fast and easy to implement for large numeric datasets.
- Compact centroids make assignment cheap at inference time.

**Cons:**
- Must choose `k` and initialize centroids carefully.
- Spherical, equal-variance assumption breaks on complex cluster shapes.

**Full description:** k-Means minimizes the within-cluster sum of squared distances `Σₖ Σ_{x∈Cₖ} ||x − μₖ||²`. Lloyd's algorithm alternates assignment and centroid updates until assignments stop changing or a maximum number of iterations is reached. Initialize with k-Means++ to spread starting centers and run several restarts, keeping the lowest objective. Standardize features so distance is meaningful. Choose `k` with an elbow plot, silhouette score, or a downstream task metric; none is universally correct. Mini-Batch k-Means samples small batches to update centroids, trading some stability for speed. Outliers pull centroids; consider trimming or using k-Medoids. If clusters are elongated or have different densities, a Gaussian mixture or density-based method may fit better. k-Means is also used to initialize vector quantization indexes and to build inverted-file partitions for retrieval.

**Use it when:** You need fast, compact clustering or quantization of large numeric data and expect roughly convex, similar-sized groups.

**Avoid it when:** Clusters are very elongated, have highly different sizes or densities, or outliers would distort the centers.

**See also:** [k-Medoids](#k-medoids); [Gaussian Mixture Model (GMM)](#gaussian-mixture-model); [DBSCAN](#dbscan)

**Sources:** Lloyd, "Least Squares Quantization in PCM," *IEEE Transactions on Information Theory* (1982); MacQueen, "Some Methods for Classification and Analysis of Multivariate Observations," *Berkeley Symposium on Mathematical Statistics and Probability* (1967); Sculley, "Web-Scale k-Means Clustering," *WWW* (2010).

<a id="k-medoids"></a>
### k-Medoids

**Family:** Classical ML › Clustering  
**Maturity:** Established  
**Covers:** k-Medoids, PAM, Partitioning Around Medoids, CLARA

**What it does:** Partitions data into `k` clusters represented by actual data points, called medoids. It chooses medoids and assignments to minimize the sum of distances from each point to its cluster's medoid.

**Improves:** Works with arbitrary distance metrics, including non-Euclidean ones, and is more robust to outliers than k-Means because centers must be real points. Medoid examples are easier to inspect and explain than synthetic means.

**Makes worse:** Standard PAM is slower than k-Means, especially for large `k` or large datasets. It still requires choosing `k`, can get stuck in local optima, and assumes clusters are reasonably compact around a representative object.

**Pros:**
- Uses any dissimilarity measure, not just squared Euclidean distance.
- Robust to outliers and gives interpretable exemplar points.

**Cons:**
- More expensive than k-Means on large datasets.
- Needs a chosen `k` and a good initialization or swap search.

**Full description:** PAM starts from an initial set of `k` medoids, assigns each point to its nearest medoid, then tries swaps between selected medoids and other points, keeping swaps that reduce total dissimilarity. It continues until no swap improves the objective. CLARA samples subsets of the data, runs PAM on each, and evaluates medoids on the full set, which helps on large collections. Use k-Medoids when the distance is a custom metric, when outliers or noise make centroid means misleading, or when you must present an actual representative example from each cluster. It is common in customer segmentation, document clustering, and anomaly-sensitive grouping. Evaluate silhouettes or domain metrics and test multiple initializations; a greedy swap search is not guaranteed to find the global optimum.

**Use it when:** You need robust clustering under a non-Euclidean distance or want real examples as cluster representatives.

**Avoid it when:** Data are very large and k-Means-style speed is required, or when clusters are expected to be large, dense, and spherical.

**See also:** [k-Means](#k-means); [DBSCAN](#dbscan); [Hierarchical Clustering](#hierarchical-clustering)

**Sources:** Kaufman & Rousseeuw, *Finding Groups in Data: An Introduction to Cluster Analysis* (1990); Van der Laan, Pollard & Bryan, "A New Partitioning Around Medoids Algorithm," *Journal of Statistical Computation and Simulation* (2003); scikit-learn User Guide, "Clustering."

<a id="hierarchical-clustering"></a>
### Hierarchical Clustering

**Family:** Classical ML › Clustering  
**Maturity:** Established  
**Covers:** Hierarchical Clustering, Agglomerative Clustering, Divisive Clustering, dendrogram, linkage methods

**What it does:** Builds a tree of nested clusters. Agglomerative methods start with each point as its own cluster and repeatedly merge the closest pair; divisive methods start with all points together and recursively split them.

**Improves:** Produces a multi-level view of data instead of a single flat partition, so users can cut the dendrogram at any height. It needs no pre-specified `k` to build the hierarchy and works with many distance and linkage choices.

**Makes worse:** Agglomerative clustering typically needs a pairwise distance matrix and `O(n²)` memory or more, which limits scale. Early merge or split decisions are irreversible, and different linkage rules produce very different trees; noisy data are hard to interpret.

**Pros:**
- Provides a full nested cluster structure and dendrogram visualization.
- Can be cut at any level to obtain a desired number of clusters.

**Cons:**
- Memory and time costs make naive methods unsuitable for very large datasets.
- Greedy steps cannot be undone and are sensitive to noise and linkage choice.

**Full description:** Agglomerative clustering begins with singleton clusters and merges the two closest clusters at each step. Linkage defines cluster distance: single linkage uses the closest pair and can chain through noisy points, complete linkage uses the farthest pair and favors compact clusters, average linkage uses the mean pairwise distance, and Ward linkage minimizes the increase in within-cluster variance. The merge sequence is recorded as a dendrogram; cutting it at a height gives a partition. Divisive clustering splits top-down, often with a flat clustering algorithm at each split. Standardize features, pick a distance, and inspect the dendrogram before cutting. For large datasets, use connectivity constraints, approximate nearest-neighbor graphs, or BIRCH-style summaries. Validate the chosen cut with silhouette scores and domain meaning, since the tree shape itself does not prove real hierarchy.

**Use it when:** You want to explore nested structure, visualize relationships, or cluster a modest dataset with flexible distance choices.

**Avoid it when:** The dataset is huge, clusters should be flat and large-scale, or early greedy mistakes would corrupt the whole hierarchy.

**See also:** [k-Means](#k-means); [DBSCAN](#dbscan); [Spectral Clustering](#spectral-clustering)

**Sources:** Johnson, "Hierarchical Clustering Schemes," *Psychometrika* (1967); Kaufman & Rousseeuw, *Finding Groups in Data* (1990); scikit-learn User Guide, "Hierarchical Clustering."

<a id="dbscan"></a>
### DBSCAN

**Family:** Classical ML › Density-based clustering  
**Maturity:** Established  
**Covers:** DBSCAN, HDBSCAN, OPTICS, density-based clustering

**What it does:** Groups points that are densely connected within a radius `ε` and counts as core points those with at least a minimum number of neighbors. It grows clusters from core points and labels sparse points as noise. HDBSCAN and OPTICS extend the idea across varying densities.

**Improves:** Finds arbitrarily shaped clusters without requiring the number of clusters, and explicitly identifies noise. It works with custom distance metrics and does not force every point into a cluster.

**Makes worse:** Results depend strongly on `ε` and the minimum-neighbor setting, and a single global density threshold fails when clusters have very different densities. Performance degrades in high dimensions, where density distinctions become weak.

**Pros:**
- Discovers non-spherical clusters and marks outliers as noise.
- Does not require a pre-specified number of clusters.

**Cons:**
- Highly sensitive to radius and density parameters.
- Struggles with varying densities and high-dimensional spaces.

**Full description:** DBSCAN defines an `ε`-neighborhood around each point. A point is core if at least `minPts` points, including itself, lie within that radius. Core points within `ε` of each other belong to the same cluster; border points join a nearby core cluster, and remaining points are noise. Because clusters are connected regions of high density, DBSCAN can follow curved shapes that k-Means cannot. HDBSCAN converts the data into a hierarchy of density levels and extracts the most persistent clusters, which removes the need for one global `ε` while retaining a minimum cluster size parameter. OPTICS produces a reachability ordering that reveals clusters across density scales. Standardize features and use a low-dimensional representation before density clustering. Pick `minPts` around the data's intrinsic dimension and inspect k-distance plots for `ε`.

**Use it when:** Clusters are irregularly shaped, noise points should be separated, and density is roughly comparable across groups.

**Avoid it when:** Cluster densities vary sharply and you cannot tune HDBSCAN, data are high-dimensional, or every point must belong to a cluster.

**See also:** [k-Means](#k-means); [Mean Shift](#mean-shift); [Anomaly Detection](#anomaly-detection)

**Sources:** Ester, Kriegel, Sander & Xu, "A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise," *KDD* (1996); Ankerst, Breunig, Kriegel & Sander, "OPTICS: Ordering Points to Identify the Clustering Structure," *SIGMOD* (1999); Campello, Moulavi & Sander, "Density-Based Clustering Based on Hierarchical Density Estimates," *PAKDD* (2013).

<a id="mean-shift"></a>
### Mean Shift

**Family:** Classical ML › Density-based clustering  
**Maturity:** Established  
**Covers:** Mean Shift, mean-shift clustering, mode-seeking clustering

**What it does:** Treats each data point as a kernel-smoothed density estimate and repeatedly moves points toward the local mean of neighbors within a bandwidth. Points that converge to the same density peak form a cluster.

**Improves:** Finds clusters of arbitrary shape without specifying the number of clusters, and naturally identifies modes of the estimated density. It is deterministic given the bandwidth and robust to initialization.

**Makes worse:** Cost grows steeply with dataset size because each update considers neighborhood kernels, and results depend heavily on the bandwidth and kernel. In high dimensions, distances concentrate and mode-seeking becomes unreliable; flat densities produce few meaningful peaks.

**Pros:**
- No need to choose `k`; clusters emerge from density peaks.
- Flexible shapes and a clear connection to kernel density estimation.

**Cons:**
- Expensive on large datasets and sensitive to bandwidth.
- Poor scaling and weak density contrast in high dimensions.

**Full description:** Mean shift estimates the density gradient at each point using a kernel `K((x − xᵢ)/h)`. The update moves the point to the weighted average of nearby points, which estimates the local mean shift vector `m(x) ≈ ∇ log p(x)`. Repeating the update climbs to a mode of the estimated density. After convergence, points at the same mode are grouped. The bandwidth `h` controls the amount of smoothing: small values create many tiny modes, while large values merge distinct clusters. Use a low-dimensional embedding or scale features first. Mean shift is useful for image segmentation and small-data mode finding. For big datasets, use approximate nearest-neighbor acceleration, bin seeding, or a density-based alternative such as HDBSCAN. Validate cluster stability across bandwidth choices.

**Use it when:** You seek density peaks in low-dimensional data and do not know the cluster count.

**Avoid it when:** Data are large or high-dimensional, or when bandwidth sensitivity would make the clustering unstable.

**See also:** [DBSCAN](#dbscan); [Gaussian Mixture Model (GMM)](#gaussian-mixture-model); [Spectral Clustering](#spectral-clustering)

**Sources:** Fukunaga & Hostetler, "The Estimation of the Gradient of a Density Function, with Applications in Pattern Recognition," *IEEE Transactions on Information Theory* (1975); Comaniciu & Meer, "Mean Shift: A Robust Approach Toward Feature Space Analysis," *IEEE Transactions on Pattern Analysis and Machine Intelligence* (2002).

<a id="spectral-clustering"></a>
### Spectral Clustering

**Family:** Classical ML › Graph-based clustering  
**Maturity:** Established  
**Covers:** Spectral Clustering, normalized spectral clustering, graph clustering, Laplacian eigenmaps clustering

**What it does:** Builds a similarity graph over data points, computes eigenvectors of a graph Laplacian, and clusters points in that low-dimensional spectral embedding using k-Means or another algorithm.

**Improves:** Detects non-convex clusters and captures manifold structure where k-Means fails. It works with any similarity graph and can separate clusters connected by only a few weak edges.

**Makes worse:** Constructing the affinity matrix is expensive at scale, and eigen-decomposition becomes costly for large graphs. Results depend on the similarity kernel, neighborhood size, and Laplacian normalization; sparse graphs can create degenerate or disconnected components.

**Pros:**
- Handles complex, elongated, and nonlinearly separable cluster shapes.
- Connects clustering to graph cuts and manifold geometry.

**Cons:**
- Graph construction and eigendecomposition scale poorly.
- Sensitive to affinity parameters and graph connectivity.

**Full description:** Given data points, spectral clustering first forms an affinity matrix `W`, often using a Gaussian kernel `exp(−||xᵢ − xⱼ||² / (2σ²))` on a k-nearest-neighbor graph. It builds the graph Laplacian `L = D − W` or its normalized version, then takes the eigenvectors associated with the smallest eigenvalues. Rows of the resulting eigenvector matrix give a new representation; k-Means on those rows yields clusters. This works because the leading eigenvectors approximate relaxed solutions to graph-cut problems, so points in the same well-connected component land close together even when the original clusters are curved. Tune the neighborhood size and kernel width; too small a graph fragments clusters, while too large a graph blurs them together. For large data, use Nyström approximations or a sparse graph, and evaluate with graph-cut objectives and held-out labeled data if available.

**Use it when:** Clusters are non-convex or graph-structured and the dataset is small enough for an affinity matrix.

**Avoid it when:** Data are large, the graph is poorly connected, or simple centroid clustering already matches task performance.

**See also:** [k-Means](#k-means); [DBSCAN](#dbscan); [Principal Component Analysis (PCA)](#principal-component-analysis)

**Sources:** Ng, Jordan & Weiss, "On Spectral Clustering: Analysis and an Algorithm," *NeurIPS* (2001); von Luxburg, "A Tutorial on Spectral Clustering," *Statistics and Computing* (2007).

<a id="gaussian-mixture-model"></a>
### Gaussian Mixture Model (GMM)

**Family:** Classical ML › Probabilistic clustering  
**Maturity:** Established  
**Covers:** Gaussian Mixture Model, GMM, mixture of Gaussians, soft clustering

**What it does:** Models the data as a weighted mixture of several Gaussian components. Each component has its own mean and covariance, and each point receives a probability of belonging to every component rather than a single hard assignment.

**Improves:** Represents elliptical clusters of different sizes and orientations, and gives soft cluster responsibilities and a likelihood for the whole dataset. It is a generative model, so it can sample new points and score how unusual a point is.

**Makes worse:** The number of components must be chosen, and each full covariance matrix needs many parameters, so GMMs overfit small or high-dimensional datasets. Expectation-maximization finds local optima, and Gaussian assumptions fail for non-Gaussian or heavy-tailed clusters.

**Pros:**
- Soft assignments and a probabilistic likelihood for model comparison.
- Flexible elliptical covariance compared with k-Means.

**Cons:**
- Needs model selection for the number of components and covariance type.
- Sensitive to initialization and singular covariances.

**Full description:** A GMM defines `p(x) = Σₖ πₖ N(x | μₖ, Σₖ)`, where the mixing weights `πₖ` sum to one. Given current parameters, the E-step computes each point's posterior responsibility for each component; the M-step updates weights, means, and covariances using those responsibilities. This is expectation-maximization. Covariance can be restricted to spherical, diagonal, tied, or full forms to trade flexibility against data needs. Initialize with k-Means or multiple random starts, and regularize covariance diagonals to avoid collapse onto a single point. Choose the number of components with BIC, held-out likelihood, or a downstream metric. GMMs are useful for density estimation, soft clustering, and speaker or feature modeling. For non-Gaussian structure, consider mixtures of other distributions or a deep generative model.

**Use it when:** Clusters look like overlapping ellipses and you want soft responsibilities or a density model.

**Avoid it when:** Components are strongly non-Gaussian, dimensions are high relative to sample size, or hard, arbitrary-shaped clusters are needed.

**See also:** [Expectation-Maximization (EM)](#expectation-maximization); [k-Means](#k-means); [Hidden Markov Model (HMM)](#hidden-markov-model)

**Sources:** Bishop, *Pattern Recognition and Machine Learning* (2006), chapter 9; McLachlan & Peel, *Finite Mixture Models* (2000).

<a id="expectation-maximization"></a>
### Expectation-Maximization (EM)

**Family:** Classical ML › Latent-variable optimization  
**Maturity:** Established  
**Covers:** Expectation-Maximization, EM algorithm, EM for latent-variable models

**What it does:** Fits models with hidden variables by alternating an expectation step, which computes posterior probabilities or expected sufficient statistics for the hidden variables, and a maximization step, which updates parameters to maximize the expected complete-data log-likelihood.

**Improves:** Turns difficult marginal-likelihood optimization into a sequence of tractable updates and guarantees that the observed-data likelihood does not decrease at each step. It applies to mixture models, hidden Markov models, missing-data problems, and many latent-variable models.

**Makes worse:** Convergence can be slow near flat ridges, and the algorithm converges to local optima rather than a global one. It requires a tractable E-step, so it is impractical for models whose posterior is too complex; variational or sampling approximations are needed there.

**Pros:**
- Monotonic likelihood improvement under standard conditions.
- Simple, modular updates for many latent-variable models.

**Cons:**
- Local optima and sensitivity to initialization.
- E-step can be intractable for rich models.

**Full description:** Let `x` be observed data and `z` be latent variables. EM maximizes the marginal log-likelihood `log p(x | θ)`, which is hard because it requires summing or integrating over `z`. The E-step computes `Q(θ | θᵗ) = E_{z | x, θᵗ}[log p(x, z | θ)]`. The M-step chooses `θᵗ⁺¹ = argmax Q`. By Jensen's inequality, each full iteration cannot decrease `log p(x | θ)`. The gap between the marginal likelihood and `Q` is the KL divergence between the posterior and its approximation, which is zero at the start of each iteration. Run multiple restarts, check convergence in both parameters and log-likelihood, and regularize degenerate solutions. For complex posteriors, variational EM uses an approximate E-step, connecting EM to variational inference.

**Use it when:** Your model has latent variables with a tractable posterior and you want a stable likelihood-improving optimizer.

**Avoid it when:** The E-step is intractable, the likelihood is multimodal and initialization cannot be controlled, or gradient-based optimization is simpler.

**See also:** [Gaussian Mixture Model (GMM)](#gaussian-mixture-model); [Variational Inference](#variational-inference); [Hidden Markov Model (HMM)](#hidden-markov-model)

**Sources:** Dempster, Laird & Rubin, "Maximum Likelihood from Incomplete Data via the EM Algorithm," *Journal of the Royal Statistical Society: Series B* (1977); Bishop, *Pattern Recognition and Machine Learning* (2006), chapter 9.

<a id="latent-dirichlet-allocation"></a>
### Latent Dirichlet Allocation (LDA Topic Model)

**Family:** Classical ML › Topic modeling  
**Maturity:** Established  
**Covers:** Latent Dirichlet Allocation, LDA topic model, topic model, Dirichlet-multinomial topic model

**What it does:** Represents each document as a mixture of latent topics and each topic as a probability distribution over vocabulary words. It infers topic assignments and word-topic distributions from a collection of documents, usually through collapsed Gibbs sampling or variational inference.

**Improves:** Discovers interpretable themes in large text collections without labels and gives each document a low-dimensional topic vector. It is a probabilistic generative model with a clear likelihood and supports held-out document scoring.

**Makes worse:** The bag-of-words assumption ignores word order and syntax, and the number of topics must be chosen. Topics can be unstable across seeds or data subsets, and short documents or sparse corpora produce noisy, hard-to-interpret themes; vocabulary grows with corpus size.

**Pros:**
- Unsupervised discovery of themes with interpretable top words per topic.
- Document-topic mixtures are useful features for retrieval and classification.

**Cons:**
- Ignores word order and struggles with short text.
- Topic count and priors require tuning; results vary by seed.

**Full description:** LDA assumes a document's topics come from a Dirichlet prior and each word is drawn by first picking a topic from the document's topic distribution and then a word from that topic's vocabulary distribution. Because the exact posterior is intractable, practitioners use collapsed Gibbs sampling or variational Bayes. The Dirichlet priors, especially the document-topic concentration, control how sparse or uniform topic mixtures are. Evaluate choices of topic count with held-out perplexity, topic coherence, and human inspection. LDA is useful for exploratory search, content analysis, and low-dimensional document features. It is not the same as Linear Discriminant Analysis, which is a supervised classifier; the shared abbreviation is a common source of confusion. For contextual or sentence-level semantics, embedding models often capture more structure, but LDA remains a transparent generative baseline.

**Use it when:** You need an unsupervised, interpretable topic decomposition of a document collection.

**Avoid it when:** Word order matters, documents are very short, or you need stable fine-grained semantics rather than broad themes.

**See also:** [Expectation-Maximization (EM)](#expectation-maximization); [Non-Negative Matrix Factorization (NMF)](#non-negative-matrix-factorization); [Feature Extraction](#feature-extraction)

**Sources:** Blei, Ng & Jordan, "Latent Dirichlet Allocation," *Journal of Machine Learning Research* (2003); Griffiths & Steyvers, "Finding Scientific Topics," *PNAS* (2004).

<a id="principal-component-analysis"></a>
### Principal Component Analysis (PCA)

**Family:** Classical ML › Dimensionality reduction  
**Maturity:** Established  
**Covers:** Principal Component Analysis, PCA, Kernel PCA, Sparse PCA, Incremental PCA, principal components

**What it does:** Finds orthogonal directions, called principal components, that capture the most variance in centered data. Projecting onto the first few components gives a lower-dimensional representation; kernel PCA performs the same idea in an implicit nonlinear feature space, sparse PCA encourages sparse loadings, and incremental PCA updates components from batches.

**Improves:** Reduces dimensionality, removes correlated noise directions, and enables visualization or faster downstream models. It has a closed-form solution through eigen-decomposition or singular value decomposition and preserves as much squared reconstruction variance as possible for a given number of components.

**Makes worse:** It is unsupervised, so high-variance directions may be irrelevant to a prediction task and low-variance directions may carry the signal. Standard PCA captures only linear structure, is sensitive to feature scaling and outliers, and components can be hard to interpret; kernel PCA needs an `n × n` kernel matrix and scales poorly.

**Pros:**
- Fast, deterministic linear compression with exact reconstruction error properties.
- Kernel and sparse variants extend it to nonlinear and interpretable regimes.

**Cons:**
- Variance is not the same as task-relevant information.
- Scaling and outliers strongly affect components.

**Full description:** After centering the data matrix `X`, PCA computes the eigenvectors of the covariance matrix or the singular value decomposition `X = UΣVᵀ`. Columns of `V` are components; projecting `x` onto the top `k` gives a score vector. The explained-variance ratio for each component is its eigenvalue divided by the total variance. Standardize features when units differ, and inspect loadings to understand what each component combines. Kernel PCA replaces inner products with a kernel and solves an eigenproblem on the kernel matrix, capturing nonlinear structure. Sparse PCA adds an L1-style constraint to produce loadings with few nonzero entries, trading explained variance for interpretability. Incremental PCA processes batches, making large datasets manageable. Use PCA for compression, denoising, visualization, and preprocessing, but validate that discarded directions are not task-relevant.

**Use it when:** You need fast linear compression, denoising, or visualization and variance is a reasonable proxy for useful structure.

**Avoid it when:** Important signal lies in low-variance directions, relationships are strongly nonlinear, or feature scaling is unreliable.

**See also:** [Truncated SVD](#truncated-svd); [Independent Component Analysis (ICA)](#independent-component-analysis); [t-SNE](#t-sne)

**Sources:** Jolliffe, *Principal Component Analysis* (2002); Schölkopf, Smola & Müller, "Nonlinear Component Analysis as a Kernel Eigenvalue Problem," *Neural Computation* (1998); Zou, Hastie & Tibshirani, "Sparse Principal Component Analysis," *Journal of Computational and Graphical Statistics* (2006).

<a id="truncated-svd"></a>
### Truncated SVD

**Family:** Classical ML › Matrix factorization  
**Maturity:** Established  
**Covers:** Truncated SVD, latent semantic analysis, LSA, low-rank matrix approximation

**What it does:** Approximates a data matrix by keeping only its largest singular values and corresponding singular vectors. Unlike PCA, it can be applied directly to sparse feature matrices without centering them.

**Improves:** Compresses very large sparse matrices, removes weak noise directions, and enables latent semantic analysis of term-document matrices. Randomized and iterative solvers make it practical for matrices that do not fit in memory.

**Makes worse:** The result depends on feature scaling and weighting, and the low-rank approximation may discard rare but important patterns. Without centering, components are driven by mean structure and are not the same as PCA components; interpretation of factors can be difficult.

**Pros:**
- Works directly on sparse, non-centered matrices.
- Efficient randomized solvers scale to large text and recommendation data.

**Cons:**
- May lose rare but useful signal in discarded singular directions.
- Factors are often hard to interpret and sensitive to preprocessing.

**Full description:** Given a matrix `A`, the singular value decomposition writes `A = UΣVᵀ`. Truncated SVD keeps the top `k` singular values and vectors, giving `Aₖ = UₖΣₖVₖᵀ`, the best rank-`k` approximation in Frobenius norm. For a term-document matrix, document rows projected into the `k`-dimensional space form latent semantic features that capture co-occurrence patterns beyond exact terms. Randomized SVD computes approximate top factors efficiently by projecting onto random subspaces. Preprocessing matters: TF-IDF weighting, sublinear scaling, and stop-word removal change what structure is captured. Evaluate the factorization on retrieval or classification tasks and monitor explained variance. Truncated SVD is often compared with PCA; the key difference is centering, which changes both the math and the sparsity behavior.

**Use it when:** You need fast low-rank compression of sparse matrices or a baseline latent-semantic representation.

**Avoid it when:** Rare signals matter, centering is essential to the analysis, or downstream tasks need nonlinear representations.

**See also:** [Principal Component Analysis (PCA)](#principal-component-analysis); [Non-Negative Matrix Factorization (NMF)](#non-negative-matrix-factorization); [Feature Extraction](#feature-extraction)

**Sources:** Eckart & Young, "The Approximation of One Matrix by Another of Lower Rank," *Psychometrika* (1936); Deerwester et al., "Indexing by Latent Semantic Analysis," *Journal of the American Society for Information Science* (1990).

<a id="independent-component-analysis"></a>
### Independent Component Analysis (ICA)

**Family:** Classical ML › Blind source separation  
**Maturity:** Established  
**Covers:** Independent Component Analysis, ICA, blind source separation, FastICA

**What it does:** Finds a linear transformation whose output components are as statistically independent as possible. It is used to recover latent sources from observed mixtures when the sources are non-Gaussian.

**Improves:** Separates mixed signals, such as overlapping audio sources or artifacts in sensor recordings, using only observed data. It can recover source directions that variance-based methods such as PCA cannot identify because PCA only decorrelates.

**Makes worse:** The linear mixing assumption and non-Gaussian source assumption are restrictive; at most one Gaussian source can be identified, and noisy or nonlinear mixtures break the model. Component order, sign, and scale are arbitrary, so interpretation needs care.

**Pros:**
- Recovers independent latent sources without labels.
- Complements PCA by using higher-order statistics instead of only variance.

**Cons:**
- Requires non-Gaussian, linearly mixed sources.
- Arbitrary scaling, sign, and ordering complicate interpretation.

**Full description:** ICA assumes observed vectors `x = As`, where `s` contains independent latent sources and `A` is an unknown mixing matrix. It estimates an unmixing matrix `W` such that `y = Wx` has maximally independent components. FastICA optimizes a measure of non-Gaussianity such as negentropy, often after whitening the data with PCA. Because the sources are assumed non-Gaussian, higher-order statistics identify directions that simple decorrelation cannot. ICA is widely used in EEG artifact removal, audio source separation, and feature extraction. Preprocess by centering and whitening, choose a nonlinearity, and check whether recovered components are stable across initializations. Component amplitude and sign have no inherent meaning; post-process them for domain use. If sources are Gaussian or the mixing is nonlinear, ICA's identifiability guarantees fail.

**Use it when:** You have linearly mixed, non-Gaussian signals and want to separate latent sources, such as artifacts or audio channels.

**Avoid it when:** Sources are Gaussian, mixtures are nonlinear, or you need meaningful component ordering and probabilities.

**See also:** [Principal Component Analysis (PCA)](#principal-component-analysis); [Non-Negative Matrix Factorization (NMF)](#non-negative-matrix-factorization); [Feature Extraction](#feature-extraction)

**Sources:** Comon, "Independent Component Analysis, a New Concept?" *Signal Processing* (1994); Hyvärinen & Oja, "Independent Component Analysis: Algorithms and Applications," *Neural Networks* (2000).

<a id="non-negative-matrix-factorization"></a>
### Non-Negative Matrix Factorization (NMF)

**Family:** Classical ML › Matrix factorization  
**Maturity:** Established  
**Covers:** Non-Negative Matrix Factorization, NMF, nonnegative matrix factorization, parts-based decomposition

**What it does:** Approximates a nonnegative data matrix as the product of two smaller nonnegative matrices. The factors act as additive parts or topics whose combination reconstructs each observation.

**Improves:** Produces parts-based, additive representations that are often easier to interpret than signed components. It works for counts, magnitudes, images, spectra, and other nonnegative data and naturally supports clustering from factor loadings.

**Makes worse:** The factorization is non-convex and depends on initialization and the chosen rank. It can converge to poor local minima, has no unique solution, and may overfit or become unstable when data are sparse; nonnegativity excludes useful cancellation or signed relationships.

**Pros:**
- Additive, interpretable parts with no cancellation.
- Works directly on nonnegative counts and magnitudes.

**Cons:**
- Solutions are non-unique and sensitive to initialization.
- Rank selection and convergence need careful monitoring.

**Full description:** NMF seeks `V ≈ WH`, with `W` and `H` entrywise nonnegative. For a term-document matrix, `W` can be read as topic-by-word profiles and `H` as document-by-topic weights. Multiplicative updates or coordinate descent minimize a divergence such as squared error or generalized Kullback-Leibler divergence, with optional sparsity penalties on `W` or `H`. Because both factors are nonnegative, components add rather than cancel, which often yields more interpretable "parts" than PCA or SVD. Initialize with NNDSVD, random seeds, or multiple restarts, and select rank by reconstruction error, stability across restarts, and domain usefulness. Inspect top entries of each factor. NMF is useful for topic modeling, audio spectrogram decomposition, and image parts, but it is not a probabilistic model and offers no automatic uncertainty estimate.

**Use it when:** Data are nonnegative and you want compact additive components that are easy to interpret.

**Avoid it when:** Signed data matter, factors must be unique or probabilistic, or initialization instability cannot be tolerated.

**See also:** [Latent Dirichlet Allocation (LDA Topic Model)](#latent-dirichlet-allocation); [Principal Component Analysis (PCA)](#principal-component-analysis); [Truncated SVD](#truncated-svd)

**Sources:** Lee & Seung, "Learning the Parts of Objects by Non-Negative Matrix Factorization," *Nature* (1999); Cichocki, Zdunek, Phan & Amari, *Nonnegative Matrix and Tensor Factorizations* (2009).

<a id="t-sne"></a>
### t-SNE

**Family:** Classical ML › Nonlinear visualization  
**Maturity:** Established  
**Covers:** t-SNE, t-distributed Stochastic Neighbor Embedding, Barnes-Hut t-SNE

**What it does:** Embeds high-dimensional points in two or three dimensions by matching neighbor probabilities in the original space with probabilities from a heavy-tailed t-distribution in the embedding. Nearby points are pulled together while distant points are pushed apart.

**Improves:** Produces informative two-dimensional visualizations that reveal local clusters and neighborhood structure. It often exposes groups that linear projections obscure.

**Makes worse:** Distances between distant clusters and cluster sizes in the plot are not reliable, so quantitative interpretation across clusters is unsafe. It is mainly for visualization, is sensitive to perplexity and random seed, can create apparent clusters from noise, and is slower than linear methods.

**Pros:**
- Excellent local-neighborhood visualization for exploratory analysis.
- Reveals cluster structure that linear methods can miss.

**Cons:**
- Global distances, sizes, and densities are not trustworthy.
- Perplexity, learning rate, and seed can change the picture.

**Full description:** t-SNE converts Euclidean distances into conditional probabilities `p_{j|i}` using a Gaussian kernel whose bandwidth is set by perplexity, then symmetrizes them. In the low-dimensional map it uses Student-t similarities `q_{ij}` with one degree of freedom, whose heavy tails let dissimilar points sit far apart without collapsing. It minimizes the KL divergence `KL(P || Q)` by gradient descent, often with Barnes-Hut or FFT acceleration. Perplexity roughly controls the effective neighborhood size, typically between 5 and 50 for small datasets. Because t-SNE preserves local neighborhoods rather than global geometry, use it to explore clusters and validate them with quantitative measures in the original space. Do not read axis units or compare cluster sizes literally. PCA followed by t-SNE can denoise the input; UMAP is a faster alternative with different global-structure behavior.

**Use it when:** You need an exploratory 2D or 3D view of local cluster structure in a modest dataset.

**Avoid it when:** You need trustworthy global distances, quantitative embeddings for downstream models, or reproducible plots across many runs.

**See also:** [UMAP](#umap); [Principal Component Analysis (PCA)](#principal-component-analysis); [Locally Linear Embedding (LLE)](#locally-linear-embedding)

**Sources:** van der Maaten & Hinton, "Visualizing Data using t-SNE," *Journal of Machine Learning Research* (2008); van der Maaten, "Accelerating t-SNE using Tree-Based Algorithms," *Journal of Machine Learning Research* (2014).

<a id="umap"></a>
### UMAP

**Family:** Classical ML › Manifold learning  
**Maturity:** Established  
**Covers:** UMAP, Uniform Manifold Approximation and Projection

**What it does:** Builds a weighted nearest-neighbor graph that approximates the local geometry of high-dimensional data, then optimizes a low-dimensional layout whose fuzzy graph best matches it. The result is a general nonlinear embedding rather than only a visualization. 

**Improves:** Runs faster than t-SNE on many datasets and often preserves more global structure while keeping local neighborhoods. It can embed into more than two dimensions and supports transform of new points in fitted implementations.

**Makes worse:** The theoretical manifold assumptions may not hold in real data, and results still depend on neighbor count, minimum-distance, metric, and random seed. Distances and densities in the embedding are not guaranteed to be comparable across clusters, and the method can create misleading structure from noise.

**Pros:**
- Fast nonlinear embedding suitable for visualization and exploratory analysis.
- Often preserves both local and some global structure better than t-SNE.

**Cons:**
- Parameters and random seeds visibly change the layout.
- Embedding distances are not reliable quantitative metrics.

**Full description:** UMAP constructs a directed k-nearest-neighbor graph and assigns edge weights from a local fuzzy simplicial set, then symmetrizes the graph. It initializes a low-dimensional layout with spectral embedding and optimizes a cross-entropy between the high- and low-dimensional fuzzy graphs using stochastic gradient descent. Important parameters are the number of neighbors, which trades local detail against global structure; `min_dist`, which controls how tightly points may pack; and the distance metric. Smaller neighbor counts emphasize local clusters, while larger values retain more global arrangement. `min_dist` near zero produces clumped clusters, and larger values spread points more evenly. Like t-SNE, UMAP is best for exploration and visualization; use the original high-dimensional features for clustering metrics and downstream models unless you validate the embedding.

**Use it when:** You need a fast nonlinear 2D or low-dimensional visualization of local and some global structure.

**Avoid it when:** Downstream decisions depend on exact distances, or when parameter and seed sensitivity would be unacceptable.

**See also:** [t-SNE](#t-sne); [Isomap](#isomap); [Locally Linear Embedding (LLE)](#locally-linear-embedding)

**Sources:** McInnes, Healy & Melville, "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction" (2018); McInnes, Healy, Saul & Großberger, "UMAP: Uniform Manifold Approximation and Projection," *Journal of Open Source Software* (2018).

<a id="isomap"></a>
### Isomap

**Family:** Classical ML › Manifold learning  
**Maturity:** Established  
**Covers:** Isomap, Isometric Feature Mapping

**What it does:** Builds a nearest-neighbor graph, estimates geodesic distances along that graph with shortest paths, and then applies classical multidimensional scaling to embed points while preserving those distances.

**Improves:** Unrolls curved manifolds such as a Swiss roll where linear PCA would collapse distant parts together. It provides a global embedding objective based on geodesic distance, not only local neighborhoods.

**Makes worse:** The graph can create shortcut edges between nearby sheets of a folded manifold, distorting geodesic distances. It is sensitive to the neighbor count and noise, and the eigen-decomposition scales poorly with dataset size.

**Pros:**
- Recovers global geometry of certain curved manifolds.
- Simple graph-plus-MDS algorithm with interpretable distance preservation.

**Cons:**
- Shortcut edges can corrupt the graph and embedding.
- Limited scalability and sensitivity to neighborhood parameters.

**Full description:** Isomap starts by connecting each point to its nearest neighbors. Edge weights are Euclidean distances. All-pairs shortest paths through the graph approximate geodesic distances on the underlying manifold, which is the key step that separates Isomap from PCA. Classical multidimensional scaling then finds low-dimensional coordinates whose pairwise distances match the geodesic distance matrix. The method works best when data lie near a smooth, low-dimensional manifold and the neighborhood graph is well connected without shortcuts. Choose the neighborhood size carefully: too small and the graph becomes disconnected; too large and edges cross folds of the manifold. Isomap is useful for visualization and for understanding manifold structure in small datasets. LLE and Laplacian eigenmaps are related local methods; t-SNE and UMAP prioritize local neighborhoods for visualization.

**Use it when:** You have a modest dataset believed to lie on a smooth curved manifold and want a global geodesic embedding.

**Avoid it when:** Data are noisy, folded with close sheets, very large, or not manifold-like.

**See also:** [Locally Linear Embedding (LLE)](#locally-linear-embedding); [Principal Component Analysis (PCA)](#principal-component-analysis); [UMAP](#umap)

**Sources:** Tenenbaum, de Silva & Langford, "A Global Geometric Framework for Nonlinear Dimensionality Reduction," *Science* (2000); Bernstein, de Silva, Langford & Tenenbaum, "Graph Approximations to Geodesics on Embedded Manifolds" (2000).

<a id="locally-linear-embedding"></a>
### Locally Linear Embedding (LLE)

**Family:** Classical ML › Manifold learning  
**Maturity:** Established  
**Covers:** Locally Linear Embedding, LLE, local linear manifold embedding

**What it does:** Represents each point as a linear combination of its nearest neighbors, then finds low-dimensional coordinates that preserve those local reconstruction weights. It assumes the manifold is locally linear even when it is globally curved.

**Improves:** Preserves local geometry without estimating global pairwise distances and can unroll nonlinear manifolds. The weights are sparse, so each point depends only on its small neighborhood.

**Makes worse:** It assumes every neighborhood is well sampled and locally linear, and noise or irregular sampling can produce poor reconstructions. The embedding is sensitive to neighbor count and regularization, can collapse or distort parts of the manifold, and scales poorly with large datasets.

**Pros:**
- Captures local manifold geometry with sparse per-point weights.
- Has a closed-form eigendecomposition after weights are computed.

**Cons:**
- Vulnerable to noise, uneven sampling, and badly chosen neighbors.
- Poor scaling and possible instability on irregular data.

**Full description:** LLE has two stages. First, for each point `xᵢ`, it finds the weights `Wᵢⱼ` that best reconstruct `xᵢ` from its `k` nearest neighbors, with weights summing to one; a small regularization term stabilizes the solve. Second, it computes low-dimensional coordinates `yᵢ` that minimize `Σ ||yᵢ − Σⱼ Wᵢⱼ yⱼ||²`, which reduces to an eigenproblem involving `(I − W)ᵀ(I − W)`. The nonzero eigenvectors corresponding to the smallest eigenvalues give the embedding. Neighbor count controls the locality; small values may fragment the manifold, while large values blur local curvature. LLE is most useful for clean, densely sampled manifold data. For visualization of complex real-world data, t-SNE and UMAP are usually more robust; for global distances, Isomap or diffusion maps may fit better.

**Use it when:** Data are clean and densely sampled from a smooth manifold, and local reconstruction is a plausible model.

**Avoid it when:** Data are noisy, sparse, high-dimensional with many irrelevant features, or large.

**See also:** [Isomap](#isomap); [Principal Component Analysis (PCA)](#principal-component-analysis); [t-SNE](#t-sne)

**Sources:** Roweis & Saul, "Nonlinear Dimensionality Reduction by Locally Linear Embedding," *Science* (2000); Saul & Roweis, "Think Globally, Fit Locally: Unsupervised Learning of Low Dimensional Manifolds," *Journal of Machine Learning Research* (2003).

<a id="random-projection"></a>
### Random Projection

**Family:** Classical ML › Dimensionality reduction  
**Maturity:** Established  
**Covers:** Random Projection, Johnson-Lindenstrauss projection, random Gaussian projection, sparse random projection

**What it does:** Maps high-dimensional vectors to a lower-dimensional space with a random matrix whose entries are drawn from a simple distribution. Under suitable conditions, pairwise distances are approximately preserved with high probability.

**Improves:** Extremely cheap and data-independent, requiring no training or covariance estimate. It can compress sparse or streaming data and preserve distances enough for approximate nearest-neighbor search, sketching, and linear classifiers.

**Makes worse:** The embedding is not aligned with meaningful variance directions, so components are not interpretable and dimensionality reduction may discard task-specific signal. Achieving low distortion requires a target dimension that depends logarithmically on the number of points, and very aggressive compression hurts performance.

**Pros:**
- Data-independent, fast, and easy to update or parallelize.
- Preserves distances and inner products approximately under theory.

**Cons:**
- Components have no interpretable meaning.
- Can destroy fine distinctions at high compression ratios.

**Full description:** The Johnson-Lindenstrauss lemma states that `n` points can be projected into `O(log n / ε²)` dimensions while preserving pairwise distances within a factor of `1 ± ε` with high probability. A practical random projection draws each entry from a Gaussian, Rademacher, or sparse distribution and rescales the result. Gaussian matrices give strong guarantees but cost more to multiply; sparse projections speed up computation for sparse inputs. Random projections are used for sketching large matrices, speeding up kNN or approximate retrieval, and building very fast baselines for linear models. They are not a substitute for learned or variance-based compression when downstream accuracy is the goal. Evaluate the projection against cross-validated task performance and tune the output dimension; do not interpret projected coordinates as semantic factors.

**Use it when:** You need fast, data-independent compression or a sketch that preserves distances for downstream search or linear models.

**Avoid it when:** You need interpretable components, high-fidelity reconstruction, or the best accuracy from a small feature budget.

**See also:** [Principal Component Analysis (PCA)](#principal-component-analysis); [Truncated SVD](#truncated-svd); [k-Nearest Neighbors (kNN)](#k-nearest-neighbors)

**Sources:** Johnson & Lindenstrauss, "Extensions of Lipschitz Mappings into a Hilbert Space," *Contemporary Mathematics* (1984); Achlioptas, "Database-Friendly Random Projections: Johnson-Lindenstrauss with Binary Coins," *Journal of Computer and System Sciences* (2003).

<a id="feature-selection"></a>
### Feature Selection

**Family:** Classical ML › Data representation  
**Maturity:** Established  
**Covers:** Feature Selection, variable selection, filter methods, wrapper methods, embedded methods

**What it does:** Chooses a subset of the original input variables for a model. Filter methods score features statistically, wrapper methods search subsets using model performance, and embedded methods perform selection inside training, as lasso does.

**Improves:** Removes irrelevant or redundant inputs, reducing overfitting, inference cost, and data collection burden. It often makes models more interpretable and can improve performance when the number of features is large relative to sample size.

**Makes worse:** Selection is data-dependent, so performed naively before cross-validation it leaks information and overstates performance. Univariate filters miss interactions and correlated groups, and wrappers are expensive and prone to overfitting validation noise.

**Pros:**
- Can cut model size, latency, and measurement cost.
- Produces a shorter, more interpretable input list.

**Cons:**
- Information leakage makes validation optimistic if done outside the resampling loop.
- Can discard features useful in combination with others.

**Full description:** Filter methods rank features with variance, correlation, mutual information, chi-square tests, or model-free scores; they are fast but ignore interactions. Wrapper methods evaluate subsets with a chosen model using forward selection, backward elimination, or recursive feature elimination; they capture interactions but multiply training cost. Embedded methods select during fitting: L1 regularization drives coefficients to zero, tree impurity importance ranks splits, and some models expose `feature_importances_`. Use resampling correctly: put selection inside each training fold, or use nested cross-validation when scoring the whole selection procedure. Correlated features make selection unstable and can split credit arbitrarily, so consider grouped tests or stability selection. Feature selection is not a substitute for causal analysis: a selected predictor need not cause the outcome.

**Use it when:** You have many candidate inputs, want a simpler faster model, or need to cut data collection costs.

**Avoid it when:** Features are highly correlated in complex ways, selection must be causal, or validation cannot be nested to prevent leakage.

**See also:** [Lasso and Elastic Net](#lasso-and-elastic-net); [Feature Extraction](#feature-extraction); [Principal Component Analysis (PCA)](#principal-component-analysis)

**Sources:** Guyon & Elisseeff, "An Introduction to Variable and Feature Selection," *Journal of Machine Learning Research* (2003); Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2009), chapter 7.

<a id="feature-extraction"></a>
### Feature Extraction

**Family:** Classical ML › Data representation  
**Maturity:** Established  
**Covers:** Feature Extraction, representation learning, feature construction, basis expansion, handcrafted features

**What it does:** Transforms raw inputs into new variables or representations intended to expose the structure a model needs. It includes handcrafted features, basis expansions, dimensionality reduction, and learned encoders.

**Improves:** Can make simple models powerful by adding domain-relevant ratios, interactions, spectral features, or embeddings. It often reduces dimensionality and removes nuisance variation before training.

**Makes worse:** Extracted features encode assumptions and can lose information or introduce leakage if computed using future or target information. Learned encoders add training cost and opacity; handcrafted features do not transfer well across domains and require maintenance.

**Pros:**
- Strong domain features can outperform complex models on small datasets.
- Can reduce input dimensionality and expose invariances.

**Cons:**
- Engineering and maintenance cost grows with each pipeline.
- Leakage and distribution shift can silently break extracted features.

**Full description:** Feature extraction differs from feature selection: rather than picking a subset of existing columns, it creates new columns. Examples include log transforms, ratios, polynomial or Fourier bases, histogram aggregates, image descriptors, and bottleneck embeddings from an autoencoder or pretrained network. Classical dimensionality reduction such as PCA or random projection is also feature extraction. Fit extraction parameters only on training folds, especially for target-based or unsupervised transforms, to avoid leakage. For tabular models, start with domain-transparent features and use ablation to check value. For text and images, learned representations usually dominate handcrafted descriptors, but classical features remain useful for small data, low-power environments, and interpretability. Document each feature's definition and input dependencies, and monitor drift in feature distributions after deployment.

**Use it when:** Domain knowledge suggests compact informative transforms, or raw inputs are too large or noisy for the available model.

**Avoid it when:** Simple scaling suffices, features would leak future or target information, or a strong learned encoder is already available.

**See also:** [Feature Selection](#feature-selection); [Principal Component Analysis (PCA)](#principal-component-analysis); [Random Projection](#random-projection)

**Sources:** Bishop, *Pattern Recognition and Machine Learning* (2006), chapter 12; Hinton & Salakhutdinov, "Reducing the Dimensionality of Data with Neural Networks," *Science* (2006).

<a id="anomaly-detection"></a>
### Anomaly Detection

**Family:** Classical ML › Detection and monitoring  
**Maturity:** Established  
**Covers:** Anomaly Detection, outlier detection, novelty detection, one-class classification

**What it does:** Identifies examples that differ from expected patterns, either by learning a boundary around normal data (novelty detection) or by scoring deviation within an unlabeled mixture that contains outliers (outlier detection).

**Improves:** Supports fraud screening, equipment monitoring, data-quality checks, and security alerts without requiring labels for every anomaly type. Scores can triage records for human review.

**Makes worse:** The definition of anomalous is context-dependent and usually unsupervised, so thresholds are hard to set. Supervised labels for anomalies are rare and imbalanced, normal changes look like anomalies, and high-dimensional data make distance and density estimates noisy.

**Pros:**
- Works with few or no anomaly labels.
- Enables early warning and selective human review.

**Cons:**
- High false-alarm rates and unstable thresholds.
- Concept drift changes what counts as normal.

**Full description:** Anomaly detection can be framed as density estimation, one-class boundary learning, reconstruction error, or supervised imbalanced classification. Isolation Forest and One-Class SVM are standard tabular methods; kNN distances, Gaussian mixture likelihoods, and reconstruction error from PCA or autoencoders are also common. In time series, forecast residuals and change-point tests capture temporal anomalies. Evaluation must use precision at a fixed review budget, recall, and alert volume rather than accuracy, because anomalies are rare. Thresholds should come from validation data or a target false-positive rate. Monitor score distributions and retrain as normal behavior drifts. Anomaly detectors flag unusual cases; they do not explain cause, so combine them with attribution, context, and human review before taking costly actions.

**Use it when:** You need unsupervised triage of unusual records or behavior under a limited review budget.

**Avoid it when:** You have reliable labels for the anomaly types that matter, or when alert fatigue would make false positives costly.

**See also:** [Isolation Forest](#isolation-forest); [One-Class SVM](#one-class-svm); [Gaussian Mixture Model (GMM)](#gaussian-mixture-model)

**Sources:** Chandola, Banerjee & Kumar, "Anomaly Detection: A Survey," *ACM Computing Surveys* (2009); Hodge & Austin, "A Survey of Outlier Detection Methodologies," *Artificial Intelligence Review* (2004).

---

## Probabilistic models and uncertainty

<a id="bayesian-model"></a>
### Bayesian Model

**Family:** Classical ML › Bayesian inference  
**Maturity:** Established  
**Covers:** Bayesian Model, Bayesian inference, prior distribution, posterior distribution, Bayes' theorem

**What it does:** Represents uncertainty about parameters or hypotheses with probability distributions. A prior distribution encodes beliefs before seeing data, the likelihood describes how data arise, and Bayes' rule combines them into a posterior distribution used for prediction and decisions.

**Improves:** Gives a principled way to combine prior knowledge with limited data and to represent uncertainty instead of a single point estimate. Posterior predictive distributions support risk-aware decisions and model comparison through marginal likelihoods.

**Makes worse:** Results depend on the chosen prior and likelihood, and poor choices can produce misleading confidence. Exact posteriors are often intractable, so approximation adds cost and error; with lots of data, Bayesian machinery can be more expensive without changing conclusions much.

**Pros:**
- Coherent uncertainty quantification and small-data regularization.
- Posterior predictive distributions and marginal likelihoods for model comparison.

**Cons:**
- Prior sensitivity and computational burden of posterior inference.
- Correctness depends on the model being reasonably specified.

**Full description:** Bayes' theorem gives `p(θ | D) = p(D | θ) p(θ) / p(D)`, where `θ` collects parameters, `D` is observed data, `p(θ)` is the prior, `p(D | θ)` is the likelihood, and `p(D)` is the marginal likelihood or evidence. Predictions integrate over the posterior: `p(y* | x*, D) = ∫ p(y* | x*, θ) p(θ | D) dθ`. For simple models, conjugate priors give closed-form posteriors; for complex ones, use MCMC or variational inference. The posterior predictive widens when data are sparse and narrows as evidence accumulates, but only if the model and prior are sensible. Check prior predictive implications and sensitivity before relying on posterior intervals. Marginal likelihood can compare models but is sensitive to priors and difficult to compute reliably.

**Use it when:** You need explicit uncertainty, have limited data, or want to combine domain knowledge with evidence in a principled model.

**Avoid it when:** Data are abundant and point predictions suffice, priors cannot be defended, or posterior inference would be too costly.

**See also:** [Bayesian Neural Network (BNN)](#bayesian-neural-network); [Variational Inference](#variational-inference); [Markov Chain Monte Carlo (MCMC)](#markov-chain-monte-carlo)

**Sources:** Gelman, Carlin, Stern, Dunson, Vehtari & Rubin, *Bayesian Data Analysis* (2013); Murphy, *Probabilistic Machine Learning: An Introduction* (2022).

<a id="bayesian-neural-network"></a>
### Bayesian Neural Network (BNN)

**Family:** Classical ML › Bayesian deep learning  
**Maturity:** Research  
**Covers:** Bayesian Neural Network, BNN, weight uncertainty, Bayesian deep learning

**What it does:** Places a probability distribution over the weights of a neural network instead of using one fixed weight vector. Predictions average the network's outputs over weight samples from the posterior, producing a distribution rather than a single score.

**Improves:** Represents epistemic uncertainty, which can grow for out-of-distribution inputs, and can reduce overconfidence compared with a point-estimate network. The prior acts as a regularizer and the predictive spread can flag cases for review.

**Makes worse:** Full Bayesian inference over millions of weights is expensive and usually approximated by mean-field variational methods or sampling, which can underestimate uncertainty. BNNs add training complexity, require prior and inference choices, and may still be miscalibrated.

**Pros:**
- Provides a principled representation of weight uncertainty.
- Can improve calibration and novelty detection on small or shifted data.

**Cons:**
- Expensive and approximate at modern model scales.
- Quality depends heavily on priors and variational assumptions.

**Full description:** A BNN specifies a prior `p(W)` over network weights, a likelihood for the task, and seeks the posterior `p(W | D)`. Exact inference is intractable, so common approaches include mean-field variational inference with a Gaussian per weight, Monte Carlo sampling, Laplace approximations, and stochastic-gradient Langevin dynamics. The predictive distribution is approximated by sampling weights `Wₛ ~ q(W)` and averaging `p(y | x, Wₛ)`. Variational BNNs optimize an evidence lower bound, which balances data fit against closeness to the prior. Because mean-field approximations ignore weight correlations, they often underestimate uncertainty and fail to capture multi-modal posteriors. Deep ensembles are a practical alternative that often calibrate better despite not being strictly Bayesian. Use BNNs when uncertainty quality justifies extra cost, and validate calibration and OOD behavior rather than trusting the label "Bayesian."

**Use it when:** You need epistemic uncertainty on a small or medium model and can afford approximate Bayesian training.

**Avoid it when:** Scale makes Bayesian inference impractical, or a simpler ensemble or conformal method already provides the needed guarantees.

**See also:** [Bayesian Model](#bayesian-model); [Variational Inference](#variational-inference); [Monte Carlo Dropout](#monte-carlo-dropout); [Deep Ensembles](#deep-ensembles)

**Sources:** MacKay, "A Practical Bayesian Framework for Backpropagation Networks," *Neural Computation* (1992); Blundell, Cornebise, Kavukcuoglu & Wierstra, "Weight Uncertainty in Neural Networks," *ICML* (2015).

<a id="variational-inference"></a>
### Variational Inference

**Family:** Classical ML › Approximate Bayesian inference  
**Maturity:** Established  
**Covers:** Variational Inference, variational Bayes, ELBO, mean-field variational inference, amortized variational inference

**What it does:** Approximates a difficult posterior distribution with a simpler tractable family of distributions and optimizes that approximation to be close to the true posterior. The standard objective is the evidence lower bound, which trades expected data likelihood against divergence from the prior.

**Improves:** Turns Bayesian inference into optimization, making it much faster than sampling for large models and datasets. It scales with stochastic gradients and supports amortized inference, where a network directly predicts approximate posterior parameters for new inputs.

**Makes worse:** The approximation can be biased, especially mean-field methods that ignore correlations and underestimate posterior variance. It can underestimate uncertainty and converge to local optima; evaluating the tightness of the bound is difficult because the true marginal likelihood is unknown.

**Pros:**
- Fast optimization-based approximate inference that scales to large data.
- Connects naturally to autoencoders, VAEs, and Bayesian neural networks.

**Cons:**
- Approximation bias and tendency to underestimate uncertainty.
- Requires choosing a variational family and checking its fit.

**Full description:** Variational inference introduces a tractable distribution `q(z)` over latent variables and maximizes the evidence lower bound `ELBO = E_q[log p(x, z)] − KL(q(z) || p(z))`. Since `log p(x) = ELBO + KL(q || p(z | x))`, maximizing the ELBO both fits the data and keeps `q` close to the prior; the gap to the true log evidence is the KL to the exact posterior. Mean-field inference factorizes `q` across variables, which is fast but ignores posterior correlations. Amortized inference trains an encoder to output `q` parameters for each input, as in a variational autoencoder. Use stochastic gradient methods with reparameterized samples for continuous latents. Check predictive calibration and sensitivity to the variational family; if calibrated uncertainty is critical, compare with MCMC, ensembles, or conformal prediction.

**Use it when:** You need approximate Bayesian inference at a scale where MCMC is too slow and can accept some approximation bias.

**Avoid it when:** High-fidelity posterior uncertainty is essential, latent correlations matter, or the variational family is too restrictive.

**See also:** [Expectation-Maximization (EM)](#expectation-maximization); [Bayesian Neural Network (BNN)](#bayesian-neural-network); [Markov Chain Monte Carlo (MCMC)](#markov-chain-monte-carlo)

**Sources:** Jordan, Ghahramani, Jaakkola & Saul, "An Introduction to Variational Methods for Graphical Models," *Machine Learning* (1999); Blei, Kucukelbir & McAuliffe, "Variational Inference: A Review for Statisticians," *Journal of the American Statistical Association* (2017).

<a id="markov-chain-monte-carlo"></a>
### Markov Chain Monte Carlo (MCMC)

**Family:** Classical ML › Bayesian sampling  
**Maturity:** Established  
**Covers:** Markov Chain Monte Carlo (MCMC), MCMC, Hamiltonian Monte Carlo (HMC), HMC, Stochastic Gradient Langevin Dynamics (SGLD), SGLD, Metropolis-Hastings, Gibbs sampling

**What it does:** Draws samples from a target probability distribution by simulating a Markov chain whose long-run distribution is that target. Hamiltonian Monte Carlo uses gradient-guided dynamics to make large moves, while stochastic gradient Langevin dynamics combines noisy gradient steps with injected noise for approximate sampling at scale.

**Improves:** Provides asymptotically exact samples from complex posteriors without assuming a tractable variational family, and can represent multimodal or correlated uncertainty. HMC is especially effective in moderately high-dimensional continuous spaces with informative gradients.

**Makes worse:** Sampling is computationally expensive, can mix slowly or get stuck in modes, and requires convergence diagnostics that are easy to misread. SGLD trades asymptotic exactness for scale, and tuning step size, trajectory length, or preconditioning is difficult.

**Pros:**
- Flexible, asymptotically exact uncertainty for complex models.
- HMC exploits gradients to explore high-dimensional posteriors efficiently.

**Cons:**
- Slow and expensive compared with optimization.
- Mixing and convergence diagnostics are hard, especially with multiple modes.

**Full description:** Metropolis-Hastings proposes a new state from the current one, accepts it with a probability that corrects for the proposal asymmetry, and repeats; the chain's stationary distribution is the target. Gibbs sampling cycles through conditional distributions when they are easy to sample. Hamiltonian Monte Carlo augments the state with momentum and simulates Hamiltonian dynamics using gradient evaluations of the log target, then applies a Metropolis correction; it avoids random-walk behavior and explores continuous posteriors much faster. Stochastic gradient Langevin dynamics updates `θ ← θ − η∇ log p(θ, D) + noise` using mini-batch gradients, interpolating between stochastic optimization and sampling. Run multiple chains from dispersed starts, inspect trace plots and effective sample size, and check split-Rhat. MCMC is a validation tool for approximate inference and a practical choice for small, complex Bayesian models.

**Use it when:** You need accurate Bayesian uncertainty for a modest-size model and can afford many likelihood or gradient evaluations.

**Avoid it when:** Data and models are very large, run time is tight, or multimodality and slow mixing would make convergence unreliable.

**See also:** [Variational Inference](#variational-inference); [Bayesian Model](#bayesian-model); [Particle Filter](#particle-filter)

**Sources:** Metropolis, Rosenbluth, Rosenbluth, Teller & Teller, "Equation of State Calculations by Fast Computing Machines," *Journal of Chemical Physics* (1953); Duane, Kennedy, Pendleton & Roweth, "Hybrid Monte Carlo," *Physics Letters B* (1987); Welling & Teh, "Bayesian Learning via Stochastic Gradient Langevin Dynamics," *ICML* (2011); Neal, "Probabilistic Inference Using Markov Chain Monte Carlo Methods" (1993).

<a id="monte-carlo-dropout"></a>
### Monte Carlo Dropout

**Family:** Classical ML › Approximate uncertainty  
**Maturity:** Research  
**Covers:** Monte Carlo Dropout, MC dropout, dropout at inference, approximate Bayesian inference with dropout

**What it does:** Keeps dropout active during inference and runs several stochastic forward passes for the same input. The spread across predictions estimates uncertainty, and the mean gives the final prediction.

**Improves:** Offers a cheap uncertainty signal from a network already trained with dropout, without training an ensemble or changing the architecture. It is easy to add to existing models and can flag out-of-distribution or ambiguous inputs.

**Makes worse:** It approximates only a restricted form of Bayesian inference, and the dropout rate and placement act as ad hoc priors. It often underestimates uncertainty, requires multiple forward passes at inference, and can be poorly calibrated; predictions are also nondeterministic unless the random seed is fixed.

**Pros:**
- Very low implementation cost on models already using dropout.
- Multiple passes provide a mean and variance for review thresholds.

**Cons:**
- Approximation quality is weak and calibration is not guaranteed.
- Multiplies inference cost and adds stochasticity.

**Full description:** Standard dropout randomly zeroes activations during training. Gal and Ghahramani showed that keeping dropout on at test time and sampling masks is approximately equivalent to variational inference in a Bayesian network with a particular Bernoulli prior. For input `x`, run `T` forward passes with different masks, compute the mean prediction and the predictive variance, and optionally use entropy or mutual information across passes. The number of passes trades latency against stable uncertainty estimates. MC dropout tends to produce conservative or poorly calibrated uncertainty with modern architectures, especially large pretrained models. It is a quick diagnostic or baseline, not a guarantee. For stronger uncertainty, compare with deep ensembles, Laplace approximations, or conformal prediction, and always evaluate calibration and selective-prediction utility on held-out data.

**Use it when:** You already use dropout and need a quick, low-effort uncertainty signal or baseline.

**Avoid it when:** Calibration and reliable uncertainty are critical, latency is tight, or architecture or dropout placement makes the approximation crude.

**See also:** [Deep Ensembles](#deep-ensembles); [Bayesian Neural Network (BNN)](#bayesian-neural-network); [Selective Classification](#selective-classification)

**Sources:** Gal & Ghahramani, "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning," *ICML* (2016); Kendall & Gal, "What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?" *NeurIPS* (2017).

<a id="deep-ensembles"></a>
### Deep Ensembles

**Family:** Classical ML › Approximate uncertainty  
**Maturity:** Established  
**Covers:** Deep Ensembles, deep ensemble uncertainty, probabilistic deep ensembles

**What it does:** Trains several neural networks independently with different initializations and data orders, then treats their predictions as a mixture distribution. The average prediction is the point estimate, and disagreement across members estimates uncertainty.

**Improves:** Often gives strong calibration and out-of-distribution detection without a Bayesian approximation, and members train in parallel. It is simple to implement and robust across architectures and domains.

**Makes worse:** Cost scales linearly with the number of members in training, storage, and inference, which is impractical for large language models. Uncertainty is not a formal posterior guarantee, members can share correlated failures, and disagreement can miss errors that all members make confidently.

**Pros:**
- Strong empirical calibration and uncertainty quality.
- Easy to parallelize and conceptually simple.

**Cons:**
- Multiplies training and serving cost by ensemble size.
- Shared training data and architecture create correlated errors.

**Full description:** Train `M` models with different random seeds, bootstrap or subsampled datasets, and data augmentation. For classification, average softmax probabilities; for regression, report the mean and variance across member means, optionally combining aleatoric variance predicted by each member. The spread captures epistemic uncertainty when members disagree, while each member's own predicted variance can capture noise. Ensembling is widely used as a strong calibration baseline because it improves both accuracy and probability quality. Performance improves with member diversity; changing only the seed may be enough for small networks but not for large pretrained models. Distillation can compress ensemble behavior into one student network, at some loss of uncertainty quality. For large models, use fewer members, snapshot ensembles, or post-hoc calibration instead.

**Use it when:** Model size permits several copies and you need reliable predictive uncertainty and calibration.

**Avoid it when:** Serving cost is dominated by model size, or all members would be too similar to give diverse errors.

**See also:** [Laplace Approximation and SWAG](#laplace-approximation-and-swag); [Monte Carlo Dropout](#monte-carlo-dropout); [Ensemble Learning](#ensemble-learning)

**Sources:** Lakshminarayanan, Pritzel & Blundell, "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles," *NeurIPS* (2017); Ovadia et al., "Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift," *NeurIPS* (2019).

<a id="laplace-approximation-and-swag"></a>
### Laplace Approximation and SWAG

**Family:** Classical ML › Post-hoc Bayesian approximations  
**Maturity:** Research  
**Covers:** Laplace Approximation, SWAG, Stochastic Weight Averaging-Gaussian, post-hoc weight posterior

**What it does:** Approximates a distribution over model weights after training. The Laplace method fits a Gaussian around a trained optimum using curvature information, while SWAG fits a Gaussian from the mean and covariance statistics of weights collected along a stochastic training trajectory.

**Improves:** Adds uncertainty estimates to an already-trained model with less cost than full Bayesian training or large ensembles. Both methods can improve calibration and represent parameter uncertainty in a local region of weight space.

**Makes worse:** The Gaussian approximation can be poor for multimodal or strongly non-Gaussian posteriors, and Laplace approximations require Hessian or Fisher approximations that are expensive, singular, or sensitive to the damping choice. SWAG depends on the trajectory covering a meaningful region and can underestimate uncertainty; both add complexity and can be miscalibrated.

**Pros:**
- Post-hoc uncertainty without retraining from scratch.
- Laplace has a principled local posterior interpretation; SWAG is inexpensive to collect.

**Cons:**
- Gaussian and local approximations may miss important structure.
- Curvature estimation and covariance choices add tuning and compute.

**Full description:** The Laplace approximation expands the log posterior around a mode `θ*` and keeps the quadratic term: `p(θ | D) ≈ N(θ*, H⁻¹)`, where `H` is the Hessian of the negative log posterior. For neural networks, `H` is too large to form, so diagonal, Kronecker-factored, or last-layer approximations are used, often with the generalized Gauss-Newton or Fisher matrix. Predictive uncertainty comes from sampling weights or a linearized Gaussian approximation. SWAG runs stochastic weight averaging with a cyclic or constant learning rate, collects weight snapshots, and models them as Gaussian with a running mean, diagonal variance, and low-rank covariance from the deviations. Laplace is useful for last-layer uncertainty and model analysis; SWAG is a cheap approximation when training snapshots are available. Validate both on shifted data and against ensembles before trusting uncertainty.

**Use it when:** You already trained a model, need post-hoc uncertainty, and cannot afford a large ensemble.

**Avoid it when:** The posterior is strongly multimodal, calibration must be guaranteed, or damping and curvature choices cannot be validated.

**See also:** [Deep Ensembles](#deep-ensembles); [Bayesian Neural Network (BNN)](#bayesian-neural-network); [Probability Calibration](#probability-calibration)

**Sources:** MacKay, "Bayesian Interpolation," *Neural Computation* (1992); Ritter, Botev & Barber, "A Scalable Laplace Approximation for Neural Networks," *ICLR* (2018); Maddox, Izmailov, Garipov, Vetrov & Wilson, "A Simple Baseline for Bayesian Uncertainty in Deep Learning," *NeurIPS* (2019).

<a id="gaussian-process"></a>
### Gaussian Process (GP)

**Family:** Classical ML › Nonparametric Bayesian models  
**Maturity:** Established  
**Covers:** Gaussian Process, GP regression, Gaussian process prior, kernel process

**What it does:** Defines a probability distribution over functions in which any finite set of function values follows a joint Gaussian distribution determined by a mean function and a kernel. Conditioning on observations yields a posterior predictive Gaussian with a mean and variance for each new input.

**Improves:** Gives principled predictive uncertainty that grows away from training data and works well on small datasets. Kernels encode smoothness and structure, and the same posterior drives Bayesian optimization and active learning.

**Makes worse:** Exact inference requires inverting an `n × n` kernel matrix, so time scales cubically and memory quadratically with sample count. Kernels are hard to choose in high-dimensional or unstructured data, predictions revert toward the prior outside data, and standard GPs do not learn hierarchical features like neural networks.

**Pros:**
- Principled calibrated uncertainty with a small number of observations.
- Flexible kernels and natural use in Bayesian optimization.

**Cons:**
- Cubic training cost and quadratic memory limit dataset size.
- Kernel selection and hyperparameter fitting are nontrivial in high dimensions.

**Full description:** A GP prior is written `f(x) ~ GP(m(x), k(x, x′))`, where `k` controls covariance between outputs. Given noisy targets `y = f(X) + ε`, the posterior predictive at `x*` has mean `k*ᵀ(K + σ²I)⁻¹y` and variance `k** − k*ᵀ(K + σ²I)⁻¹k*`. Common kernels include squared exponential, Matérn, periodic, and linear; kernel hyperparameters are fitted by maximizing the marginal likelihood. Sparse GPs, inducing points, and random Fourier features reduce cost for larger data. GPs are excellent for low-dimensional regression, hyperparameter optimization, and experiment design. For images, text, or large tabular datasets, deep kernels or neural networks usually outperform vanilla GPs, though the GP can still provide a calibrated last layer.

**Use it when:** You have small-to-medium data, need reliable uncertainty, or are optimizing expensive experiments over a low-dimensional space.

**Avoid it when:** Data are large or high-dimensional and unstructured, or when cubic cost and kernel design are unacceptable.

**See also:** [Kernel Ridge Regression](#kernel-ridge-regression); [Bayesian Model](#bayesian-model); Bayesian optimization (covered in the symbolic and search file)

**Sources:** Rasmussen & Williams, *Gaussian Processes for Machine Learning* (2006); Williams & Rasmussen, "Gaussian Processes for Regression," *Neural Information Processing Systems* (1995).

<a id="hidden-markov-model"></a>
### Hidden Markov Model (HMM)

**Family:** Classical ML › Latent-state sequence models  
**Maturity:** Established  
**Covers:** Hidden Markov Model, HMM, forward-backward algorithm, Viterbi decoding, Baum-Welch algorithm

**What it does:** Models a sequence of observations as generated by a hidden discrete state that changes over time according to a Markov chain. Each state emits an observation from a state-specific distribution, and algorithms infer states or fit parameters from observation sequences.

**Improves:** Captures temporal regimes and structured sequences efficiently with dynamic programming. The forward-backward algorithm computes state marginals, Viterbi finds the most likely state path, and Baum-Welch learns parameters by expectation-maximization.

**Makes worse:** The Markov assumption limits memory to the previous state, and the state count and emission families must be chosen. Exact inference scales with the square of the number of states, and plain HMMs handle only discrete latent states; continuous nonlinear dynamics need Kalman or particle filters.

**Pros:**
- Efficient exact inference for discrete latent-state sequences.
- Interpretable states and a complete probabilistic generative model.

**Cons:**
- First-order Markov and emission assumptions are restrictive.
- Number of states and emission models require tuning.

**Full description:** An HMM has transition probabilities `Aᵢⱼ = P(zₜ = j | zₜ₋₁ = i)`, emission probabilities `Bⱼ(o) = P(xₜ = o | zₜ = j)`, and an initial state distribution `π`. The forward algorithm sums over paths to compute the likelihood and filtering marginals; the backward algorithm completes smoothing; Viterbi replaces summation with maximization to find the best state sequence. Baum-Welch, a form of EM, re-estimates `A`, `B`, and `π` from unlabeled sequences. In speech and language, HMMs historically provided phone and word alignments; in time series, they detect regimes such as machine states. Initialize states sensibly, watch for zero-probability emissions with smoothing, and select the state count with held-out likelihood or BIC. For richer continuous dynamics, use a Kalman filter or particle filter.

**Use it when:** You need an interpretable model of discrete hidden regimes over sequential data and can accept Markov dynamics.

**Avoid it when:** Long-range dependencies, continuous nonlinear states, or large state spaces make exact dynamic programming impractical.

**See also:** [Conditional Random Field (CRF)](#conditional-random-field); [Kalman Filter](#kalman-filter); [Expectation-Maximization (EM)](#expectation-maximization)

**Sources:** Rabiner, "A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition," *Proceedings of the IEEE* (1989); Bishop, *Pattern Recognition and Machine Learning* (2006), chapter 13.

<a id="conditional-random-field"></a>
### Conditional Random Field (CRF)

**Family:** Classical ML › Structured prediction  
**Maturity:** Established  
**Covers:** Conditional Random Field, CRF, linear-chain CRF, structured prediction model

**What it does:** Models the conditional probability of a structured output sequence given an input sequence using learned feature functions over neighboring labels and input positions. It is a discriminative undirected graphical model, trained by maximizing conditional likelihood.

**Improves:** Can use rich overlapping input features and model dependencies between output labels without assuming observations are independent. Linear-chain CRFs often outperform HMMs for sequence labeling such as named-entity recognition and part-of-speech tagging.

**Makes worse:** Training requires computing a partition function over all label sequences, which is expensive for large label sets or loopy structures. The model needs hand-designed or neural features, exact inference is limited to simple structures, and it does not model the input distribution.

**Pros:**
- Rich feature engineering and coherent label-sequence predictions.
- Avoids the HMM assumption that observations are independent given states.

**Cons:**
- Partition-function computation makes training and inference costly.
- Feature design and structured inference are complex outside chains and trees.

**Full description:** A linear-chain CRF defines `P(y | x) = (1/Z(x)) exp(Σₜ Σₖ λₖ fₖ(yₜ, yₜ₋₁, x, t))`, where feature functions `fₖ` score labels using current and neighboring inputs, and `Z(x)` sums over all possible label sequences. Training minimizes negative conditional log-likelihood plus regularization, using forward-backward dynamic programming to compute `Z` and marginals. Viterbi decoding finds the highest-scoring label sequence. Because features can look at arbitrary input properties, CRFs pair well with lexical, orthographic, and neural representations. Neural CRFs place a network encoder above or inside the potential functions. Exact inference is tractable on chains and trees; general graphs need approximate inference. For many tasks, a sequence model with a structured loss or constrained decoding achieves similar coherence with less specialized machinery.

**Use it when:** You need coherent structured outputs over sequences and have informative local features or a neural encoder.

**Avoid it when:** Output structures are large and loopy, or when an end-to-end sequence model with constrained decoding is simpler and performs as well.

**See also:** [Hidden Markov Model (HMM)](#hidden-markov-model); [Markov Random Field and Factor Graph](#markov-random-field-and-factor-graph); [Bayesian Network](#bayesian-network)

**Sources:** Lafferty, McCallum & Pereira, "Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data," *ICML* (2001); Sutton & McCallum, "An Introduction to Conditional Random Fields," *Foundations and Trends in Machine Learning* (2012).

<a id="bayesian-network"></a>
### Bayesian Network

**Family:** Classical ML › Probabilistic graphical models  
**Maturity:** Established  
**Covers:** Bayesian Network, belief network, directed acyclic graphical model, DAG model

**What it does:** Represents a joint probability distribution over variables as a directed acyclic graph, where each node stores a conditional distribution given its parents. The graph encodes conditional independencies, and inference answers probability queries conditioned on observed evidence.

**Improves:** Provides a compact, interpretable representation of dependencies among many variables and supports exact or approximate inference, parameter learning, and structure discovery. Missing values can be handled through marginalization and the graph exposes assumptions to inspection.

**Makes worse:** Learning the graph structure from data is hard and sensitive to assumptions, and exact inference is NP-hard for general networks. The direction of edges can be mistaken for causation when edges are learned from observational data; continuous variables and large cliques require parametric or approximate methods.

**Pros:**
- Compact representation with explicit conditional-independence assumptions.
- Supports probabilistic queries, evidence absorption, and causal reasoning when the graph is justified.

**Cons:**
- Structure learning and exact inference are computationally hard in general.
- Directed edges alone do not establish causation.

**Full description:** A Bayesian network factorizes a joint distribution as `P(X₁, …, Xₙ) = Πᵢ P(Xᵢ | Pa(Xᵢ))`, where `Pa(Xᵢ)` are the parents of node `i` in a directed acyclic graph. The graph implies conditional independencies via d-separation. Given a graph, parameters can be estimated from counts or likelihood optimization; with hidden variables, EM or Bayesian methods are needed. Inference computes posterior probabilities given evidence using variable elimination, junction trees, or approximate sampling. Structure learning searches over DAGs with score-based or constraint-based methods. When edges reflect causal mechanisms rather than mere correlation, the network becomes a causal model; without that justification, edge directions are only a factorization choice. Use Bayesian networks for diagnostic reasoning, risk models, and expert systems, and validate graph assumptions with domain review.

**Use it when:** You need a transparent probabilistic model over interrelated variables and can justify the graph structure.

**Avoid it when:** The graph is unknown and hard to learn, inference queries are intractable, or edges would be casually interpreted as causal without evidence.

**See also:** [Markov Random Field and Factor Graph](#markov-random-field-and-factor-graph); [Bayesian Model](#bayesian-model); [Hidden Markov Model (HMM)](#hidden-markov-model)

**Sources:** Pearl, *Probabilistic Reasoning in Intelligent Systems* (1988); Koller & Friedman, *Probabilistic Graphical Models: Principles and Techniques* (2009).

<a id="markov-random-field-and-factor-graph"></a>
### Markov Random Field and Factor Graph

**Family:** Classical ML › Probabilistic graphical models  
**Maturity:** Established  
**Covers:** Markov Random Field (MRF), MRF, undirected graphical model, Factor Graph, belief propagation, sum-product algorithm

**What it does:** A Markov random field represents dependencies with undirected edges and potential functions over cliques. A factor graph is a bipartite graph of variables and factors that makes the factorization explicit, enabling message-passing algorithms such as belief propagation.

**Improves:** Handles symmetric, cyclic, or spatial relationships naturally, as in image segmentation and conditional random fields, without requiring a directed acyclic structure. Factor graphs modularize complex models and support efficient exact inference on trees and chains.

**Makes worse:** The partition function is intractable for general loopy graphs, and belief propagation is only approximate there and may not converge. Learning potentials and choosing graph structure are costly, and high-treewidth graphs make exact inference exponential.

**Pros:**
- Natural representation for symmetric and spatial dependencies.
- Factor graphs make inference algorithms modular and reusable.

**Cons:**
- Intractable partition functions and approximate inference on cycles.
- Structure and potential design strongly affect results.

**Full description:** An MRF defines `P(x) = (1/Z) Π_C ψ_C(x_C)`, where each potential `ψ_C` scores a clique of variables and `Z = Σ_x Π_C ψ_C(x_C)` normalizes. Unlike a Bayesian network, the undirected factorization does not require acyclicity or local conditional distributions. A factor graph introduces factor nodes for each `ψ_C`, connected to the variable nodes they involve. The sum-product algorithm passes messages between variable and factor nodes; on trees it computes exact marginals in time linear in graph size, and on chains it reduces to forward-backward. Max-product or max-sum finds the most probable assignment. On loopy graphs, loopy belief propagation often works well in practice but lacks general guarantees. Use MRFs for spatial smoothness, image denoising, and CRF factorizations; consider approximate inference or graph-cut methods when exact inference is too costly.

**Use it when:** Dependencies are symmetric or spatial, or you want a modular factor representation with message-passing inference.

**Avoid it when:** The graph is densely cyclic with high treewidth, or exact calibrated marginals are required on a loopy structure.

**See also:** [Conditional Random Field (CRF)](#conditional-random-field); [Bayesian Network](#bayesian-network); [Hidden Markov Model (HMM)](#hidden-markov-model)

**Sources:** Kindermann & Snell, *Markov Random Fields and Their Applications* (1980); Kschischang, Frey & Loeliger, "Factor Graphs and the Sum-Product Algorithm," *IEEE Transactions on Information Theory* (2001); Koller & Friedman, *Probabilistic Graphical Models* (2009).

<a id="kalman-filter"></a>
### Kalman Filter

**Family:** Classical ML › State estimation  
**Maturity:** Established  
**Covers:** Kalman Filter, KF, Extended Kalman Filter (EKF), EKF, Unscented Kalman Filter (UKF), UKF

**What it does:** Recursively estimates a hidden continuous state from noisy measurements under linear Gaussian dynamics and observations. It predicts the next state distribution, then updates it with each measurement using the Kalman gain. The extended and unscented variants approximate nonlinear dynamics and observations.

**Improves:** Gives the optimal linear-Gaussian state estimate with an explicit uncertainty covariance, in time linear in state dimension per step. It fuses sensor streams online with low memory and is a cornerstone of navigation, tracking, and control.

**Makes worse:** Nonlinear or strongly non-Gaussian problems require approximations that can diverge or lose calibration. Results depend on process and measurement noise covariances, which are hard to tune; EKF linearization can fail on sharp nonlinearities, and the UKF adds sigma-point cost.

**Pros:**
- Fast recursive estimation with principled uncertainty tracking.
- Simple closed-form updates for linear Gaussian systems.

**Cons:**
- Model and noise-covariance tuning is difficult.
- Nonlinear extensions are approximate and can diverge.

**Full description:** The filter maintains a Gaussian belief `x ~ N(μ, P)`. Prediction applies the state-transition model `F` and process-noise covariance `Q`: `μ⁻ = Fμ`, `P⁻ = FPFᵀ + Q`. The update computes the Kalman gain `K = P⁻Hᵀ(HP⁻Hᵀ + R)⁻¹` for observation matrix `H` and measurement noise `R`, then corrects the mean and covariance using the residual `z − Hμ⁻`. The extended Kalman filter replaces `F` and `H` with Jacobians at the current estimate; the unscented filter propagates deterministic sigma points through the nonlinear functions. EKF is cheap but fragile on strong nonlinearity; UKF often gives better covariance estimates at higher cost. The particle filter is a more flexible alternative for non-Gaussian, multimodal beliefs. Tune `Q` and `R` with data and check innovations for consistency; overconfident covariances cause filter divergence.

**Use it when:** You track a continuous state from noisy sensors with roughly linear Gaussian dynamics, or need a fast nonlinear approximation.

**Avoid it when:** Beliefs are multimodal or strongly non-Gaussian, dynamics are highly nonlinear, or covariances cannot be tuned reliably.

**See also:** [Particle Filter](#particle-filter); [Hidden Markov Model (HMM)](#hidden-markov-model); [Bayesian Network](#bayesian-network)

**Sources:** Kalman, "A New Approach to Linear Filtering and Prediction Problems," *Journal of Basic Engineering* (1960); Thrun, Burgard & Fox, *Probabilistic Robotics* (2005); Julier & Uhlmann, "Unscented Filtering and Nonlinear Estimation," *Proceedings of the IEEE* (2004).

<a id="particle-filter"></a>
### Particle Filter

**Family:** Classical ML › Sequential Monte Carlo  
**Maturity:** Established  
**Covers:** Particle Filter, Sequential Monte Carlo, SMC, bootstrap filter, importance sampling filter

**What it does:** Represents the posterior over a hidden state with a set of weighted samples, or particles. At each step, particles are propagated through the dynamics model, reweighted by observation likelihood, and resampled to concentrate on plausible states.

**Improves:** Handles nonlinear dynamics and non-Gaussian or multimodal beliefs that break Kalman-filter assumptions. It is flexible, easy to combine with arbitrary simulators, and converges toward the true posterior as particle count grows under suitable conditions.

**Makes worse:** Particle count must grow quickly with state dimension, so high-dimensional problems suffer from weight degeneracy and sample impoverishment. Results are stochastic, resampling can lose diversity, and each update is more expensive than a Kalman step.

**Pros:**
- Flexible approximation for nonlinear, non-Gaussian, multimodal state estimation.
- Works with simulation-based dynamics and arbitrary observation models.

**Cons:**
- Curse of dimensionality and particle degeneracy.
- Stochastic outputs and higher compute than Kalman variants.

**Full description:** A particle filter approximates `p(xₜ | z₁:ₜ)` with weighted samples `{(xₜⁱ, wₜⁱ)}`. Proposal particles are drawn from the dynamics or a proposal distribution, weights are multiplied by the observation likelihood `p(zₜ | xₜⁱ)` and normalized, and resampling duplicates high-weight particles when effective sample size falls. The bootstrap filter uses the transition model as its proposal, which is simple but can waste particles when observations are informative. Improved proposals, auxiliary particle filters, and Rao-Blackwellization reduce variance. Choose particle count based on state dimension and runtime budget, and monitor effective sample size and particle diversity. Particle filters are used in robot localization, visual tracking, and nonlinear time-series state estimation. For low-dimensional linear Gaussian problems, a Kalman filter is faster and exact.

**Use it when:** Dynamics or observations are nonlinear and beliefs may be multimodal, and state dimension is modest.

**Avoid it when:** State dimension is high, particle budgets are tiny, or Gaussian linear assumptions make a Kalman filter sufficient.

**See also:** [Kalman Filter](#kalman-filter); [Markov Chain Monte Carlo (MCMC)](#markov-chain-monte-carlo); [Hidden Markov Model (HMM)](#hidden-markov-model)

**Sources:** Gordon, Salmond & Smith, "Novel Approach to Nonlinear/Non-Gaussian Bayesian State Estimation," *IEE Proceedings F* (1993); Doucet, de Freitas & Gordon, *Sequential Monte Carlo Methods in Practice* (2001); Thrun, Burgard & Fox, *Probabilistic Robotics* (2005).

<a id="conformal-prediction"></a>
### Conformal Prediction

**Family:** Classical ML › Distribution-free uncertainty  
**Maturity:** Established  
**Covers:** Conformal Prediction, conformal prediction sets, split conformal prediction, conformal interval, coverage guarantee

**What it does:** Uses a held-out calibration set and a nonconformity score to build prediction sets or intervals that contain the true outcome with a chosen coverage rate. Split conformal prediction computes scores on calibration examples and uses their empirical quantile to size the set for a new input.

**Improves:** Provides finite-sample, distribution-free marginal coverage under exchangeability for almost any underlying predictor. It wraps existing models without retraining and turns heuristic confidence into an explicit set with a coverage target.

**Makes worse:** The exchangeability assumption is violated by time series, distribution shift, and grouped or adaptive data, so naive coverage can fail. Prediction sets may be too wide to be useful, coverage is marginal rather than conditional on each input, and the score function determines efficiency; classification sets can also fail to be nested or intuitive.

**Pros:**
- Model-agnostic coverage guarantee with an explicit calibration step.
- Works for regression intervals and classification prediction sets.

**Cons:**
- Marginal coverage can hide poor conditional coverage on subgroups.
- Sets can be large or unstable when the score is poorly chosen or calibration data are scarce.

**Full description:** In split conformal prediction, split data into a training set and a calibration set. Fit the model on the training set, compute nonconformity scores `sᵢ = score(xᵢ, yᵢ)` on calibration examples, and let `q` be the `⌈(n + 1)(1 − α)⌉ / n` empirical quantile. For a new input `x`, output every label or value with score at most `q`; for regression this often gives an interval. Under exchangeability, `P(Y ∈ C(X)) ≥ 1 − α`. The score can be absolute residual, normalized residual from a predicted standard deviation, or a classification margin; better scores give smaller sets. For time series and shifted data, use adaptive conformal methods, weighted conformal prediction, or group-conditional variants and validate coverage over time. Conformal prediction does not make the base model accurate; it quantifies how often the set covers.

**Use it when:** You need an explicit coverage guarantee around an existing predictor and calibration data are exchangeable with future inputs.

**Avoid it when:** Data are strongly dependent over time, distribution shift is large, or subgroup conditional coverage is required without a suitable conditional method.

**See also:** [Prediction Interval](#prediction-interval); [Probability Calibration](#probability-calibration); [Selective Classification](#selective-classification)

**Sources:** Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World* (2005); Lei, G'Sell, Rinaldo, Tibshirani & Wasserman, "Distribution-Free Predictive Inference for Regression," *Journal of the American Statistical Association* (2018); Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification" (2021).

<a id="prediction-interval"></a>
### Prediction Interval

**Family:** Classical ML › Uncertainty reporting  
**Maturity:** Established  
**Covers:** Prediction Interval, forecast interval, tolerance interval, interval estimate for a future observation

**What it does:** Reports a range that is intended to contain a future observation with a stated probability or confidence level. Unlike a confidence interval for a parameter, it includes both uncertainty about the model and the irreducible noise of a new observation.

**Improves:** Communicates the practical spread of outcomes for decisions such as capacity planning and risk limits. It distinguishes plausible future values from a single point forecast and can be asymmetric when built from quantiles or conformal scores.

**Makes worse:** Achieving a nominal coverage requires correct model assumptions or a valid calibration procedure; naive Gaussian intervals fail under heavy tails and heteroskedasticity. Intervals can be wide and conditional coverage can be poor in subgroups or over time, and extrapolation far outside training data collapses to model assumptions.

**Pros:**
- Directly usable for planning and risk thresholds.
- Can be produced from quantile models, Bayesian posteriors, or conformal calibration.

**Cons:**
- Coverage is only as good as the underlying assumptions or calibration.
- Overly wide intervals may provide little decision value.

**Full description:** A prediction interval targets a future response `Y*`, not a model parameter. In linear regression with Gaussian errors, an approximate `1 − α` interval is `ŷ ± t * s * sqrt(1 + x*ᵀ(XᵀX)⁻¹x*)`, where the extra `1` accounts for new observation noise. Quantile regression directly estimates lower and upper conditional quantiles, while conformal prediction wraps any point predictor with a distribution-free interval under exchangeability. Evaluate intervals empirically with coverage rate, interval width, and conditional coverage across groups and time. For time series, use rolling-origin backtests rather than random splits. If the interval feeds a safety or financial decision, specify whether the target is marginal coverage over a population or conditional coverage for a given input, because the two differ sharply.

**Use it when:** A decision needs a plausible range for a future value, not just a point forecast.

**Avoid it when:** Data are nonstationary and no adaptive calibration is available, or when the required coverage is conditional on inputs that are poorly represented.

**See also:** [Conformal Prediction](#conformal-prediction); [Quantile Regression](#quantile-regression); [Probability Calibration](#probability-calibration)

**Sources:** Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (2021); Hahn & Meeker, *Statistical Intervals: A Guide for Practitioners* (1991); Lei et al., "Distribution-Free Predictive Inference for Regression," *JASA* (2018).

<a id="selective-classification"></a>
### Selective Classification

**Family:** Classical ML › Uncertainty and abstention  
**Maturity:** Established  
**Covers:** Selective Classification, classification with a reject option, abstention, selective prediction

**What it does:** Lets a classifier abstain on inputs where its confidence is low, returning a prediction only for examples that pass a confidence or score threshold. The coverage rate is the fraction of inputs accepted, and the selective risk is the error rate among accepted predictions.

**Improves:** Trades coverage for accuracy so that a system can defer uncertain cases to a human or a stronger model. Risk-coverage curves make the trade-off explicit and help choose an operating threshold for a review budget.

**Makes worse:** Confidence scores are often miscalibrated, so abstention may not target the cases that are actually wrong. Under distribution shift, a model can be confidently wrong on rejected-distribution inputs, and setting the threshold requires labeled validation data at the desired coverage. Abstaining too often shifts work to humans and can hurt user experience.

**Pros:**
- Converts a fixed classifier into a controllable accuracy-coverage trade-off.
- Compatible with any base model and useful for human review triage.

**Cons:**
- Only as good as the underlying confidence signal.
- Threshold selection needs validation and ongoing monitoring.

**Full description:** A selective classifier uses a base predictor `f(x)` and a confidence score `g(x)`, accepting the prediction when `g(x) ≥ τ`. By varying `τ`, one obtains a risk-coverage curve: at coverage `c`, measure the error rate among the accepted examples. The goal is to minimize selective risk at a chosen coverage or maximize coverage at a chosen risk. Useful confidence signals include maximum softmax probability, margin, entropy, ensemble disagreement, Monte Carlo dropout variance, and conformal scores. For neural networks, plain softmax confidence often overestimates correctness, so calibrate it first or use a learned selector. Evaluate on held-out and shifted data, report coverage alongside accuracy, and choose thresholds with the cost of abstention in mind. For a formal guarantee, combine with conformal prediction or a calibrated rejection method, and monitor acceptance rates after deployment.

**Use it when:** Errors are expensive, human review capacity is limited, and you can validate a confidence threshold.

**Avoid it when:** Confidence is uninformative under the expected shift, human review is unavailable, or users need an answer for every input.

**See also:** [Probability Calibration](#probability-calibration); [Conformal Prediction](#conformal-prediction); [Monte Carlo Dropout](#monte-carlo-dropout)

**Sources:** Chow, "On Optimum Recognition Error and Reject Tradeoff," *IEEE Transactions on Information Theory* (1970); El-Yaniv & Wiener, "On the Foundations of Noise-Free Selective Classification," *Journal of Machine Learning Research* (2010); Geifman & El-Yaniv, "Selective Classification for Deep Neural Networks," *NeurIPS* (2017).

<a id="probability-calibration"></a>
### Probability Calibration

**Family:** Classical ML › Uncertainty quality  
**Maturity:** Established  
**Covers:** Probability Calibration, calibration, reliability diagram, confidence calibration, calibrated probabilities

**What it does:** Adjusts predicted confidence scores so that they match observed frequencies. A model is calibrated when predictions assigned probability `p` are correct about `p` of the time across a population of examples.

**Improves:** Makes probabilities meaningful for thresholds, expected-cost calculations, selective prediction, and risk communication. Calibration often improves decision quality without changing the model's ranking ability.

**Makes worse:** Calibration is usually marginal over a dataset and can hide poor calibration for specific inputs, classes, or subgroups. It needs held-out data, can be distorted by distribution shift, and improving probability calibration does not fix a model's ranking errors or lack of knowledge.

**Pros:**
- Turns arbitrary confidence scores into usable probabilities.
- Cheap post-processing that improves decision thresholds and risk estimates.

**Cons:**
- Marginal calibration can fail on subgroups and shifted inputs.
- Requires representative calibration data and ongoing monitoring.

**Full description:** For a binary classifier, reliability diagrams group predictions by confidence and compare average confidence with empirical accuracy; the expected calibration error summarizes the average gap across bins. Modern neural networks are often overconfident, especially with depth, width, and weight decay. Post-hoc calibrators map raw scores or logits to calibrated probabilities using held-out data: Platt scaling fits a logistic transform, isotonic regression fits a monotone step function, and temperature scaling divides logits by one learned scalar for multiclass models. Evaluate with negative log-likelihood, Brier score, reliability diagrams, and ECE, but remember that ECE is binning-dependent and can be gamed. Report calibration on held-out and shifted sets, and check group-conditional calibration when decisions affect subgroups.

**Use it when:** Downstream decisions depend on predicted probabilities, risk thresholds, or abstention.

**Avoid it when:** Calibration data are not representative, or when subgroup and shift-robust calibration cannot be validated.

**See also:** [Temperature Scaling](#temperature-scaling); [Platt Scaling and Isotonic Regression Calibration](#platt-scaling-and-isotonic-regression); [Selective Classification](#selective-classification)

**Sources:** Niculescu-Mizil & Caruana, "Predicting Good Probabilities with Supervised Learning," *ICML* (2005); Guo, Pleiss, Sun & Weinberger, "On Calibration of Modern Neural Networks," *ICML* (2017).

<a id="platt-scaling-and-isotonic-regression"></a>
### Platt Scaling and Isotonic Regression Calibration

**Family:** Classical ML › Post-hoc probability calibration  
**Maturity:** Established  
**Covers:** Platt Scaling, Platt calibration, Isotonic Regression Calibration, isotonic regression, nonparametric calibration

**What it does:** Platt scaling fits a logistic function to a model's scores using a calibration set, producing a smooth mapping to probabilities. Isotonic regression fits a nondecreasing step function to the scores, learning a flexible monotone calibration curve.

**Improves:** Both methods turn uncalibrated scores into more reliable probabilities. Platt scaling is smooth and works with small calibration sets; isotonic regression can capture arbitrary monotone miscalibration when enough data are available.

**Makes worse:** Platt scaling assumes a sigmoid-shaped relationship and can underfit complex calibration curves. Isotonic regression is flexible but overfits small calibration sets and creates stepwise, tied outputs; neither method fixes errors in ranking or changes what the model knows.

**Pros:**
- Simple post-hoc methods that leave the base model unchanged.
- Isotonic regression is more flexible; Platt scaling is more stable on small samples.

**Cons:**
- Both need a representative calibration split.
- Isotonic regression can overfit and produce non-smooth probabilities.

**Full description:** Platt scaling, introduced for support vector machines, fits `P(y = 1 | s) = 1 / (1 + exp(A s + B))` on a calibration set, where `s` is a raw margin or logit and `A`, `B` are learned by regularized maximum likelihood. Isotonic regression solves a constrained least-squares problem to find a nondecreasing function `g(s)` that maps scores to calibrated probabilities, often using the pool-adjacent-violators algorithm. For multiclass problems, one-vs-rest calibration followed by normalization is common, though it can be inconsistent. Use cross-validation or a disjoint calibration set to avoid optimistic estimates; if data are limited, use cross-validated or bagged calibration. Compare reliability diagrams and log loss before and after. Isotonic calibration is popular for random forests and boosted trees, which often produce distorted probabilities; Platt scaling remains a robust default for SVMs and small datasets.

**Use it when:** You have a representative calibration set and raw scores whose relationship to correctness is roughly monotone.

**Avoid it when:** Calibration data are tiny for isotonic regression, or when the input distribution at deployment differs from calibration.

**See also:** [Probability Calibration](#probability-calibration); [Temperature Scaling](#temperature-scaling); [Support Vector Machine (SVM)](#support-vector-machine)

**Sources:** Platt, "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods," in *Advances in Large Margin Classifiers* (1999); Zadrozny & Elkan, "Transforming Classifier Scores into Accurate Multiclass Probability Estimates," *KDD* (2002); Barlow, Bartholomew, Bremner & Brunk, *Statistical Inference under Order Restrictions* (1972).

<a id="temperature-scaling"></a>
### Temperature Scaling

**Family:** Classical ML › Post-hoc probability calibration  
**Maturity:** Established  
**Covers:** Temperature Scaling, logit temperature calibration, single-parameter multiclass calibration

**What it does:** Divides the logits of a multiclass classifier by a single learned scalar temperature `T > 0` before applying softmax. A held-out calibration set chooses `T` to minimize negative log-likelihood.

**Improves:** Very simple and effective for correcting overconfident neural networks without changing the predicted class, because a positive scalar preserves the argmax. It adds only one parameter and is easy to deploy alongside a trained model.

**Makes worse:** It assumes one temperature applies across all inputs and classes, so it cannot fix class-specific or input-dependent miscalibration. It does not improve accuracy or ranking, and calibration can degrade under distribution shift or when the calibration set is not representative.

**Pros:**
- One-parameter, low-cost calibration that preserves predictions.
- Strong baseline for overconfident softmax classifiers.

**Cons:**
- Cannot capture class-wise or input-dependent calibration errors.
- Needs a representative calibration set and can degrade under shift.

**Full description:** For logits `z`, scaled probabilities are `softmax(z / T)`. When `T = 1` the model is unchanged; `T > 1` softens predictions and reduces overconfidence, while `T < 1` sharpens them. Fit `T` by minimizing cross-entropy on a held-out calibration set, often with LBFGS; one parameter is hard to overfit. Temperature scaling is the simplest case of the family studied by Guo et al., who found it often fixes most of the overconfidence in modern networks. It is also closely related to the temperature used in knowledge distillation, though the goal and training differ. Report reliability diagrams, ECE, and negative log-likelihood on held-out and shifted data. For open-set or out-of-distribution inputs, temperature scaling may still be overconfident; combine with distance-aware or ensemble methods.

**Use it when:** You have a multiclass neural model with overconfident softmax scores and a representative calibration set.

**Avoid it when:** Miscalibration varies by class or input in ways one scalar cannot fix, or the deployment distribution is very different from calibration.

**See also:** [Probability Calibration](#probability-calibration); [Platt Scaling and Isotonic Regression Calibration](#platt-scaling-and-isotonic-regression); [Selective Classification](#selective-classification)

**Sources:** Guo, Pleiss, Sun & Weinberger, "On Calibration of Modern Neural Networks," *ICML* (2017); Hinton, Vinyals & Dean, "Distilling the Knowledge in a Neural Network" (2015).

<a id="double-descent"></a>
### Double Descent

**Family:** Classical ML › Generalization and model selection  
**Maturity:** Established  
**Covers:** double descent, model-wise double descent, epoch-wise double descent, sample-wise double descent, interpolation threshold, benign overfitting, overparameterization

**What it does:** Describes a test-error curve that falls as model capacity grows, rises to a peak near the interpolation threshold where the model can fit the training data, and then falls again with still more capacity. The pattern can appear across model size, training time, or dataset size.

**Improves:** Explains why very large overparameterized networks can generalize well after fitting noisy training data, which the classical U-shaped bias–variance picture does not predict. It helps researchers interpret capacity sweeps.

**Makes worse:** The peak is not universal and depends on label noise, architecture, optimizer, and regularization. Assuming that more capacity always helps, or that validation curves should be monotonic, can lead to bad model-selection and stopping rules.

**Pros:**
- Gives a clearer picture of generalization in overparameterized models.
- Warns against reading a validation dip near the interpolation threshold as a permanent limit.

**Cons:**
- Does not appear in every dataset and training setup.
- Can be used to justify scaling without measuring out-of-distribution behavior.

**Full description:** Classical learning theory predicts that test error falls as model complexity rises, reaches a minimum, then rises again as the model overfits. Belkin and colleagues showed that in the heavily overparameterized regime, test error can instead fall a second time once the model has enough capacity to interpolate the training data. Nakkiran and colleagues documented model-wise, epoch-wise, and sample-wise forms of double descent. The exact peak depends on label noise, data size, regularization, and optimization details. Benign overfitting suggests that some interpolating models fit noise without hurting test performance, but the conditions are not general. In practice, use validation data to choose capacity and stopping time, test under distribution shift, and avoid assuming the validation curve must be smooth or monotonic.

**Use it when:** You are sweeping model size, training time, or sample count and see a validation dip that may be a double-descent peak.

**Avoid it when:** You use it to claim that a bigger model is always better without validation and robustness checks.

**See also:** [Deep Ensembles](#deep-ensembles), [Gaussian Process (GP)](#gaussian-process), [Ridge Regression](#ridge-regression)

**Sources:** Belkin et al., *Reconciling modern machine-learning practice and the classical bias–variance trade-off* (PNAS 2019); Nakkiran et al., *Deep Double Descent: Where Bigger Models and More Data Hurt* (ICLR 2020).

---

