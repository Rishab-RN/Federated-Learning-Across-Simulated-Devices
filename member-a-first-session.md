# Member A · First mathematics session

Member A works through the centralised mathematics independently, then shares the completed work with the team. For each question, record your prediction, your working, a check that could expose an error, and what you learned. Keep each assumption next to the first line that needs it.

## Start with one image

**First question.** Imagine one image that could be either a 3 or an 8. If the score difference favours 3 by an amount that gives odds of three to one, what fraction of the total probability belongs to 3? Use equally sized shares to check your reasoning. Then replace those odds by a positive symbol and see whether the same argument works.

Suppose two possible digit classes receive scores $u$ and $v$. You want positive probabilities summing to one, and you choose their odds to be `exp(u − v)`. If the same constant is added to both scores, what information about the image has changed?

1. Call the first probability $p$. Express the odds using only $p$. Solve your equation on paper.
2. Check your expression by exchanging the two class names, then by giving them equal scores. Can you predict the outcome before doing the algebra?
3. Give each of ten classes a score. Can you choose one denominator so that all ten probabilities sum to one and every pair has the required odds?
4. If the true label is $y$, write the negative log of the probability assigned to $y$. Can you evaluate that expression after subtracting the largest score, even when the probability itself would underflow?

The exponential odds are a modelling choice. Normalisation alone could describe many probability models. In your notebook, mark the line where the choice enters.

## Build the shared problem

Recommended starting convention for the team to ratify: append a constant feature for the intercept and include its coefficients in the squared penalty. This keeps the uniqueness argument applicable to the entire parameter matrix. If using a separate unpenalised intercept, examine the common shift of all class intercepts before claiming uniqueness.

- **A1 · Define the objective.** Give the shapes of one image vector, the class-weight matrix, one score vector and the training matrix. Using the loss you just obtained, write a mean over images and add one squared penalty with a positive coefficient. Underline the parameters over which you minimise. Set aside the test labels for final evaluation.
- **A2 · Share the objective.** Imagine two devices holding different numbers of images. Circle one image on each device. Expand a weighted sum of the two local mean losses. What weights give the two circled images the same coefficient as every other training image? Where does the regulariser appear when each client includes it locally?
- **A3 · Differentiate in one direction.** Choose a perturbation matrix the same shape as the weights. Treat the loss along this line as a scalar function. Identify its first derivative with an inner product. Check the gradient's shape before expanding the second derivative. Can you read the second derivative of the data term as the variance of possible changes in class score under the model's current probabilities?
- **A4 · Study curvature.** Which perturbations give every class the same score change? What happens to the data loss along such a line? Revisit it after adding the penalty. Distinguish existence of a minimiser, uniqueness, and an upper bound on curvature. State where each argument uses the penalty or the data matrix.
- **A5–A7 · Plan validation, convergence and failure.** Specify a directional central-difference check in float64, then list the conventions a small library reference must match (mean versus sum, penalty scaling, intercept). On a one-dimensional quadratic, find which step sizes lead to monotone parameter motion, alternating convergence, or instability. When transferring your argument to softmax, distinguish a sufficient global step-size guarantee from an observed failure threshold. A high-accuracy numerical reference is an estimate of the optimum.

## Choose one interpretation to investigate

**Can two models predict the same digits yet differ in how confidently we can certify that they have minimised the pooled objective?** Your contribution could be to use one certificate across three update rules and account for its evaluation cost. Begin with the ordinary weak-duality inequality. Draw the order of a feasible dual value, the optimal primal value and the current primal value on a number line. Which two are computable? Which distance can those two bound? A large upper bound alone cannot establish a positive error floor.

Before adopting a particular dual, match the sign convention, mean/sum scaling and intercept treatment to your objective. Check every proposed dual point against its constraints. Evaluate the certificate at common checkpoints. If it requires a pass over all training data or a server reduction, record that work. For a simpler starting diagnostic, investigate what strong convexity lets you bound from the full gradient norm.

Read Yu, Huang and Lin, section 4.1 and equations (38)–(39), for the established maximum-entropy dual. Read Dünner et al. for prior work on algorithm-independent certificates. Applying a known certificate to this comparison is a project question. A claim of a new theorem would require a separate literature check.

- [Yu, Huang and Lin · Dual Coordinate Descent Methods for Logistic Regression and Maximum Entropy Models](https://www.csie.ntu.edu.tw/~cjlin/papers/maxent_dual.pdf)
- [Dünner et al. · Primal-Dual Rates and Certificates](https://proceedings.mlr.press/v48/dunner16.html)
- [McMahan et al. · Communication-Efficient Learning of Deep Networks from Decentralized Data](https://proceedings.mlr.press/v54/mcmahan17a.html)

## Hand the other members an experiment they can audit

- **Member B, mini-batch SGD.** Agree on the same pooled training loss, regularisation and stopping tolerance. Count individual example gradients processed. Pair method comparisons on the same partition seeds and report spread across independent repeats. Points along a single training curve are dependent.
- **Member C, FedAvg.** Start all clients at the same weights. With every client participating, full local gradients, common step size, sample-count weights and exactly one local step, compare one aggregated update against Member A's pooled update. This is the first mathematical consistency check, including under label skew. Next allow a second local step and identify exactly where the two calculations cease to use the same weights for gradient evaluation.
- **Client-count study.** Hold the pooled MNIST training set and evaluation set fixed. Sweep at least five client counts spanning 10–100. Pair IID and label-skew conditions at each count and record client sizes and label proportions. Test whether changing the client count also changes the realised skew. Keep local steps distinct from local epochs. Use torchvision or Keras for ingestion and basic NumPy operations for the solvers.
- **Communication.** A pooled GD or SGD update has no client exchange after pooling. For accuracy against communication rounds, explicitly simulate synchronous distributed equivalents: broadcast a common model and reduce full gradients for GD or gradients of the chosen global mini-batch for SGD. State the batch sampling and weighting. Compare with one FedAvg broadcast and return after several local steps. Also compare accuracy at equal example-gradient budgets and state whether checkpoint traffic is included.
- **Hardware.** Start on paper. If the model has `P` parameters, how much storage is needed for a dense Hessian versus a single Hessian-vector product output? What other arrays must be live to compute that product? Count model payloads from the participating clients, distinguishing per-client unicast from a shared broadcast. Later, time matrix operations at the same precision and thread count. Single-machine timings and modelled network transfer answer different questions.

**Handoff after Member A finishes.** Keep the two-class solution, ten-class objective and client-weight argument in your working notes as you proceed to the gradient, curvature, GD convergence, baseline validation and failure case. Share the completed work together. C can then check A's derivation, A can check B's, and B can check C's.
