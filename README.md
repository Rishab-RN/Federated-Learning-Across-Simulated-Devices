# Federated Learning Across Simulated Devices

### A Mathematical and Experimental Comparison of Centralised Gradient Descent, Mini-Batch SGD, and Federated Averaging (FedAvg)

## Overview

### Run the centralised GD baseline

From this repository directory, install dependencies with `python -m pip install -r requirements.txt`.
The bundled offline pilot needs only NumPy. Run a numerical and scikit-learn check with
`python -m unittest discover -s tests -v`.

```bash
python baseline.py --archive examples/mnist-pilot-100-10.npz --steps 10000 --tolerance 1e-6 --output results/pilot
python baseline.py --train-size 2000 --steps 100 --output results/subset
```

The first command uses 100 real training images and 10 test images from
[the Make Your Own Neural Network MNIST examples](https://github.com/makeyourownneuralnetwork/makeyourownneuralnetwork/tree/master/mnist_dataset).
The archive preserves CSV row order and uint8 pixels. Source blobs for train and test respectively:
`76f1588cb2a499d76a2eee35acfbcf6b26eb4647` and `2eb1befad4869b1b824d9158df4e0f273fd86097`.
It is a small correctness check. The second command loads official MNIST via torchvision,
with a seeded training subset and the official test split. Omit `--train-size` for full training.
An existing Keras-format MNIST archive also works with `--archive`.

Each command needs a new output directory. It saves training indices, final weights,
per-step loss and gradient norm, and a JSON summary including the stopping reason.
The solver uses float64, a penalised bias and average cross-entropy plus half the
penalty coefficient times the squared weight norm. The terminal gradient check is counted
as a full pass. Pooled training uses zero network rounds.

### Download MNIST and generate the gradient descent comparison

From the repository root on Windows, download the same archive used by Keras:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz' -OutFile data/mnist.npz
Get-FileHash data/mnist.npz -Algorithm SHA256
```

Expected SHA-256: `731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1`.
The full archive has 60,000 train and 10,000 test images. The bundled pilot is separate.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python gradient_descent_study.py --archive examples/mnist-pilot-100-10.npz --clients 10 --reference-steps 40000 --output results/pilot-analysis
python gradient_descent_study.py --archive data/mnist.npz --clients 10 --output results/full-gd
```

Use new output directories. The second command uses all training images; for a shorter preliminary run add
`--train-size 2000`. Reference solves run once per penalty. Increase `--reference-steps` for tighter references
if the CSV reports `converged=False`. Use `--sweep` with no additional penalties to run just the primary penalty.
The default L2 penalty is 0.01. Test accuracy is a reporting metric; choose settings independently of the test set.

* `rounds.csv`, `accuracy_rounds.png`: full-participation synchronous GD, including the untrained round zero.
  Every client evaluates at identical weights. Gradients are weighted by image count; this reproduces pooled GD.
  A round counts one unicast model per client down and an equal-size gradient per client up.
  The simulated training time excludes evaluation and network latency. Checkpoints use a pooled evaluator;
  evaluator gradient work is listed separately and incurs no simulated training traffic.
* `regularisation.csv`: certified lower/upper Hessian bounds, conservative condition-number bound, local top
  eigenvalue estimate and residual, reference convergence, and entropy dual certificate. With current probabilities
  as the dual point, the gap equals the squared full-gradient norm divided by twice the penalty in exact arithmetic.
* `timing.csv`, `time_size.png`: median and quartiles from seven calls after warm-up at each of five sample counts
  with fixed feature/class counts. The manifest records a fitted log–log slope and the actual thread pools.
* `step_stress.csv`: shared bias direction under a conservative step and an unstable step. Compare measured and
  predicted mean bias. `indices.npz` records training selection and client indices within that selection.

For the final comparison use the same training selection, partition, test set, penalty and initial weights.
Pass `--client-grid` to measure both split types at all five client counts in one run; references and
timings are computed once. Each additional configuration saves its client indices and round weights.
Use the same checkpoint schedule, seed list and tuning budget. Record held-out accuracy and pooled loss against
rounds, example gradients, bytes and time. Run the client grid 10, 25, 50, 75 and 100 under both IID-style
and label-skew partitions. Report spread across seeds. The reference GD curve should agree across partitions
up to roundoff, although transmitted bytes and simulator timings can differ.

| Method | Training work per update or round (dense) | Unicast training payload |
| --- | --- | --- |
| Pooled GD | O(n d C) per update | Zero after pooling |
| Synchronous full GD | O(n d C) across all clients per round | 2 m d C s bytes |
| Pooled mini-batch SGD | O(b d C) per update | Zero after pooling; count actual participating clients for its distributed equivalent |
| FedAvg, K local mini-batch steps | O(m K b d C) across participating clients per round | 2 m d C s bytes |

Here m counts participating clients, b examples per batch, s bytes per scalar and d includes bias.
With full local gradients FedAvg work is O(K d C times the sum of participating client sizes).
A full GD pass needs O(n d + n C + d C) memory; mini-batch score buffers scale with b instead of n.
Client copies and stored local models add memory in a simulator. A centralised iteration alone is never a network round.

This project investigates and compares three optimization approaches for machine learning: **Centralised Gradient Descent (GD), Mini-Batch Stochastic Gradient Descent (SGD), and Federated Averaging (FedAvg)**.

The objective is to understand how these algorithms behave when training a machine learning model on centralized data versus data distributed across multiple simulated devices.

Using the MNIST handwritten digit classification dataset, we implement and evaluate the three optimization methods under different data distributions, client configurations, and local training settings.

Particular attention is given to the effects of non-IID data distributions, communication overhead, convergence behaviour, and the scalability of federated learning as the number of clients increases.

The core implementation is developed from scratch using **NumPy**, with machine learning libraries used only for validation and comparison on smaller test cases.

## Objectives

- Implement Centralised Gradient Descent, Mini-Batch SGD, and FedAvg.
- Develop a common mathematical framework for comparing all three methods.
- Implement a Softmax Regression model with L2 regularization.
- Simulate distributed training across 10–100 clients.
- Investigate the impact of IID and non-IID data distributions.
- Analyse the influence of local training steps and client participation.
- Compare model accuracy against communication rounds and gradient evaluations.
- Evaluate computational complexity, memory requirements, and communication costs.
- Validate theoretical results through controlled experiments and mathematical tests.
- Investigate failure cases and explain their behaviour mathematically.

## Algorithms in the project plan

### 1. Centralised Gradient Descent (GD)

Centralised Gradient Descent computes the gradient using the complete training dataset at every iteration and updates the model parameters using the calculated gradient.

It serves as the centralized optimization baseline for evaluating the other approaches.

### 2. Mini-Batch Stochastic Gradient Descent (SGD)

Mini-Batch SGD updates model parameters using gradients computed from smaller subsets of the training data.

The implementation investigates:
- Mini-batch sampling with and without replacement.
- Constant and decreasing learning-rate schedules.
- Gradient estimator unbiasedness.
- Gradient variance and batch-size effects.
- Convergence behaviour and the stochastic noise floor.

### 3. Federated Averaging (FedAvg)

FedAvg simulates a distributed learning environment in which multiple clients independently train local models without sharing their raw training data.

The process consists of:
1. A central server distributes the current global model to participating clients.
2. Each client performs a specified number of local optimization steps.
3. Clients send their updated model parameters to the server.
4. The server aggregates the received models using weighted averaging.
5. The updated global model is distributed for the next communication round.

The implementation investigates local training steps, client participation, client data heterogeneity, and communication overhead.

## Dataset

**MNIST Handwritten Digit Classification**

| Property | Description |
|---|---|
| Dataset | MNIST |
| Training samples | 60,000 |
| Testing samples | 10,000 |
| Image dimensions | 28 × 28 |
| Input features | 784 |
| Number of classes | 10 |
| Task | Multi-class classification |
| Data loading | torchvision or Keras |

The images are normalized and converted into NumPy arrays for the core implementations.

The training dataset is partitioned across simulated clients to construct centralized and federated training environments.

## Experimental Configuration

### Client Simulation

The federated learning environment simulates multiple independent devices.

- Number of clients: 10–100.
- IID distribution: Samples are distributed randomly across clients.
- Non-IID distribution: Clients receive heterogeneous class distributions.
- Dirichlet label distribution and class-based shard partitioning.
- Unequal client dataset sizes.
- Full and partial client participation.

### Experimental Parameters

The experiments investigate the influence of:

- Number of clients (N).
- Number of local training steps (K).
- Mini-batch size.
- Learning rate.
- Regularization strength (λ).
- Client participation fraction.
- IID versus non-IID data distributions.
- Numerical precision (float32 versus float64).

The final configurations and parameter values will be documented in `DECISIONS.md`.

## Evaluation Metrics

All methods are evaluated using a common logging and measurement framework.

| Metric | Purpose |
|---|---|
| Test Accuracy | Classification performance |
| Training Objective | Optimization progress |
| Suboptimality | Difference from reference optimal objective |
| Communication Rounds | Distributed training efficiency |
| Gradient Evaluations | Computational fairness |
| Communication Cost | Number of transmitted parameters and bytes |
| Wall-Clock Time | Runtime performance |
| Memory Complexity | Storage requirements |
| Confidence Intervals | Statistical reliability across random seeds |

## Planned Experiments

1. **Accuracy vs Communication Rounds:** Compare all three algorithms under IID data distributions.
2. **Non-IID Data Evaluation:** Investigate how increasing data heterogeneity affects FedAvg.
3. **Client Scalability:** Evaluate performance with at least five client counts between 10 and 100.
4. **Local Training Steps:** Study the influence of different values of K on FedAvg.
5. **Batch Size Analysis:** Examine the relationship between mini-batch size, gradient variance, and convergence.
6. **Learning Rate Stability:** Investigate divergence and oscillation when the learning rate exceeds the stability limit.
7. **Computational Complexity:** Measure execution time across different problem sizes and compare fitted log-log slopes against theoretical complexity.
8. **Numerical Precision:** Compare float32 and float64 implementations.
9. **Partial Participation:** Study the effect of sampling only a fraction of clients in each communication round.
10. **Quadratic Sandbox:** Validate the theoretical fixed-point behaviour of FedAvg using synthetic heterogeneous quadratic objectives.

## Mathematical Foundations

The project connects the implementation and experimental results to the mathematical concepts covered in the Mathematical Algorithms for AI syllabus.

| Syllabus Unit | Mathematical Concepts |
|---|---|
| Unit I | Eigenvalues, positive semidefinite matrices, affine iterations, and stability |
| Unit II | Least squares, covariance, variance, and regression-based complexity analysis |
| Unit III | Least Mean Squares (LMS) and its relationship with SGD, spectral theorem |
| Unit IV | Matrix calculus, gradients, Hessians, convexity, and convergence analysis |
| Unit V | Convex optimization, federated learning, duality, and constrained optimization |

The mathematical analysis includes convergence properties, computational complexity, gradient variance, client drift, and the fixed-point behaviour of federated optimization.

## Project Structure

```text
el20-federated/
│
├── README.md
├── requirements.txt
├── make_all.py
├── DECISIONS.md
├── AI_LOG.md
├── CONTRIBUTIONS.md
├── references.bib
│
├── src/
│   ├── data.py
│   ├── partition.py
│   ├── model.py
│   ├── metrics.py
│   ├── gd.py
│   ├── sgd.py
│   ├── fedavg.py
│   ├── timing.py
│   ├── fit.py
│   ├── stats.py
│   └── quadratic_sandbox.py
│
├── experiments/
│
├── tests/
│   ├── test_gradcheck.py
│   ├── test_library_match.py
│   ├── test_fedavg_k1_equals_gd.py
│   ├── test_partition.py
│   ├── test_sgd_unbiased.py
│   └── test_sgd_variance_scaling.py
│
├── results/
├── figures/
│
├── report/
└── slides/
```

## Validation and Testing

Mathematical properties are validated through automated tests.

- Finite-difference gradient verification.
- Comparison with scikit-learn's multinomial logistic regression on a small dataset.
- Verification of FedAvg with one local step and full client participation against centralized GD.
- Validation of client data partitioning.
- Mini-batch gradient unbiasedness testing.
- Gradient variance scaling experiments.
- Reproducibility checks using fixed random seeds.
- Comparison of theoretical and measured convergence behaviour.

## Reproducibility

The project aims to maintain reproducible experimental results through:

- Fixed random seeds.
- Consistent dataset partitions across methods.
- Common evaluation metrics and stopping criteria.
- Version-controlled dependencies.
- Automated experiment execution.
- Automated generation of figures and comparison tables.

The baseline commands above are implemented. The full-study runner, SGD and FedAvg are planned.


## References

1. McMahan, B. et al. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data*. AISTATS 2017.
2. Boyd, S. and Vandenberghe, L. *Convex Optimization*.
3. Bottou, L., Curtis, F. E., and Nocedal, J. (2018). *Optimization Methods for Large-Scale Machine Learning*.
4. Charles, Z. and Konečný, J. *On the Benefits and Risks of Local Updates for Federated Learning*.
5. Mangold, P. et al. (2024). Research on the convergence and fixed-point behaviour of local and federated optimization.

Additional references and verified reading sections are maintained in `references.bib`.

## Project Information

**Course:** AI255TBC – Mathematical Algorithms for AI  
**Institution:** RV College of Engineering    

---

*This repository contains the implementation, mathematical analysis, experiments, and evaluation of centralized and federated optimization methods. Experimental results and conclusions will be added after execution and validation.*
