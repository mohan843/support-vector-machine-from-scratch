# Support Vector Machine from Scratch

A dependency-free binary classifier that trains a linear Support Vector Machine with hinge-loss subgradient descent. The project exposes margins, predictions, configurable regularization, sample data, a CLI, and unit tests.

## Overview

A Support Vector Machine separates classes by finding a decision boundary with a large margin. This implementation shows how the hinge-loss objective and L2 regularization translate into an iterative optimizer without hiding the algorithm behind a machine-learning library.

## Problem statement

Classify linearly separable numeric observations into two classes and expose the learned decision function for inspection.

## Features

- Linear SVM with hinge-loss subgradients.
- L2 regularization and configurable learning rate.
- Deterministic training with no random initialization.
- Decision scores and labels in `{-1, 1}`.
- CSV input, training-accuracy CLI, sample data, and unit tests.

## Technology stack

- Python 3.10+
- Supervised machine learning
- Maximum-margin classification
- Hinge loss and subgradient descent
- Python `csv`, `math`, and `argparse`

## Installation

```bash
git clone https://github.com/mohan843/support-vector-machine-from-scratch.git
cd support-vector-machine-from-scratch
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

No third-party dependencies are required.

## Input format

The CSV must contain numeric `x1`, `x2`, and integer `label` columns. Labels must be `1` or `-1`:

```csv
x1,x2,label
2.0,2.5,1
-2.0,-2.5,-1
```

## Execution

```bash
python svm.py data/training.csv --epochs 500
```

## Sample output

```text
Training accuracy: 100.0%
Weights: [0.2554, 0.2124], bias: 0.0100
```

The learned weights depend on the learning rate, regularization, and number of epochs.

## Testing

```bash
python -m unittest discover -s tests -v
```

## How it works

For each training example, the algorithm computes `y * (w·x + b)`. Examples inside the unit margin contribute a hinge-loss gradient. The update also applies the L2 regularization gradient to keep weights controlled. Prediction uses the sign of the decision score.

## Limitations and responsible use

This educational classifier handles binary, linearly separable problems. Feature scaling affects optimization, and the simple sample-by-sample optimizer is slower and less flexible than production implementations. A high training score does not establish performance on unseen data.

## Future improvements

- Add feature standardization and validation metrics.
- Support kernelized SVMs through the kernel trick.
- Add mini-batch and Pegasos optimization.
- Support multiclass one-vs-rest training.
- Add margin plots and cross-validation.
