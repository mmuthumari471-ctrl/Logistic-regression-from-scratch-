# Logistic Regression from Scratch - Binary Classification

A complete implementation of Logistic Regression for binary classification using only NumPy, with comparison to scikit-learn's implementation.

## 📋 Project Overview

This project implements the core mechanics of Logistic Regression from scratch, focusing on:
- **Sigmoid activation function** for probability predictions
- **Binary Cross-Entropy (Log Loss)** as the cost function
- **Gradient Descent optimization** for finding optimal weights
- **Performance evaluation** with multiple metrics

## 🎯 Project Objectives

1. Generate a synthetic binary classification dataset
2. Implement Sigmoid activation and Binary Cross-Entropy loss
3. Build a complete Logistic Regression model with Gradient Descent
4. Train and evaluate the custom implementation
5. Compare performance with scikit-learn's implementation

## 📁 Project Structure

```
logistic-regression-project/
│
├── logistic_regression.py    # Main implementation file
├── README.md                  # Project documentation
├── requirements.txt           # Python dependencies
├── loss_curve.png            # Generated training loss visualization
└── project_summary.md        # Detailed project explanation
```

## 🚀 Getting Started

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

### Running the Project

Execute the main script:

```bash
python logistic_regression.py
```

## 📊 Expected Output

The script will:

1. **Generate Dataset**: Create 1000 synthetic samples with 10 features
2. **Train Custom Model**: Run 1000 iterations of gradient descent
3. **Evaluate Performance**: Calculate Accuracy, Precision, and Recall
4. **Compare with sklearn**: Show performance differences
5. **Generate Visualization**: Save training loss curve as PNG

### Sample Output

```
======================================================================
LOGISTIC REGRESSION FROM SCRATCH - BINARY CLASSIFICATION
======================================================================

[Task 1] Generating synthetic binary classification dataset...
Training samples: 700
Testing samples:  300
Number of features: 10

[Task 2-3] Training Logistic Regression from scratch...
----------------------------------------------------------------------
Iteration 100/1000, Loss: 0.4523
Iteration 200/1000, Loss: 0.3845
...

[Task 4] Evaluating custom implementation...

Custom Implementation Performance Metrics:
==================================================
Accuracy:  0.9100
Precision: 0.8950
Recall:    0.9200

[Task 5] Training sklearn Logistic Regression for comparison...

Sklearn Implementation Performance Metrics:
==================================================
Accuracy:  0.9133
Precision: 0.9000
Recall:    0.9250

======================================================================
PERFORMANCE COMPARISON
======================================================================
Metric          Custom          Sklearn         Difference     
----------------------------------------------------------------------
Accuracy        0.9100          0.9133          0.0033        
Precision       0.8950          0.9000          0.0050        
Recall          0.9200          0.9250          0.0050        
```

## 🧮 Mathematical Background

### Sigmoid Function

The sigmoid function maps any real value to the range [0, 1]:

```
σ(z) = 1 / (1 + e^(-z))
```

### Binary Cross-Entropy Loss

Measures the difference between predicted probabilities and true labels:

```
Loss = -1/n Σ [y_i * log(ŷ_i) + (1 - y_i) * log(1 - ŷ_i)]
```

### Gradient Descent Update Rule

Parameters are updated iteratively:

```
w = w - α * ∂L/∂w
b = b - α * ∂L/∂b
```

where α is the learning rate.

## 📈 Performance Metrics

- **Accuracy**: Overall correctness of predictions
- **Precision**: Proportion of positive predictions that are correct
- **Recall**: Proportion of actual positives correctly identified

## 🔧 Hyperparameters

The model uses the following hyperparameters (tunable):

- `learning_rate`: 0.01 (controls step size in gradient descent)
- `n_iterations`: 1000 (number of training epochs)
- `threshold`: 0.5 (decision boundary for classification)

## 💡 Key Implementation Details

### Custom Class: `LogisticRegressionFromScratch`

**Methods:**
- `sigmoid()`: Activation function
- `binary_cross_entropy()`: Loss calculation
- `fit()`: Training with gradient descent
- `predict_proba()`: Probability predictions
- `predict()`: Binary class predictions

### Data Generation

Uses `sklearn.datasets.make_classification` with:
- 1000 samples
- 10 features (8 informative, 2 redundant)
- 70/30 train/test split

## 🎓 Learning Outcomes

This project demonstrates:

1. **Mathematical foundations** of logistic regression
2. **Gradient descent optimization** from first principles
3. **NumPy operations** for efficient computation
4. **Model evaluation** with standard metrics
5. **Comparison techniques** to validate implementations

## 📝 Notes

- The custom implementation achieves performance within ~0.5% of scikit-learn
- Small differences are due to solver choice and regularization
- Training loss should decrease monotonically (check loss_curve.png)
- Convergence can be improved by tuning learning rate and iterations

## 🛠️ Troubleshooting

**Issue: Model not converging**
- Solution: Reduce learning rate or increase iterations

**Issue: Overflow warnings**
- Solution: Values are clipped in sigmoid function to prevent this

**Issue: Poor performance**
- Solution: Check data quality, increase iterations, or adjust learning rate

## 📚 References

- Logistic Regression: [scikit-learn documentation](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
- Gradient Descent: [Stanford CS229 Notes](http://cs229.stanford.edu/)
- Binary Classification Metrics: [Wikipedia](https://en.wikipedia.org/wiki/Precision_and_recall)

## 📄 License

This project is open source and available for educational purposes.

## 👤 Author

Created as a machine learning educational project demonstrating logistic regression implementation from scratch.

---

**Note**: This implementation is for educational purposes. For production use, consider scikit-learn or other optimized libraries.
