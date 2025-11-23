# Logistic Regression from Scratch - Interactive Notebook Version
# This file can be converted to Jupyter notebook or run as a Python script

"""
CELL 1: Introduction and Imports
"""
# Import necessary libraries
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("All libraries imported successfully!")
print(f"NumPy version: {np.__version__}")

"""
CELL 2: Logistic Regression Class Implementation
"""
class LogisticRegressionFromScratch:
    """Complete Logistic Regression implementation using NumPy"""
    
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.losses = []
    
    def sigmoid(self, z):
        """Sigmoid activation: σ(z) = 1 / (1 + e^(-z))"""
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def binary_cross_entropy(self, y_true, y_pred):
        """Binary Cross-Entropy Loss"""
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        n_samples = len(y_true)
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss
    
    def fit(self, X, y, verbose=True):
        """Train the model using gradient descent"""
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for iteration in range(self.n_iterations):
            # Forward pass
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self.sigmoid(linear_model)
            
            # Compute loss
            loss = self.binary_cross_entropy(y, y_pred)
            self.losses.append(loss)
            
            # Backward pass (gradients)
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            if verbose and (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1}/{self.n_iterations}, Loss: {loss:.4f}")
    
    def predict_proba(self, X):
        """Predict probabilities"""
        linear_model = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_model)
    
    def predict(self, X, threshold=0.5):
        """Predict binary labels"""
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)

print("LogisticRegressionFromScratch class defined!")

"""
CELL 3: Generate Synthetic Dataset
"""
# Generate synthetic binary classification data
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=8,
    n_redundant=2,
    n_classes=2,
    random_state=42
)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("Dataset Generated:")
print(f"  Training samples: {X_train.shape[0]}")
print(f"  Testing samples:  {X_test.shape[0]}")
print(f"  Number of features: {X_train.shape[1]}")
print(f"  Class distribution (train): {np.bincount(y_train)}")
print(f"  Class distribution (test):  {np.bincount(y_test)}")

"""
CELL 4: Visualize Sample Data
"""
# Visualize first two features
plt.figure(figsize=(10, 6))
plt.scatter(X_train[y_train==0, 0], X_train[y_train==0, 1], 
           c='blue', label='Class 0', alpha=0.6, edgecolors='k')
plt.scatter(X_train[y_train==1, 0], X_train[y_train==1, 1], 
           c='red', label='Class 1', alpha=0.6, edgecolors='k')
plt.xlabel('Feature 1', fontsize=12)
plt.ylabel('Feature 2', fontsize=12)
plt.title('Training Data Visualization (First 2 Features)', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('data_visualization.png', dpi=300, bbox_inches='tight')
plt.show()

"""
CELL 5: Train Custom Logistic Regression
"""
print("\n" + "="*70)
print("TRAINING CUSTOM LOGISTIC REGRESSION MODEL")
print("="*70)

custom_model = LogisticRegressionFromScratch(learning_rate=0.01, n_iterations=1000)
custom_model.fit(X_train, y_train, verbose=True)

print("\nTraining completed!")
print(f"Final loss: {custom_model.losses[-1]:.4f}")
print(f"Learned weights shape: {custom_model.weights.shape}")
print(f"Learned bias: {custom_model.bias:.4f}")

"""
CELL 6: Visualize Training Loss
"""
plt.figure(figsize=(12, 6))

# Full loss curve
plt.subplot(1, 2, 1)
plt.plot(custom_model.losses, linewidth=2, color='#2E86AB')
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('Binary Cross-Entropy Loss', fontsize=12)
plt.title('Training Loss Curve - Full', fontsize=13, fontweight='bold')
plt.grid(True, alpha=0.3)

# Loss curve after iteration 100
plt.subplot(1, 2, 2)
plt.plot(range(100, len(custom_model.losses)), custom_model.losses[100:], 
         linewidth=2, color='#A23B72')
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('Binary Cross-Entropy Loss', fontsize=12)
plt.title('Training Loss Curve - After Iteration 100', fontsize=13, fontweight='bold')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('loss_curves.png', dpi=300, bbox_inches='tight')
plt.show()

"""
CELL 7: Make Predictions and Evaluate
"""
# Predictions
y_pred_custom = custom_model.predict(X_test)
y_pred_proba = custom_model.predict_proba(X_test)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred_custom)
precision = precision_score(y_test, y_pred_custom)
recall = recall_score(y_test, y_pred_custom)

print("\n" + "="*70)
print("CUSTOM MODEL PERFORMANCE METRICS")
print("="*70)
print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")

"""
CELL 8: Confusion Matrix Visualization
"""
cm = confusion_matrix(y_test, y_pred_custom)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Class 0', 'Class 1'],
            yticklabels=['Class 0', 'Class 1'])
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title('Confusion Matrix - Custom Implementation', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix_custom.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nConfusion Matrix:")
print(cm)
print(f"\nTrue Negatives:  {cm[0,0]}")
print(f"False Positives: {cm[0,1]}")
print(f"False Negatives: {cm[1,0]}")
print(f"True Positives:  {cm[1,1]}")

"""
CELL 9: Train sklearn Model for Comparison
"""
print("\n" + "="*70)
print("TRAINING SKLEARN LOGISTIC REGRESSION MODEL")
print("="*70)

sklearn_model = LogisticRegression(max_iter=1000, random_state=42)
sklearn_model.fit(X_train, y_train)
y_pred_sklearn = sklearn_model.predict(X_test)

# Calculate metrics
sklearn_accuracy = accuracy_score(y_test, y_pred_sklearn)
sklearn_precision = precision_score(y_test, y_pred_sklearn)
sklearn_recall = recall_score(y_test, y_pred_sklearn)

print("\nSKLEARN MODEL PERFORMANCE METRICS")
print("="*70)
print(f"Accuracy:  {sklearn_accuracy:.4f} ({sklearn_accuracy*100:.2f}%)")
print(f"Precision: {sklearn_precision:.4f} ({sklearn_precision*100:.2f}%)")
print(f"Recall:    {sklearn_recall:.4f} ({sklearn_recall*100:.2f}%)")

"""
CELL 10: Side-by-Side Comparison
"""
metrics_comparison = {
    'Metric': ['Accuracy', 'Precision', 'Recall'],
    'Custom': [accuracy, precision, recall],
    'Sklearn': [sklearn_accuracy, sklearn_precision, sklearn_recall]
}

# Create comparison visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Bar chart comparison
x = np.arange(len(metrics_comparison['Metric']))
width = 0.35

bars1 = ax1.bar(x - width/2, metrics_comparison['Custom'], width, 
                label='Custom', color='#2E86AB', alpha=0.8)
bars2 = ax1.bar(x + width/2, metrics_comparison['Sklearn'], width, 
                label='Sklearn', color='#A23B72', alpha=0.8)

ax1.set_xlabel('Metrics', fontsize=12)
ax1.set_ylabel('Score', fontsize=12)
ax1.set_title('Performance Comparison', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(metrics_comparison['Metric'])
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim([0.85, 1.0])

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)

# Difference chart
differences = [abs(c - s) for c, s in zip(metrics_comparison['Custom'], 
                                           metrics_comparison['Sklearn'])]
bars3 = ax2.bar(metrics_comparison['Metric'], differences, 
                color='#F18F01', alpha=0.8)
ax2.set_xlabel('Metrics', fontsize=12)
ax2.set_ylabel('Absolute Difference', fontsize=12)
ax2.set_title('Performance Difference (|Custom - Sklearn|)', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')

# Add value labels
for bar in bars3:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.4f}',
            ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

"""
CELL 11: Detailed Comparison Table
"""
print("\n" + "="*70)
print("DETAILED PERFORMANCE COMPARISON")
print("="*70)
print(f"{'Metric':<15} {'Custom':<15} {'Sklearn':<15} {'Difference':<15}")
print("-"*70)

for i, metric_name in enumerate(metrics_comparison['Metric']):
    custom_val = metrics_comparison['Custom'][i]
    sklearn_val = metrics_comparison['Sklearn'][i]
    diff = abs(custom_val - sklearn_val)
    print(f"{metric_name:<15} {custom_val:<15.4f} {sklearn_val:<15.4f} {diff:<15.4f}")

avg_diff = np.mean(differences)
print("-"*70)
print(f"Average Difference: {avg_diff:.4f} ({avg_diff*100:.2f}%)")

"""
CELL 12: Analyze Probability Predictions
"""
# Compare probability distributions
custom_proba = custom_model.predict_proba(X_test)
sklearn_proba = sklearn_model.predict_proba(X_test)[:, 1]  # Probability of class 1

plt.figure(figsize=(14, 5))

# Custom model probabilities
plt.subplot(1, 3, 1)
plt.hist(custom_proba[y_test==0], bins=30, alpha=0.7, label='Class 0', color='blue')
plt.hist(custom_proba[y_test==1], bins=30, alpha=0.7, label='Class 1', color='red')
plt.xlabel('Predicted Probability', fontsize=11)
plt.ylabel('Frequency', fontsize=11)
plt.title('Custom Model - Probability Distribution', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# Sklearn model probabilities
plt.subplot(1, 3, 2)
plt.hist(sklearn_proba[y_test==0], bins=30, alpha=0.7, label='Class 0', color='blue')
plt.hist(sklearn_proba[y_test==1], bins=30, alpha=0.7, label='Class 1', color='red')
plt.xlabel('Predicted Probability', fontsize=11)
plt.ylabel('Frequency', fontsize=11)
plt.title('Sklearn Model - Probability Distribution', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# Probability comparison scatter
plt.subplot(1, 3, 3)
plt.scatter(custom_proba, sklearn_proba, alpha=0.5, c=y_test, cmap='RdYlBu', edgecolors='k')
plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Perfect Agreement')
plt.xlabel('Custom Model Probability', fontsize=11)
plt.ylabel('Sklearn Model Probability', fontsize=11)
plt.title('Probability Predictions Comparison', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.colorbar(label='True Label')

plt.tight_layout()
plt.savefig('probability_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

"""
CELL 13: Final Summary
"""
print("\n" + "="*70)
print("PROJECT COMPLETION SUMMARY")
print("="*70)
print("\n✓ Task 1: Synthetic dataset generated (1000 samples, 10 features)")
print("✓ Task 2: Sigmoid activation and Binary Cross-Entropy implemented")
print("✓ Task 3: Full Logistic Regression model with Gradient Descent created")
print("✓ Task 4: Custom model trained and evaluated successfully")
print("✓ Task 5: Sklearn model comparison completed")
print("\nFINAL RESULTS:")
print(f"  • Custom model achieves {accuracy*100:.2f}% accuracy")
print(f"  • Performance within {avg_diff*100:.2f}% of sklearn")
print(f"  • Model converged in {len(custom_model.losses)} iterations")
print(f"  • Final training loss: {custom_model.losses[-1]:.4f}")
print("\n🎉 All project requirements successfully completed!")
print("="*70)

"""
CELL 14: Export Results Summary
"""
# Create summary dictionary
results_summary = {
    'Dataset': {
        'Total Samples': 1000,
        'Training Samples': len(X_train),
        'Testing Samples': len(X_test),
        'Features': X_train.shape[1]
    },
    'Custom Model': {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'Final Loss': custom_model.losses[-1],
        'Iterations': len(custom_model.losses)
    },
    'Sklearn Model': {
        'Accuracy': sklearn_accuracy,
        'Precision': sklearn_precision,
        'Recall': sklearn_recall
    },
    'Comparison': {
        'Accuracy Difference': abs(accuracy - sklearn_accuracy),
        'Precision Difference': abs(precision - sklearn_precision),
        'Recall Difference': abs(recall - sklearn_recall),
        'Average Difference': avg_diff
    }
}

print("\nResults Summary (can be exported to JSON):")
import json
print(json.dumps(results_summary, indent=2))

print("\n✅ All visualizations saved:")
print("  - data_visualization.png")
print("  - loss_curves.png")
print("  - confusion_matrix_custom.png")
print("  - model_comparison.png")
print("  - probability_analysis.png")
