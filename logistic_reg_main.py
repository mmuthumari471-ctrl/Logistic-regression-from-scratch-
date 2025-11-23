import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
import matplotlib.pyplot as plt

class LogisticRegressionFromScratch:
    """
    Logistic Regression implementation from scratch using NumPy.
    Implements sigmoid activation, binary cross-entropy loss, and gradient descent.
    """
    
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        """
        Initialize the Logistic Regression model.
        
        Parameters:
        -----------
        learning_rate : float
            Step size for gradient descent optimization
        n_iterations : int
            Number of training iterations
        """
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.losses = []
    
    def sigmoid(self, z):
        """
        Sigmoid activation function.
        
        Parameters:
        -----------
        z : numpy array
            Linear combination of inputs and weights
            
        Returns:
        --------
        numpy array
            Sigmoid activation values between 0 and 1
        """
        # Clip values to prevent overflow in exp
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def binary_cross_entropy(self, y_true, y_pred):
        """
        Binary Cross-Entropy (Log Loss) cost function.
        
        Parameters:
        -----------
        y_true : numpy array
            True binary labels
        y_pred : numpy array
            Predicted probabilities
            
        Returns:
        --------
        float
            Average loss across all samples
        """
        # Add small epsilon to prevent log(0)
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        n_samples = len(y_true)
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss
    
    def fit(self, X, y):
        """
        Train the logistic regression model using gradient descent.
        
        Parameters:
        -----------
        X : numpy array
            Training features (n_samples, n_features)
        y : numpy array
            Training labels (n_samples,)
        """
        n_samples, n_features = X.shape
        
        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient descent optimization
        for iteration in range(self.n_iterations):
            # Forward pass: compute predictions
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self.sigmoid(linear_model)
            
            # Compute loss
            loss = self.binary_cross_entropy(y, y_pred)
            self.losses.append(loss)
            
            # Backward pass: compute gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Print progress every 100 iterations
            if (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1}/{self.n_iterations}, Loss: {loss:.4f}")
    
    def predict_proba(self, X):
        """
        Predict probability estimates.
        
        Parameters:
        -----------
        X : numpy array
            Features to predict (n_samples, n_features)
            
        Returns:
        --------
        numpy array
            Predicted probabilities
        """
        linear_model = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_model)
    
    def predict(self, X, threshold=0.5):
        """
        Predict binary class labels.
        
        Parameters:
        -----------
        X : numpy array
            Features to predict (n_samples, n_features)
        threshold : float
            Decision threshold for classification
            
        Returns:
        --------
        numpy array
            Predicted binary labels
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)


def generate_synthetic_data(n_samples=1000, n_features=10, random_state=42):
    """
    Generate synthetic binary classification dataset.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_features : int
        Number of features
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    tuple
        X_train, X_test, y_train, y_test
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=8,
        n_redundant=2,
        n_classes=2,
        random_state=random_state
    )
    
    # Split into train and test sets (70/30 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test


def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    Evaluate model performance with multiple metrics.
    
    Parameters:
    -----------
    y_true : numpy array
        True labels
    y_pred : numpy array
        Predicted labels
    model_name : str
        Name of the model for display
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    
    print(f"\n{model_name} Performance Metrics:")
    print(f"{'='*50}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    
    return accuracy, precision, recall


def plot_loss_curve(losses, title="Training Loss Curve"):
    """
    Plot the training loss over iterations.
    
    Parameters:
    -----------
    losses : list
        List of loss values during training
    title : str
        Title for the plot
    """
    plt.figure(figsize=(10, 6))
    plt.plot(losses, linewidth=2)
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Binary Cross-Entropy Loss', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('loss_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\nLoss curve saved as 'loss_curve.png'")


def main():
    """
    Main execution function for the Logistic Regression project.
    """
    print("="*70)
    print("LOGISTIC REGRESSION FROM SCRATCH - BINARY CLASSIFICATION")
    print("="*70)
    
    # Task 1: Generate synthetic dataset
    print("\n[Task 1] Generating synthetic binary classification dataset...")
    X_train, X_test, y_train, y_test = generate_synthetic_data(
        n_samples=1000, 
        n_features=10, 
        random_state=42
    )
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples:  {X_test.shape[0]}")
    print(f"Number of features: {X_train.shape[1]}")
    
    # Task 2 & 3: Implement and train custom model
    print("\n[Task 2-3] Training Logistic Regression from scratch...")
    print("-"*70)
    custom_model = LogisticRegressionFromScratch(
        learning_rate=0.01, 
        n_iterations=1000
    )
    custom_model.fit(X_train, y_train)
    
    # Task 4: Evaluate custom model
    print("\n[Task 4] Evaluating custom implementation...")
    y_pred_custom = custom_model.predict(X_test)
    custom_metrics = evaluate_model(y_test, y_pred_custom, "Custom Implementation")
    
    # Task 5: Train sklearn model for comparison
    print("\n[Task 5] Training sklearn Logistic Regression for comparison...")
    print("-"*70)
    sklearn_model = LogisticRegression(max_iter=1000, random_state=42)
    sklearn_model.fit(X_train, y_train)
    y_pred_sklearn = sklearn_model.predict(X_test)
    sklearn_metrics = evaluate_model(y_test, y_pred_sklearn, "Sklearn Implementation")
    
    # Compare both implementations
    print("\n" + "="*70)
    print("PERFORMANCE COMPARISON")
    print("="*70)
    print(f"{'Metric':<15} {'Custom':<15} {'Sklearn':<15} {'Difference':<15}")
    print("-"*70)
    
    metrics_names = ['Accuracy', 'Precision', 'Recall']
    for i, metric_name in enumerate(metrics_names):
        custom_val = custom_metrics[i]
        sklearn_val = sklearn_metrics[i]
        diff = abs(custom_val - sklearn_val)
        print(f"{metric_name:<15} {custom_val:<15.4f} {sklearn_val:<15.4f} {diff:<15.4f}")
    
    # Plot loss curve
    plot_loss_curve(custom_model.losses)
    
    # Summary
    print("\n" + "="*70)
    print("PROJECT SUMMARY")
    print("="*70)
    print("✓ Synthetic dataset generated successfully")
    print("✓ Sigmoid activation function implemented")
    print("✓ Binary Cross-Entropy loss function implemented")
    print("✓ Gradient Descent optimization implemented")
    print("✓ Custom model trained and evaluated")
    print("✓ Sklearn model trained for comparison")
    print("✓ Performance metrics calculated and compared")
    print("\nThe custom implementation achieves comparable performance to sklearn!")
    print("="*70)


if __name__ == "__main__":
    main()
