# Setup Guide - Logistic Regression Project

## Quick Start (5 Minutes)

### Step 1: Create Project Directory

Open VS Code and create a new folder for your project:

```bash
mkdir logistic-regression-project
cd logistic-regression-project
```

### Step 2: Create Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Create Project Files

Create the following files in your project directory:

1. **logistic_regression.py** - Main implementation file
2. **README.md** - Project documentation
3. **requirements.txt** - Dependencies
4. **project_summary.md** - Detailed explanation
5. **logistic_regression_notebook.py** - Interactive version

Copy the content from each artifact into the respective files.

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- numpy (numerical computations)
- scikit-learn (comparison model and dataset generation)
- matplotlib (visualizations)

### Step 5: Run the Project

```bash
python logistic_regression.py
```

Expected output:
- Console output with training progress
- Performance metrics for both models
- Comparison table
- `loss_curve.png` file generated

## VS Code Setup

### Recommended Extensions

1. **Python** (Microsoft)
   - Python language support
   - IntelliSense and debugging

2. **Pylance** (Microsoft)
   - Enhanced Python support
   - Type checking

3. **Jupyter** (Microsoft) - Optional
   - If you want to run the notebook version interactively

### Configure VS Code

1. **Open the folder in VS Code:**
   ```
   File → Open Folder → Select your project folder
   ```

2. **Select Python Interpreter:**
   - Press `Ctrl+Shift+P` (Windows/Linux) or `Cmd+Shift+P` (macOS)
   - Type "Python: Select Interpreter"
   - Choose your virtual environment (venv)

3. **Run the file:**
   - Right-click on `logistic_regression.py`
   - Select "Run Python File in Terminal"
   
   Or simply press `F5` to debug

## Project Structure

```
logistic-regression-project/
│
├── venv/                          # Virtual environment (created by you)
├── logistic_regression.py         # Main implementation
├── logistic_regression_notebook.py # Interactive/notebook version
├── README.md                      # Documentation
├── project_summary.md             # Detailed explanation
├── requirements.txt               # Dependencies
├── SETUP_GUIDE.md                 # This file
│
└── Generated files (after running):
    ├── loss_curve.png            # Training loss visualization
    ├── data_visualization.png    # Data distribution (notebook version)
    ├── confusion_matrix_custom.png
    ├── model_comparison.png
    └── probability_analysis.png
```

## Verification Checklist

After setup, verify everything works:

- [ ] Virtual environment activated
- [ ] Dependencies installed (`pip list` shows numpy, scikit-learn, matplotlib)
- [ ] Can run `python logistic_regression.py` without errors
- [ ] See training progress in console
- [ ] `loss_curve.png` is generated
- [ ] Performance metrics displayed

## Troubleshooting

### Issue: "No module named numpy"
**Solution:** Make sure virtual environment is activated and run:
```bash
pip install -r requirements.txt
```

### Issue: "Python not found"
**Solution:** Install Python 3.7+ from python.org

### Issue: matplotlib errors on macOS
**Solution:** Install with:
```bash
pip install matplotlib
# If issues persist:
brew install python-tk
```

### Issue: Permission denied
**Solution (Linux/macOS):**
```bash
chmod +x logistic_regression.py
```

### Issue: Script runs but no output
**Solution:** Check that you're in the correct directory:
```bash
pwd  # Should show your project directory
```

## Running Different Versions

### Basic Script (Fastest)
```bash
python logistic_regression.py
```

### Interactive Notebook Version
```bash
# Option 1: Run as script
python logistic_regression_notebook.py

# Option 2: Convert to Jupyter Notebook
pip install nbformat
# Then manually create .ipynb file or use an online converter
```

### Debug Mode (VS Code)
1. Set breakpoints by clicking left of line numbers
2. Press `F5` to start debugging
3. Use debug console to inspect variables

## Performance Optimization Tips

### If training is slow:
1. **Reduce iterations:**
   ```python
   custom_model = LogisticRegressionFromScratch(
       learning_rate=0.01, 
       n_iterations=500  # Instead of 1000
   )
   ```

2. **Reduce dataset size:**
   ```python
   X, y = make_classification(
       n_samples=500,  # Instead of 1000
       ...
   )
   ```

3. **Use fewer features:**
   ```python
   X, y = make_classification(
       n_features=5,  # Instead of 10
       ...
   )
   ```

## Advanced Usage

### Experiment with Hyperparameters

Try different learning rates:
```python
for lr in [0.001, 0.01, 0.1]:
    model = LogisticRegressionFromScratch(learning_rate=lr)
    model.fit(X_train, y_train)
    print(f"Learning Rate: {lr}, Final Loss: {model.losses[-1]:.4f}")
```

### Save Model Weights
```python
import pickle

# Save
with open('model_weights.pkl', 'wb') as f:
    pickle.dump({
        'weights': custom_model.weights,
        'bias': custom_model.bias
    }, f)

# Load
with open('model_weights.pkl', 'rb') as f:
    saved = pickle.load(f)
    custom_model.weights = saved['weights']
    custom_model.bias = saved['bias']
```

### Export Results to CSV
```python
import pandas as pd

results_df = pd.DataFrame({
    'True_Label': y_test,
    'Predicted_Label': y_pred_custom,
    'Predicted_Probability': custom_model.predict_proba(X_test)
})
results_df.to_csv('predictions.csv', index=False)
```

## Learning Path

### Beginner:
1. Run `logistic_regression.py` and observe output
2. Read `README.md` for overview
3. Review code comments in the main file

### Intermediate:
1. Read `project_summary.md` for deep understanding
2. Modify hyperparameters and observe effects
3. Add print statements to understand gradient descent

### Advanced:
1. Implement additional features (L2 regularization, momentum)
2. Add multi-class classification support
3. Compare with other optimization algorithms (Adam, RMSprop)

## Getting Help

If you encounter issues:

1. **Check Python version:** `python --version` (should be 3.7+)
2. **Verify dependencies:** `pip list`
3. **Read error messages carefully** - they usually indicate the problem
4. **Check file paths** - ensure all files are in the correct directory

## Next Steps

After successfully running the project:

1. ✅ Understand the mathematical concepts
2. ✅ Experiment with hyperparameters
3. ✅ Try different datasets
4. ✅ Add visualizations
5. ✅ Extend to multi-class classification
6. ✅ Implement regularization
7. ✅ Compare with other ML algorithms

## Additional Resources

- NumPy Documentation: https://numpy.org/doc/
- Scikit-learn Documentation: https://scikit-learn.org/
- Matplotlib Examples: https://matplotlib.org/stable/gallery/
- Gradient Descent Visualization: https://cs231n.github.io/

---

**Ready to start?** Just follow Steps 1-5 above and you'll have the project running in minutes!

For questions or improvements, refer to the code comments and project documentation.
