# ⚡ Quick Start Guide

Get your ML project running in 5 minutes!

---

## 📦 Step 1: Install Dependencies

```bash
# Create virtual environment (optional but recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

**Expected Output:**
```
Successfully installed pandas-2.0.3 numpy-1.24.3 scikit-learn-1.3.0 xgboost-2.0.3 ...
```

---

## 📥 Step 2: Prepare Your Data

1. **Download DataCo Smart Supply Chain Dataset** from Kaggle or your source
2. **Create data folder:**
   ```bash
   mkdir data
   ```
3. **Place CSV file:**
   ```
   data/supply_chain_data.csv
   ```

---

## 🏃 Step 3: Run the Pipeline

### Option A: Run Everything (Recommended for First Time)

```bash
# This will run data engineering + model training
python model_pipeline.py
```

**What happens:**
- Loads data
- Performs feature selection
- Splits into train/test
- Tunes Random Forest
- Tunes XGBoost
- Compares models
- Prints results to console

**Expected Duration:** 5-30 minutes (depending on dataset size)

### Option B: Step-by-Step

```bash
# Step 1: Data Engineering Only
python data_engineering.py

# Step 2: Model Training (after data engineering)
python model_pipeline.py
```

### Option C: Interactive Jupyter Notebook

```bash
# Launch Jupyter
jupyter notebook

# Open: evaluation_metrics.ipynb
# Run cells sequentially from top to bottom
```

---

## 📊 Step 4: View Results

### Console Output
After running `model_pipeline.py`, you'll see:
```
INFO:__main__:Random Forest best params: {'n_estimators': 200, 'max_depth': 20, ...}
INFO:__main__:Random Forest best CV score: 0.8234

INFO:__main__:XGBoost best params: {'learning_rate': 0.05, 'max_depth': 5, ...}
INFO:__main__:XGBoost best CV score: 0.8421

Model Comparison:
    Model     Accuracy  Precision    Recall  F1-Score   ROC-AUC
RandomForest     0.8345     0.8123     0.7654     0.7885     0.8765
      XGBoost     0.8512     0.8234     0.7891     0.8062     0.8901
```

### Jupyter Notebook Visualizations
Open `evaluation_metrics.ipynb` to see:
- ✅ Confusion matrices
- ✅ ROC-AUC curves
- ✅ Feature importance plots
- ✅ Model metrics comparison

---

## 🔧 Customization

### Modify Feature Selection
Edit `data_engineering.py`:
```python
# Line ~180
priority_features = [
    'Your_Feature_1',
    'Your_Feature_2',
    'Your_Feature_3',
    # Add your priority features
]
```

### Adjust Hyperparameter Grid
Edit `model_pipeline.py`:
```python
# Random Forest tuning (line ~150)
param_grid = {
    'n_estimators': [50, 100, 150],  # Change here
    'max_depth': [5, 10, 15],         # Change here
    ...
}

# XGBoost tuning (line ~200)
param_grid = {
    'learning_rate': [0.01, 0.05],    # Change here
    'max_depth': [3, 5, 7],           # Change here
    ...
}
```

### Change Train-Test Split
Edit `data_engineering.py`:
```python
# Line ~320 in prepare_data()
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,  # Change from 0.2 to 0.25 for 75-25 split
    random_state=42,
    stratify=y
)
```

---

## 🐛 Troubleshooting

### Problem: `ModuleNotFoundError: No module named 'xgboost'`
**Solution:**
```bash
pip install xgboost --upgrade
```

### Problem: `FileNotFoundError: supply_chain_data.csv`
**Solution:**
```bash
# Check your data folder structure
dir data/
# Should show: supply_chain_data.csv

# If missing, download from Kaggle or update path in code
```

### Problem: `MemoryError` during GridSearchCV
**Solution:**
Reduce hyperparameter grid size:
```python
# Instead of:
'n_estimators': [100, 200, 300],

# Use:
'n_estimators': [100, 200],  # Fewer options
```

### Problem: Jupyter notebook not starting
**Solution:**
```bash
pip install jupyter ipykernel --upgrade
python -m ipykernel install --user
jupyter notebook
```

### Problem: Slow training
**Solution:**
- Reduce dataset size for testing
- Decrease GridSearchCV parameter combinations
- Use fewer CV folds (change `n_splits=5` to `n_splits=3`)

---

## 📈 Expected Results

After successful run, you should see:

**Model Performance:**
- Random Forest ROC-AUC: ~0.85-0.90
- XGBoost ROC-AUC: ~0.85-0.92
- Recall: 75%+ (catch most late deliveries)

**Top Features** (typically):
1. Days for Delivery
2. Shipping Mode
3. Order Priority
4. Product Category
5. Quantity Ordered

**Files Generated:**
```
results/
├── confusion_matrices.png
├── roc_auc_curves.png
├── feature_importance.png
└── model_metrics.csv

models/
├── random_forest_best.pkl
└── xgboost_best.pkl
```

---

## 🎯 Next Steps After First Run

1. **Review Results**
   - Check which model performs better
   - Analyze confusion matrices

2. **Interpret Features**
   - Look at top features
   - Discuss with business team

3. **Fine-Tune**
   - Adjust hyperparameters based on results
   - Try different feature combinations

4. **Deploy**
   - Save best model
   - Create inference API

5. **Share**
   - Update README with actual results
   - Post on GitHub and LinkedIn

---

## 💡 Using GitHub Copilot

Want to extend this project? Try these prompts with Copilot:

- "Write a function to plot cumulative feature importance"
- "Create an API endpoint to serve model predictions"
- "Generate synthetic data for testing"
- "Implement SHAP value calculations"
- "Write unit tests for the DataEngineer class"

---

## 📞 Common Tasks

### Save & Load Trained Model
```python
from model_pipeline import pipeline
import joblib

# Save
pipeline.save_model('XGBoost', 'models/xgb_model.pkl')

# Load
loaded_model = pipeline.load_model('XGBoost', 'models/xgb_model.pkl')
```

### Make Predictions on New Data
```python
from model_pipeline import pipeline

# Assuming X_new is preprocessed like training data
predictions = pipeline.models['XGBoost'].predict(X_new)
probabilities = pipeline.models['XGBoost'].predict_proba(X_new)[:, 1]
```

### View Feature Importance
```python
from model_pipeline import pipeline

importance_df = pipeline.get_feature_importance('XGBoost', feature_names)
print(importance_df.head(10))
```

---

## 🎓 Learning Resources

While the code runs:
- Read: [scikit-learn docs on GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
- Watch: [XGBoost tutorial](https://xgboost.readthedocs.io/)
- Explore: Feature importance methodology

---

## ✅ Verification Checklist

Run this to verify everything is set up correctly:

```bash
# Check Python version
python --version

# Check if packages are installed
python -c "import pandas; import sklearn; import xgboost; print('✅ All packages installed')"

# Check if data file exists
ls data/supply_chain_data.csv

# Check project structure
ls *.py *.ipynb *.txt *.md
```

Expected output:
```
✅ All packages installed
supply_chain_data.csv
data_engineering.py model_pipeline.py evaluation_metrics.ipynb ...
```

---

## 🚀 You're Ready!

Everything is set up. Choose your path:

- **Fast path:** `python model_pipeline.py` → See results in 5-30 min
- **Explore path:** `jupyter notebook evaluation_metrics.ipynb` → Interactive learning
- **Deep dive:** Read code, understand architecture, then run

**Happy modeling! 🎯**

