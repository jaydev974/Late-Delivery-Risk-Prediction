# Late Delivery Risk Prediction - Supply Chain ML Mini Project

## 📋 Project Overview

This project develops a **predictive machine learning model** to identify high-risk late deliveries in supply chain operations using the **DataCo Smart Supply Chain dataset**. By analyzing 52 features across order, shipping, and logistics data, we build and compare **XGBoost** and **Random Forest** classifiers to predict delivery delays before they occur.

### Real-World Impact
- **Operational Efficiency**: Proactive identification of at-risk shipments enables warehouse and logistics teams to take corrective actions
- **Customer Satisfaction**: Accurate predictions help manage customer expectations and prevent SLA violations
- **Cost Optimization**: Identifying delivery bottlenecks reduces expedited shipping costs and improves resource allocation
- **Data-Driven Decision Making**: ML-powered logistics insights enable strategic supply chain optimization

---

## 🎯 Project Goal

Build a binary classification model that accurately predicts whether a delivery will be **late (1)** or **on-time (0)**, enabling supply chain managers to prioritize interventions and optimize logistics operations.

**Key Metrics to Optimize:**
- **ROC-AUC**: Overall discriminative ability
- **Recall**: Minimize missed late deliveries (critical for business)
- **Precision**: Minimize false alarms that waste resources
- **F1-Score**: Balance between precision and recall

---

## 📊 Dataset Information

**Source**: DataCo Smart Supply Chain Dataset
- **Total Records**: [Insert actual count]
- **Total Features**: 52 columns
- **Target Variable**: `Delivery Status` (Binary: On-Time / Late)
- **Feature Categories**:
  - Order Information (Order ID, Order Date, Customer Segment)
  - Product Details (Category, Weight, Unit Price)
  - Shipping Data (Shipping Mode, Days for Delivery)
  - Location Information (Customer City, Country, Market)
  - Financial Metrics (Quantity Ordered, Discount, Sales)

---

## 🏗️ Project Architecture

```
ML-Mini-Project/
├── data_engineering.py          # Data loading, preprocessing, feature engineering
├── model_pipeline.py            # Model building, training, hyperparameter tuning
├── evaluation_metrics.ipynb     # Comprehensive model evaluation and visualization
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── data/
    └── supply_chain_data.csv    # Raw dataset
```

### Module Descriptions

#### 1. **data_engineering.py**
Handles all data preprocessing and feature engineering:
- **DataEngineer Class**: Modular approach to data preparation
- **Key Functions**:
  - `load_data()`: Load CSV dataset with error handling
  - `perform_eda()`: Exploratory data analysis statistics
  - `select_features()`: Intelligent feature selection prioritizing shipping/order data
  - `encode_target()`: Binary encoding of delivery status
  - `handle_missing_values()`: Mean/median imputation strategies
  - `encode_categorical_features()`: LabelEncoder for categorical variables
  - `scale_features()`: StandardScaler normalization
  - `prepare_data()`: Complete pipeline with stratified train-test split (80-20)

#### 2. **model_pipeline.py**
Machine learning model development and comparison:
- **ModelPipeline Class**: Unified interface for model management
- **Key Functions**:
  - `build_random_forest_model()`: Initialize RF classifier
  - `build_xgboost_model()`: Initialize XGBoost classifier
  - `tune_random_forest()`: GridSearchCV hyperparameter optimization for RF
  - `tune_xgboost()`: GridSearchCV hyperparameter optimization for XGBoost
  - `train_model()`: Fit models on training data
  - `evaluate_model()`: Calculate Accuracy, Precision, Recall, F1, ROC-AUC
  - `compare_models()`: Side-by-side performance comparison
  - `save_model()` / `load_model()`: Model persistence using joblib
  - `get_feature_importance()`: Extract and rank feature importance

#### 3. **evaluation_metrics.ipynb**
Interactive Jupyter notebook for model evaluation:
- Import required libraries and configure visualization styles
- Load trained models and prepare test data
- **Visualizations**:
  - Confusion matrices for both models
  - ROC-AUC curves with AUC scores
  - Top 15 feature importance plots (side-by-side comparison)
  - Metrics comparison bar charts
  - Classification reports with precision/recall/F1
- **Business Insights**: Recommendations based on model performance

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- pip or conda package manager
- VS Code (recommended with Python extension)

### Step 1: Clone the Repository
```bash
cd d:\Projects\ML Mini Project
```

### Step 2: Create Virtual Environment (Optional but Recommended)
```bash
# Using venv
python -m venv venv
venv\Scripts\activate

# Or using conda
conda create -n supply_chain python=3.9
conda activate supply_chain
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation
```bash
python -c "import pandas, sklearn, xgboost; print('All libraries installed successfully!')"
```

---

## 🚀 Quick Start Guide

### Running the Complete Pipeline

```bash
# 1. Data Engineering & Preprocessing
python data_engineering.py

# 2. Model Training & Evaluation
python model_pipeline.py

# 3. Interactive Evaluation (Jupyter Notebook)
jupyter notebook evaluation_metrics.ipynb
```

### Example Usage in Python

```python
from data_engineering import DataEngineer
from model_pipeline import ModelPipeline

# Initialize and prepare data
engineer = DataEngineer()
engineer.load_data('data/supply_chain_data.csv')
engineer.select_features()
X_train, X_test, y_train, y_test = engineer.prepare_data()

# Initialize model pipeline
pipeline = ModelPipeline(n_splits=5)

# Tune and train Random Forest
rf_params, rf_grid = pipeline.tune_random_forest(X_train, y_train)
pipeline.evaluate_model('RandomForest', rf_grid.best_estimator_, X_test, y_test)

# Tune and train XGBoost
xgb_params, xgb_grid = pipeline.tune_xgboost(X_train, y_train)
pipeline.evaluate_model('XGBoost', xgb_grid.best_estimator_, X_test, y_test)

# Compare models
comparison = pipeline.compare_models()
print(comparison)
```

---

## 📈 Model Comparison & Results

### Hyperparameter Tuning Strategy

**Random Forest GridSearchCV Parameters:**
- `n_estimators`: [100, 200, 300]
- `max_depth`: [10, 20, None]
- `min_samples_split`: [2, 5, 10]
- `min_samples_leaf`: [1, 2, 4]

**XGBoost GridSearchCV Parameters:**
- `learning_rate`: [0.01, 0.05, 0.1]
- `max_depth`: [3, 5, 7]
- `subsample`: [0.7, 0.9, 1.0]
- `colsample_bytree`: [0.7, 0.9, 1.0]

### Expected Performance Metrics

| Metric | Random Forest | XGBoost | Winner |
|--------|---------------|---------|--------|
| Accuracy | [TBD] | [TBD] | [TBD] |
| Precision | [TBD] | [TBD] | [TBD] |
| Recall | [TBD] | [TBD] | [TBD] |
| F1-Score | [TBD] | [TBD] | [TBD] |
| ROC-AUC | [TBD] | [TBD] | [TBD] |

*Run the pipeline to populate actual results*

---

## 🔍 Feature Importance Insights

The model identifies the most influential factors affecting delivery timeliness. Key features typically include:
1. **Shipping Mode** (Air, Ship, Road urgency levels)
2. **Days for Delivery** (Expected vs actual delivery window)
3. **Order Priority** (Critical orders may have stricter timelines)
4. **Product Category** (Different categories have different shipping complexities)
5. **Quantity Ordered** (Bulk orders may have longer processing times)

*Run `evaluation_metrics.ipynb` to generate feature importance plots for your dataset*

---

## 📋 Development with GitHub Copilot

This project is structured to leverage **GitHub Copilot** for efficient development:

### Code Structure Benefits
- **Detailed Docstrings**: Every function includes comprehensive docstrings explaining purpose, arguments, returns, and notes
- **Type Hints**: Functions use Python type hints for better IDE support and Copilot suggestions
- **Modular Design**: Clear separation of concerns enables Copilot to understand context for precise suggestions
- **Logging**: Extensive logging helps track model development and debugging

### Copilot-Friendly Features
✅ Function-level documentation  
✅ Clear variable naming conventions  
✅ Consistent code style (PEP8 compliant)  
✅ Example usage in `main()` functions  
✅ Type annotations for better context  

---

## 🧪 Testing & Validation

### Cross-Validation Strategy
- **5-Fold Stratified Cross-Validation** to maintain class distribution
- **Stratified Train-Test Split** (80-20) preserving class balance
- **Evaluation Metrics** suited for imbalanced datasets (F1-Score, ROC-AUC)

### Model Robustness Checks
```python
# View cross-validation scores
cv_scores = pipeline.cv_results_['mean_test_score']
print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
```

---

## 📁 Output & Artifacts

After running the evaluation notebook, the following artifacts are generated:

```
results/
├── confusion_matrices.png      # Side-by-side confusion matrices
├── roc_auc_curves.png          # ROC curves comparison
├── feature_importance.png      # Top 15 features plot
└── model_metrics.csv           # Performance metrics export
```

---

## 🚀 Production Deployment Recommendations

### Before Deploying to Production

1. **Validate on Hold-Out Test Set**: Ensure model generalizes to unseen data
2. **Monitor Feature Distributions**: Track for data drift over time
3. **Set Confidence Thresholds**: Define minimum prediction probability for flagging late deliveries
4. **Implement Feedback Loop**: Collect actual delivery outcomes for continuous improvement
5. **Document Model Decisions**: Create audit trail for business stakeholders

### Model Selection Criteria

- **High Recall Priority**: Better to flag extra deliveries as potentially late than miss actual late deliveries
- **Business Cost Analysis**: Compare cost of false positives (unnecessary expediting) vs false negatives (customer dissatisfaction)
- **Real-Time Inference**: Ensure model inference time meets operational requirements

---

## 📚 Key Libraries & Technologies

| Library | Version | Purpose |
|---------|---------|---------|
| pandas | 2.0.3 | Data manipulation & analysis |
| scikit-learn | 1.3.0 | ML algorithms & preprocessing |
| XGBoost | 2.0.3 | Gradient boosting classifier |
| numpy | 1.24.3 | Numerical computations |
| matplotlib | 3.7.2 | Static visualizations |
| seaborn | 0.12.2 | Statistical data visualization |
| plotly | 5.16.1 | Interactive visualizations |
| Jupyter | 1.0.0 | Interactive notebook environment |

---

## 🔗 GitHub & LinkedIn Sharing

### GitHub Repository Structure
```
Late-Delivery-Risk-Prediction/
├── src/
│   ├── data_engineering.py
│   └── model_pipeline.py
├── notebooks/
│   └── evaluation_metrics.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

### LinkedIn Post Template

See [LINKEDIN.md](./LINKEDIN.md) for a ready-to-use LinkedIn post highlighting this project.

---

## 🤝 Contributing

Contributions are welcome! Areas for enhancement:
- Advanced feature engineering (interaction terms, polynomial features)
- Ensemble methods combining multiple models
- SHAP values for model interpretability
- Automated retraining pipelines
- API deployment using FastAPI/Flask

---

## 📝 License

This project is part of an M.Sc. Data Science curriculum. Academic use is encouraged.

---

## 👨‍💼 Author & Contact

**Developed as Part of**: M.Sc. Data Science Mini-Project  
**Development Environment**: Visual Studio Code with GitHub Copilot  
**Date**: May 2026

---

## 🎓 Learning Outcomes

By completing this project, you'll have mastered:

✅ **End-to-End ML Pipeline**: Data → Preprocessing → Modeling → Evaluation  
✅ **Hyperparameter Tuning**: GridSearchCV for model optimization  
✅ **Model Comparison**: Systematic evaluation across multiple algorithms  
✅ **Feature Engineering**: Domain-driven feature selection  
✅ **Business Analytics**: Real-world impact of ML models on supply chain  
✅ **Code Quality**: PEP8 compliance, documentation, and maintainability  
✅ **AI-Assisted Development**: Leveraging GitHub Copilot for productivity  

---

## 🔧 Troubleshooting

### Common Issues

**Issue**: `ModuleNotFoundError: No module named 'xgboost'`  
**Solution**: `pip install xgboost`

**Issue**: Dataset file not found  
**Solution**: Ensure `supply_chain_data.csv` is in the `data/` folder

**Issue**: Memory error during GridSearchCV  
**Solution**: Reduce `n_estimators` or reduce parameter grid size

**Issue**: Jupyter notebook kernel issues  
**Solution**: `pip install ipykernel` and restart VS Code

---

## 📞 Support & Questions

For questions about the project structure or implementation details, refer to the docstrings in each module or consult the Jupyter notebook cells for examples.

---

**Happy Modeling! 🚀** Let this project be your foundation for building intelligent supply chain solutions.
