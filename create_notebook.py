"""
evaluation_metrics.ipynb - Notebook for model evaluation and visualization
"""

notebook_content = '''
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Late Delivery Risk Prediction - Model Evaluation\\n",
    "\\n",
    "## Objective\\n",
    "Evaluate and visualize the performance of XGBoost and Random Forest models for predicting late deliveries in supply chain data.\\n",
    "\\n",
    "## Key Deliverables\\n",
    "- Confusion matrices for both models\\n",
    "- ROC-AUC curves\\n",
    "- Feature importance plots\\n",
    "- Model comparison and recommendations"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Import Required Libraries"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\\n",
    "import numpy as np\\n",
    "import matplotlib.pyplot as plt\\n",
    "import seaborn as sns\\n",
    "from sklearn.metrics import confusion_matrix, roc_curve, auc, roc_auc_score\\n",
    "import plotly.express as px\\n",
    "import plotly.graph_objects as go\\n",
    "import warnings\\n",
    "warnings.filterwarnings(\\'ignore\\')\\n",
    "\\n",
    "# Set style for better visualizations\\n",
    "sns.set_style(\\'whitegrid\\')\\n",
    "plt.rcParams[\\'figure.figsize\\'] = (12, 6)\\n",
    "\\n",
    "print(\\'Libraries imported successfully!\\')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Load Data and Models\\n",
    "Load trained models and test data for evaluation."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from data_engineering import DataEngineer\\n",
    "from model_pipeline import ModelPipeline\\n",
    "import joblib\\n",
    "\\n",
    "# Initialize and prepare data\\n",
    "engineer = DataEngineer()\\n",
    "engineer.load_data(\\'data/supply_chain_data.csv\\')\\n",
    "engineer.select_features()\\n",
    "\\n",
    "X_train, X_test, y_train, y_test = engineer.prepare_data()\\n",
    "\\n",
    "# Initialize pipeline and train models\\n",
    "pipeline = ModelPipeline(n_splits=5)\\n",
    "\\n",
    "# Train Random Forest\\n",
    "rf_params, rf_grid = pipeline.tune_random_forest(X_train, y_train)\\n",
    "rf_model = rf_grid.best_estimator_\\n",
    "\\n",
    "# Train XGBoost\\n",
    "xgb_params, xgb_grid = pipeline.tune_xgboost(X_train, y_train)\\n",
    "xgb_model = xgb_grid.best_estimator_\\n",
    "\\n",
    "print(\\'Models trained successfully!\\')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Generate Confusion Matrices"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.metrics import confusion_matrix, classification_report\\n",
    "\\n",
    "# Make predictions\\n",
    "rf_pred = rf_model.predict(X_test)\\n",
    "xgb_pred = xgb_model.predict(X_test)\\n",
    "\\n",
    "# Create confusion matrices\\n",
    "rf_cm = confusion_matrix(y_test, rf_pred)\\n",
    "xgb_cm = confusion_matrix(y_test, xgb_pred)\\n",
    "\\n",
    "# Plot confusion matrices\\n",
    "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\\n",
    "\\n",
    "# Random Forest CM\\n",
    "sns.heatmap(rf_cm, annot=True, fmt=\\'d\\', cmap=\\'Blues\\', ax=axes[0],\\n",
    "            xticklabels=[\\'On-Time\\', \\'Late\\'],\\n",
    "            yticklabels=[\\'On-Time\\', \\'Late\\'])\\n",
    "axes[0].set_title(\\'Random Forest - Confusion Matrix\\', fontsize=14, fontweight=\\'bold\\')\\n",
    "axes[0].set_ylabel(\\'Actual\\', fontsize=12)\\n",
    "axes[0].set_xlabel(\\'Predicted\\', fontsize=12)\\n",
    "\\n",
    "# XGBoost CM\\n",
    "sns.heatmap(xgb_cm, annot=True, fmt=\\'d\\', cmap=\\'Greens\\', ax=axes[1],\\n",
    "            xticklabels=[\\'On-Time\\', \\'Late\\'],\\n",
    "            yticklabels=[\\'On-Time\\', \\'Late\\'])\\n",
    "axes[1].set_title(\\'XGBoost - Confusion Matrix\\', fontsize=14, fontweight=\\'bold\\')\\n",
    "axes[1].set_ylabel(\\'Actual\\', fontsize=12)\\n",
    "axes[1].set_xlabel(\\'Predicted\\', fontsize=12)\\n",
    "\\n",
    "plt.tight_layout()\\n",
    "plt.savefig(\\'results/confusion_matrices.png\\', dpi=300, bbox_inches=\\'tight\\')\\n",
    "plt.show()\\n",
    "\\n",
    "print(\\'Confusion matrices generated and saved!\\')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Plot ROC-AUC Curves"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.metrics import roc_curve, auc, roc_auc_score\\n",
    "\\n",
    "# Get probability predictions\\n",
    "rf_proba = rf_model.predict_proba(X_test)[:, 1]\\n",
    "xgb_proba = xgb_model.predict_proba(X_test)[:, 1]\\n",
    "\\n",
    "# Calculate ROC curves\\n",
    "rf_fpr, rf_tpr, rf_thresholds = roc_curve(y_test, rf_proba)\\n",
    "xgb_fpr, xgb_tpr, xgb_thresholds = roc_curve(y_test, xgb_proba)\\n",
    "\\n",
    "rf_auc = auc(rf_fpr, rf_tpr)\\n",
    "xgb_auc = auc(xgb_fpr, xgb_tpr)\\n",
    "\\n",
    "# Plot ROC curves\\n",
    "plt.figure(figsize=(10, 8))\\n",
    "\\n",
    "plt.plot(rf_fpr, rf_tpr, label=f\\'Random Forest (AUC = {rf_auc:.4f})\\', linewidth=2.5, color=\\'#1f77b4\\')\\n",
    "plt.plot(xgb_fpr, xgb_tpr, label=f\\'XGBoost (AUC = {xgb_auc:.4f})\\', linewidth=2.5, color=\\'#ff7f0e\\')\\n",
    "plt.plot([0, 1], [0, 1], \\'k--\\', label=\\'Random Classifier\\', linewidth=1.5, alpha=0.5)\\n",
    "\\n",
    "plt.xlabel(\\'False Positive Rate (1 - Specificity)\\', fontsize=12)\\n",
    "plt.ylabel(\\'True Positive Rate (Sensitivity)\\', fontsize=12)\\n",
    "plt.title(\\'ROC-AUC Curves: Model Comparison\\', fontsize=14, fontweight=\\'bold\\')\\n",
    "plt.legend(loc=\\'lower right\\', fontsize=11)\\n",
    "plt.grid(alpha=0.3)\\n",
    "plt.tight_layout()\\n",
    "plt.savefig(\\'results/roc_auc_curves.png\\', dpi=300, bbox_inches=\\'tight\\')\\n",
    "plt.show()\\n",
    "\\n",
    "print(f\\'Random Forest ROC-AUC: {rf_auc:.4f}\\')\\n",
    "print(f\\'XGBoost ROC-AUC: {xgb_auc:.4f}\\')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Feature Importance Analysis"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Extract feature importance from both models\\n",
    "rf_importance = rf_model.feature_importances_\\n",
    "xgb_importance = xgb_model.feature_importances_\\n",
    "\\n",
    "# Get feature names (use generic names if not available)\\n",
    "feature_names = engineer.feature_cols\\n",
    "\\n",
    "# Create DataFrames for importance\\n",
    "rf_importance_df = pd.DataFrame({\\n",
    "    \\'Feature\\': feature_names,\\n",
    "    \\'Importance\\': rf_importance\\n",
    "}).sort_values(\\'Importance\\', ascending=False).head(15)\\n",
    "\\n",
    "xgb_importance_df = pd.DataFrame({\\n",
    "    \\'Feature\\': feature_names,\\n",
    "    \\'Importance\\': xgb_importance\\n",
    "}).sort_values(\\'Importance\\', ascending=False).head(15)\\n",
    "\\n",
    "# Plot feature importance\\n",
    "fig, axes = plt.subplots(1, 2, figsize=(16, 6))\\n",
    "\\n",
    "# Random Forest Feature Importance\\n",
    "axes[0].barh(range(len(rf_importance_df)), rf_importance_df[\\'Importance\\'], color=\\'#1f77b4\\')\\n",
    "axes[0].set_yticks(range(len(rf_importance_df)))\\n",
    "axes[0].set_yticklabels(rf_importance_df[\\'Feature\\'])\\n",
    "axes[0].set_xlabel(\\'Importance Score\\', fontsize=12)\\n",
    "axes[0].set_title(\\'Random Forest - Top 15 Features\\', fontsize=14, fontweight=\\'bold\\')\\n",
    "axes[0].invert_yaxis()\\n",
    "\\n",
    "# XGBoost Feature Importance\\n",
    "axes[1].barh(range(len(xgb_importance_df)), xgb_importance_df[\\'Importance\\'], color=\\'#ff7f0e\\')\\n",
    "axes[1].set_yticks(range(len(xgb_importance_df)))\\n",
    "axes[1].set_yticklabels(xgb_importance_df[\\'Feature\\'])\\n",
    "axes[1].set_xlabel(\\'Importance Score\\', fontsize=12)\\n",
    "axes[1].set_title(\\'XGBoost - Top 15 Features\\', fontsize=14, fontweight=\\'bold\\')\\n",
    "axes[1].invert_yaxis()\\n",
    "\\n",
    "plt.tight_layout()\\n",
    "plt.savefig(\\'results/feature_importance.png\\', dpi=300, bbox_inches=\\'tight\\')\\n",
    "plt.show()\\n",
    "\\n",
    "print(\\'Feature Importance Analysis Complete!\\')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Detailed Model Metrics Comparison"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score\\n",
    "\\n",
    "# Calculate metrics\\n",
    "metrics_comparison = {\\n",
    "    \\'Model\\': [\\'Random Forest\\', \\'XGBoost\\'],\\n",
    "    \\'Accuracy\\': [\\n",
    "        accuracy_score(y_test, rf_pred),\\n",
    "        accuracy_score(y_test, xgb_pred)\\n",
    "    ],\\n",
    "    \\'Precision\\': [\\n",
    "        precision_score(y_test, rf_pred, zero_division=0),\\n",
    "        precision_score(y_test, xgb_pred, zero_division=0)\\n",
    "    ],\\n",
    "    \\'Recall\\': [\\n",
    "        recall_score(y_test, rf_pred, zero_division=0),\\n",
    "        recall_score(y_test, xgb_pred, zero_division=0)\\n",
    "    ],\\n",
    "    \\'F1-Score\\': [\\n",
    "        f1_score(y_test, rf_pred, zero_division=0),\\n",
    "        f1_score(y_test, xgb_pred, zero_division=0)\\n",
    "    ],\\n",
    "    \\'ROC-AUC\\': [rf_auc, xgb_auc]\\n",
    "}\\n",
    "\\n",
    "metrics_df = pd.DataFrame(metrics_comparison)\\n",
    "\\n",
    "# Display metrics\\n",
    "print(\\'\\\\n\\' + \\'=\\'*70)\\n",
    "print(\\'MODEL PERFORMANCE COMPARISON\\')\\n",
    "print(\\'=\\'*70)\\n",
    "print(metrics_df.to_string(index=False))\\n",
    "print(\\'=\\'*70)\\n",
    "\\n",
    "# Create visualization\\n",
    "metrics_df_melted = metrics_df.melt(id_vars=\\'Model\\', var_name=\\'Metric\\', value_name=\\'Score\\')\\n",
    "\\n",
    "fig = px.bar(metrics_df_melted, x=\\'Metric\\', y=\\'Score\\', color=\\'Model\\',\\n",
    "             barmode=\\'group\\', title=\\'Model Performance Metrics Comparison\\',\\n",
    "             labels={\\'Score\\': \\'Score\\', \\'Metric\\': \\'Evaluation Metric\\'},\\n",
    "             color_discrete_map={\\'Random Forest\\': \\'#1f77b4\\', \\'XGBoost\\': \\'#ff7f0e\\'})\\n",
    "\\n",
    "fig.update_layout(\\n",
    "    height=500,\\n",
    "    font=dict(size=12),\\n",
    "    hovermode=\\'x unified\\'\\n",
    ")\\n",
    "fig.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Classification Report"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.metrics import classification_report\\n",
    "\\n",
    "print(\\'\\\\n\\' + \\'=\\'*70)\\n",
    "print(\\'RANDOM FOREST - CLASSIFICATION REPORT\\')\\n",
    "print(\\'=\\'*70)\\n",
    "print(classification_report(y_test, rf_pred, target_names=[\\'On-Time\\', \\'Late\\']))\\n",
    "\\n",
    "print(\\'\\\\n\\' + \\'=\\'*70)\\n",
    "print(\\'XGBOOST - CLASSIFICATION REPORT\\')\\n",
    "print(\\'=\\'*70)\\n",
    "print(classification_report(y_test, xgb_pred, target_names=[\\'On-Time\\', \\'Late\\']))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Key Insights and Recommendations\\n",
    "\\n",
    "### Summary of Findings\\n",
    "\\n",
    "1. **Model Performance**: [Insert model comparison results]\\n",
    "2. **Top Predictive Features**: [List top 5 features affecting late deliveries]\\n",
    "3. **Class Imbalance**: [Discuss if any class imbalance present]\\n",
    "4. **Business Impact**: Understanding late delivery patterns can help optimize logistics operations\\n",
    "\\n",
    "### Recommendations\\n",
    "\\n",
    "- **Best Performing Model**: [Choose RF or XGBoost based on metrics]\\n",
    "- **Production Deployment**: Focus on recall to minimize missed late deliveries\\n",
    "- **Feature Engineering**: Consider creating interaction terms for top features\\n",
    "- **Continuous Monitoring**: Regularly retrain the model with new supply chain data"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.9.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
'''

with open('d:\\\\Projects\\\\ML Mini Project\\\\evaluation_metrics.ipynb', 'w') as f:
    f.write(notebook_content)
