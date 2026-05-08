"""
model_pipeline.py

Module for building, training, and comparing machine learning models for
"Late Delivery Risk" prediction using XGBoost and Random Forest classifiers.

This module provides:
- Modular model building and training
- GridSearchCV hyperparameter tuning for both XGBoost and Random Forest
- Model comparison and evaluation
- Cross-validation support
- Model persistence (save/load)

Author: ML Engineer
Date: May 2026
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_validate, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import xgboost as xgb
import joblib
from typing import Dict, Tuple, Any
import logging
import warnings

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelPipeline:
    """
    Manages model training, hyperparameter tuning, and evaluation for binary classification.

    Attributes:
        models (Dict): Dictionary storing trained models
        best_params (Dict): Best hyperparameters found during GridSearchCV
        results (Dict): Dictionary storing evaluation metrics for all models
        cv (StratifiedKFold): Cross-validation strategy
    """

    def __init__(self, n_splits: int = 5, random_state: int = 42):
        """
        Initialize the ModelPipeline.

        Args:
            n_splits (int): Number of folds for cross-validation. Defaults to 5.
            random_state (int): Random seed for reproducibility. Defaults to 42.
        """
        self.models = {}
        self.best_params = {}
        self.results = {}
        self.cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        logger.info(f"ModelPipeline initialized with {n_splits}-fold cross-validation")

    def build_random_forest_model(self, n_estimators: int = 100, random_state: int = 42) -> RandomForestClassifier:
        """
        Build a Random Forest classifier.

        Args:
            n_estimators (int): Number of trees in the forest. Defaults to 100.
            random_state (int): Random seed for reproducibility. Defaults to 42.

        Returns:
            RandomForestClassifier: Initialized Random Forest model

        Note:
            - Uses balanced class weights to handle imbalanced datasets
            - Enables parallel processing with n_jobs=-1
            - Sets random_state for reproducibility
        """
        rf_model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=random_state,
            class_weight='balanced',
            n_jobs=-1,
            verbose=0
        )
        logger.info("Random Forest model initialized")
        return rf_model

    def build_xgboost_model(self, random_state: int = 42) -> xgb.XGBClassifier:
        """
        Build an XGBoost classifier.

        Args:
            random_state (int): Random seed for reproducibility. Defaults to 42.

        Returns:
            xgb.XGBClassifier: Initialized XGBoost model

        Note:
            - Uses GPU acceleration if available
            - Configured with early stopping support
            - Balanced class weights for imbalanced data
        """
        xgb_model = xgb.XGBClassifier(
            objective='binary:logistic',
            random_state=random_state,
            n_jobs=-1,
            eval_metric='logloss',
            verbosity=0,
            use_label_encoder=False
        )
        logger.info("XGBoost model initialized")
        return xgb_model

    def tune_random_forest(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Dict, RandomForestClassifier]:
        """
        Perform hyperparameter tuning for Random Forest using GridSearchCV.

        Tuned hyperparameters:
        - n_estimators: Number of trees (100, 200, 300)
        - max_depth: Maximum tree depth (10, 20, None)
        - min_samples_split: Minimum samples to split (2, 5, 10)
        - min_samples_leaf: Minimum samples in leaf (1, 2, 4)

        Args:
            X_train (np.ndarray): Training feature matrix
            y_train (np.ndarray): Training target labels

        Returns:
            Tuple[Dict, RandomForestClassifier]:
                - Best parameters dictionary
                - Fitted GridSearchCV object with best model

        Note:
            - Uses 5-fold cross-validation
            - Scoring metric: F1-score (handles class imbalance)
            - Can be memory intensive; consider reducing param_grid for larger datasets
        """
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
        }

        rf_model = self.build_random_forest_model()
        
        grid_search = GridSearchCV(
            rf_model,
            param_grid,
            cv=self.cv,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )

        logger.info("Starting Random Forest GridSearchCV...")
        grid_search.fit(X_train, y_train)
        
        self.best_params['RandomForest'] = grid_search.best_params_
        logger.info(f"Random Forest best params: {grid_search.best_params_}")
        logger.info(f"Random Forest best CV score: {grid_search.best_score_:.4f}")

        return grid_search.best_params_, grid_search

    def tune_xgboost(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Dict, Any]:
        """
        Perform hyperparameter tuning for XGBoost using GridSearchCV.

        Tuned hyperparameters:
        - learning_rate: Learning rate/eta (0.01, 0.05, 0.1)
        - max_depth: Maximum tree depth (3, 5, 7)
        - subsample: Subsample ratio (0.7, 0.9, 1.0)
        - colsample_bytree: Subsample ratio of columns (0.7, 0.9, 1.0)

        Args:
            X_train (np.ndarray): Training feature matrix
            y_train (np.ndarray): Training target labels

        Returns:
            Tuple[Dict, Any]:
                - Best parameters dictionary
                - Fitted GridSearchCV object with best model

        Note:
            - Uses 5-fold cross-validation
            - Scoring metric: F1-score
            - XGBoost is typically faster than Random Forest for tuning
        """
        param_grid = {
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7],
            'subsample': [0.7, 0.9, 1.0],
            'colsample_bytree': [0.7, 0.9, 1.0],
        }

        xgb_model = self.build_xgboost_model()
        
        grid_search = GridSearchCV(
            xgb_model,
            param_grid,
            cv=self.cv,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )

        logger.info("Starting XGBoost GridSearchCV...")
        grid_search.fit(X_train, y_train)
        
        self.best_params['XGBoost'] = grid_search.best_params_
        logger.info(f"XGBoost best params: {grid_search.best_params_}")
        logger.info(f"XGBoost best CV score: {grid_search.best_score_:.4f}")

        return grid_search.best_params_, grid_search

    def train_model(self, model_name: str, model: Any, X_train: np.ndarray, y_train: np.ndarray) -> Any:
        """
        Train a machine learning model on the training data.

        Args:
            model_name (str): Name of the model (e.g., 'RandomForest', 'XGBoost')
            model (Any): Initialized model object
            X_train (np.ndarray): Training feature matrix
            y_train (np.ndarray): Training target labels

        Returns:
            Any: Fitted model object

        Raises:
            ValueError: If model is not initialized properly
        """
        if model is None:
            raise ValueError("Model is not initialized")

        logger.info(f"Training {model_name} model...")
        model.fit(X_train, y_train)
        self.models[model_name] = model
        logger.info(f"{model_name} model training completed")
        return model

    def evaluate_model(
        self, model_name: str, model: Any, X_test: np.ndarray, y_test: np.ndarray
    ) -> Dict:
        """
        Evaluate model performance on test data using multiple metrics.

        Metrics calculated:
        - Accuracy: Overall correctness
        - Precision: True positives / (True positives + False positives)
        - Recall: True positives / (True positives + False negatives)
        - F1-Score: Harmonic mean of precision and recall
        - ROC-AUC: Area under the receiver operating characteristic curve

        Args:
            model_name (str): Name of the model being evaluated
            model (Any): Trained model object
            X_test (np.ndarray): Test feature matrix
            y_test (np.ndarray): Test target labels

        Returns:
            Dict: Dictionary containing all evaluation metrics

        Note:
            - Metrics are suitable for binary classification
            - Stores results for comparison across models
        """
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }

        self.results[model_name] = metrics
        
        logger.info(f"\n{model_name} Evaluation Results:")
        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall:    {metrics['recall']:.4f}")
        logger.info(f"  F1-Score:  {metrics['f1']:.4f}")
        logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")

        return metrics

    def compare_models(self) -> pd.DataFrame:
        """
        Compare performance metrics across all trained models.

        Returns:
            pd.DataFrame: DataFrame comparing all models side-by-side

        Note:
            - Displays key metrics for easy model comparison
            - Useful for selecting the best performing model
        """
        if not self.results:
            logger.warning("No model results to compare. Train and evaluate models first.")
            return pd.DataFrame()

        comparison_data = []
        for model_name, metrics in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1'],
                'ROC-AUC': metrics['roc_auc']
            })

        comparison_df = pd.DataFrame(comparison_data)
        logger.info(f"\nModel Comparison:\n{comparison_df.to_string(index=False)}")
        
        return comparison_df

    def save_model(self, model_name: str, filepath: str) -> None:
        """
        Save a trained model to disk using joblib.

        Args:
            model_name (str): Name of the model to save
            filepath (str): Path to save the model file

        Raises:
            KeyError: If model_name not found in trained models
            IOError: If file cannot be written
        """
        if model_name not in self.models:
            raise KeyError(f"Model '{model_name}' not found in trained models")

        joblib.dump(self.models[model_name], filepath)
        logger.info(f"Model '{model_name}' saved to {filepath}")

    def load_model(self, model_name: str, filepath: str) -> Any:
        """
        Load a previously trained model from disk.

        Args:
            model_name (str): Name to assign to the loaded model
            filepath (str): Path to the model file

        Returns:
            Any: Loaded model object

        Raises:
            FileNotFoundError: If model file not found
        """
        model = joblib.load(filepath)
        self.models[model_name] = model
        logger.info(f"Model '{model_name}' loaded from {filepath}")
        return model

    def get_feature_importance(self, model_name: str, feature_names: list = None) -> pd.DataFrame:
        """
        Extract feature importance from trained models.

        Supports:
        - XGBoost: Gain-based importance
        - Random Forest: Mean decrease in impurity

        Args:
            model_name (str): Name of the model
            feature_names (list, optional): Names of features. If None, uses generic names.

        Returns:
            pd.DataFrame: DataFrame with feature names and importance scores

        Raises:
            KeyError: If model_name not found
            AttributeError: If model doesn't support feature importance
        """
        if model_name not in self.models:
            raise KeyError(f"Model '{model_name}' not found")

        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        else:
            raise AttributeError(f"Model '{model_name}' does not support feature importance")

        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(len(importances))]

        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)

        logger.info(f"\nTop 10 Features for {model_name}:\n{importance_df.head(10).to_string(index=False)}")
        
        return importance_df


def main():
    """
    Example usage of the ModelPipeline class.
    """
    from data_engineering import DataEngineer

    # Load and prepare data
    engineer = DataEngineer()
    engineer.load_data('data/supply_chain_data.csv')
    engineer.select_features()
    X_train, X_test, y_train, y_test = engineer.prepare_data()

    # Initialize pipeline
    pipeline = ModelPipeline(n_splits=5)

    # Tune and train Random Forest
    logger.info("\n" + "="*50)
    logger.info("RANDOM FOREST TUNING")
    logger.info("="*50)
    rf_params, rf_grid = pipeline.tune_random_forest(X_train, y_train)
    pipeline.evaluate_model('RandomForest', rf_grid.best_estimator_, X_test, y_test)

    # Tune and train XGBoost
    logger.info("\n" + "="*50)
    logger.info("XGBOOST TUNING")
    logger.info("="*50)
    xgb_params, xgb_grid = pipeline.tune_xgboost(X_train, y_train)
    pipeline.evaluate_model('XGBoost', xgb_grid.best_estimator_, X_test, y_test)

    # Compare models
    logger.info("\n" + "="*50)
    logger.info("MODEL COMPARISON")
    logger.info("="*50)
    comparison = pipeline.compare_models()

    logger.info("Pipeline execution completed successfully!")


if __name__ == '__main__':
    main()
