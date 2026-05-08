"""
config.py

Configuration and constants for the Late Delivery Risk Prediction project.
Centralized configuration management for easy parameter adjustments.

Usage:
    from config import Config
    config = Config()
    print(config.RANDOM_FOREST_PARAMS)
"""

class Config:
    """
    Centralized configuration for the ML pipeline.
    
    All configurable parameters are defined here for easy adjustment
    without modifying the actual implementation code.
    """
    
    # ========================
    # Data Configuration
    # ========================
    
    DATASET_PATH = 'data/supply_chain_data.csv'
    TARGET_COLUMN = 'Delivery Status'
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    
    # Priority features for feature selection
    PRIORITY_FEATURES = [
        'Shipping Mode',
        'Order Priority',
        'Product Name',
        'Product Category',
        'Quantity Ordered',
        'Unit Price',
        'Discount Applied',
        'Weight in lbs',
        'Customer Country',
        'Customer City',
        'Market',
        'Days for Delivery',
        'Late Delivery Risk',
    ]
    
    # ========================
    # Cross-Validation
    # ========================
    
    CV_FOLDS = 5
    CV_SHUFFLE = True
    CV_SCORING_METRIC = 'f1'
    
    # ========================
    # Random Forest Parameters
    # ========================
    
    # Base model initialization
    RANDOM_FOREST_BASE = {
        'n_estimators': 100,
        'max_depth': None,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'random_state': RANDOM_STATE,
        'class_weight': 'balanced',
        'n_jobs': -1,
        'verbose': 0
    }
    
    # GridSearchCV parameter grid
    RANDOM_FOREST_GRID = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
    }
    
    # ========================
    # XGBoost Parameters
    # ========================
    
    # Base model initialization
    XGBOOST_BASE = {
        'objective': 'binary:logistic',
        'random_state': RANDOM_STATE,
        'n_jobs': -1,
        'eval_metric': 'logloss',
        'verbosity': 0,
        'use_label_encoder': False
    }
    
    # GridSearchCV parameter grid
    XGBOOST_GRID = {
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'subsample': [0.7, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.9, 1.0],
    }
    
    # ========================
    # Feature Engineering
    # ========================
    
    # Missing value handling strategy
    MISSING_VALUE_STRATEGY = 'mean'  # Options: 'mean', 'median', 'drop'
    
    # Feature scaling
    FEATURE_SCALING_TYPE = 'standard'  # Options: 'standard', 'minmax', 'robust'
    
    # ========================
    # Model Evaluation
    # ========================
    
    # Metrics to calculate
    EVALUATION_METRICS = [
        'accuracy',
        'precision',
        'recall',
        'f1',
        'roc_auc',
        'confusion_matrix',
        'classification_report'
    ]
    
    # ========================
    # Output & Logging
    # ========================
    
    # Directories
    MODEL_SAVE_DIR = 'models/'
    RESULTS_SAVE_DIR = 'results/'
    LOGS_DIR = 'logs/'
    
    # File names
    RANDOM_FOREST_MODEL_FILE = 'random_forest_best.pkl'
    XGBOOST_MODEL_FILE = 'xgboost_best.pkl'
    
    # Logging
    LOG_LEVEL = 'INFO'
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # ========================
    # Visualization
    # ========================
    
    # Plot settings
    PLOT_FIGURE_SIZE = (12, 6)
    PLOT_DPI = 300
    PLOT_STYLE = 'whitegrid'
    
    # Colors
    COLOR_PALETTE = {
        'random_forest': '#1f77b4',
        'xgboost': '#ff7f0e',
        'positive': '#2ca02c',
        'negative': '#d62728',
    }
    
    # ========================
    # Business Thresholds
    # ========================
    
    # Minimum probability threshold for flagging late delivery
    PREDICTION_THRESHOLD = 0.5
    
    # Acceptable recall (minimize missed late deliveries)
    MIN_RECALL_THRESHOLD = 0.75
    
    # Acceptable precision (minimize false alarms)
    MIN_PRECISION_THRESHOLD = 0.70
    
    # ========================
    # Development
    # ========================
    
    # Debug mode
    DEBUG = False
    
    # Verbose output
    VERBOSE = True
    
    # Random seed for reproducibility
    SEED = 42
    
    # ========================
    # Quick Access Methods
    # ========================
    
    @classmethod
    def get_random_forest_config(cls):
        """Get combined Random Forest configuration (base + grid)."""
        return {
            'base': cls.RANDOM_FOREST_BASE,
            'grid': cls.RANDOM_FOREST_GRID,
            'cv_folds': cls.CV_FOLDS,
        }
    
    @classmethod
    def get_xgboost_config(cls):
        """Get combined XGBoost configuration (base + grid)."""
        return {
            'base': cls.XGBOOST_BASE,
            'grid': cls.XGBOOST_GRID,
            'cv_folds': cls.CV_FOLDS,
        }
    
    @classmethod
    def get_data_config(cls):
        """Get data-related configuration."""
        return {
            'dataset_path': cls.DATASET_PATH,
            'target_column': cls.TARGET_COLUMN,
            'test_size': cls.TEST_SIZE,
            'random_state': cls.RANDOM_STATE,
            'priority_features': cls.PRIORITY_FEATURES,
        }
    
    @classmethod
    def to_dict(cls):
        """Convert all configuration to dictionary."""
        return {
            'data': cls.get_data_config(),
            'random_forest': cls.get_random_forest_config(),
            'xgboost': cls.get_xgboost_config(),
            'cv_folds': cls.CV_FOLDS,
            'cv_scoring_metric': cls.CV_SCORING_METRIC,
            'output_dir': cls.RESULTS_SAVE_DIR,
        }


class ExperimentConfig(Config):
    """
    Extended configuration for specific experiments.
    Inherit from Config and override specific parameters for different experiments.
    """
    
    # Example: Experiment with reduced feature set
    class ReducedFeatures(Config):
        """Configuration for reduced feature experiment."""
        PRIORITY_FEATURES = [
            'Shipping Mode',
            'Days for Delivery',
            'Order Priority',
            'Quantity Ordered',
        ]
    
    # Example: Experiment with more aggressive tuning
    class AggressiveTuning(Config):
        """Configuration with expanded hyperparameter grid."""
        RANDOM_FOREST_GRID = {
            'n_estimators': [50, 100, 150, 200, 250, 300],
            'max_depth': [5, 10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
        }
        
        XGBOOST_GRID = {
            'learning_rate': [0.001, 0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7, 9],
            'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
        }
    
    # Example: Fast tuning for quick iterations
    class FastTuning(Config):
        """Configuration for rapid prototyping."""
        CV_FOLDS = 3
        
        RANDOM_FOREST_GRID = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20],
        }
        
        XGBOOST_GRID = {
            'learning_rate': [0.05, 0.1],
            'max_depth': [5, 7],
        }


if __name__ == '__main__':
    """
    Example usage of configuration module.
    """
    # Use default configuration
    config = Config()
    print("Default Random Forest Grid:", config.RANDOM_FOREST_GRID)
    print("Default Data Path:", config.DATASET_PATH)
    
    # Use experiment configuration
    fast_config = ExperimentConfig.FastTuning()
    print("\nFast Tuning Grid:", fast_config.RANDOM_FOREST_GRID)
    
    # Get all configuration as dictionary
    all_config = config.to_dict()
    print("\nAll Configuration:", all_config)
