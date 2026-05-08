"""
data_engineering.py

Module for data loading, feature engineering, and preprocessing for the
"Late Delivery Risk" prediction model using the DataCo Smart Supply Chain dataset.

This module handles:
- Loading large datasets from CSV files
- Feature selection from 52 columns (prioritizing shipping and order data)
- Target variable encoding (Delivery Status -> Binary Classification)
- Data validation and quality checks
- Train-test split with stratification

Author: ML Engineer
Date: May 2026
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataEngineer:
    """
    Handles data loading, preprocessing, and feature engineering for supply chain data.

    Attributes:
        data (pd.DataFrame): The loaded dataset
        feature_cols (List[str]): Selected feature columns for modeling
        target_col (str): Target variable column name
        label_encoders (Dict): Dictionary storing encoders for categorical features
    """

    def __init__(self, target_col: str = 'Delivery Status'):
        """
        Initialize the DataEngineer.

        Args:
            target_col (str): Name of the target column. Defaults to 'Delivery Status'.
        """
        self.data = None
        self.feature_cols = []
        self.target_col = target_col
        self.label_encoders = {}
        logger.info("DataEngineer initialized")

    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load the supply chain dataset from a CSV file.

        Args:
            filepath (str): Path to the CSV file containing the dataset

        Returns:
            pd.DataFrame: Loaded dataset

        Raises:
            FileNotFoundError: If the file does not exist
            pd.errors.ParserError: If the file cannot be parsed as CSV
        """
        try:
            self.data = pd.read_csv(filepath)
            logger.info(f"Dataset loaded successfully from {filepath}")
            logger.info(f"Dataset shape: {self.data.shape}")
            return self.data
        except FileNotFoundError:
            logger.error(f"File not found: {filepath}")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise

    def perform_eda(self) -> Dict:
        """
        Perform exploratory data analysis on the loaded dataset.

        Returns:
            Dict: Dictionary containing EDA statistics (missing values, dtypes, etc.)
        """
        if self.data is None:
            logger.error("Data not loaded. Call load_data() first.")
            return {}

        eda_stats = {
            'shape': self.data.shape,
            'missing_values': self.data.isnull().sum(),
            'data_types': self.data.dtypes,
            'duplicates': self.data.duplicated().sum(),
        }
        logger.info(f"EDA Summary: {eda_stats['shape'][0]} rows, {eda_stats['shape'][1]} columns")
        logger.info(f"Missing values: {eda_stats['missing_values'].sum()} total")
        return eda_stats

    def select_features(self, priority_features: List[str] = None) -> List[str]:
        """
        Perform feature selection prioritizing shipping and order-related columns.

        This method identifies the most relevant features from the 52-column dataset,
        prioritizing shipping data, order metrics, and logistics-related attributes.

        Args:
            priority_features (List[str], optional): List of priority features to include.
                If None, uses default shipping/order features.

        Returns:
            List[str]: List of selected feature column names

        Note:
            - Excludes ID columns, timestamps, and redundant features
            - Prioritizes: Shipping Mode, Order Priority, Product, Location, Quantity, Price
            - Handles categorical and numerical features separately
        """
        if self.data is None:
            logger.error("Data not loaded. Call load_data() first.")
            return []

        if priority_features is None:
            # Default priority features for supply chain data
            priority_features = [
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

        # Filter available columns
        available_features = [f for f in priority_features if f in self.data.columns]
        
        # Remove target column from features
        self.feature_cols = [f for f in available_features if f != self.target_col]
        
        logger.info(f"Selected {len(self.feature_cols)} features for modeling")
        logger.info(f"Features: {self.feature_cols}")
        
        return self.feature_cols

    def encode_target(self) -> Tuple[np.ndarray, Dict]:
        """
        Encode the target variable (Delivery Status) into binary classification.

        Maps delivery statuses to binary labels:
        - 'Late' or 'Delayed' -> 1
        - 'On Time' or 'Early' -> 0

        Returns:
            Tuple[np.ndarray, Dict]: Encoded target array and encoding mapping dictionary

        Raises:
            ValueError: If target column not found in dataset
        """
        if self.target_col not in self.data.columns:
            logger.error(f"Target column '{self.target_col}' not found in dataset")
            raise ValueError(f"Target column '{self.target_col}' not found")

        # Create binary encoding for delivery status
        target_mapping = {
            'Late': 1,
            'Delayed': 1,
            'On Time': 0,
            'Early': 0,
        }

        target = self.data[self.target_col].map(target_mapping)
        
        if target.isnull().any():
            logger.warning("Some target values could not be mapped. Setting to 0.")
            target = target.fillna(0).astype(int)

        logger.info(f"Target encoding completed. Class distribution:\n{target.value_counts()}")
        return target.values, target_mapping

    def handle_missing_values(self, strategy: str = 'mean') -> None:
        """
        Handle missing values in the dataset.

        Args:
            strategy (str): Strategy for handling missing values.
                Options: 'mean', 'median', 'drop'. Defaults to 'mean'.

        Note:
            - Numerical columns: Filled with mean/median
            - Categorical columns: Filled with mode or 'Unknown'
        """
        if self.data is None:
            logger.error("Data not loaded. Call load_data() first.")
            return

        initial_missing = self.data[self.feature_cols].isnull().sum().sum()
        
        for col in self.feature_cols:
            if self.data[col].isnull().any():
                if self.data[col].dtype in ['float64', 'int64']:
                    fill_value = self.data[col].mean() if strategy == 'mean' else self.data[col].median()
                    self.data[col].fillna(fill_value, inplace=True)
                else:
                    self.data[col].fillna(self.data[col].mode()[0] if not self.data[col].mode().empty else 'Unknown', inplace=True)

        final_missing = self.data[self.feature_cols].isnull().sum().sum()
        logger.info(f"Missing values handled: {initial_missing} -> {final_missing}")

    def encode_categorical_features(self) -> Dict:
        """
        Encode categorical features using LabelEncoder.

        Returns:
            Dict: Dictionary mapping categorical columns to their encoders

        Note:
            - Stores encoders for later inverse transformation
            - Converts all categorical features to numerical format
        """
        categorical_cols = self.data[self.feature_cols].select_dtypes(include=['object']).columns

        for col in categorical_cols:
            le = LabelEncoder()
            self.data[col] = le.fit_transform(self.data[col].astype(str))
            self.label_encoders[col] = le
            logger.info(f"Encoded {col}: {len(le.classes_)} unique classes")

        return self.label_encoders

    def scale_features(self, scaler_type: str = 'standard') -> StandardScaler:
        """
        Scale numerical features to standardized format.

        Args:
            scaler_type (str): Type of scaler to use. Currently supports 'standard'.
                Defaults to 'standard' (zero mean, unit variance).

        Returns:
            StandardScaler: Fitted scaler object for inverse transformation

        Note:
            - Uses StandardScaler for zero mean and unit variance
            - Fit and transform on the selected features
        """
        scaler = StandardScaler()
        self.data[self.feature_cols] = scaler.fit_transform(self.data[self.feature_cols])
        logger.info(f"Features scaled using {scaler_type} scaler")
        return scaler

    def prepare_data(self, test_size: float = 0.2, random_state: int = 42) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        """
        Prepare the complete data pipeline: encoding, handling missing values, scaling, and splitting.

        Args:
            test_size (float): Proportion of data to use for testing. Defaults to 0.2.
            random_state (int): Random seed for reproducibility. Defaults to 42.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                X_train, X_test, y_train, y_test

        Note:
            - Applies stratified split to maintain class distribution
            - Handles missing values before scaling
            - Encodes categorical features
        """
        if self.data is None:
            logger.error("Data not loaded. Call load_data() first.")
            raise ValueError("Data not loaded. Call load_data() first.")

        # Handle missing values
        self.handle_missing_values(strategy='mean')

        # Encode categorical features
        self.encode_categorical_features()

        # Encode target
        y, _ = self.encode_target()

        # Get feature matrix
        X = self.data[self.feature_cols].values

        # Scale features
        scaler = self.scale_features()

        # Stratified train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        logger.info(f"Data prepared: X_train={X_train.shape}, X_test={X_test.shape}")
        logger.info(f"Class distribution - Train: {np.bincount(y_train)} | Test: {np.bincount(y_test)}")

        return X_train, X_test, y_train, y_test


def main():
    """
    Example usage of the DataEngineer class.
    """
    # Initialize DataEngineer
    engineer = DataEngineer()

    # Load data (update path as needed)
    data_path = 'data/supply_chain_data.csv'
    try:
        engineer.load_data(data_path)

        # Perform EDA
        eda_stats = engineer.perform_eda()

        # Select features
        engineer.select_features()

        # Prepare data
        X_train, X_test, y_train, y_test = engineer.prepare_data()

        logger.info("Data preparation completed successfully!")
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")

    except Exception as e:
        logger.error(f"Error in main: {str(e)}")


if __name__ == '__main__':
    main()
