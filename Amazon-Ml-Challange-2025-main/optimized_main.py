import pandas as pd
import numpy as np
import re
import os
import json
import logging
import sys
from typing import Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import joblib

# Add the source path for utils
sys.path.append("D:/student_resource/student_resource/src")
from utils import download_images

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OptimizedPricingModel:
    """Optimized ML model for product price prediction."""

    def __init__(self, config_path: str):
        """Initialize the model with configuration settings."""
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        self.models = {}
        self.best_model = None
        self.scaler = StandardScaler()

    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract all features efficiently."""
        logger.info("Extracting features...")
        df = df.copy()

        # Text length features
        df['text_length'] = df['catalog_content'].astype(str).str.len()
        df['word_count'] = df['catalog_content'].astype(str).str.split().str.len()

        # Pack quantity extraction
        df['pack_quantity'] = df['catalog_content'].astype(str).apply(self._extract_pack_quantity)

        # Weight/volume extraction
        df['weight_oz'] = df['catalog_content'].astype(str).apply(self._extract_weight_oz)

        # Brand extraction
        df['brand'] = df['catalog_content'].astype(str).apply(self._extract_brand)

        # Unit extraction
        df['unit'] = df['catalog_content'].astype(str).apply(self._extract_unit)

        # Average word length
        df['avg_word_length'] = df['catalog_content'].astype(str).apply(self._get_avg_word_length)

        # Price statistics (for training data only)
        if 'price' in df.columns:
            df['price_log'] = np.log1p(df['price'])
            df['price_sqrt'] = np.sqrt(df['price'])

        return df

    def _extract_pack_quantity(self, text: str) -> float:
        """Extract pack quantity efficiently."""
        try:
            # Look for "Pack of X" pattern
            pack_match = re.search(r'Pack of (\d+)', str(text), re.IGNORECASE)
            if pack_match:
                return float(pack_match.group(1))

            # Look for "X Pack" pattern
            pack_match2 = re.search(r'(\d+) Pack', str(text), re.IGNORECASE)
            if pack_match2:
                return float(pack_match2.group(1))

            # Look for Value field
            value_match = re.search(r'Value:\s*(\d+\.?\d*)', str(text))
            if value_match:
                return float(value_match.group(1))

            return 1.0
        except:
            return 1.0

    def _extract_weight_oz(self, text: str) -> float:
        """Extract weight in ounces."""
        try:
            # Look for weight patterns
            weight_patterns = [
                r'(\d+(?:\.\d+)?)\s*(?:oz|ounce|fl oz)',
                r'(\d+(?:\.\d+)?)\s*Ounce'
            ]

            for pattern in weight_patterns:
                match = re.search(pattern, str(text), re.IGNORECASE)
                if match:
                    return float(match.group(1))

            return 0.0
        except:
            return 0.0

    def _extract_brand(self, text: str) -> str:
        """Extract brand information."""
        try:
            # Look for common brand patterns
            brand_match = re.search(r'Brand:\s*([^\n\r]+)', str(text))
            if brand_match:
                brand = brand_match.group(1).strip()
                return brand[:30] if len(brand) > 30 else brand
            return 'unknown'
        except:
            return 'unknown'

    def _extract_unit(self, text: str) -> str:
        """Extract unit of measurement."""
        try:
            unit_match = re.search(r'Unit:\s*(\w+)', str(text))
            if unit_match:
                unit = unit_match.group(1).lower()
                if unit in ['fl oz', 'ounce', 'oz', 'count', 'pack', 'bottle', 'can', 'jar']:
                    return unit
            return 'count'
        except:
            return 'count'

    def _get_avg_word_length(self, text: str) -> float:
        """Calculate average word length."""
        try:
            words = str(text).split()
            if not words:
                return 0.0
            return np.mean([len(word) for word in words])
        except:
            return 0.0

    def initialize_models(self):
        """Initialize optimized ML models."""
        logger.info("Initializing models...")

        # Linear Regression (baseline)
        self.models['linear'] = LinearRegression()

        # Random Forest (optimized)
        self.models['rf'] = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )

        # XGBoost (optimized)
        self.models['xgb'] = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=12,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )

        # LightGBM (optimized)
        self.models['lgb'] = lgb.LGBMRegressor(
            n_estimators=300,
            max_depth=12,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )

        # CatBoost (optimized)
        self.models['catboost'] = CatBoostRegressor(
            iterations=300,
            depth=12,
            learning_rate=0.05,
            random_state=42,
            verbose=False
        )

        # Gradient Boosting (optimized)
        self.models['gbm'] = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=12,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42
        )

        logger.info(f"Initialized {len(self.models)} models")

    def train_models(self, X_train: np.ndarray, X_val: np.ndarray,
                    y_train: np.ndarray, y_val: np.ndarray) -> dict:
        """Train all models and evaluate performance."""
        logger.info("Training models...")
        performance_results = {}

        for name, model in self.models.items():
            logger.info(f"Training {name}...")

            try:
                # Train the model
                model.fit(X_train, y_train)

                # Make predictions on validation set
                y_pred = model.predict(X_val)

                # Ensure positive predictions
                y_pred = np.maximum(y_pred, 0.1)

                # Calculate metrics
                mae = mean_absolute_error(y_val, y_pred)
                mse = mean_squared_error(y_val, y_pred)
                rmse = np.sqrt(mse)
                r2 = r2_score(y_val, y_pred)

                # Calculate SMAPE
                smape = self._calculate_smape(y_val, y_pred)

                performance_results[name] = {
                    'MAE': mae,
                    'RMSE': rmse,
                    'R2': r2,
                    'SMAPE': smape,
                    'model': model
                }

                logger.info(f"{name} - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}, SMAPE: {smape:.4f}")

            except Exception as e:
                logger.error(f"Error training {name}: {str(e)}")
                performance_results[name] = {'error': str(e)}

        # Select best model based on SMAPE
        valid_results = {k: v for k, v in performance_results.items() if 'error' not in v}
        if valid_results:
            best_model_name = min(valid_results, key=lambda x: valid_results[x]['SMAPE'])
            self.best_model = valid_results[best_model_name]['model']
            logger.info(f"Best model: {best_model_name} with SMAPE: {valid_results[best_model_name]['SMAPE']:.4f}")

        return performance_results

    def _calculate_smape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Symmetric Mean Absolute Percentage Error."""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # Avoid division by zero
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        smape = np.mean(np.abs(y_pred - y_true) / denominator) * 100

        return smape

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Make predictions using the best model."""
        if self.best_model is None:
            raise ValueError("No trained model available. Please train models first.")

        logger.info("Making predictions...")
        predictions = self.best_model.predict(X_test)

        # Ensure positive predictions
        predictions = np.maximum(predictions, 0.1)

        logger.info(f"Generated {len(predictions)} predictions")
        logger.info(f"Prediction range: {predictions.min():.2f} - {predictions.max():.2f}")

        return predictions

    def save_model(self, model_name: str = 'best_model'):
        """Save the best model to disk."""
        if self.best_model is None:
            raise ValueError("No model to save")

        model_path = os.path.join(self.config['model_save_path'], f'{model_name}.pkl')
        os.makedirs(self.config['model_save_path'], exist_ok=True)
        joblib.dump(self.best_model, model_path)
        logger.info(f"Model saved to {model_path}")

    def load_model(self, model_path: str):
        """Load a trained model from disk."""
        self.best_model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")

def main():
    """Main function to train the model and generate predictions."""
    logger.info("=== OPTIMIZED ML Pricing Challenge ===")

    # Load configuration
    config_path = "D:/c++ homework/python/ml projects/ml_pricing_challenge/config.json"

    if not os.path.exists(config_path):
        logger.error(f"Config file not found: {config_path}")
        return

    with open(config_path, 'r') as f:
        config = json.load(f)

    # Initialize model
    model = OptimizedPricingModel(config_path)

    # Load and preprocess data
    logger.info("Loading data...")
    train_path = os.path.join(config['dataset_path'], 'train.csv')
    test_path = os.path.join(config['dataset_path'], 'test.csv')

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    logger.info(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")

    # Extract features
    train_processed = model.extract_features(train_df)
    test_processed = model.extract_features(test_df)

    # Define feature columns (only features available in both train and test)
    base_feature_cols = [
        'text_length', 'word_count', 'pack_quantity',
        'weight_oz', 'avg_word_length'
    ]

    # For training, we can use additional price-based features
    train_feature_cols = base_feature_cols.copy()
    if 'price' in train_processed.columns:
        train_feature_cols.extend(['price_log', 'price_sqrt'])

    # Prepare feature matrices
    logger.info("Preparing feature matrices...")
    X = train_processed[base_feature_cols].values
    y = train_processed['price'].values

    # Handle missing values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Split data for validation
    logger.info("Splitting data for validation...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.1, random_state=42
    )

    # Scale features (using only base features for consistency)
    X_train = model.scaler.fit_transform(X_train)
    X_val = model.scaler.transform(X_val)

    # Initialize and train models
    logger.info("Initializing models...")
    model.initialize_models()

    logger.info("Training models...")
    performance_results = model.train_models(X_train, X_val, y_train, y_val)

    # Save the best model
    logger.info("Saving best model...")
    model.save_model('optimized_best_model')

    # Print performance summary
    logger.info("=== MODEL PERFORMANCE SUMMARY ===")
    for model_name, results in performance_results.items():
        if 'error' not in results:
            logger.info(f"{model_name.upper()}:")
            logger.info(f"  MAE: {results['MAE']:.4f}")
            logger.info(f"  RMSE: {results['RMSE']:.4f}")
            logger.info(f"  R2: {results['R2']:.4f}")
            logger.info(f"  SMAPE: {results['SMAPE']:.4f}%")
            logger.info("")

    # Generate predictions for test set
    logger.info("=== GENERATING PREDICTIONS ===")

    # Prepare test features (use only base features, not price-based features)
    X_test = test_processed[base_feature_cols].values
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = model.scaler.transform(X_test)

    # Generate predictions
    predictions = model.predict(X_test)

    # Create submission file
    submission_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': predictions
    })

    # Save predictions
    output_file = os.path.join(config['dataset_path'], 'test_out.csv')
    submission_df.to_csv(output_file, index=False)

    logger.info(f"✓ Submission file saved: {output_file}")
    logger.info(f"✓ Total predictions: {len(submission_df)}")
    logger.info(f"✓ Price range: ${submission_df['price'].min():.2f} - ${submission_df['price'].max():.2f}")

    # Validate submission
    logger.info("Validating submission...")
    assert len(submission_df) == len(test_df), "Sample count mismatch"
    assert (submission_df['price'] > 0).all(), "Negative prices found"
    assert submission_df['sample_id'].equals(test_df['sample_id']), "Sample IDs don't match"

    logger.info("✓ All validation checks passed!")
    logger.info("🎉 OPTIMIZED MODEL TRAINING AND PREDICTION COMPLETE!")

if __name__ == "__main__":
    main()
