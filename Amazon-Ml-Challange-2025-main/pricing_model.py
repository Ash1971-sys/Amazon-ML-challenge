import pandas as pd
import numpy as np
import json
import logging
import os
from typing import Tuple, List, Dict, Any
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PricingModel:
    """Main ML model for product price prediction."""

    def __init__(self, config_path: str):
        """Initialize the model with configuration settings."""
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        self.models = {}
        self.model_performance = {}
        self.best_model = None

    def initialize_models(self):
        """Initialize different ML models for comparison."""
        logger.info("Initializing ML models...")

        # Linear Regression (baseline)
        self.models['linear'] = LinearRegression()

        # Random Forest
        self.models['rf'] = RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            random_state=self.config['random_state'],
            n_jobs=-1
        )

        # Gradient Boosting
        self.models['gbm'] = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=10,
            learning_rate=0.1,
            random_state=self.config['random_state']
        )

        # XGBoost
        self.models['xgb'] = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=10,
            learning_rate=0.1,
            random_state=self.config['random_state'],
            n_jobs=-1
        )

        # LightGBM
        self.models['lgb'] = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=10,
            learning_rate=0.1,
            random_state=self.config['random_state'],
            n_jobs=-1
        )

        # CatBoost
        self.models['catboost'] = CatBoostRegressor(
            iterations=100,
            depth=10,
            learning_rate=0.1,
            random_state=self.config['random_state'],
            verbose=False
        )

        logger.info(f"Initialized {len(self.models)} models")

    def train_models(self, X_train: np.ndarray, X_val: np.ndarray,
                    y_train: np.ndarray, y_val: np.ndarray) -> Dict[str, float]:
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

                # Calculate SMAPE (Symmetric Mean Absolute Percentage Error)
                smape = self._calculate_smape(y_val, y_pred)

                performance_results[name] = {
                    'MAE': mae,
                    'RMSE': rmse,
                    'R2': r2,
                    'SMAPE': smape,
                    'model': model
                }

                logger.info(f"{name} - MAE: {mae".4f"}, RMSE: {rmse".4f"}, R2: {r2".4f"}, SMAPE: {smape".4f"}")

            except Exception as e:
                logger.error(f"Error training {name}: {str(e)}")
                performance_results[name] = {'error': str(e)}

        # Select best model based on SMAPE (lower is better)
        valid_results = {k: v for k, v in performance_results.items() if 'error' not in v}
        if valid_results:
            best_model_name = min(valid_results, key=lambda x: valid_results[x]['SMAPE'])
            self.best_model = valid_results[best_model_name]['model']
            logger.info(f"Best model: {best_model_name} with SMAPE: {valid_results[best_model_name]['SMAPE']".4f"}")

        self.model_performance = performance_results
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
        logger.info(f"Prediction range: {predictions.min()".2f"} - {predictions.max()".2f"}")

        return predictions

    def save_model(self, model_name: str = 'best_model'):
        """Save the best model to disk."""
        if self.best_model is None:
            raise ValueError("No model to save")

        model_path = os.path.join(self.config['model_save_path'], f'{model_name}.pkl')
        joblib.dump(self.best_model, model_path)
        logger.info(f"Model saved to {model_path}")

    def load_model(self, model_path: str):
        """Load a trained model from disk."""
        self.best_model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")

    def plot_feature_importance(self, feature_names: List[str]):
        """Plot feature importance for tree-based models."""
        if self.best_model is None:
            raise ValueError("No trained model available")

        # Only works for tree-based models
        tree_models = ['rf', 'gbm', 'xgb', 'lgb', 'catboost']

        for name, model in self.models.items():
            if name in tree_models and hasattr(model, 'feature_importances_'):
                try:
                    importances = model.feature_importances_
                    indices = np.argsort(importances)[::-1]

                    plt.figure(figsize=(12, 8))
                    plt.title(f'Feature Importance - {name}')
                    plt.bar(range(len(importances)), importances[indices])
                    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
                    plt.tight_layout()

                    plot_path = os.path.join(self.config['output_path'], f'feature_importance_{name}.png')
                    plt.savefig(plot_path)
                    plt.close()
                    logger.info(f"Feature importance plot saved to {plot_path}")
                    break  # Only plot for the first available tree model
                except:
                    continue

    def plot_predictions_vs_actual(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str = 'Best Model'):
        """Plot predictions vs actual values."""
        plt.figure(figsize=(10, 8))

        # Scatter plot
        plt.scatter(y_true, y_pred, alpha=0.6, s=10)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)

        plt.xlabel('Actual Price')
        plt.ylabel('Predicted Price')
        plt.title(f'{model_name}: Predictions vs Actual')
        plt.grid(True, alpha=0.3)

        # Add correlation coefficient
        correlation = np.corrcoef(y_true, y_pred)[0, 1]
        plt.text(0.05, 0.95, f'Correlation: {correlation".3f"}',
                transform=plt.gca().transAxes, fontsize=12,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        plot_path = os.path.join(self.config['output_path'], f'predictions_vs_actual_{model_name.lower().replace(" ", "_")}.png')
        plt.savefig(plot_path)
        plt.close()
        logger.info(f"Predictions vs actual plot saved to {plot_path}")

    def generate_submission_file(self, test_df: pd.DataFrame, predictions: np.ndarray, output_filename: str = None):
        """Generate submission file in the required format."""
        if output_filename is None:
            output_filename = os.path.join(self.config['dataset_path'], 'test_out.csv')

        # Create submission DataFrame
        submission_df = pd.DataFrame({
            'sample_id': test_df['sample_id'],
            'price': predictions
        })

        # Save to CSV
        submission_df.to_csv(output_filename, index=False)

        logger.info(f"Submission file saved to {output_filename}")
        logger.info(f"Total predictions: {len(submission_df)}")
        logger.info(f"Sample predictions:\n{submission_df.head()}")

        return submission_df
