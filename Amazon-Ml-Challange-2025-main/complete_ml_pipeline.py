"""
Complete ML Pricing Pipeline - All-in-One Module
Combines all enhancements: feature engineering, hyperparameter tuning, ensembling, and training.
Created by merging: data_preprocessing.py, enhanced_main.py, feature_engineering.py, 
hyperparameter_tuning.py, and model_ensembling.py
"""

import pandas as pd
import numpy as np
import re
import os
import json
import logging
import argparse
from pathlib import Path
from typing import Tuple, Dict, List, Any
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.base import BaseEstimator, RegressorMixin, clone
from scipy import stats
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CompletePricingModel:
    """All-in-one ML pricing model with advanced features"""

    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        self.models = {}
        self.best_model = None
        self.scaler = RobustScaler()
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='median')

    # Feature Extraction Methods
    def extract_features(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """Extract all features with advanced engineering"""
        logger.info("Extracting features...")
        df = df.copy()
        
        # Basic features
        df['text_length'] = df['catalog_content'].astype(str).str.len()
        df['word_count'] = df['catalog_content'].astype(str).str.split().str.len()
        df['avg_word_length'] = df['catalog_content'].astype(str).apply(self._get_avg_word_length)
        df['pack_quantity'] = df['catalog_content'].astype(str).apply(self._extract_pack_quantity)
        df['weight_oz'] = df['catalog_content'].astype(str).apply(self._extract_weight_oz)
        df['brand'] = df['catalog_content'].astype(str).apply(self._extract_brand)
        df['unit'] = df['catalog_content'].astype(str).apply(self._extract_unit)
        df['uppercase_count'] = df['catalog_content'].astype(str).apply(lambda x: sum(1 for c in x if c.isupper()))
        df['digit_count'] = df['catalog_content'].astype(str).apply(lambda x: sum(1 for c in x if c.isdigit()))
        df['special_char_count'] = df['catalog_content'].astype(str).apply(
            lambda x: sum(1 for c in x if not c.isalnum() and not c.isspace()))
        
        # Encode categoricals
        if is_train:
            self.label_encoders['brand'] = LabelEncoder()
            self.label_encoders['unit'] = LabelEncoder()
            df['brand_encoded'] = self.label_encoders['brand'].fit_transform(df['brand'])
            df['unit_encoded'] = self.label_encoders['unit'].fit_transform(df['unit'])
        else:
            df['brand_encoded'] = df['brand'].apply(
                lambda x: self.label_encoders['brand'].transform([x])[0] 
                if x in self.label_encoders['brand'].classes_ else -1)
            df['unit_encoded'] = df['unit'].apply(
                lambda x: self.label_encoders['unit'].transform([x])[0] 
                if x in self.label_encoders['unit'].classes_ else -1)
        
        # Interactions
        df['pack_weight_interaction'] = df['pack_quantity'] * df['weight_oz']
        df['text_pack_interaction'] = df['text_length'] * df['pack_quantity']
        df['word_weight_interaction'] = df['word_count'] * df['weight_oz']
        
        # Polynomials & Transforms
        df['pack_quantity_squared'] = df['pack_quantity'] ** 2
        df['weight_oz_squared'] = df['weight_oz'] ** 2
        df['text_length_log'] = np.log1p(df['text_length'])
        df['word_count_log'] = np.log1p(df['word_count'])
        
        # Ratios
        df['words_per_char'] = df['word_count'] / (df['text_length'] + 1)
        df['weight_per_pack'] = df['weight_oz'] / (df['pack_quantity'] + 1)
        
        return df

    def _extract_pack_quantity(self, text: str) -> float:
        try:
            if m := re.search(r'Pack of (\d+)', str(text), re.IGNORECASE):
                return float(m.group(1))
            if m := re.search(r'(\d+) Pack', str(text), re.IGNORECASE):
                return float(m.group(1))
            if m := re.search(r'Value:\s*(\d+\.?\d*)', str(text)):
                return float(m.group(1))
            return 1.0
        except:
            return 1.0

    def _extract_weight_oz(self, text: str) -> float:
        try:
            for pattern in [r'(\d+(?:\.\d+)?)\s*(?:oz|ounce|fl oz)', r'(\d+(?:\.\d+)?)\s*Ounce']:
                if m := re.search(pattern, str(text), re.IGNORECASE):
                    return float(m.group(1))
            return 0.0
        except:
            return 0.0

    def _extract_brand(self, text: str) -> str:
        try:
            if m := re.search(r'Brand:\s*([^\n\r]+)', str(text)):
                return m.group(1).strip()[:30]
            return 'unknown'
        except:
            return 'unknown'

    def _extract_unit(self, text: str) -> str:
        try:
            if m := re.search(r'Unit:\s*(\w+)', str(text)):
                unit = m.group(1).lower()
                if unit in ['fl oz', 'ounce', 'oz', 'count', 'pack', 'bottle', 'can', 'jar']:
                    return unit
            return 'count'
        except:
            return 'count'

    def _get_avg_word_length(self, text: str) -> float:
        try:
            words = str(text).split()
            return np.mean([len(w) for w in words]) if words else 0.0
        except:
            return 0.0

    # Data Preprocessing
    def handle_outliers(self, X: np.ndarray, y: np.ndarray, z_threshold: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
        """Remove outliers using z-score"""
        if np.ptp(y) == 0:
            return X, y
        z_scores = np.abs(stats.zscore(y))
        mask = z_scores < z_threshold
        logger.info(f"Removed {np.sum(~mask)} outliers ({np.sum(~mask)/len(y)*100:.2f}%)")
        return X[mask], y[mask]

    # Model Initialization
    def initialize_base_models(self) -> Dict:
        """Initialize all models"""
        return {
            'linear': LinearRegression(),
            'ridge': Ridge(alpha=1.0),
            'rf': RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
            'xgb': xgb.XGBRegressor(n_estimators=300, max_depth=12, learning_rate=0.05, random_state=42, n_jobs=-1),
            'lgb': lgb.LGBMRegressor(n_estimators=300, max_depth=12, learning_rate=0.05, random_state=42, n_jobs=-1, verbose=-1),
            'catboost': CatBoostRegressor(iterations=300, depth=12, learning_rate=0.05, random_state=42, verbose=False),
            'svr': SVR(kernel='rbf', C=1.0),
            'mlp': MLPRegressor(hidden_layer_sizes=(128, 64, 32), max_iter=500, random_state=42, early_stopping=True)
        }

    # Hyperparameter Tuning
    def tune_model(self, model, X_train, y_train, model_name: str, n_iter: int = 10):
        """Quick hyperparameter tuning"""
        param_grids = {
            'xgb': {'n_estimators': [200, 300, 500], 'max_depth': [8, 10, 12], 'learning_rate': [0.01, 0.05, 0.1]},
            'lgb': {'n_estimators': [200, 300, 500], 'max_depth': [8, 10, 12], 'learning_rate': [0.01, 0.05, 0.1]},
            'catboost': {'iterations': [200, 300, 500], 'depth': [6, 8, 10], 'learning_rate': [0.01, 0.05, 0.1]},
            'rf': {'n_estimators': [100, 200, 300], 'max_depth': [10, 15, 20]}
        }
        
        if model_name not in param_grids:
            return model
            
        search = RandomizedSearchCV(model, param_grids[model_name], n_iter=n_iter, cv=3,
                                   scoring='neg_mean_absolute_error', n_jobs=-1, random_state=42)
        search.fit(X_train, y_train)
        logger.info(f"Best params for {model_name}: {search.best_params_}")
        return search.best_estimator_

    # Training
    def train_models(self, X_train, X_val, y_train, y_val, tune_hyperparams=False) -> dict:
        """Train all models and evaluate"""
        logger.info("Training models...")
        results = {}
        base_models = self.initialize_base_models()

        for name, model in base_models.items():
            logger.info(f"Training {name}...")
            try:
                if tune_hyperparams and name in ['xgb', 'lgb', 'catboost', 'rf']:
                    model = self.tune_model(model, X_train, y_train, name)
                
                model.fit(X_train, y_train)
                self.models[name] = model
                
                y_pred = np.maximum(model.predict(X_val), 0.1)
                mae = mean_absolute_error(y_val, y_pred)
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                r2 = r2_score(y_val, y_pred)
                smape = self._calculate_smape(y_val, y_pred)
                
                results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'SMAPE': smape, 'model': model}
                logger.info(f"{name} - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}, SMAPE: {smape:.2f}%")
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                results[name] = {'error': str(e)}

        # Ensemble
        try:
            logger.info("Creating ensemble...")
            ensemble = StackingRegressor(
                estimators=[('xgb', self.models.get('xgb')), ('lgb', self.models.get('lgb')), 
                           ('catboost', self.models.get('catboost'))],
                final_estimator=Ridge(alpha=1.0), cv=3, n_jobs=-1)
            ensemble.fit(X_train, y_train)
            
            y_pred = np.maximum(ensemble.predict(X_val), 0.1)
            results['stacking'] = {
                'MAE': mean_absolute_error(y_val, y_pred),
                'RMSE': np.sqrt(mean_squared_error(y_val, y_pred)),
                'R2': r2_score(y_val, y_pred),
                'SMAPE': self._calculate_smape(y_val, y_pred),
                'model': ensemble
            }
            logger.info(f"Stacking - MAE: {results['stacking']['MAE']:.4f}")
        except Exception as e:
            logger.error(f"Ensemble error: {e}")

        # Select best
        valid = {k: v for k, v in results.items() if 'error' not in v}
        if valid:
            best_name = min(valid, key=lambda x: valid[x]['SMAPE'])
            self.best_model = valid[best_name]['model']
            logger.info(f"Best model: {best_name} (SMAPE: {valid[best_name]['SMAPE']:.2f}%)")

        return results

    def _calculate_smape(self, y_true, y_pred) -> float:
        """Calculate SMAPE"""
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        return np.mean(np.abs(y_pred - y_true) / denominator) * 100

    def predict(self, X_test) -> np.ndarray:
        """Make predictions"""
        if self.best_model is None:
            raise ValueError("No trained model available")
        predictions = self.best_model.predict(X_test)
        return np.maximum(predictions, 0.1)

    def save_model(self, model_name: str = 'complete_best_model'):
        """Save model"""
        os.makedirs(self.config['model_save_path'], exist_ok=True)
        joblib.dump(self.best_model, f"{self.config['model_save_path']}/{model_name}.pkl")
        joblib.dump(self.scaler, f"{self.config['model_save_path']}/{model_name}_scaler.pkl")
        joblib.dump(self.label_encoders, f"{self.config['model_save_path']}/{model_name}_encoders.pkl")
        joblib.dump(self.imputer, Path(self.config['model_save_path']) / f"{model_name}_imputer.pkl")
        logger.info("Model saved")


def main():
    """Main training function"""
    logger.info("=== COMPLETE ML PRICING PIPELINE ===")
    
    parser = argparse.ArgumentParser(description="Train on a local catalog and export predictions.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--dataset", type=Path, help="Directory containing train.csv and test.csv")
    parser.add_argument("--model-dir", type=Path, help="Directory for fitted model and preprocessing files")
    args = parser.parse_args()
    model = CompletePricingModel(args.config)
    config = model.config
    folder = args.dataset or Path(config["dataset_path"])
    config["model_save_path"] = str(args.model_dir or config["model_save_path"])
    for name in ("train.csv", "test.csv"):
        if not (folder / name).is_file():
            parser.error(f"Missing {folder / name}. Set --dataset to your CSV directory.")

    train_df = pd.read_csv(folder / "train.csv")
    test_df = pd.read_csv(folder / "test.csv", dtype={"sample_id": str}, keep_default_na=False)
    for frame, required in [(train_df, {"catalog_content", "price"}), (test_df, {"sample_id", "catalog_content"})]:
        missing = required.difference(frame.columns)
        if missing or frame.empty:
            parser.error(f"Expected nonempty data with columns {sorted(required)}")
        if frame["catalog_content"].fillna("").astype(str).str.strip().eq("").any():
            parser.error("Catalog descriptions cannot be empty.")
    if test_df["sample_id"].duplicated().any() or test_df["sample_id"].str.strip().eq("").any():
        parser.error("Test sample IDs must be unique and nonempty.")
    train_df["price"] = pd.to_numeric(train_df["price"], errors="coerce")
    if not np.isfinite(train_df["price"]).all() or (train_df["price"] <= 0).any():
        parser.error("Training prices must be finite and positive.")
    logger.info("Train: %s, Test: %s", train_df.shape, test_df.shape)

    # Hold out raw rows before fitting encoders, removing outliers or computing medians.
    fit_df, validation_df = train_test_split(train_df, test_size=0.15, random_state=42)
    train_processed = model.extract_features(fit_df, is_train=True)
    val_processed = model.extract_features(validation_df, is_train=False)
    test_processed = model.extract_features(test_df, is_train=False)

    # Feature columns
    feature_cols = [
        'text_length', 'word_count', 'avg_word_length', 'pack_quantity', 'weight_oz',
        'brand_encoded', 'unit_encoded', 'uppercase_count', 'digit_count', 'special_char_count',
        'pack_weight_interaction', 'text_pack_interaction', 'word_weight_interaction',
        'pack_quantity_squared', 'weight_oz_squared', 'text_length_log', 'word_count_log',
        'words_per_char', 'weight_per_pack'
    ]

    X_train, y_train = model.handle_outliers(
        train_processed[feature_cols].values, train_processed["price"].values, z_threshold=3.0
    )
    X_train = model.imputer.fit_transform(X_train)
    X_val = model.imputer.transform(val_processed[feature_cols].values)
    y_val = val_processed["price"].values

    # Scale
    X_train = model.scaler.fit_transform(X_train)
    X_val = model.scaler.transform(X_val)

    # Train
    results = model.train_models(X_train, X_val, y_train, y_val, tune_hyperparams=False)

    if model.best_model is None:
        raise RuntimeError("Training failed for all models. Check the logged errors.")
    model.save_model()

    # Summary
    logger.info("\n=== PERFORMANCE SUMMARY ===")
    for name, res in results.items():
        if 'error' not in res:
            logger.info(f"{name.upper()}: MAE={res['MAE']:.4f}, RMSE={res['RMSE']:.4f}, R2={res['R2']:.4f}, SMAPE={res['SMAPE']:.2f}%")

    # Predict
    logger.info("\n=== GENERATING PREDICTIONS ===")
    X_test = test_processed[feature_cols].values
    X_test = model.imputer.transform(X_test)
    X_test = model.scaler.transform(X_test)
    predictions = model.predict(X_test)

    # Save
    submission = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': predictions})
    output_file = folder / "complete_test_out.csv"
    submission.to_csv(output_file, index=False)

    logger.info(f"✓ Saved: {output_file}")
    logger.info(f"✓ Predictions: {len(submission)}")
    logger.info(f"✓ Price range: ${submission['price'].min():.2f} - ${submission['price'].max():.2f}")
    logger.info("🎉 COMPLETE!")


if __name__ == "__main__":
    main()
