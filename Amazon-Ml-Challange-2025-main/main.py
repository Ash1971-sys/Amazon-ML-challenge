import os
import sys
import json
import logging
import argparse
import pandas as pd
import numpy as np
from typing import Optional

# Import our custom modules
from data_preprocessing import DataPreprocessor
from pricing_model import PricingModel

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Main function to train the model and generate predictions."""
    parser = argparse.ArgumentParser(description='Train pricing prediction model')
    parser.add_argument('--mode', type=str, choices=['train', 'predict', 'full'], default='full',
                        help='Mode: train (train model), predict (generate predictions), full (both)')
    parser.add_argument('--config', type=str, default='config.json', help='Path to config file')
    parser.add_argument('--model_name', type=str, default='best_model', help='Name of the model to save/load')

    args = parser.parse_args()

    # Load configuration
    if not os.path.exists(args.config):
        logger.error(f"Config file not found: {args.config}")
        return

    with open(args.config, 'r') as f:
        config = json.load(f)

    logger.info("=== ML Pricing Challenge - Smart Product Pricing ===")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Config: {args.config}")

    # Initialize preprocessor and model
    preprocessor = DataPreprocessor(args.config)
    model = PricingModel(args.config)

    if args.mode in ['train', 'full']:
        logger.info("=== TRAINING PHASE ===")

        # Load and preprocess data
        logger.info("Loading data...")
        train_df, test_df = preprocessor.load_data()

        # Prepare features
        logger.info("Preparing features...")
        X_train, X_test, feature_names = preprocessor.prepare_features(train_df, test_df)

        # Get target variable
        y_train = preprocessor.get_target_variable(train_df)

        # Split data for validation
        logger.info("Splitting data for validation...")
        X_train_split, X_val_split, y_train_split, y_val_split = preprocessor.split_data(X_train, y_train)

        # Initialize and train models
        logger.info("Initializing models...")
        model.initialize_models()

        logger.info("Training models...")
        performance_results = model.train_models(X_train_split, X_val_split, y_train_split, y_val_split)

        # Save the best model
        logger.info("Saving best model...")
        model.save_model(args.model_name)

        # Plot feature importance and predictions vs actual
        logger.info("Generating plots...")
        model.plot_feature_importance(feature_names)
        model.plot_predictions_vs_actual(y_val_split, model.best_model.predict(X_val_split))

        # Print performance summary
        logger.info("=== MODEL PERFORMANCE SUMMARY ===")
        for model_name, results in performance_results.items():
            if 'error' not in results:
                logger.info(f"{model_name.upper()}:")
                logger.info(f"  MAE: {results['MAE']".4f"}")
                logger.info(f"  RMSE: {results['RMSE']".4f"}")
                logger.info(f"  R2: {results['R2']".4f"}")
                logger.info(f"  SMAPE: {results['SMAPE']".4f"}%")
                logger.info("")

    if args.mode in ['predict', 'full']:
        logger.info("=== PREDICTION PHASE ===")

        # Load test data
        logger.info("Loading test data...")
        train_df, test_df = preprocessor.load_data()

        # Prepare test features
        logger.info("Preparing test features...")
        X_train_dummy, X_test, feature_names = preprocessor.prepare_features(train_df, test_df)

        # Load the trained model
        model_path = os.path.join(config['model_save_path'], f'{args.model_name}.pkl')
        if os.path.exists(model_path):
            logger.info(f"Loading model from {model_path}...")
            model.load_model(model_path)
        else:
            logger.error(f"Model not found: {model_path}")
            logger.info("Please train the model first using --mode train")
            return

        # Generate predictions
        logger.info("Generating predictions...")
        predictions = model.predict(X_test)

        # Generate submission file
        logger.info("Generating submission file...")
        output_file = os.path.join(config['dataset_path'], 'test_out.csv')
        submission_df = model.generate_submission_file(test_df, predictions, output_file)

        # Validate submission file
        logger.info("Validating submission file...")
        validate_submission(submission_df, test_df)

        logger.info("=== PREDICTION COMPLETE ===")
        logger.info(f"Submission file: {output_file}")
        logger.info(f"Total predictions: {len(submission_df)}")

def validate_submission(submission_df: pd.DataFrame, test_df: pd.DataFrame):
    """Validate that the submission file matches requirements."""
    logger.info("Validating submission file...")

    # Check if sample_ids match
    submission_ids = set(submission_df['sample_id'])
    test_ids = set(test_df['sample_id'])

    if submission_ids != test_ids:
        logger.warning("Sample IDs don't match between submission and test files")
        missing_ids = test_ids - submission_ids
        extra_ids = submission_ids - test_ids
        if missing_ids:
            logger.warning(f"Missing IDs: {len(missing_ids)}")
        if extra_ids:
            logger.warning(f"Extra IDs: {len(extra_ids)}")
    else:
        logger.info("✓ Sample IDs match")

    # Check if all prices are positive
    negative_prices = (submission_df['price'] <= 0).sum()
    if negative_prices > 0:
        logger.warning(f"Found {negative_prices} non-positive prices")
    else:
        logger.info("✓ All prices are positive")

    # Check required columns
    required_columns = {'sample_id', 'price'}
    if not required_columns.issubset(submission_df.columns):
        logger.error(f"Missing required columns. Required: {required_columns}")
    else:
        logger.info("✓ Required columns present")

    # Check data types
    if not pd.api.types.is_numeric_dtype(submission_df['price']):
        logger.error("Price column is not numeric")
    else:
        logger.info("✓ Price column is numeric")

    logger.info(f"Submission file shape: {submission_df.shape}")
    logger.info(f"Price range: {submission_df['price'].min()".2f"} - {submission_df['price'].max()".2f"}")

def create_sample_prediction():
    """Create a sample prediction for testing purposes."""
    logger.info("Creating sample prediction...")

    # This is a simple function for testing - in practice, you'd use the full pipeline
    import random

    def predictor(sample_id, catalog_content, image_link):
        """Simple predictor for testing."""
        # Generate random price based on text features
        base_price = random.uniform(5.0, 500.0)

        # Adjust based on pack quantity if mentioned
        pack_match = re.search(r'Pack of (\d+)', str(catalog_content))
        if pack_match:
            pack_size = float(pack_match.group(1))
            base_price *= pack_size * 0.1  # Simple scaling

        # Adjust based on weight if mentioned
        weight_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:oz|ounce)', str(catalog_content), re.IGNORECASE)
        if weight_match:
            weight = float(weight_match.group(1))
            base_price *= weight * 0.05  # Simple scaling

        return round(max(base_price, 0.1), 2)

    # Load sample test data
    sample_test_path = os.path.join("D:/student_resource/student_resource/dataset", 'sample_test.csv')
    if os.path.exists(sample_test_path):
        sample_df = pd.read_csv(sample_test_path)

        # Generate predictions
        sample_df['price'] = sample_df.apply(
            lambda row: predictor(row['sample_id'], row['catalog_content'], row['image_link']),
            axis=1
        )

        # Save sample output
        sample_output_path = os.path.join("D:/student_resource/student_resource/dataset", 'sample_test_out.csv')
        sample_df[['sample_id', 'price']].to_csv(sample_output_path, index=False)

        logger.info(f"Sample prediction completed. Output: {sample_output_path}")

if __name__ == "__main__":
    main()
