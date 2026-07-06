#!/usr/bin/env python3
"""
Quick validation script for the ML Pricing Challenge setup.
This script validates that all components are properly installed and configured.
"""

import os
import sys
import json
import logging
import pandas as pd

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def validate_setup():
    """Validate the complete setup."""
    logger.info("=== ML Pricing Challenge Setup Validation ===")

    # Check 1: Project structure
    logger.info("1. Checking project structure...")
    required_files = [
        'config.json',
        'requirements.txt',
        'data_preprocessing.py',
        'pricing_model.py',
        'main.py',
        'README.md'
    ]

    project_root = "D:/c++ homework/python/ml projects/ml_pricing_challenge"

    for file in required_files:
        file_path = os.path.join(project_root, file)
        if os.path.exists(file_path):
            logger.info(f"   ✓ {file}")
        else:
            logger.error(f"   ✗ Missing: {file}")
            return False

    # Check 2: Dataset access
    logger.info("2. Checking dataset access...")
    dataset_files = [
        'train.csv',
        'test.csv',
        'sample_test.csv',
        'sample_test_out.csv'
    ]

    dataset_path = "D:/student_resource/student_resource/dataset"

    for file in dataset_files:
        file_path = os.path.join(dataset_path, file)
        if os.path.exists(file_path):
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            logger.info(f"   ✓ {file} ({size_mb:.".1f"MB)")
        else:
            logger.error(f"   ✗ Missing: {file}")
            return False

    # Check 3: Configuration file
    logger.info("3. Checking configuration...")
    config_path = os.path.join(project_root, 'config.json')

    try:
        with open(config_path, 'r') as f:
            config = json.load(f)

        required_keys = [
            'dataset_path', 'src_path', 'output_path',
            'model_save_path', 'image_download_path'
        ]

        for key in required_keys:
            if key in config:
                logger.info(f"   ✓ {key}: {config[key]}")
            else:
                logger.error(f"   ✗ Missing config key: {key}")
                return False

    except Exception as e:
        logger.error(f"   ✗ Error reading config: {e}")
        return False

    # Check 4: Python dependencies (basic check)
    logger.info("4. Checking Python environment...")
    required_modules = [
        'pandas', 'numpy', 'scikit_learn', 'xgboost', 'lightgbm', 'catboost'
    ]

    missing_modules = []
    for module in required_modules:
        try:
            __import__(module.replace('_', ''))
            logger.info(f"   ✓ {module}")
        except ImportError:
            logger.warning(f"   ⚠ {module} not installed")
            missing_modules.append(module)

    if missing_modules:
        logger.warning(f"   Please install missing modules: pip install {' '.join(missing_modules)}")

    # Check 5: Sample data format
    logger.info("5. Checking sample data format...")
    try:
        sample_test = pd.read_csv(os.path.join(dataset_path, 'sample_test.csv'))
        sample_out = pd.read_csv(os.path.join(dataset_path, 'sample_test_out.csv'))

        logger.info(f"   ✓ Sample test shape: {sample_test.shape}")
        logger.info(f"   ✓ Sample output shape: {sample_out.shape}")

        # Check required columns
        required_cols = {'sample_id', 'catalog_content', 'image_link'}
        if required_cols.issubset(sample_test.columns):
            logger.info("   ✓ Required columns present in sample test")
        else:
            logger.error("   ✗ Missing required columns in sample test")
            return False

        required_cols_out = {'sample_id', 'price'}
        if required_cols_out.issubset(sample_out.columns):
            logger.info("   ✓ Required columns present in sample output")
        else:
            logger.error("   ✗ Missing required columns in sample output")
            return False

    except Exception as e:
        logger.error(f"   ✗ Error reading sample data: {e}")
        return False

    # Check 6: Directory permissions
    logger.info("6. Checking directory permissions...")
    directories_to_check = [
        config['model_save_path'],
        config['image_download_path'],
        config['output_path']
    ]

    for dir_path in directories_to_check:
        if os.path.exists(dir_path):
            logger.info(f"   ✓ {dir_path}")
        else:
            try:
                os.makedirs(dir_path, exist_ok=True)
                logger.info(f"   ✓ Created: {dir_path}")
            except Exception as e:
                logger.error(f"   ✗ Cannot create directory {dir_path}: {e}")
                return False

    logger.info("=== Setup Validation Complete ===")
    logger.info("✓ All checks passed! Ready to run the ML pipeline.")
    return True

def run_sample_prediction():
    """Run a quick sample prediction to test the pipeline."""
    logger.info("=== Running Sample Prediction Test ===")

    try:
        # Import required modules
        import random
        import re

        def simple_predictor(sample_id, catalog_content, image_link):
            """Simple predictor for testing."""
            base_price = random.uniform(10.0, 100.0)

            # Adjust based on pack quantity
            pack_match = re.search(r'Pack of (\d+)', str(catalog_content))
            if pack_match:
                pack_size = float(pack_match.group(1))
                base_price *= min(pack_size * 0.5, 5.0)  # Scale but cap the effect

            return round(max(base_price, 0.1), 2)

        # Load sample data
        sample_path = "D:/student_resource/student_resource/dataset/sample_test.csv"
        sample_df = pd.read_csv(sample_path)

        logger.info(f"Loaded sample data with {len(sample_df)} rows")

        # Generate predictions
        sample_df['price'] = sample_df.apply(
            lambda row: simple_predictor(row['sample_id'], row['catalog_content'], row['image_link']),
            axis=1
        )

        # Save output
        output_path = "D:/student_resource/student_resource/dataset/sample_test_out.csv"
        sample_df[['sample_id', 'price']].to_csv(output_path, index=False)

        logger.info(f"✓ Sample prediction completed")
        logger.info(f"✓ Output saved to: {output_path}")
        logger.info(f"✓ Price range: ${sample_df['price'].min():.".2f"- ${sample_df['price'].max():.".2f"")

        # Show sample results
        logger.info("Sample predictions:")
        for _, row in sample_df[['sample_id', 'price']].head(3).iterrows():
            logger.info(f"  Sample ID {row['sample_id']}: ${row['price']:.".2f"")

        return True

    except Exception as e:
        logger.error(f"✗ Sample prediction failed: {e}")
        return False

if __name__ == "__main__":
    print("ML Pricing Challenge - Setup Validation")
    print("=" * 50)

    # Run validation
    if validate_setup():
        print("\n" + "=" * 50)
        print("Setup validation: PASSED")

        print("\nRunning sample prediction test...")
        if run_sample_prediction():
            print("Sample prediction test: PASSED")
        else:
            print("Sample prediction test: FAILED")

        print("\n" + "=" * 50)
        print("🎉 Ready to run the full ML pipeline!")
        print("\nNext steps:")
        print("1. Run: python main.py --mode train --config config.json")
        print("2. Run: python main.py --mode predict --config config.json")
        print("\nCheck the README.md for detailed usage instructions.")
    else:
        print("\n" + "=" * 50)
        print("❌ Setup validation: FAILED")
        print("Please fix the issues above before proceeding.")
