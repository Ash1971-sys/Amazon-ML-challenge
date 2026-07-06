#!/usr/bin/env python3
"""
Quick verification script for ML Pricing Challenge setup.
"""

import sys
import os

def test_imports():
    """Test if all required modules can be imported."""
    print("Testing imports...")

    required_modules = [
        'pandas', 'numpy', 'sklearn', 'xgboost', 'lightgbm', 'catboost', 'joblib'
    ]

    missing = []
    for module in required_modules:
        try:
            __import__(module)
            print(f"✓ {module}")
        except ImportError as e:
            print(f"✗ {module}: {e}")
            missing.append(module)

    if missing:
        print(f"\n❌ Missing modules: {', '.join(missing)}")
        return False

    print("✓ All modules imported successfully!")
    return True

def test_data_loading():
    """Test data loading functionality."""
    print("\nTesting data loading...")

    try:
        import pandas as pd

        train_path = "D:/student_resource/student_resource/dataset/train.csv"
        test_path = "D:/student_resource/student_resource/dataset/test.csv"

        # Load first 1000 rows for testing
        train_df = pd.read_csv(train_path, nrows=1000)
        test_df = pd.read_csv(test_path, nrows=1000)

        print(f"✓ Training data: {train_df.shape}")
        print(f"✓ Test data: {test_df.shape}")

        # Check required columns
        required_cols = {'sample_id', 'catalog_content', 'image_link', 'price'}
        if required_cols.issubset(train_df.columns):
            print("✓ Training data has required columns")
        else:
            print("✗ Training data missing required columns")
            return False

        test_cols = {'sample_id', 'catalog_content', 'image_link'}
        if test_cols.issubset(test_df.columns):
            print("✓ Test data has required columns")
        else:
            print("✗ Test data missing required columns")
            return False

        return True

    except Exception as e:
        print(f"✗ Data loading error: {e}")
        return False

def test_feature_extraction():
    """Test feature extraction functionality."""
    print("\nTesting feature extraction...")

    try:
        import pandas as pd
        import numpy as np
        import re

        # Load sample data
        sample_path = "D:/student_resource/student_resource/dataset/sample_test.csv"
        df = pd.read_csv(sample_path)

        # Test feature extraction functions
        def extract_pack_quantity(text):
            pack_match = re.search(r'Pack of (\d+)', str(text), re.IGNORECASE)
            return float(pack_match.group(1)) if pack_match else 1.0

        def extract_weight(text):
            weight_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:oz|ounce)', str(text), re.IGNORECASE)
            return float(weight_match.group(1)) if weight_match else 0.0

        # Apply feature extraction
        df['pack_quantity'] = df['catalog_content'].apply(extract_pack_quantity)
        df['weight_oz'] = df['catalog_content'].apply(extract_weight)
        df['text_length'] = df['catalog_content'].str.len()

        print(f"✓ Features extracted: {df.shape}")
        print(f"✓ Sample pack quantities: {df['pack_quantity'].head(3).tolist()}")
        print(f"✓ Sample weights: {df['weight_oz'].head(3).tolist()}")

        return True

    except Exception as e:
        print(f"✗ Feature extraction error: {e}")
        return False

def test_model_training():
    """Test basic model training."""
    print("\nTesting model training...")

    try:
        import pandas as pd
        import numpy as np
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import mean_absolute_error

        # Load small sample for testing
        sample_path = "D:/student_resource/student_resource/dataset/sample_test.csv"
        df = pd.read_csv(sample_path)

        # Simple feature extraction
        df['text_length'] = df['catalog_content'].str.len()
        df['pack_quantity'] = df['catalog_content'].str.extract(r'Pack of (\d+)', expand=False).fillna(1).astype(float)

        # Prepare data
        X = df[['text_length', 'pack_quantity']].values
        y = df['price'].values

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        # Train model
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        # Make predictions
        predictions = model.predict(X_test)

        # Calculate error
        mae = mean_absolute_error(y_test, predictions)

        print(f"✓ Model trained successfully")
        print(f"✓ MAE on test set: {mae:.4f}")
        print(f"✓ Sample predictions: {predictions[:3]}")

        return True

    except Exception as e:
        print(f"✗ Model training error: {e}")
        return False

def main():
    """Run all tests."""
    print("=== ML PRICING CHALLENGE - VERIFICATION TEST ===")
    print("=" * 60)

    tests = [
        ("Import Test", test_imports),
        ("Data Loading Test", test_data_loading),
        ("Feature Extraction Test", test_feature_extraction),
        ("Model Training Test", test_model_training)
    ]

    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        success = test_func()
        results.append((test_name, success))

    print("\n" + "=" * 60)
    print("FINAL RESULTS:")

    all_passed = True
    for test_name, success in results:
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"  {test_name}: {status}")
        if not success:
            all_passed = False

    print("=" * 60)
    if all_passed:
        print("🎉 ALL TESTS PASSED! Ready for ML Pricing Challenge!")
        print("\n📋 Next Steps:")
        print("1. Run: python optimized_main.py")
        print("2. Check: test_out.csv in dataset folder")
        print("3. Submit: Use test_out.csv for competition")
    else:
        print("❌ Some tests failed. Please fix issues before proceeding.")

    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
