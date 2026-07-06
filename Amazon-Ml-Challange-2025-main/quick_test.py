#!/usr/bin/env python3
"""
Simple test script to verify the ML Pricing Challenge setup.
"""

import os
import sys

def main():
    print("=== ML Pricing Challenge Setup Test ===")

    # Check project structure
    print("1. Checking project files...")
    project_root = r"D:\c++ homework\python\ml projects\ml_pricing_challenge"

    required_files = [
        'config.json',
        'requirements.txt',
        'data_preprocessing.py',
        'pricing_model.py',
        'main.py',
        'README.md',
        'validate_setup.py'
    ]

    all_files_present = True
    for file in required_files:
        file_path = os.path.join(project_root, file)
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            print(f"   ✓ {file} ({size} bytes)")
        else:
            print(f"   ✗ Missing: {file}")
            all_files_present = False

    if not all_files_present:
        print("❌ Some project files are missing")
        return False

    # Check dataset access
    print("\n2. Checking dataset access...")
    dataset_path = r"D:\student_resource\student_resource\dataset"

    dataset_files = ['train.csv', 'test.csv', 'sample_test.csv', 'sample_test_out.csv']
    all_datasets_present = True

    for file in dataset_files:
        file_path = os.path.join(dataset_path, file)
        if os.path.exists(file_path):
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            print(f"   ✓ {file} ({size_mb".1f"} MB)")
        else:
            print(f"   ✗ Missing: {file}")
            all_datasets_present = False

    if not all_datasets_present:
        print("❌ Some dataset files are missing")
        return False

    # Check directories
    print("\n3. Checking directories...")
    directories = [
        r"D:\c++ homework\python\ml projects\ml_pricing_challenge\models",
        r"D:\c++ homework\python\ml projects\ml_pricing_challenge\downloaded_images"
    ]

    for dir_path in directories:
        if os.path.exists(dir_path):
            print(f"   ✓ {dir_path}")
        else:
            try:
                os.makedirs(dir_path)
                print(f"   ✓ Created: {dir_path}")
            except Exception as e:
                print(f"   ✗ Cannot create {dir_path}: {e}")
                return False

    print("\n=== Setup Test Complete ===")
    print("✓ All checks passed!")
    print("✓ Project is ready to run")

    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Train model: python main.py --mode train --config config.json")
    print("3. Generate predictions: python main.py --mode predict --config config.json")

    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
