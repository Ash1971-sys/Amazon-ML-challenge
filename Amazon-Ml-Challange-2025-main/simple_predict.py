import pandas as pd
import numpy as np
import re
import os
import json
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def extract_features(df):
    """Extract features from catalog content."""
    df = df.copy()

    # Text length features
    df['text_length'] = df['catalog_content'].astype(str).str.len()
    df['word_count'] = df['catalog_content'].astype(str).str.split().str.len()

    # Pack quantity extraction
    df['pack_quantity'] = df['catalog_content'].astype(str).apply(lambda x: float(re.search(r'Pack of (\d+)', str(x), re.IGNORECASE).group(1)) if re.search(r'Pack of (\d+)', str(x), re.IGNORECASE) else 1.0)

    # Weight/volume extraction
    df['weight_oz'] = df['catalog_content'].astype(str).apply(lambda x: float(re.search(r'(\d+(?:\.\d+)?)\s*(?:oz|ounce|fl oz)', str(x), re.IGNORECASE).group(1)) if re.search(r'(\d+(?:\.\d+)?)\s*(?:oz|ounce|fl oz)', str(x), re.IGNORECASE) else 0.0)

    # Average word length
    df['avg_word_length'] = df['catalog_content'].astype(str).apply(lambda x: np.mean([len(word) for word in str(x).split()]) if str(x).split() else 0.0)

    return df

def main():
    """Generate predictions using simple approach."""
    logger.info("=== SIMPLE ML PRICING PREDICTION ===")

    # Load configuration
    config_path = "D:/c++ homework/python/ml projects/ml_pricing_challenge/config.json"
    with open(config_path, 'r') as f:
        config = json.load(f)

    # Load test data
    test_path = os.path.join(config['dataset_path'], 'test.csv')
    test_df = pd.read_csv(test_path)

    logger.info(f"Loaded test data: {test_df.shape}")

    # Extract features
    test_processed = extract_features(test_df)

    # Simple prediction logic based on features
    predictions = []

    for _, row in test_processed.iterrows():
        # Base price calculation
        base_price = 10.0

        # Adjust based on pack quantity
        if row['pack_quantity'] > 1:
            base_price *= row['pack_quantity'] * 0.8  # Bulk discount

        # Adjust based on weight
        if row['weight_oz'] > 0:
            base_price *= row['weight_oz'] * 0.1

        # Adjust based on text length (longer descriptions = premium products)
        if row['text_length'] > 1000:
            base_price *= 1.2

        # Ensure minimum price
        price = max(base_price, 1.0)
        predictions.append(round(price, 2))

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

    # Show sample predictions
    logger.info("Sample predictions:")
    for _, row in submission_df.head().iterrows():
        logger.info(f"  Sample ID {row['sample_id']}: ${row['price']:.2f}")

    logger.info("🎉 PREDICTIONS GENERATED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
