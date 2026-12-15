# Amazon ML Challenge 2025 · Product pricing

How much does a product cost when all you have is its catalog listing? This project extracts clues such as brand, pack quantity and weight from product descriptions and uses them as features for regression.

## Follow the pipeline

1. Open the [training pipeline](Amazon-Ml-Challange-2025-main/complete_ml_pipeline.py) to see how catalog text becomes numerical features.
2. Compare the regression approaches in [pricing_model.py](Amazon-Ml-Challange-2025-main/pricing_model.py), including random forests, XGBoost, LightGBM and CatBoost.
3. Review the [configuration](Amazon-Ml-Challange-2025-main/config.json) and [dependencies](Amazon-Ml-Challange-2025-main/requirements.txt) before training.

## Run with the challenge data

The training and test CSVs are separate from this repository. Place `train.csv` and `test.csv` in a local folder. Set `dataset_path` in the configuration to that folder and change the hard-coded `config_path` in the training script to point to your local copy of `config.json`.

From the repository root, in a Python virtual environment, run

```sh
cd Amazon-Ml-Challange-2025-main
python -m pip install -r requirements.txt
python complete_ml_pipeline.py
```

The pipeline writes `complete_test_out.csv` to the dataset folder. Check that it contains one prediction per test row and the columns `sample_id` and `price`.

## License

The [MIT License](LICENSE) covers original code in this repository. Challenge data and other materials supplied by competition organizers remain subject to their respective terms.
