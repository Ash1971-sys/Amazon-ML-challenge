# PriceLab · Amazon ML Challenge 2025

**[Open the live estimator](https://ashmit-pricelab.vercel.app/)** · [Price a CSV](https://ashmit-pricelab.vercel.app/#batch) · [Train and evaluate a model](https://ashmit-pricelab.vercel.app/#model)

How much does a pack of coffee cost when all you have is its listing? PriceLab turns product descriptions into price estimates and lets you compare pack sizes, inspect similar training listings and test the model on your own data.

## Try it in a minute

1. Select **Coffee** in the estimator. Compare the two-pack with the four-pack by selecting a bar. The other listing details stay fixed.
2. Open **Batch pricing**, choose **Try four examples** and export the predictions. The CSV keeps the original ID order.
3. In **Model report**, compare the regression error with a baseline that always predicts the training median. Inspect the largest errors, then export all held-out predictions to trace a mistake to its source row.

The public demo uses **896 fictional grocery listings** with simulated USD prices. It does not retrieve live retail prices. This is an independent portfolio project. The challenge data and fitted competition models are not distributed here.

## Bring your own catalog

| Task | Required CSV columns | Example row |
| --- | --- | --- |
| Train a browser model | `catalog_content,price` | `"Dark roast coffee, 12 oz, pack of 2",22.50` |
| Generate predictions | `sample_id,catalog_content` | `001,"Dark roast coffee, 12 oz, pack of 4"` |
| Export | `sample_id,price` | One positive price per input row |

Use a UTF-8 comma-separated file. Quote fields containing commas, double quotes or newlines. Use unique IDs starting with a letter, digit or underscore, followed by letters, digits, dots, hyphens or underscores (100 characters maximum). Prices must use one currency. Extra columns such as `image_link` are ignored.

- **Training** accepts 30–80,000 rows with at least two distinct descriptions. **Batch pricing** accepts 1–80,000 rows. Both allow 64 MiB per file and 12,000 characters per listing. Shorter listings work best on mobile.
- Files and training records stay inside a browser worker. Reloading clears the custom model. Export results before leaving the page.
- The demo focuses on groceries. If a listing has unfamiliar terms, check the match indicator and train on comparable products before relying on an estimate.

## Two implementations

| | [Browser model](web/model.js) | [Python pipeline](Amazon-Ml-Challange-2025-main/complete_ml_pipeline.py) |
| --- | --- | --- |
| Training | Log-linear regression with sparse word indicators, pack count and size | Compares linear, tree, boosting and stacking models |
| Evaluation | 20% of normalized description groups held out, MAE and SMAPE vs. a median baseline | 15% validation split for model selection by SMAPE |
| Runtime | Plain JavaScript in a Web Worker | Python with scikit-learn, XGBoost, LightGBM and CatBoost |

The browser model recognizes formats such as `2 × 250 g`, `pack of 3` and labeled `Value` / `Unit` fields. It treats the first recognized size as the size per item and bounds predictions to observed training prices. Similar listings use shared terms and size proximity for context. They are not a confidence interval. The two implementations train separately and can return different predictions.

The included demo splits into 716 training rows and 180 validation rows. The measured demo MAE is **$2.81** for regression and **$21.52** for the median baseline. These numbers describe synthetic data only. For real deployments, also evaluate on separate products and a fresh test set.

## Reading the validation report

Repeated descriptions stay together after Unicode normalization, lowercasing and whitespace cleanup. The browser sets aside one fifth of the distinct descriptions, rounded up. When one listing repeats many times, the share of held-out rows can differ from 20%. Very similar products with different wording can still land on opposite sides. A product-family split is worth using if you have reliable SKU families.

**Largest pricing errors** ranks up to five held-out records by the absolute difference between the supplied and estimated prices. The validation export contains all held-out rows, ordered by error. The record number starts at 1 after the header and identifies a CSV record, even if its description spans multiple lines. The export omits listing text and customer-provided IDs.

The unit parser distinguishes mass (mg, g, kg, oz, lb) from volume (mL, cL, L, fl oz). For example, 25 cL and 250 mL give the model the same input. Check whether each quantity in your data describes one item or the full pack.

### Design references

- [scikit-learn group splitters](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/model_selection/_split.py) informed the independent JavaScript implementation of a group holdout.
- [mithra009's Amazon ML Challenge write-up](https://github.com/mithra009/Amazon-ML-challenge-2025/blob/main/Documentation.md) motivated broader handling of quantities and units. PriceLab converts values locally and keeps the model lightweight.

## Run locally

Serve the static app over HTTP so the worker can load. No web dependencies or API keys are required.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory web
```

Open [localhost:8000](http://localhost:8000). To publish a copy on Vercel, use `web` as the project root with the Other framework preset and no build step. Publish only the web folder.

Run the model and CSV tests with Node.js 20 or newer.

```sh
node --test tests/pricing.test.js
```

## Train the Python version

Use a Python 3.10 or 3.11 virtual environment and place authorized copies of `train.csv` and `test.csv` in a local `data` directory. Use the column names shown above. From the repository root, run

```sh
python -m pip install -r requirements-train.txt
python Amazon-Ml-Challange-2025-main/complete_ml_pipeline.py --dataset ./data --model-dir ./models
```

The command fits preprocessing on training rows and writes `data/complete_test_out.csv` and model, imputer, scaler and encoder files under `models/`. Use a fresh output location if you want to keep previous results. The full comparison can be resource intensive. The CLI flags override the original machine-specific paths in [config.json](Amazon-Ml-Challange-2025-main/config.json). Use `--config PATH` for an alternate configuration.

See [pricing_model.py](Amazon-Ml-Challange-2025-main/pricing_model.py) for the alternate regression implementation and [requirements.txt](Amazon-Ml-Challange-2025-main/requirements.txt) for the broader experimental environment.

## License

The [MIT License](LICENSE) covers original code in this repository. Competition materials and datasets remain subject to their respective terms.
