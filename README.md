# Bitcoin Market Sentiment vs Trader Profitability – GPU Data Pipeline

A GPU-accelerated data pipeline that joins the **Bitcoin Fear & Greed Index** with **historical trader data** to study how market sentiment relates to trading profitability. Data loading, cleaning, joins and aggregations run on the GPU with **NVIDIA RAPIDS (cuDF, cuML)**. The result is an ML-ready dataset, a calibrated XGBoost model and an interactive **Dash** dashboard.

Built as a data science assignment for PrimeTrade.ai.

**Author:** Vaibhav Sharma (B.E. ECE, CS Minor, Thapar Institute of Engineering & Technology)

---

## Highlights

- **GPU data processing:** loads, cleans, merges and aggregates both datasets with **cuDF** and **CuPy**.
- **Data cleaning:** normalises mixed-format timestamps, aligns dates across the two sources, drops incomplete rows and engineers features such as a 7-day sentiment momentum and trade hour.
- **ML-ready output:** a merged dataset of **38,553 rows × 23 columns** exported to `ml_ready_trading_data.csv`.
- **Model:** XGBoost on CUDA, tuned with grid search and probability-calibrated. Predicts whether a trade is profitable with **ROC-AUC 0.950** and **87.3% accuracy**.
- **Analysis:** market regimes with K-Means and trader archetypes with GPU **UMAP**.
- **Dashboard:** a Dash app with sentiment and win-rate views.

---

## Data

| Dataset | Rows | Description |
|---------|------|-------------|
| `fear_greed_index.csv` | 2,644 | Daily Fear & Greed Index value and classification |
| `historical_data.csv` | 38,559 | Trade-level records: account, size, fee, closed PnL, timestamps |

---

## Pipeline

| Step | Description |
|------|-------------|
| 1. Data loading | Read both CSV files directly onto the GPU with `cudf.read_csv` |
| 2. Overview | Schema, data types, missing values and summary statistics |
| 3. Exploratory analysis | Sentiment trend, PnL distribution (log scale), trade size vs fee, market regimes (K-Means on sentiment value and 7-day momentum), trader archetypes (cuML UMAP on per-account aggregates) |
| 4. Merge and visualise | Align timestamps, inner-join trades to daily sentiment on date, aggregate daily PnL and win rate by sentiment class |
| 5. Clean and export | Engineer features, rename columns, drop rows missing critical fields, export `ml_ready_trading_data.csv` |
| 6. Model training | XGBoost (CUDA) with `GridSearchCV` and sigmoid calibration; evaluated with accuracy, ROC-AUC, log loss and a confusion matrix |
| 7. Web UI | Dash dashboard with sentiment, win-rate-by-hour and model-probability views |

---

## Results

| Metric | Value |
|--------|-------|
| Accuracy | 0.873 |
| ROC-AUC | 0.950 |
| Log loss | 0.289 |

- **Target:** `Is_Profitable` (closed PnL > 0)
- **Features:** trade size (USD), fee, trade hour, sentiment value, 7-day sentiment momentum
- **Best parameters:** learning rate 0.1, max depth 7, 200 estimators

---

## Tech Stack

| Area | Tools |
|------|-------|
| GPU data processing | RAPIDS cuDF, CuPy |
| Machine learning | XGBoost (CUDA), RAPIDS cuML (UMAP, train/test split, metrics), scikit-learn (GridSearchCV, calibration, K-Means) |
| Visualisation | Plotly, Matplotlib, Seaborn |
| Dashboard | Dash |
| Runtime | Python, Google Colab with an NVIDIA GPU |

---

## Repository Structure

| File | Purpose |
|------|---------|
| `Stock_PricePred.ipynb` | Complete pipeline: loading, EDA, merge, cleaning, export, model training and the Dash dashboard |
| `requirements.txt` | Python dependencies |

---

## Getting Started

1. Open `Stock_PricePred.ipynb` in **Google Colab** and choose a **GPU runtime**.
2. Install the dependencies (RAPIDS packages come from NVIDIA's package index, which `requirements.txt` already includes):
   ```bash
   pip install -r requirements.txt
   ```
3. Upload `fear_greed_index.csv` and `historical_data.csv` to Google Drive and update the file paths in the loading cells.
4. Run the cells in order. Step 5 writes `ml_ready_trading_data.csv`, which steps 6 and 7 read.
5. The last cell starts the Dash dashboard in a Colab output window.

**Note:** the dashboard's "live" sentiment feed is simulated with random values for demonstration.

---

## License

Eclipse Public License 2.0. See [`LICENSE`](LICENSE).
