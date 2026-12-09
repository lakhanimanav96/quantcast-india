# QuantCast India
Probabilistic NIFTY 50 forecasting with FinBERT news sentiment, walk-forward backtesting,
explainability (SHAP / attention) and a FastAPI + Docker deployment.

> Work in progress. Currently implemented: **Week 1 / Step 1 - data ingestion pipeline**.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest                                  # run tests
python -m quantcast.data.ingest         # download dev tickers into data/raw/
```

## Structure
```
config/       project configuration (YAML)
src/quantcast/data/         ingestion (download -> clean -> validate -> parquet)
src/quantcast/features/     feature engineering (next)
src/quantcast/models/       baseline, XGBoost, LSTM, Transformer
src/quantcast/evaluation/   walk-forward validation, metrics, backtest
api/  frontend/  docker/    serving layer
tests/  docs/  notebooks/
```
