# QuantCast India

![CI](https://github.com/lakhanimanav96/quantcast-india/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.14-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Probabilistic forecasting of NIFTY 50 stock returns.** Instead of predicting a single price, the system forecasts a _range_: the 10th, 50th and 90th percentile of each stock's next-5-day return. It compares baselines, XGBoost and an LSTM under strict walk-forward validation, and tests whether any improvement is statistically real.

> **Status: work in progress.** The research pipeline is complete (data → features → models → evaluation). The strategy backtest, API, dashboard and deployment are in progress. See the [roadmap](#roadmap).

## Key findings

Evaluated on **125,427 out-of-sample predictions** across 22 walk-forward test windows (~6 months each), 50 NIFTY constituents, daily data from 2012.

| Model                                  | Pinball loss ↓ | Skill vs historical | 80% band coverage | Folds won vs historical | DM t-stat   |
| -------------------------------------- | -------------- | ------------------- | ----------------- | ----------------------- | ----------- |
| Historical quantiles (baseline)        | 0.01001        | –                   | 82.3%             | –                       | –           |
| Volatility-scaled quantiles (baseline) | 0.00999        | +0.18%              | 80.2%             | 10 / 22                 | 0.49 (n.s.) |
| **XGBoost (raw target)**               | **0.00983**    | **+1.81%**          | 81.3%             | 21 / 22                 | 9.18        |
| XGBoost (vol-scaled target)            | 0.00983        | +1.78%              | 80.9%             | 19 / 22                 | 6.64        |
| LSTM                                   | 0.00983        | +1.79%              | 80.7%             | 20 / 22                 | 5.62        |

1. **Gradient boosting and an LSTM both beat strong baselines** by about 1.8% in pinball loss, consistently across market regimes (19-21 of 22 folds, HAC-corrected Diebold-Mariano test).
2. **The LSTM adds nothing over XGBoost.** The difference is 0.01% (p = 0.93). The simpler model wins on speed and interpretability.
3. **Calibration is the real benefit.** A fixed-width band is too wide in calm markets and too narrow in volatile ones, while XGBoost's coverage stays close to the nominal 80% in every volatility regime (`scripts/diagnose_coverage.py`).
4. **No model predicts direction.** Directional accuracy is about 53%, below the 53.8% you get by always guessing "up". The models' value is in the _uncertainty_, not in calling the market.

Full tables: [`reports/model_comparison.csv`](reports/model_comparison.csv), [`reports/significance.csv`](reports/significance.csv).

## What makes this different from a typical "LSTM predicts stock price" project

- **Probabilistic output** with quantile (pinball) loss, scored on interval coverage and calibration, not just point error.
- **Leakage-safe by construction:** a unit test proves that changing future prices never changes past features. Walk-forward validation uses a **purge gap** because 5-day targets overlap.
- **Honest evaluation:** every model is scored on _identical_ rows, compared against strong baselines, and tested with a **HAC-corrected Diebold-Mariano test** plus per-fold win counts.
- **Reproducibility guard:** each prediction file carries a fingerprint of the data and fold settings, and the comparison refuses to mix stale results.
- **Data audited before use:** the news-sentiment idea was checked against the available datasets first (see [Limitations](#limitations)).

## Pipeline

```mermaid
flowchart LR
    A[yfinance OHLCV<br/>NIFTY 50] --> B[Ingest<br/>clean + validate + Parquet]
    B --> C[Features + 5-day<br/>forward-return target]
    C --> D[Walk-forward folds<br/>with purge gap]
    D --> E1[Baselines]
    D --> E2[XGBoost quantile]
    D --> E3[LSTM quantile]
    E1 --> F[Aligned scoring<br/>pinball, coverage]
    E2 --> F
    E3 --> F
    F --> G[Significance<br/>fold wins + HAC DM test]
    E2 --> H[SHAP explanations]
    G --> I[FastAPI + dashboard<br/>in progress]
```

## Quickstart

```bash
git clone https://github.com/lakhanimanav96/quantcast-india.git
cd quantcast-india
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt     # tip: for a small CPU-only PyTorch, first run:
                                    # pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
pytest                              # all tests use synthetic data, no downloads needed
```

Run the full research pipeline (each step takes minutes; the LSTM step is the longest):

```bash
python -m quantcast.data.ingest --all                 # download + validate prices
python -m quantcast.features.build                    # features + targets -> data/processed/panel.parquet
python -m quantcast.evaluation.compare                # baselines + XGBoost, walk-forward
python -m quantcast.evaluation.run_dl --model lstm    # LSTM, walk-forward
python -m quantcast.evaluation.summary                # aligned comparison table
python -m quantcast.evaluation.significance           # fold wins + Diebold-Mariano
python -m quantcast.evaluation.explain_xgb            # SHAP feature importance
```

## Method

| Stage          | Choice                                                                                                 | Why                                                                                       |
| -------------- | ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------- |
| Target         | 5-day forward **log-return**                                                                           | Roughly stationary and additive over time; avoids "predicting price by copying yesterday" |
| Features (18)  | Momentum, volatility (5/20/60/252d), RSI, MACD, Bollinger, trend, volume z-score                       | All scale-free, so one model trains on all stocks                                         |
| Validation     | Expanding-window **walk-forward**, 756-day minimum training, 126-day test windows, **5-day purge gap** | Always trains on the past, tests on the future; the gap stops overlapping labels leaking  |
| Loss / metrics | **Pinball loss**, interval coverage, directional accuracy                                              | Quantile-proper scoring; coverage checks that uncertainty is honest                       |
| XGBoost        | Depth 3, `min_child_weight=50`, 300 trees, `reg:quantileerror`                                         | Shallow and regularised because returns are extremely noisy                               |
| LSTM           | 40-day window, 32 hidden units, early stopping on a purged validation block                            | Standard sequence baseline for deep learning                                              |
| Statistics     | Daily loss differences, Newey-West variance (lag 10)                                                   | Same-day stocks are correlated and 5-day targets overlap                                  |

## Repository structure

```
config/                    YAML configuration
src/quantcast/
  data/                    ingestion, validation, ticker list, news audit
  features/                feature engineering, sequence windows
  models/                  baselines, XGBoost, LSTM, shared PyTorch trainer
  evaluation/              walk-forward, metrics, comparison, significance, SHAP
scripts/                   diagnostics
tests/                     leakage, walk-forward, metrics, models, significance
docs/interview_notes.md    plain-language Q&A on every design decision
```

## Limitations

- **Survivorship bias:** the NIFTY 50 list is a fixed snapshot, so companies that dropped out of the index are not represented.
- **Small effect size:** about 1.8% lower loss is statistically solid but its economic value is untested until the strategy backtest (with transaction costs) is done.
- **Mild selection bias:** models and features were chosen while looking at the same walk-forward folds, and there is no untouched final holdout.
- **No directional skill** at a 5-day horizon.
- **News sentiment is not a core feature.** The available public Indian news datasets cover only February to August 2025 (dated) or have no dates at all (labelled). A pilot study and live headline sentiment are planned instead of claiming a result the data cannot support.
- **Untuned deep model:** one seed per fold and no hyperparameter search.
- **Data source:** free Yahoo Finance data via `yfinance`, with occasional gaps and revisions, which the validation step reports.

## Roadmap

- [x] Ingestion with validation, incremental updates
- [x] Leakage-safe features and targets
- [x] Walk-forward validation with purge gap
- [x] Baselines, XGBoost and LSTM quantile models
- [x] Aligned comparison, significance tests, SHAP
- [ ] Strategy backtest with transaction costs and Sharpe ratio
- [ ] Conformal calibration of prediction intervals
- [ ] FinBERT sentiment pilot and live headline sentiment
- [ ] FastAPI backend and HTML/JS dashboard
- [ ] Docker, CI/CD and cloud deployment

## Data and credits

- Prices: Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance) (check Yahoo's terms for your use).
- News datasets used for the audit are third-party. Check each dataset's license before redistributing anything.

## Disclaimer

This project is for education and research. It is **not financial advice**, and nothing here should be used to make investment decisions.

## Author

<Manav Lakhani> · [GitHub](https://github.com/lakhanimanav96)
