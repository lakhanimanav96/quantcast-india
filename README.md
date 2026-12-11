# QuantCast India

![CI](https://github.com/lakhanimanav96/quantcast-india/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.14-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Live demo:** [dashboard](https://lakhanimanav96.github.io/quantcast-india/) · [API docs](https://quantcast-india-api.onrender.com/docs)  
_The API runs on a free tier that sleeps when idle, so the first request can take about a minute._

**Probabilistic forecasting of NIFTY 50 stock returns.** Instead of predicting a single price, the system forecasts a _range_: the 10th, 50th and 90th percentile of each stock's next-5-day return. It compares baselines, XGBoost and an LSTM under strict walk-forward validation, and tests whether any improvement is statistically real.

> **Status:** research pipeline, strategy backtest, API, dashboard and cloud deployment are live. Optional extensions (conformal calibration, sentiment pilot) are on the [roadmap](#roadmap).

<!-- After adding your screenshots, uncomment these lines (images go in docs/img/):
![Dashboard: forecast range for one stock](docs/img/dashboard.png)
![Backtest and drivers](docs/img/dashboard-backtest.png)
-->

## Key findings

Evaluated on **125,427 out-of-sample predictions** across 22 walk-forward test windows (~6 months each), 49 NIFTY 50 constituents (one listed ticker returned no usable data from Yahoo Finance), daily data from 2012.

| Model                                  | Pinball loss ↓ | Skill vs historical | 80% band coverage | Folds won vs historical | DM t-stat   |
| -------------------------------------- | -------------- | ------------------- | ----------------- | ----------------------- | ----------- |
| Historical quantiles (baseline)        | 0.01001        | –                   | 82.3%             | –                       | –           |
| Volatility-scaled quantiles (baseline) | 0.00999        | +0.18%              | 80.2%             | 10 / 22                 | 0.49 (n.s.) |
| **XGBoost (raw target)**               | **0.00983**    | **+1.81%**          | 81.3%             | 21 / 22                 | 9.18        |
| XGBoost (vol-scaled target)            | 0.00983        | +1.78%              | 80.9%             | 19 / 22                 | 6.64        |
| LSTM                                   | 0.00983        | +1.79%              | 80.7%             | 20 / 22                 | 5.62        |

1. **Gradient boosting and an LSTM both beat strong baselines** by about 1.8% in pinball loss, consistently across market regimes (19-21 of 22 folds, HAC-corrected Diebold-Mariano test).
2. **The LSTM adds nothing over XGBoost.** The difference is 0.01% (p = 0.93). The simpler model wins on speed and interpretability.
3. **Calibration is the real benefit.** Coverage of the nominal 80% band, by volatility regime (`scripts/diagnose_coverage.py`):

   | Model                      | Calm  | Medium | Volatile |
   | -------------------------- | ----- | ------ | -------- |
   | Historical (fixed width)   | 89.4% | 83.5%  | 74.0%    |
   | Volatility-scaled baseline | 72.4% | 80.7%  | 87.4%    |
   | XGBoost                    | 78.9% | 81.0%  | 83.0%    |
   | LSTM                       | 79.8% | 81.2%  | 81.2%    |

   A fixed band is too wide in calm markets and too narrow in volatile ones. The volatility-scaled rule overcorrects in the opposite direction. The trained models learn how much to trust volatility and stay close to 80% in every regime, with the LSTM the most uniform. Volatility clustering is present but modest (Spearman correlation 0.18 between recent volatility and the next 5-day move).

4. **No model predicts direction.** Directional accuracy is about 53%, below the 53.8% you get by always guessing "up". The models' value is in the _uncertainty_, not in calling the market.

Full tables: [`reports/model_comparison.csv`](reports/model_comparison.csv), [`reports/significance.csv`](reports/significance.csv).

## Strategy backtest: risk-aware position sizing

Because no model predicts direction, the forecast bands are used for **risk management**: hold an equal-weight basket and shrink each stock's weight when its predicted band is wider than usual (`weight = (1/N) * min(1, typical_risk / predicted_risk)`, where "typical" is the expanding median of past predicted risk). No leverage, 5-day rebalancing, 0.05% round-trip cost, averaged over 5 start phases.

| Strategy                                           | Return/yr | Vol/yr | Sharpe | Max drawdown | Avg exposure |
| -------------------------------------------------- | --------- | ------ | ------ | ------------ | ------------ |
| Equal weight (benchmark)                           | 21.9%     | 16.4%  | 1.295  | -34.3%       | 100%         |
| Sized by vol-scaled baseline (plain vol targeting) | 17.6%     | 12.9%  | 1.325  | -23.6%       | 87%          |
| Sized by XGBoost (raw)                             | 19.2%     | 14.4%  | 1.299  | -28.6%       | 94%          |
| Sized by XGBoost (vol-scaled)                      | 18.1%     | 13.6%  | 1.296  | -26.2%       | 91%          |
| Sized by LSTM                                      | 18.5%     | 13.8%  | 1.305  | -26.0%       | 92%          |

- Risk-aware sizing cut volatility by 12-21% and the worst drawdown by 6-11 points, at the cost of 2.7-4.3 points of annual return.
- **Sharpe ratios are statistically indistinguishable** (all 95% block-bootstrap intervals for the difference include 0).
- **Trained models did not beat plain volatility targeting**, even though their bands are better calibrated.
- Results barely change with costs from 0.05% to 0.20% round trip (Sharpe moves by under 0.02) because turnover is low.
- **Do not read the absolute returns as achievable.** The stock list is today's NIFTY 50, which flatters history (survivorship bias). Sharpe uses a 0% risk-free rate and cash earns 0%. Costs exclude taxes, slippage and market impact. The drawdown is one historical path.

Details: [`reports/backtest_summary.csv`](reports/backtest_summary.csv).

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

## Deployment

Static dashboard on **GitHub Pages** -> FastAPI in **Docker on Render** -> bundled `artifacts/` (final XGBoost model + price snapshot). A scheduled GitHub Action refreshes prices every weekday after the NSE close and redeploys; the model is retrained manually. See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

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

## Testing

57 automated tests run on every push (see the CI badge). They check the properties that make the results trustworthy, not just that functions run:

- **No look-ahead:** changing future prices never changes past features or sequence windows
- **Correct labels and validation:** forward-return target, walk-forward folds that never overlap and respect the purge gap
- **Metrics and statistics:** pinball loss and coverage on known values, HAC Diebold-Mariano behaviour, bootstrap intervals
- **Models learn real signal:** XGBoost and LSTM beat a baseline on synthetic data with a planted signal and stay calibrated
- **Reproducibility guards:** stale prediction files are detected and refused
- **Serving:** the API reproduces the research pipeline's forecast exactly, explanations add up, errors are clean

```bash
pytest                                                    # unit tests, no data download needed
python scripts/smoke_test.py https://quantcast-india-api.onrender.com   # live check of every endpoint and ticker
```

## Reproducing and retraining

```bash
python -m quantcast.data.ingest --all                 # 1. prices (about 14 years, 49 stocks)
python -m quantcast.features.build                    # 2. features -> data/processed/panel.parquet
python -m quantcast.evaluation.compare                # 3. baselines + XGBoost (walk-forward)
python -m quantcast.evaluation.run_dl --model lstm    # 4. LSTM (the slowest step)
python -m quantcast.evaluation.summary                # 5. aligned comparison table
python -m quantcast.evaluation.significance           # 6. fold wins + Diebold-Mariano
python -m quantcast.evaluation.backtest               # 7. risk-aware sizing backtest
python -m quantcast.serving.build_artifacts           # 8. final model + snapshot -> artifacts/
```

Commit `artifacts/` and `reports/`; pushing redeploys the API. Rebuild features and re-run steps 3-4 whenever the data or settings change: prediction files carry a fingerprint, and the comparison refuses to mix stale ones. The daily GitHub Action only refreshes prices; **retraining is manual** (monthly is plenty): re-run steps 1-2 and 8.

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
- **Backtest absolute returns are inflated** by survivorship bias (see above); only relative comparisons are meaningful.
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
- [x] Strategy backtest with transaction costs and Sharpe ratio
- [ ] Conformal calibration of prediction intervals
- [ ] Point-in-time NIFTY 50 membership (removes survivorship bias; needs historical index-change data)
- [ ] FinBERT sentiment pilot and live headline sentiment
- [x] FastAPI backend and HTML/JS dashboard
- [x] Docker, CI/CD and cloud deployment (Render + GitHub Pages, daily price refresh)

## Data and credits

- Prices: Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance) (check Yahoo's terms for your use).
- News datasets used for the audit are third-party. Check each dataset's license before redistributing anything.

## Disclaimer

This project is for education and research. It is **not financial advice**, and nothing here should be used to make investment decisions.

## Author

<Manav Lakhani> · [LinkedIn](https://www.linkedin.com/in/manav-lakhani/) · [GitHub](https://github.com/lakhanimanav96)
