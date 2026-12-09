# QuantCast India: study guide

Plain-language answers to the questions a reviewer is most likely to ask. Read the numbers section first, then the questions in order.

## 30-second pitch
"I built a pipeline that forecasts the *distribution* of 5-day returns for NIFTY 50 stocks: the 10th, 50th and 90th percentile, not a single price. I compared baselines, XGBoost and an LSTM under walk-forward validation with a purge gap, scored them on identical rows, and tested significance with a HAC-corrected Diebold-Mariano test. XGBoost and the LSTM both beat strong baselines by about 1.8%, they are statistically tied with each other, and no model predicts direction, so the value is in calibrated uncertainty."

## Numbers to remember
- 50 stocks, daily data from 2012, 18 features, target = 5-day forward log-return
- 22 walk-forward folds, 125,427 out-of-sample predictions
- Pinball loss: historical 0.01001, XGBoost 0.00983, LSTM 0.00983
- Skill vs historical: XGBoost +1.8%, LSTM +1.8%; wins 19-21 of 22 folds
- XGBoost vs LSTM: difference 0.01%, p = 0.93
- Directional accuracy about 53%, below "always up" at 53.8%
- Volatility-scaled baseline vs historical: +0.18%, p = 0.62

## Problem framing
**1. Why forecast a distribution, not a price?**
A single number hides how uncertain it is. Quantiles give a range, and a range can be checked: if the 10-90 band is honest it contains the outcome about 80% of the time. Risk and position sizing need the range, not the guess.

**2. Why predict returns instead of prices?**
Prices trend and are not stationary, and tomorrow's price is trivially close to today's, so a model can look accurate by copying it. Returns are roughly stationary. I used log-returns because they add up over time.

**3. Why a 5-day horizon?**
Daily returns are almost pure noise. A week gives slightly more signal while staying short enough to evaluate on many non-overlapping periods.

## Data and features
**4. Why adjusted prices?**
Splits and dividends would otherwise appear as fake crashes or jumps. I also flag any daily move above 25% in validation, because it is usually a data error or an unadjusted corporate action.

**5. What is survivorship bias, and does it affect you?**
Using today's index members for past dates ignores companies that failed or left the index, which flatters results. Yes, it affects this project and it is listed under limitations.

**6. Why only scale-free features?**
Returns, ratios and z-scores make a Rs 100 stock and a Rs 10,000 stock comparable, so one model trains on all 50 stocks and has far more data than 50 separate models.

**7. How did you prove there is no leakage?**
A unit test changes every price after a cutoff date and asserts that all features up to the cutoff are identical. The same idea tests the sequence windows. Only the target is allowed to look forward.

## Validation
**8. Why walk-forward instead of k-fold?**
Random folds put future days in the training set, so the model sees the market regime it is tested on. Walk-forward always trains on the past and tests on the future, as in production.

**9. What is the purge gap and why 5 days?**
The label at day t uses prices up to t+5. A training row near the end of the training window would therefore overlap the first test days. Leaving 5 days between them removes that contamination. The same gap separates fit and validation data inside the LSTM's early stopping.

**10. Why fit feature scaling on training data only?**
Using test-period means and standard deviations would leak future information into the model.

## Metrics and baselines
**11. What is pinball loss?**
The proper scoring rule for a quantile. It penalises under-prediction by q and over-prediction by (1-q), so minimising it makes each output converge to the true q-th quantile. MSE targets the mean, which is not what we want here.

**12. What does coverage tell you that the loss does not?**
Whether the uncertainty is honest. Two models can have similar average loss while one is too wide in calm periods and too narrow in volatile ones, which is exactly what happened with the two baselines.

**13. Why two baselines?**
The historical baseline is the simplest honest benchmark. The volatility-scaled one checks whether a model is only learning volatility clustering. It turned out not to beat the simple one: its errors mirror the historical baseline's (too narrow when calm, too wide when volatile), so the averages cancel out.

**14. Why did you score all models on identical rows?**
A sequence model needs 40 days of history, so it skips the first 39 days of recently listed stocks. Comparing on different rows lets a model benefit from skipping hard rows. The comparison keeps only rows every model predicted.

## Models
**15. How is the XGBoost configured and why?**
One model outputs all three quantiles. Trees are shallow (depth 3) with `min_child_weight=50` and strong regularisation, because the signal-to-noise ratio is tiny and a flexible model would memorise noise.

**16. What is the "vol-scaled target"?**
The model predicts the return divided by recent volatility, then the output is rescaled. It removes the obvious effect that volatile periods have bigger moves. In the end it made no significant difference.

**17. How does the LSTM work here, and why did it not win?**
It reads a 40-day window of the 18 features and a small head outputs one value per quantile. At a 5-day horizon the signal is weak and mostly captured by volatility, which the trees already use, so extra model capacity has nothing to add. A tie is a legitimate finding.

**18. What does SHAP tell you, and what are its limits?**
It shows how much each feature pushed a prediction above or below average. Averaging absolute values gives importance. It describes what the model uses, not what causes returns, and correlated features (several trend measures) share credit.

## Statistics
**19. Why a Diebold-Mariano test on daily losses?**
Stocks on the same day share market moves, so rows are not independent. Averaging losses across stocks per day fixes that. The test compares the two models' daily losses.

**20. What does the HAC correction do?**
The 5-day targets overlap, so losses on neighbouring days are correlated. A plain t-test ignores that and is over-confident. The Newey-West variance corrects for it, and a test confirms it gives a smaller t-value than the naive one.

**21. Why also count folds won?**
If a model wins 21 of 22 windows, its edge is consistent across market regimes, not driven by one lucky period.

**22. Is 1.8% important?**
It is statistically solid, but a small effect. Whether it has economic value is untested until the strategy backtest with transaction costs.

## Engineering
**23. What was the stale-predictions problem?**
After adding features I re-ran the LSTM but not the baselines, so their old predictions were silently compared with new ones. A suspicious row count exposed it. Fix: each prediction file now carries a fingerprint of the data and fold settings, and the comparison refuses to mix mismatches.

**24. What do your tests prove?**
No look-ahead in features and windows, correct forward-return target, walk-forward folds that never overlap and respect the purge gap, correct metrics on known values, calibration and signal recovery on synthetic data with a planted signal, and correct stale-file detection.

**25. Why did sentiment not become a core feature?**
I audited the data first. The dated Indian news dataset covers only February to August 2025 (a median stock has news on about 22% of trading days), and the larger one has labels but no dates, so it cannot be joined to prices. A pilot and live headline sentiment are planned instead.

## Limitations to state yourself
Survivorship bias; models and features chosen on the same folds that were reported (no untouched holdout); small effect size; no directional skill; untuned deep model; free data source with occasional gaps.
