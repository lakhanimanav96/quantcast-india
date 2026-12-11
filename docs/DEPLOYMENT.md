# Deployment guide

Architecture: **GitHub Pages** (static dashboard) -> **Render** (Docker API) -> bundled `artifacts/` (model + price snapshot).
A scheduled GitHub Action refreshes prices every weekday and pushes the snapshot, which redeploys the API.

## One-time setup
1. Build and commit the artifacts (run locally after the research pipeline):
   ```
   python -m quantcast.serving.build_artifacts
   git add artifacts reports && git commit -m "feat: add serving artifacts" && git push
   ```
2. **API on Render:** render.com -> New -> Blueprint -> pick this repo (it reads `render.yaml`). Wait for the build; note the URL, e.g. `https://quantcast-india-api.onrender.com`. Check `<url>/health` and `<url>/docs`.
3. **Dashboard:** put the API URL in `frontend/config.js`, commit, push.
4. **GitHub Pages:** repo Settings -> Pages -> Source: **GitHub Actions**. The `Deploy dashboard` workflow publishes `frontend/`. Your dashboard URL is shown in the workflow run.
5. Put both links at the top of the README.

## Things to know
- Render's free tier sleeps after ~15 minutes idle; the first request can take about a minute. The dashboard says so while it waits.
- Retrain the model occasionally (monthly is plenty) by re-running `build_artifacts` locally and pushing. The daily job only refreshes prices.
- Yahoo Finance sometimes rate-limits cloud IPs. If the daily job fails, nothing is committed and the old snapshot keeps serving (the dashboard shows the data date).
- Train and serve with the same major version of `xgboost` (see `requirements-api.txt`).
