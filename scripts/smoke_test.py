"""Check a running deployment: every endpoint and every ticker.

    python scripts/smoke_test.py https://quantcast-india-api.onrender.com
    python scripts/smoke_test.py                       # defaults to http://localhost:8000

Exit code 0 = everything passed. The first call may take ~1 minute on a free tier that was asleep.
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
failures: list[str] = []


def get(path: str, timeout: int = 90):
    try:
        with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception as e:                      # network errors, timeouts, bad JSON
        return 0, str(e)


def check(ok: bool, what: str) -> None:
    if not ok:
        failures.append(what)
        print("  FAIL:", what)


t0 = time.time()
status, health = get("/health")
print(f"{BASE}\n/health -> {status} {health} ({time.time() - t0:.1f}s)")
check(status == 200 and health.get("status") == "ok", "/health")
if status != 200:
    sys.exit("API not reachable, stopping.")

status, meta = get("/meta")
check(status == 200 and "model" in meta, "/meta")
print(f"model: {meta.get('model')} | prices through {meta.get('price_data_through')} | trained through {meta.get('trained_through')}")

status, tick = get("/tickers")
rows = tick["forecasts"] if status == 200 else []
check(len(rows) > 0, "/tickers returned no rows")
check(all(r["q10"] <= r["q50"] <= r["q90"] for r in rows), "/tickers quantiles not ordered")

for r in rows:
    t = urllib.parse.quote(r["ticker"], safe="")          # M&M needs encoding
    s, f = get(f"/forecast/{t}")
    ok = s == 200 and f["return_quantiles"]["q10"] <= f["return_quantiles"]["q50"] <= f["return_quantiles"]["q90"] \
        and f["last_close"] > 0 and len(f["history"]) > 0 and f["predicted_risk"] > 0
    check(ok, f"/forecast/{r['ticker']}")
    s, e = get(f"/explain/{t}")
    check(s == 200 and len(e["features"]) > 0, f"/explain/{r['ticker']}")
print(f"checked {len(rows)} tickers (forecast + explain)")

for path, key in (("/backtest", "equity"), ("/metrics", "model_comparison")):
    s, body = get(path)
    print(f"{path} -> {s}")
    check(s == 200 and key in body, path)

print(f"\n{'ALL CHECKS PASSED' if not failures else str(len(failures)) + ' FAILURE(S)'} in {time.time() - t0:.0f}s")
sys.exit(1 if failures else 0)
