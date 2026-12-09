"""NIFTY 50 constituents (Yahoo Finance format: <SYMBOL>.NS).

NOTE: Index membership changes over time (and companies get renamed or
demerged). Verify this list against the official NSE factsheet before the
final run. If a ticker returns no data, the pipeline logs it and moves on.

Survivorship bias: using *today's* constituents for *past* dates flatters
results, because failed companies were already removed. Mention this in the
README's limitations section.
"""

NIFTY50_SYMBOLS = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO",
    "HINDUNILVR", "ICICIBANK", "INDUSINDBK", "INFY", "ITC",
    "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT", "M&M",
    "MARUTI", "NESTLEIND", "NTPC", "ONGC", "POWERGRID",
    "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN", "SUNPHARMA",
    "TATACONSUM", "TATAMOTORS", "TATASTEEL", "TCS", "TECHM",
    "TITAN", "TRENT", "ULTRACEMCO", "WIPRO", "HEROMOTOCO",
]

NIFTY50_TICKERS = [f"{s}.NS" for s in NIFTY50_SYMBOLS]
