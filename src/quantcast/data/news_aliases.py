"""How company names appear in news text, for mapping articles to NIFTY 50 tickers.

Alias rules:
  - plain mixed-case text  -> case-insensitive, word-boundary match   ("Tata Steel")
  - ALL-CAPS text          -> case-sensitive, word-boundary match     ("ITC", "L&T")
  - starts with "re:"      -> raw regex, used exactly as written      (for tricky names)

Keyword matching is noisy (e.g. "L&T Finance" matches L&T). We accept that for
an audit and for a first sentiment feature, and list it under limitations.
"""

ALIASES: dict[str, list[str]] = {
    "ADANIENT": ["Adani Enterprises"],
    "ADANIPORTS": ["Adani Ports"],
    "APOLLOHOSP": ["Apollo Hospitals"],
    "ASIANPAINT": ["Asian Paints"],
    "AXISBANK": ["Axis Bank"],
    "BAJAJ-AUTO": ["Bajaj Auto"],
    "BAJFINANCE": ["Bajaj Finance"],
    "BAJAJFINSV": ["Bajaj Finserv"],
    "BEL": ["Bharat Electronics", "BEL"],
    "BHARTIARTL": ["Bharti Airtel", "Airtel"],
    "CIPLA": ["Cipla"],
    "COALINDIA": ["Coal India"],
    "DRREDDY": [r"re:(?i)\bDr\.?\s+Reddy"],
    "EICHERMOT": ["Eicher Motors", "Royal Enfield"],
    "ETERNAL": ["Zomato", "Blinkit", r"re:\bEternal\b(?=\s+(Ltd|Limited|share|shares|stock))"],
    "GRASIM": ["Grasim"],
    "HCLTECH": [r"re:(?i)\bHCL\s?Tech"],
    "HDFCBANK": ["HDFC Bank"],
    "HDFCLIFE": ["HDFC Life"],
    "HINDALCO": ["Hindalco"],
    "HINDUNILVR": ["Hindustan Unilever", "HUL"],
    "ICICIBANK": ["ICICI Bank"],
    "INDUSINDBK": ["IndusInd Bank"],
    "INFY": ["Infosys"],
    "ITC": ["ITC"],
    "JIOFIN": ["Jio Financial"],
    "JSWSTEEL": ["JSW Steel"],
    "KOTAKBANK": ["Kotak Mahindra Bank", "Kotak Bank"],
    "LT": ["Larsen & Toubro", "Larsen and Toubro", "L&T"],
    "M&M": ["Mahindra & Mahindra", "Mahindra and Mahindra", "M&M"],
    "MARUTI": ["Maruti Suzuki", "Maruti"],
    "NESTLEIND": [r"re:(?i)\bNestl[eé] India"],
    "NTPC": ["NTPC"],
    "ONGC": ["ONGC"],
    "POWERGRID": ["Power Grid"],
    "RELIANCE": ["Reliance Industries", "RIL",
                 r"re:\bReliance\b(?!\s+(Power|Infra|Infrastructure|Capital|Communications|Naval))"],
    "SBILIFE": ["SBI Life"],
    "SBIN": ["State Bank of India", r"re:\bSBI\b(?!\s+(Life|Cards?|General|Mutual|MF))"],
    "SHRIRAMFIN": ["Shriram Finance"],
    "SUNPHARMA": ["Sun Pharma"],
    "TATACONSUM": ["Tata Consumer"],
    "TATAMOTORS": ["Tata Motors"],
    "TATASTEEL": ["Tata Steel"],
    "TCS": ["TCS", "Tata Consultancy"],
    "TECHM": ["Tech Mahindra"],
    "TITAN": ["Titan Company", r"re:\bTitan\b(?=\s+(share|shares|stock|Ltd|Limited))"],
    "TRENT": [r"re:\bTrent\b(?=\s+(share|shares|stock|Ltd|Limited))"],
    "ULTRACEMCO": ["UltraTech"],
    "WIPRO": ["Wipro"],
    "HEROMOTOCO": ["Hero MotoCorp"],
}
