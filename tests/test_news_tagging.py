from quantcast.data.news_audit import match_tickers


def test_basic_company_matches():
    assert "TCS" in match_tickers("TCS shares rise after strong quarter")
    assert "TATASTEEL" in match_tickers("tata steel plans new plant")
    assert "DRREDDY" in match_tickers("Dr. Reddy's Laboratories gains")


def test_sbi_life_is_not_sbi_bank():
    t = match_tickers("SBI Life reports premium growth")
    assert "SBILIFE" in t and "SBIN" not in t
    assert "SBIN" in match_tickers("SBI raises lending rates")


def test_abbreviations_are_case_sensitive_and_word_bounded():
    assert "ITC" in match_tickers("ITC hikes cigarette prices")
    assert "ITC" not in match_tickers("The switch to a new itc standard")      # lowercase
    assert "ITC" not in match_tickers("ELITCH garden opens")                   # inside a word


def test_other_reliance_group_companies_excluded():
    assert "RELIANCE" in match_tickers("Reliance Industries Q2 profit")
    assert "RELIANCE" not in match_tickers("Reliance Power shares jump")


def test_generic_words_do_not_match():
    assert match_tickers("Eternal optimism lifted the market") == []
    assert "TRENT" in match_tickers("Trent shares hit a record high")
