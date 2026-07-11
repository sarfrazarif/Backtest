"""
Backtest: trend-gated tranche entry system vs buy-and-hold vs plain 200-day filter.

v3 changes:
- Tries Yahoo Finance first, falls back to Stooq CSV if Yahoo is blocked.
- Prints a clean plain-text results block designed to be copied and
  pasted back to Claude for analysis.

Requirements:  pip install yfinance pandas numpy requests
Run:           python rubric_backtest.py
"""

import io
import time
import urllib.request

import numpy as np
import pandas as pd
import requests

TICKERS = [
    "HIMS", "ZETA", "OSCR", "UNH", "SLV",          # Long Investor picks (SLV = silver proxy)
    "TSLA", "MSFT", "AAPL", "GOOGL", "AMZN", "NVDA", "META",   # Mag 7
    "INTC", "PYPL",                                 # value-trap controls
]
# WYFI / NBIS / ADUR omitted: 2024-25 listings, insufficient history to test.

START = "2015-01-01"
INITIAL_CAPITAL = 10_000.0

T2_DAYS_ABOVE_200 = 10
T1_MA50_RISING_DAYS = 5
ABORT_BELOW_MA50_PCT = 0.05
EXIT_BELOW_MA200_DAYS = 10


def load_prices(ticker: str) -> pd.Series | None:
    """Try Yahoo Finance (yfinance, then a direct chart-API call), then Stooq."""
    # --- attempt 1: yfinance ---
    try:
        import yfinance as yf
        px = yf.download(ticker, start=START, auto_adjust=True, progress=False)["Close"]
        if isinstance(px, pd.DataFrame):
            px = px.squeeze()
        px = px.dropna()
        if len(px) >= 300:
            return px
    except Exception:
        pass
    # --- attempt 2: Yahoo chart API directly (bypasses yfinance's HTTP client,
    #     which some networks block even though plain HTTPS to Yahoo works) ---
    try:
        start_ts = int(pd.Timestamp(START).timestamp())
        end_ts = int(time.time())
        r = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
            params={"period1": start_ts, "period2": end_ts, "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30,
        )
        r.raise_for_status()
        result = r.json()["chart"]["result"][0]
        ts = pd.to_datetime(result["timestamp"], unit="s").normalize()
        adjclose = result["indicators"]["adjclose"][0]["adjclose"]
        px = pd.Series(adjclose, index=ts).dropna()
        if len(px) >= 300:
            return px
    except Exception:
        pass
    # --- attempt 3: stooq CSV ---
    try:
        url = f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&i=d"
        raw = urllib.request.urlopen(url, timeout=30).read().decode()
        df = pd.read_csv(io.StringIO(raw), parse_dates=["Date"], index_col="Date")
        px = df["Close"].dropna()
        px = px[px.index >= START]
        if len(px) >= 300:
            return px
    except Exception:
        pass
    return None


def run_strategy(px: pd.Series) -> pd.Series:
    ma50 = px.rolling(50).mean()
    ma200 = px.rolling(200).mean()
    ma50_rising = ma50.diff(T1_MA50_RISING_DAYS) > 0

    above200 = (px > ma200).astype(int)
    consec_above = above200.groupby((above200 != above200.shift()).cumsum()).cumsum()
    below200 = (px < ma200).astype(int)
    consec_below = below200.groupby((below200 != below200.shift()).cumsum()).cumsum()

    cash, shares, tranches_in = INITIAL_CAPITAL, 0.0, 0
    values = []
    for i in range(len(px)):
        p = px.iloc[i]
        if np.isnan(ma200.iloc[i]):
            values.append(cash + shares * p)
            continue

        if tranches_in >= 1:
            if tranches_in == 1 and p < ma50.iloc[i] * (1 - ABORT_BELOW_MA50_PCT):
                cash += shares * p
                shares, tranches_in = 0.0, 0
            elif consec_below.iloc[i] >= EXIT_BELOW_MA200_DAYS:
                cash += shares * p
                shares, tranches_in = 0.0, 0

        third = INITIAL_CAPITAL / 3
        if tranches_in == 0 and p > ma50.iloc[i] and ma50_rising.iloc[i]:
            spend = min(third, cash)
            shares += spend / p
            cash -= spend
            tranches_in = 1
        elif tranches_in == 1 and consec_above.iloc[i] >= T2_DAYS_ABOVE_200:
            spend = min(third, cash)
            shares += spend / p
            cash -= spend
            tranches_in = 2
        elif tranches_in == 2 and ma50.iloc[i] > ma200.iloc[i] and p > ma200.iloc[i]:
            shares += cash / p
            cash = 0.0
            tranches_in = 3

        values.append(cash + shares * p)
    return pd.Series(values, index=px.index)


def run_faber(px: pd.Series) -> pd.Series:
    ma200 = px.rolling(200).mean()
    monthly = px.resample("ME").last()
    monthly_ma = ma200.resample("ME").last()
    in_market = (monthly > monthly_ma).reindex(px.index, method="ffill").fillna(False)

    cash, shares = INITIAL_CAPITAL, 0.0
    values = []
    for i in range(len(px)):
        p = px.iloc[i]
        if in_market.iloc[i] and shares == 0 and cash > 0:
            shares, cash = cash / p, 0.0
        elif not in_market.iloc[i] and shares > 0:
            cash, shares = shares * p, 0.0
        values.append(cash + shares * p)
    return pd.Series(values, index=px.index)


def stats(curve: pd.Series) -> dict:
    yrs = (curve.index[-1] - curve.index[0]).days / 365.25
    cagr = (curve.iloc[-1] / curve.iloc[0]) ** (1 / yrs) - 1
    dd = (curve / curve.cummax() - 1).min()
    return {"CAGR": f"{cagr:6.1%}", "MaxDD": f"{dd:6.1%}", "Final": f"${curve.iloc[-1]:>10,.0f}"}


def main():
    rows, skipped = [], []
    for t in TICKERS:
        px = load_prices(t)
        if px is None:
            skipped.append(t)
            continue
        bh = INITIAL_CAPITAL * px / px.iloc[0]
        for name, curve in [("BuyHold", bh), ("Faber200d", run_faber(px)), ("Tranche", run_strategy(px))]:
            s = stats(curve)
            rows.append({"Ticker": t, "Strategy": name, "From": str(px.index[0].date()), **s})

    df = pd.DataFrame(rows)
    print("=" * 60)
    print("COPY EVERYTHING BELOW THIS LINE AND PASTE IT TO CLAUDE")
    print("=" * 60)
    print("\n=== RUBRIC BACKTEST RESULTS ===")
    print(df.to_string(index=False))
    if skipped:
        print(f"\nSkipped (no data): {', '.join(skipped)}")
    print("\nParams: tranche thirds; T1=price>MA50 rising; T2=10 closes>MA200;")
    print("T3=MA50>MA200; abort=5% below MA50 (T1 only); exit=10 closes<MA200.")
    print("No costs/taxes included.")
    print("=" * 60)


if __name__ == "__main__":
    main()
