"""
Backtest: trend-gated tranche entry system vs buy-and-hold vs plain 200-day filter.

Tests ONLY the mechanical (trend/timing) half of the scoring rubric.
The quality/F-Score half cannot be honestly backtested with free data
(requires point-in-time fundamentals); its evidence rests on the
published Piotroski / Novy-Marx / AQR studies.

Requirements:  pip install yfinance pandas numpy
Run:           python rubric_backtest.py
"""

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------
# Long Investor picks + Mag 7 + value-trap controls.
# Notes: SLV = silver ETF proxy. WYFI / NBIS / ADUR are very young
# stocks (2024-25 listings) and may be skipped for lack of history.
# ---------------------------------------------------------------
TICKERS = [
    "HIMS", "ZETA", "OSCR", "UNH", "ADUR", "SLV", "WYFI", "NBIS",   # Long Investor picks
    "TSLA", "MSFT", "AAPL", "GOOGL", "AMZN", "NVDA", "META",        # Mag 7
    "INTC", "PYPL",                                                 # value-trap controls
]

START = "2015-01-01"
END = None            # None = today
INITIAL_CAPITAL = 10_000.0   # per ticker, for like-for-like comparison

# Strategy parameters (mirror the rubric's tranche triggers)
T2_DAYS_ABOVE_200 = 10        # tranche 2: closes above 200d for N consecutive days
T1_MA50_RISING_DAYS = 5       # tranche 1: 50d MA rising for N days
ABORT_BELOW_MA50_PCT = 0.05   # abort tranche 1 if close < MA50 by 5%
EXIT_BELOW_MA200_DAYS = 10    # exit all if below 200d MA this many consecutive days


def run_strategy(px: pd.Series) -> pd.Series:
    """Return daily portfolio value for the tranche strategy on one ticker."""
    ma50 = px.rolling(50).mean()
    ma200 = px.rolling(200).mean()
    ma50_rising = ma50.diff(T1_MA50_RISING_DAYS) > 0

    above200 = (px > ma200).astype(int)
    consec_above = above200.groupby((above200 != above200.shift()).cumsum()).cumsum()
    below200 = (px < ma200).astype(int)
    consec_below = below200.groupby((below200 != below200.shift()).cumsum()).cumsum()

    cash = INITIAL_CAPITAL
    shares = 0.0
    tranches_in = 0            # 0..3
    values = []

    for i in range(len(px)):
        p = px.iloc[i]
        if np.isnan(ma200.iloc[i]):
            values.append(cash + shares * p)
            continue

        # ---- exits first ----
        if tranches_in >= 1:
            # abort rule: tranche-1-only position, price breaks below MA50 by 5%
            if tranches_in == 1 and p < ma50.iloc[i] * (1 - ABORT_BELOW_MA50_PCT):
                cash += shares * p
                shares, tranches_in = 0.0, 0
            # full exit: sustained loss of the 200-day
            elif consec_below.iloc[i] >= EXIT_BELOW_MA200_DAYS:
                cash += shares * p
                shares, tranches_in = 0.0, 0

        # ---- entries ----
        third = INITIAL_CAPITAL / 3  # fixed tranche sizing for clarity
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
            spend = cash  # deploy remainder
            shares += spend / p
            cash -= spend
            tranches_in = 3

        values.append(cash + shares * p)

    return pd.Series(values, index=px.index)


def run_faber(px: pd.Series) -> pd.Series:
    """Plain Faber benchmark: fully in above 200d MA, fully out below (monthly check)."""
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
    rows = []
    for t in TICKERS:
        try:
            px = yf.download(t, start=START, end=END, auto_adjust=True, progress=False)["Close"]
            if isinstance(px, pd.DataFrame):
                px = px.squeeze()
            px = px.dropna()
            if len(px) < 300:
                print(f"{t}: insufficient data, skipped")
                continue
        except Exception as e:
            print(f"{t}: download failed ({e})")
            continue

        bh = INITIAL_CAPITAL * px / px.iloc[0]
        strat = run_strategy(px)
        faber = run_faber(px)

        for name, curve in [("BuyHold", bh), ("Faber200d", faber), ("Tranche", strat)]:
            s = stats(curve)
            rows.append({"Ticker": t, "Strategy": name, **s})

    df = pd.DataFrame(rows)
    print("\n=== Per-ticker results ===")
    print(df.to_string(index=False))

    print("\nNotes:")
    print("- Tranche = the rubric's mechanical entry/exit rules (quality gate NOT simulated).")
    print("- No transaction costs or taxes included; add ~0.1-0.3% per trade mentally.")
    print("- Young listings (WYFI, NBIS, ADUR) have too little history for reliable results.")
    print("- Expect Tranche to LOSE to BuyHold on relentless uptrends (AAPL, MSFT, NVDA)")
    print("  and WIN on max drawdown and on names with deep bear phases (META, PYPL, INTC).")
    print("- The honest success criterion is drawdown reduction per unit of return given up,")
    print("  not beating buy-and-hold on every ticker.")


if __name__ == "__main__":
    main()
