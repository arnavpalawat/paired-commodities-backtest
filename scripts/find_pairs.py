"""Screen ETF pairs for cointegration, half-life, and rolling stability."""
import logging
import warnings
logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.stattools import coint, adfuller
import statsmodels.api as sm
from itertools import combinations

# --- CANDIDATE PAIRS ---
# Grouped by category so results are interpretable
CANDIDATES = {
    # Precious metals
    "GLD": "Gold ETF",
    "SLV": "Silver ETF",
    "PPLT": "Platinum ETF",
    "PALL": "Palladium ETF",
    # Gold miners
    "GDX": "Gold Miners",
    "GDXJ": "Junior Gold Miners",
    # Oil & energy
    "USO": "US Oil",
    "BNO": "Brent Oil",
    "XLE": "Energy Sector",
    "XOP": "Oil & Gas Exploration",
    # Bonds
    "TLT": "20+ Year Treasury",
    "IEF": "7-10 Year Treasury",
    "SHY": "1-3 Year Treasury",
    "LQD": "Investment Grade Corp",
    "HYG": "High Yield Corp",
    # Equity indices
    "SPY": "S&P 500",
    "QQQ": "Nasdaq 100",
    "IWM": "Russell 2000",
    "DIA": "Dow Jones",
    # International
    "EWA": "Australia",
    "EWC": "Canada",
    # REITs
    "VNQ": "US REITs",
    "VNQI": "Intl REITs",
    # Utilities / Staples (defensive)
    "XLU": "Utilities",
    "XLP": "Consumer Staples",
    # Volatility
    # Commodities
    "DBA": "Agriculture",
    "DBB": "Base Metals",
    "DBC": "Commodity Index",
}

# Specific pair hypotheses to test (beyond all-vs-all)
HYPOTHESES = [
    ("GDX", "GDXJ", "Gold miners large vs junior"),
    ("GLD", "GDX", "Gold vs gold miners"),
    ("USO", "BNO", "WTI vs Brent crude"),
    ("XLE", "XOP", "Energy sector vs exploration"),
    ("TLT", "IEF", "Long vs medium treasuries"),
    ("LQD", "HYG", "IG vs HY corporate bonds"),
    ("SPY", "QQQ", "S&P vs Nasdaq"),
    ("SPY", "IWM", "Large cap vs small cap"),
    ("SPY", "DIA", "S&P vs Dow"),
    ("EWA", "EWC", "Australia vs Canada (commodity exporters)"),
    ("XLU", "XLP", "Utilities vs consumer staples"),
    ("VNQ", "VNQI", "US vs intl REITs"),
    ("GLD", "SLV", "Gold vs silver (baseline)"),
    ("GLD", "PPLT", "Gold vs platinum"),
    ("DBA", "DBC", "Agriculture vs commodity index"),
    ("DBB", "DBC", "Base metals vs commodity index"),
    ("IEF", "LQD", "Treasury vs IG corporate"),
    ("TLT", "LQD", "Long treasury vs IG corporate"),
    ("QQQ", "IWM", "Nasdaq vs Russell"),
    ("EWC", "XLE", "Canada vs US energy"),
]

print("Downloading price data for all candidates...")
tickers = list(CANDIDATES.keys())
data = yf.download(tickers, start="2010-01-01", auto_adjust=True, progress=False)

# Handle MultiIndex columns
if isinstance(data.columns, pd.MultiIndex):
    prices = data["Close"]
else:
    prices = data

# Drop tickers with insufficient data
min_days = 1000
valid_tickers = [t for t in tickers if t in prices.columns and prices[t].dropna().shape[0] >= min_days]
prices = prices[valid_tickers].dropna(how="all")
print(f"Got {len(valid_tickers)} tickers with {len(prices)} trading days\n")


def test_pair(s1, s2, prices_df):
    """Test a pair for cointegration and compute key stats."""
    p1 = prices_df[s1].dropna()
    p2 = prices_df[s2].dropna()
    # Align
    common = p1.index.intersection(p2.index)
    if len(common) < 500:
        return None
    p1 = np.log(p1.loc[common])
    p2 = np.log(p2.loc[common])

    # Full-period cointegration
    score, pvalue, _ = coint(p1, p2)

    # Hedge ratio
    X = sm.add_constant(p1)
    model = sm.OLS(p2, X).fit()
    beta = model.params.iloc[1]
    alpha = model.params.iloc[0]
    r_squared = model.rsquared

    # Spread and half-life
    spread = p2 - beta * p1 - alpha
    lag = spread.shift(1)
    delta = spread.diff()
    valid = lag.notna() & delta.notna()
    if valid.sum() < 50:
        return None
    ols = sm.OLS(delta[valid], sm.add_constant(lag[valid])).fit()
    phi = ols.params.iloc[1]
    ar_coeff = 1 + phi
    if 0 < ar_coeff < 1:
        half_life = -np.log(2) / np.log(ar_coeff)
    else:
        half_life = np.inf

    # Rolling cointegration (252-day windows, sampled quarterly)
    n_coint = 0
    n_windows = 0
    window = 252
    for i in range(window, len(common), 63):
        try:
            _, pv, _ = coint(p1.iloc[i-window:i], p2.iloc[i-window:i])
            n_windows += 1
            if pv < 0.05:
                n_coint += 1
        except Exception:
            pass

    pct_coint = n_coint / n_windows * 100 if n_windows > 0 else 0

    # ADF on spread
    adf_stat, adf_p, _, _, _, _ = adfuller(spread.dropna(), autolag="AIC")

    return {
        "ticker1": s1,
        "ticker2": s2,
        "coint_p": pvalue,
        "adf_p": adf_p,
        "beta": beta,
        "r_squared": r_squared,
        "half_life": half_life,
        "pct_rolling_coint": pct_coint,
        "n_days": len(common),
        "spread_std": spread.std(),
    }


# Test hypothesized pairs
print("=" * 90)
print("TESTING HYPOTHESIZED PAIRS")
print("=" * 90)
print(f"\n{'Pair':<20} {'Coint p':>8} {'ADF p':>8} {'HL(d)':>7} {'Roll%':>6} {'R²':>6} {'Beta':>7} {'Verdict'}")
print("-" * 90)

results = []
for t1, t2, desc in HYPOTHESES:
    if t1 not in valid_tickers or t2 not in valid_tickers:
        print(f"{t1}/{t2:<17} {'N/A':>8}  (insufficient data)")
        continue
    r = test_pair(t1, t2, prices)
    if r is None:
        print(f"{t1}/{t2:<17} {'N/A':>8}  (insufficient overlap)")
        continue
    results.append({**r, "desc": desc})

    # Verdict
    if r["coint_p"] < 0.05 and r["half_life"] < 30 and r["pct_rolling_coint"] > 30:
        verdict = "*** STRONG ***"
    elif r["coint_p"] < 0.05 and r["half_life"] < 60:
        verdict = "** GOOD **"
    elif r["coint_p"] < 0.10:
        verdict = "* MARGINAL *"
    else:
        verdict = "NO"

    hl_str = f"{r['half_life']:.0f}" if r["half_life"] < 1000 else "inf"
    print(
        f"{t1}/{t2:<17} {r['coint_p']:>8.4f} {r['adf_p']:>8.4f} "
        f"{hl_str:>7} {r['pct_rolling_coint']:>5.0f}% "
        f"{r['r_squared']:>6.3f} {r['beta']:>7.2f}  {verdict}"
    )

# Now do a broader scan of all pairs from "interesting" categories
print("\n\n" + "=" * 90)
print("BROAD SCAN: ALL PAIRS (top results only)")
print("=" * 90)

all_results = []
tested = set()
for t1, t2 in combinations(valid_tickers, 2):
    key = tuple(sorted([t1, t2]))
    if key in tested:
        continue
    tested.add(key)
    r = test_pair(t1, t2, prices)
    if r is not None:
        all_results.append(r)

df = pd.DataFrame(all_results)
df = df.sort_values("coint_p")

print(f"\nTested {len(all_results)} pairs. Showing top 25 by cointegration p-value:\n")
print(f"{'#':>3} {'Pair':<15} {'Coint p':>8} {'ADF p':>8} {'HL(d)':>7} {'Roll%':>6} {'R²':>6} {'Beta':>7}")
print("-" * 75)

for i, (_, r) in enumerate(df.head(25).iterrows()):
    hl_str = f"{r['half_life']:.0f}" if r["half_life"] < 1000 else "inf"
    print(
        f"{i+1:>3} {r['ticker1']}/{r['ticker2']:<12} "
        f"{r['coint_p']:>8.4f} {r['adf_p']:>8.4f} "
        f"{hl_str:>7} {r['pct_rolling_coint']:>5.0f}% "
        f"{r['r_squared']:>6.3f} {r['beta']:>7.2f}"
    )

# Filter for tradeable pairs
print("\n\n" + "=" * 90)
print("VIABLE PAIRS (p<0.05, half-life<45d, rolling coint>20%)")
print("=" * 90)

viable = df[
    (df["coint_p"] < 0.05) &
    (df["half_life"] < 45) &
    (df["half_life"] > 2) &
    (df["pct_rolling_coint"] > 20)
].copy()

if viable.empty:
    # Relax criteria
    print("\nNo pairs meet strict criteria. Relaxing to p<0.10, HL<60d, rolling>15%:\n")
    viable = df[
        (df["coint_p"] < 0.10) &
        (df["half_life"] < 60) &
        (df["half_life"] > 2) &
        (df["pct_rolling_coint"] > 15)
    ].copy()

if viable.empty:
    print("No viable pairs found even with relaxed criteria.")
else:
    print(f"\n{'Pair':<15} {'Coint p':>8} {'ADF p':>8} {'HL(d)':>7} {'Roll%':>6} {'R²':>6} {'Category'}")
    print("-" * 75)
    for _, r in viable.iterrows():
        t1, t2 = r["ticker1"], r["ticker2"]
        cat = f"{CANDIDATES.get(t1, t1)} / {CANDIDATES.get(t2, t2)}"
        hl_str = f"{r['half_life']:.0f}" if r["half_life"] < 1000 else "inf"
        print(
            f"{t1}/{t2:<12} {r['coint_p']:>8.4f} {r['adf_p']:>8.4f} "
            f"{hl_str:>7} {r['pct_rolling_coint']:>5.0f}% "
            f"{r['r_squared']:>6.3f}  {cat}"
        )

print("\n\n" + "=" * 90)
print("SUMMARY")
print("=" * 90)
n_tested = len(all_results)
n_coint = len(df[df["coint_p"] < 0.05])
n_viable = len(viable)
print(f"""
Pairs tested:        {n_tested}
Cointegrated (p<5%): {n_coint} ({n_coint/n_tested*100:.0f}%)
Viable for strategy: {n_viable}

For the options pairs strategy to work, you need:
  1. Cointegration (p < 0.05) — the relationship must be statistically real
  2. Short half-life (< 45 days) — gaps must close within option expiry
  3. Rolling stability (> 20%) — the relationship must hold consistently, not just on average
  4. Liquid options market — both ETFs need active option chains
""")
