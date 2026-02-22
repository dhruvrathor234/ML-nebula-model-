import yfinance as yf
import pandas as pd
import numpy as np

# ==============================
# 1. Download Data
# ==============================
data = yf.download("GC=F", start="2021-01-01")
data = data[["Open", "High", "Low", "Close"]].copy()

# ==============================
# 2. ALMA Function
# ==============================
def alma(series, window=2, offset=0.85, sigma=5):
    m = offset * (window - 1)
    s = window / sigma
    weights = np.exp(-((np.arange(window) - m) ** 2) / (2 * s * s))
    weights /= weights.sum()
    return series.rolling(window).apply(lambda x: np.dot(x, weights), raw=True)

data["closeSeries"] = alma(data["Close"], window=2)
data["openSeries"] = alma(data["Open"], window=2)

# ==============================
# 3. Crossover Logic
# ==============================
data["xlong"] = (
    (data["closeSeries"] > data["openSeries"]) &
    (data["closeSeries"].shift(1) <= data["openSeries"].shift(1))
)

data["xshort"] = (
    (data["closeSeries"] < data["openSeries"]) &
    (data["closeSeries"].shift(1) >= data["openSeries"].shift(1))
)

# ==============================
# 4. Pivot Detection
# ==============================
pivot_period = 5

data["pivot_high"] = np.where(
    data["High"] == data["High"].rolling(pivot_period*2+1, center=True).max(),
    data["High"],
    np.nan
)

data["pivot_low"] = np.where(
    data["Low"] == data["Low"].rolling(pivot_period*2+1, center=True).min(),
    data["Low"],
    np.nan
)

# ==============================
# 5. COMPLETE STATE MACHINE
# ==============================
pivot_state = np.zeros(len(data))

for i in range(1, len(data)):

    prev_state = pivot_state[i-1]

    pivot_low = not np.isnan(data["pivot_low"].iloc[i])
    pivot_high = not np.isnan(data["pivot_high"].iloc[i])

    xlong = data["xlong"].iloc[i]
    xshort = data["xshort"].iloc[i]

    # 0 → 1 (pivot low detected)
    if prev_state == 0 and pivot_low:
        pivot_state[i] = 1

    # 1 → 2 (buy triggered)
    elif prev_state == 1 and xlong:
        pivot_state[i] = 2

    # 2 → 3 (pivot high detected)
    elif prev_state == 2 and pivot_high:
        pivot_state[i] = 3

    # 3 → 0 (sell triggered)
    elif prev_state == 3 and xshort:
        pivot_state[i] = 0

    else:
        pivot_state[i] = prev_state

data["pivotState"] = pivot_state

# ==============================
# 6. Final Signals
# ==============================
data["buy"] = data["xlong"] & (data["pivotState"] == 1)
data["sell"] = data["xshort"] & (data["pivotState"] == 3)

print("Total Buy Signals:", int(data["buy"].sum()))
print("Total Sell Signals:", int(data["sell"].sum()))

# ==============================
# 7. Simple Backtest
# ==============================

position = 0
entry_price = 0
profits = []

for i in range(len(data)):

    if position == 0 and data["buy"].iloc[i]:
        position = 1
        entry_price = data["Close"].iloc[i]

    elif position == 1 and data["sell"].iloc[i]:
        exit_price = data["Close"].iloc[i]
        profit = exit_price - entry_price
        profits.append(profit)
        position = 0

# Close open position at end
if position == 1:
    exit_price = data["Close"].iloc[-1]
    profit = exit_price - entry_price
    profits.append(profit)

profits = np.array(profits)

if len(profits) > 0:
    gross_profit = profits[profits > 0].sum()
    gross_loss = abs(profits[profits < 0].sum())
    profit_factor = gross_profit / gross_loss if gross_loss != 0 else 0
    win_rate = (profits > 0).mean() * 100

    print("Total Trades:", len(profits))
    print("Win Rate:", round(win_rate, 2), "%")
    print("Profit Factor:", round(profit_factor, 2))
    print("Net Profit:", round(profits.sum(), 2))
else:
    print("No trades executed.")