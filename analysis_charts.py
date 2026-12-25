import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

CHART_DIR = Path("charts")
CHART_DIR.mkdir(exist_ok=True)

CLOSED_FILE = "closed_trades_analysis.csv"
JOURNAL_FILE = "learning_journal.csv"

def save_plot(name):
    path = CHART_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    print(f"Saved: {path}")

def load_data():
    if not os.path.exists(CLOSED_FILE):
        print(f"Missing {CLOSED_FILE}. Run: python bot.py analyze")
        return None

    df = pd.read_csv(CLOSED_FILE)

    if "pnl" not in df.columns:
        print("closed_trades_analysis.csv does not have a pnl column.")
        print("Columns:", list(df.columns))
        return None

    df["pnl"] = pd.to_numeric(df["pnl"], errors="coerce")
    df = df.dropna(subset=["pnl"])

    return df

def add_time_columns(df):
    possible_time_cols = [
        "entry_time", "exit_time", "time", "buy_time", "sell_time", "date"
    ]

    found = None

    for col in possible_time_cols:
        if col in df.columns:
            found = col
            break

    if found:
        dt = pd.to_datetime(df[found], errors="coerce")
        df["hour"] = dt.dt.hour
        df["weekday"] = dt.dt.day_name()
    else:
        df["hour"] = None
        df["weekday"] = None

    return df

def chart_equity_curve(df):
    df = df.copy()
    df["trade_number"] = range(1, len(df) + 1)
    df["cumulative_pnl"] = df["pnl"].cumsum()

    plt.figure(figsize=(10, 5))
    plt.plot(df["trade_number"], df["cumulative_pnl"])
    plt.axhline(0, linewidth=1)
    plt.title("Equity Curve: Cumulative P/L")
    plt.xlabel("Closed Trade Number")
    plt.ylabel("Cumulative P/L ($)")
    save_plot("equity_curve.png")

def chart_strategy_boxplot(df):
    if "strategy" not in df.columns:
        print("No strategy column for strategy boxplot.")
        return

    usable = df.dropna(subset=["strategy", "pnl"])

    if usable.empty:
        return

    strategies = sorted(usable["strategy"].astype(str).unique())
    data = [usable[usable["strategy"].astype(str) == s]["pnl"] for s in strategies]

    plt.figure(figsize=(10, 5))
    plt.boxplot(data, labels=strategies, showmeans=True)
    plt.axhline(0, linewidth=1)
    plt.title("P/L Box Plot by Strategy")
    plt.xlabel("Strategy")
    plt.ylabel("P/L ($)")
    plt.xticks(rotation=20)
    save_plot("strategy_pnl_boxplot.png")

def chart_symbol_bar(df):
    if "symbol" not in df.columns:
        print("No symbol column for symbol chart.")
        return

    symbol_pnl = (
        df.groupby("symbol")["pnl"]
        .sum()
        .sort_values()
    )

    if symbol_pnl.empty:
        return

    worst = symbol_pnl.head(10)
    best = symbol_pnl.tail(10)
    combined = pd.concat([worst, best])

    plt.figure(figsize=(11, 6))
    combined.plot(kind="bar")
    plt.axhline(0, linewidth=1)
    plt.title("Best and Worst Symbols by Total P/L")
    plt.xlabel("Symbol")
    plt.ylabel("Total P/L ($)")
    save_plot("best_worst_symbols.png")

def chart_score_performance(df):
    score_col = None

    for col in ["score", "entry_score", "buy_score"]:
        if col in df.columns:
            score_col = col
            break

    if not score_col:
        print("No score column for score performance chart.")
        return

    usable = df.copy()
    usable[score_col] = pd.to_numeric(usable[score_col], errors="coerce")
    usable = usable.dropna(subset=[score_col, "pnl"])

    if usable.empty:
        return

    grouped = usable.groupby(score_col).agg(
        trades=("pnl", "count"),
        total_pnl=("pnl", "sum"),
        avg_pnl=("pnl", "mean"),
        win_rate=("pnl", lambda x: (x > 0).mean() * 100),
    ).reset_index()

    plt.figure(figsize=(10, 5))
    plt.bar(grouped[score_col].astype(str), grouped["avg_pnl"])
    plt.axhline(0, linewidth=1)
    plt.title("Average P/L by Signal Score")
    plt.xlabel("Signal Score")
    plt.ylabel("Average P/L ($)")
    save_plot("avg_pnl_by_score.png")

    print("\nScore performance:")
    print(grouped.to_string(index=False))

def chart_hour_boxplot(df):
    df = add_time_columns(df)

    if "hour" not in df.columns or df["hour"].isna().all():
        print("No usable time column for hourly boxplot.")
        return

    usable = df.dropna(subset=["hour", "pnl"])
    hours = sorted(usable["hour"].unique())
    data = [usable[usable["hour"] == h]["pnl"] for h in hours]

    plt.figure(figsize=(10, 5))
    plt.boxplot(data, labels=[str(int(h)) for h in hours], showmeans=True)
    plt.axhline(0, linewidth=1)
    plt.title("P/L Box Plot by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("P/L ($)")
    save_plot("hourly_pnl_boxplot.png")

def print_summary(df):
    wins = df[df["pnl"] > 0]
    losses = df[df["pnl"] < 0]

    total_pnl = df["pnl"].sum()
    win_rate = (df["pnl"] > 0).mean() * 100 if len(df) else 0
    avg_win = wins["pnl"].mean() if not wins.empty else 0
    avg_loss = losses["pnl"].mean() if not losses.empty else 0
    profit_factor = wins["pnl"].sum() / abs(losses["pnl"].sum()) if not losses.empty else float("inf")

    print("\n--- Visual Analyzer Summary ---")
    print(f"Closed trades: {len(df)}")
    print(f"Total P/L: ${total_pnl:.2f}")
    print(f"Win rate: {win_rate:.2f}%")
    print(f"Average win: ${avg_win:.2f}")
    print(f"Average loss: ${avg_loss:.2f}")
    print(f"Profit factor: {profit_factor:.2f}")

def main():
    df = load_data()

    if df is None or df.empty:
        print("No data to chart yet.")
        return

    print_summary(df)
    chart_equity_curve(df)
    chart_strategy_boxplot(df)
    chart_symbol_bar(df)
    chart_score_performance(df)
    chart_hour_boxplot(df)

    print("\nCharts created in the charts folder.")
    print("Open them with:")
    print("open charts")

if __name__ == "__main__":
    main()
