import os
from dotenv import load_dotenv
import requests
import pandas as pd
import numpy as np

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path


# =========================================================
# SPY STRATEGY HISTORICAL LAB
# =========================================================

VERSION = "SPY_RESEARCH_v1.0"

SYMBOL = "SPY"
ET = ZoneInfo("America/New_York")

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

API_KEY = os.getenv("APCA_API_KEY_ID")
API_SECRET = os.getenv("APCA_API_SECRET_KEY")

DATA_URL = "https://data.alpaca.markets/v2/stocks/SPY/bars"

OUTPUT_FILE = Path("spy_backtest_results.csv")
REJECTION_FILE = Path("spy_backtest_rejections.csv")


# =========================================================
# TEST RANGE
# =========================================================

DAYS_BACK = 90


# =========================================================
# CORE PARAMETERS
# SAME GENERAL LOGIC AS spy_setups.py
# =========================================================

RETEST_TOLERANCE = 0.0015

MAX_VWAP_EXTENSION = 0.0040
MIN_VWAP_EXTENSION = 0.0002

MIN_VOLUME_RATIO = 1.10
MAX_VOLUME_RATIO = 4.00

MIN_RSI = 45
MAX_RSI = 68

MAX_SMA20_VWAP_DISTANCE = 0.0040

ORB_RETEST_TOLERANCE = 0.0015

MIN_ORB_WIDTH_PERCENT = 0.0015
MAX_ORB_WIDTH_PERCENT = 0.0090

MIN_ORB_BREAKOUT_VOLUME = 1.15

MAX_ORB_BREAKOUT_EXTENSION = 0.0040
MAX_ORB_REENTRY_PERCENT = 0.0015


# =========================================================
# SHADOW TRADE RULES
#
# We are evaluating the underlying SPY move first.
# =========================================================

STOP_PERCENT = 0.0025
TARGET_PERCENT = 0.00375

MAX_HOLD_BARS = 18
# 18 x 5min = 90 minutes


# =========================================================
# DATA
# =========================================================

def fetch_data():

    if not API_KEY or not API_SECRET:
        raise RuntimeError(
            "Missing APCA_API_KEY_ID or APCA_API_SECRET_KEY."
        )

    end = datetime.now(ET)
    start = end - timedelta(days=DAYS_BACK + 15)

    headers = {
        "APCA-API-KEY-ID": API_KEY,
        "APCA-API-SECRET-KEY": API_SECRET,
    }

    params = {
        "timeframe": "5Min",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "limit": 10000,
        "adjustment": "raw",
        "feed": "iex",
    }

    all_bars = []
    page_token = None

    while True:

        if page_token:
            params["page_token"] = page_token

        response = requests.get(
            DATA_URL,
            headers=headers,
            params=params,
            timeout=30,
        )

        response.raise_for_status()

        data = response.json()

        bars = data.get("bars", [])
        all_bars.extend(bars)

        page_token = data.get("next_page_token")

        if not page_token:
            break

    if not all_bars:
        return pd.DataFrame()

    df = pd.DataFrame(all_bars)

    df = df.rename(
        columns={
            "t": "timestamp",
            "o": "open",
            "h": "high",
            "l": "low",
            "c": "close",
            "v": "volume",
        }
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
    ).dt.tz_convert(ET)

    # Keep regular market session only.
    minutes = (
        df["timestamp"].dt.hour * 60
        + df["timestamp"].dt.minute
    )

    df = df[
        (minutes >= 570)
        &
        (minutes < 960)
    ].copy()

    df = df.sort_values("timestamp")
    df = df.reset_index(drop=True)

    return df


# =========================================================
# INDICATORS
# =========================================================

def add_indicators(df):

    df = df.copy()

    df["session_date"] = df["timestamp"].dt.date

    df["sma20"] = df["close"].rolling(20).mean()
    df["sma200"] = df["close"].rolling(200).mean()

    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["rsi"] = 100 - (100 / (1 + rs))

    typical_price = (
        df["high"]
        + df["low"]
        + df["close"]
    ) / 3

    df["tp_volume"] = typical_price * df["volume"]

    df["cum_tp_volume"] = (
        df.groupby("session_date")["tp_volume"]
        .cumsum()
    )

    df["cum_volume"] = (
        df.groupby("session_date")["volume"]
        .cumsum()
    )

    df["vwap"] = (
        df["cum_tp_volume"]
        /
        df["cum_volume"].replace(0, np.nan)
    )

    df["avg_volume"] = (
        df["volume"]
        .rolling(20)
        .mean()
    )

    df["volume_ratio"] = (
        df["volume"]
        /
        df["avg_volume"].replace(0, np.nan)
    )

    return df


# =========================================================
# HELPERS
# =========================================================

def near(value, level, tolerance):

    if level <= 0:
        return False

    return (
        abs(value - level) / level
        <= tolerance
    )


def pct_distance(a, b):

    if b == 0:
        return 999

    return abs(a - b) / abs(b)


def save_rejection(
    rows,
    timestamp,
    strategy,
    direction,
    reason,
):

    rows.append({
        "version": VERSION,
        "timestamp": timestamp,
        "strategy": strategy,
        "direction": direction,
        "reason": reason,
    })


# =========================================================
# VWAP / SMA SETUP
# =========================================================

def detect_vwap_setup(
    history,
    rejection_rows,
):

    if len(history) < 205:
        return None

    latest = history.iloc[-1]
    previous = history.iloc[-2]

    fields = [
        "close",
        "open",
        "high",
        "low",
        "vwap",
        "sma20",
        "sma200",
        "volume_ratio",
        "rsi",
    ]

    if any(pd.isna(latest[x]) for x in fields):
        return None

    price = float(latest["close"])
    vwap = float(latest["vwap"])

    sma20 = float(latest["sma20"])
    sma200 = float(latest["sma200"])

    volume_ratio = float(latest["volume_ratio"])
    rsi = float(latest["rsi"])

    timestamp = latest["timestamp"]

    confluence_distance = pct_distance(
        sma20,
        vwap,
    )

    # -----------------------------------------------------
    # CALL
    # -----------------------------------------------------

    bullish = (
        price > vwap
        and price > sma20
        and price > sma200
        and sma20 > sma200
    )

    if bullish:

        if confluence_distance > MAX_SMA20_VWAP_DISTANCE:

            save_rejection(
                rejection_rows,
                timestamp,
                "kay_vwap_sma_retest",
                "CALL",
                "VWAP/SMA20 too far apart",
            )

            return None

        extension = (
            price - vwap
        ) / vwap

        if extension > MAX_VWAP_EXTENSION:

            save_rejection(
                rejection_rows,
                timestamp,
                "kay_vwap_sma_retest",
                "CALL",
                "too extended above VWAP",
            )

            return None

        if extension < MIN_VWAP_EXTENSION:
            return None

        if not MIN_RSI <= rsi <= MAX_RSI:

            save_rejection(
                rejection_rows,
                timestamp,
                "kay_vwap_sma_retest",
                "CALL",
                "RSI rejected",
            )

            return None

        if not MIN_VOLUME_RATIO <= volume_ratio <= MAX_VOLUME_RATIO:

            save_rejection(
                rejection_rows,
                timestamp,
                "kay_vwap_sma_retest",
                "CALL",
                "volume rejected",
            )

            return None

        retest = (
            near(
                float(latest["low"]),
                vwap,
                RETEST_TOLERANCE,
            )
            or near(
                float(latest["low"]),
                sma20,
                RETEST_TOLERANCE,
            )
        )

        if not retest:
            return None

        confirmation = (
            price > float(latest["open"])
            and
            price > float(previous["close"])
        )

        if not confirmation:

            save_rejection(
                rejection_rows,
                timestamp,
                "kay_vwap_sma_retest",
                "CALL",
                "retest failed confirmation",
            )

            return None

        return {
            "strategy": "kay_vwap_sma_retest",
            "direction": "CALL",
            "entry": price,
            "timestamp": timestamp,
        }

    # -----------------------------------------------------
    # PUT
    # -----------------------------------------------------

    bearish = (
        price < vwap
        and price < sma20
        and price < sma200
        and sma20 < sma200
    )

    if bearish:

        if confluence_distance > MAX_SMA20_VWAP_DISTANCE:
            return None

        extension = (
            vwap - price
        ) / vwap

        if not (
            MIN_VWAP_EXTENSION
            <= extension
            <= MAX_VWAP_EXTENSION
        ):
            return None

        if not MIN_RSI <= rsi <= MAX_RSI:
            return None

        if not MIN_VOLUME_RATIO <= volume_ratio <= MAX_VOLUME_RATIO:
            return None

        retest = (
            near(
                float(latest["high"]),
                vwap,
                RETEST_TOLERANCE,
            )
            or near(
                float(latest["high"]),
                sma20,
                RETEST_TOLERANCE,
            )
        )

        if not retest:
            return None

        confirmation = (
            price < float(latest["open"])
            and
            price < float(previous["close"])
        )

        if not confirmation:
            return None

        return {
            "strategy": "kay_vwap_sma_retest",
            "direction": "PUT",
            "entry": price,
            "timestamp": timestamp,
        }

    return None


# =========================================================
# ORB SETUP
# =========================================================

def detect_orb_setup(
    history,
    rejection_rows,
):

    latest = history.iloc[-1]

    timestamp = latest["timestamp"]
    date = timestamp.date()

    today = history[
        history["timestamp"].dt.date == date
    ]

    if today.empty:
        return None

    opening = today[
        (
            (today["timestamp"].dt.hour == 9)
            &
            (today["timestamp"].dt.minute >= 30)
            &
            (today["timestamp"].dt.minute < 45)
        )
    ]

    if len(opening) < 3:
        return None

    # Do not even evaluate until 9:55+
    current_minutes = (
        timestamp.hour * 60
        + timestamp.minute
    )

    if current_minutes < 595:
        return None

    orb_high = float(
        opening["high"].max()
    )

    orb_low = float(
        opening["low"].min()
    )

    midpoint = (
        orb_high + orb_low
    ) / 2

    width = (
        orb_high - orb_low
    ) / midpoint

    if width < MIN_ORB_WIDTH_PERCENT:

        save_rejection(
            rejection_rows,
            timestamp,
            "kay_orb_retest",
            "NONE",
            "ORB too narrow",
        )

        return None

    if width > MAX_ORB_WIDTH_PERCENT:

        save_rejection(
            rejection_rows,
            timestamp,
            "kay_orb_retest",
            "NONE",
            "ORB too wide",
        )

        return None

    post_orb = today[
        (
            today["timestamp"].dt.hour * 60
            +
            today["timestamp"].dt.minute
        ) >= 585
    ]

    if len(post_orb) < 3:
        return None

    first = post_orb.iloc[-3]
    second = post_orb.iloc[-2]
    retest = post_orb.iloc[-1]

    # -----------------------------------------------------
    # CALL
    # -----------------------------------------------------

    if (
        float(first["close"]) > orb_high
        and
        float(second["close"]) > orb_high
    ):

        extension = (
            max(
                float(first["close"]),
                float(second["close"]),
            )
            - orb_high
        ) / orb_high

        if extension > MAX_ORB_BREAKOUT_EXTENSION:

            save_rejection(
                rejection_rows,
                timestamp,
                "kay_orb_retest",
                "CALL",
                "breakout too extended",
            )

            return None

        if (
            float(first["volume_ratio"])
            < MIN_ORB_BREAKOUT_VOLUME
            and
            float(second["volume_ratio"])
            < MIN_ORB_BREAKOUT_VOLUME
        ):

            save_rejection(
                rejection_rows,
                timestamp,
                "kay_orb_retest",
                "CALL",
                "breakout volume too weak",
            )

            return None

        penetration = (
            orb_high
            -
            float(retest["low"])
        ) / orb_high

        if penetration > MAX_ORB_REENTRY_PERCENT:

            save_rejection(
                rejection_rows,
                timestamp,
                "kay_orb_retest",
                "CALL",
                "retest went too far inside ORB",
            )

            return None

        touches = (
            float(retest["low"])
            <= orb_high
            * (1 + ORB_RETEST_TOLERANCE)
        )

        holds = (
            float(retest["close"])
            > orb_high
        )

        bullish_candle = (
            float(retest["close"])
            >
            float(retest["open"])
        )

        above_vwap = (
            float(retest["close"])
            >
            float(retest["vwap"])
        )

        if (
            touches
            and holds
            and bullish_candle
            and above_vwap
        ):

            return {
                "strategy": "kay_orb_retest",
                "direction": "CALL",
                "entry": float(
                    retest["close"]
                ),
                "timestamp": timestamp,
            }

    # -----------------------------------------------------
    # PUT
    # -----------------------------------------------------

    if (
        float(first["close"]) < orb_low
        and
        float(second["close"]) < orb_low
    ):

        extension = (
            orb_low
            -
            min(
                float(first["close"]),
                float(second["close"]),
            )
        ) / orb_low

        if extension > MAX_ORB_BREAKOUT_EXTENSION:
            return None

        penetration = (
            float(retest["high"])
            - orb_low
        ) / orb_low

        if penetration > MAX_ORB_REENTRY_PERCENT:
            return None

        touches = (
            float(retest["high"])
            >= orb_low
            * (1 - ORB_RETEST_TOLERANCE)
        )

        holds = (
            float(retest["close"])
            < orb_low
        )

        bearish_candle = (
            float(retest["close"])
            <
            float(retest["open"])
        )

        below_vwap = (
            float(retest["close"])
            <
            float(retest["vwap"])
        )

        if (
            touches
            and holds
            and bearish_candle
            and below_vwap
        ):

            return {
                "strategy": "kay_orb_retest",
                "direction": "PUT",
                "entry": float(
                    retest["close"]
                ),
                "timestamp": timestamp,
            }

    return None


# =========================================================
# TRADE OUTCOME SIMULATOR
# =========================================================

def simulate_trade(
    df,
    entry_index,
    signal,
):

    entry = float(
        signal["entry"]
    )

    direction = signal["direction"]

    if direction == "CALL":

        stop = (
            entry
            * (1 - STOP_PERCENT)
        )

        target = (
            entry
            * (1 + TARGET_PERCENT)
        )

    else:

        stop = (
            entry
            * (1 + STOP_PERCENT)
        )

        target = (
            entry
            * (1 - TARGET_PERCENT)
        )

    future = df.iloc[
        entry_index + 1:
        entry_index + 1 + MAX_HOLD_BARS
    ]

    if future.empty:
        return None

    exit_price = float(
        future.iloc[-1]["close"]
    )

    exit_time = (
        future.iloc[-1]["timestamp"]
    )

    result = "TIME_EXIT"

    max_favorable = 0
    max_adverse = 0

    for _, bar in future.iterrows():

        high = float(bar["high"])
        low = float(bar["low"])

        if direction == "CALL":

            favorable = (
                high - entry
            ) / entry

            adverse = (
                entry - low
            ) / entry

            max_favorable = max(
                max_favorable,
                favorable,
            )

            max_adverse = max(
                max_adverse,
                adverse,
            )

            # Conservative assumption:
            # if stop and target occur same bar,
            # count stop first.
            if low <= stop:

                exit_price = stop
                exit_time = bar["timestamp"]
                result = "LOSS"
                break

            if high >= target:

                exit_price = target
                exit_time = bar["timestamp"]
                result = "WIN"
                break

        else:

            favorable = (
                entry - low
            ) / entry

            adverse = (
                high - entry
            ) / entry

            max_favorable = max(
                max_favorable,
                favorable,
            )

            max_adverse = max(
                max_adverse,
                adverse,
            )

            if high >= stop:

                exit_price = stop
                exit_time = bar["timestamp"]
                result = "LOSS"
                break

            if low <= target:

                exit_price = target
                exit_time = bar["timestamp"]
                result = "WIN"
                break

    if direction == "CALL":

        pnl_percent = (
            exit_price - entry
        ) / entry

    else:

        pnl_percent = (
            entry - exit_price
        ) / entry

    return {
        "version": VERSION,
        "strategy": signal["strategy"],
        "direction": direction,
        "entry_time": signal["timestamp"],
        "entry_price": round(entry, 4),
        "stop_price": round(stop, 4),
        "target_price": round(target, 4),
        "exit_time": exit_time,
        "exit_price": round(
            exit_price,
            4,
        ),
        "result": result,
        "pnl_percent": round(
            pnl_percent * 100,
            4,
        ),
        "mfe_percent": round(
            max_favorable * 100,
            4,
        ),
        "mae_percent": round(
            max_adverse * 100,
            4,
        ),
    }


# =========================================================
# BACKTEST
# =========================================================

def run():

    print(
        "\n--- SPY HISTORICAL LAB ---"
    )

    print(
        f"Version: {VERSION}"
    )

    print(
        f"Downloading approximately "
        f"{DAYS_BACK} days of SPY data..."
    )

    df = fetch_data()

    if df.empty:

        print("No data received.")
        return

    df = add_indicators(df)

    results = []
    rejections = []

    last_signal = {}

    for i in range(
        205,
        len(df),
    ):

        current = df.iloc[i]

        current_date = (
            current["timestamp"].date()
        )

        history = df.iloc[:i + 1]

        signals = [
            detect_vwap_setup(
                history,
                rejections,
            ),
            detect_orb_setup(
                history,
                rejections,
            ),
        ]

        for signal in signals:

            if signal is None:
                continue

            key = (
                current_date,
                signal["strategy"],
                signal["direction"],
            )

            # Only one same-direction signal
            # per strategy per day initially.
            if key in last_signal:
                continue

            outcome = simulate_trade(
                df,
                i,
                signal,
            )

            if outcome:

                results.append(
                    outcome
                )

                last_signal[key] = True

    result_df = pd.DataFrame(
        results
    )

    rejection_df = pd.DataFrame(
        rejections
    )

    if not rejection_df.empty:

        rejection_df.to_csv(
            REJECTION_FILE,
            index=False,
        )

    if result_df.empty:

        print(
            "No strategies triggered."
        )

        return

    result_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"\nSaved: {OUTPUT_FILE}"
    )

    print(
        f"Saved: {REJECTION_FILE}"
    )

    print(
        "\n--- OVERALL RESULTS ---"
    )

    trades = len(result_df)

    wins = (
        result_df["pnl_percent"] > 0
    ).sum()

    losses = (
        result_df["pnl_percent"] < 0
    ).sum()

    win_rate = (
        wins / trades * 100
        if trades
        else 0
    )

    print("Trades:", trades)

    print(
        "Wins:",
        wins,
    )

    print(
        "Losses:",
        losses,
    )

    print(
        "Win rate:",
        round(win_rate, 2),
        "%",
    )

    print(
        "Average trade:",
        round(
            result_df[
                "pnl_percent"
            ].mean(),
            4,
        ),
        "%",
    )

    print(
        "Total:",
        round(
            result_df[
                "pnl_percent"
            ].sum(),
            4,
        ),
        "%",
    )

    winners = result_df[
        result_df["pnl_percent"] > 0
    ]

    losers = result_df[
        result_df["pnl_percent"] < 0
    ]

    avg_win = (
        winners[
            "pnl_percent"
        ].mean()
        if not winners.empty
        else 0
    )

    avg_loss = (
        losers[
            "pnl_percent"
        ].mean()
        if not losers.empty
        else 0
    )

    gross_win = (
        winners[
            "pnl_percent"
        ].sum()
    )

    gross_loss = abs(
        losers[
            "pnl_percent"
        ].sum()
    )

    profit_factor = (
        gross_win / gross_loss
        if gross_loss > 0
        else 0
    )

    print(
        "Average winner:",
        round(avg_win, 4),
        "%",
    )

    print(
        "Average loser:",
        round(avg_loss, 4),
        "%",
    )

    print(
        "Profit factor:",
        round(
            profit_factor,
            2,
        ),
    )

    print(
        "\n--- BY STRATEGY ---"
    )

    summary = (
        result_df
        .groupby(
            [
                "strategy",
                "direction",
            ]
        )
        .agg(
            trades=(
                "pnl_percent",
                "count",
            ),
            wins=(
                "pnl_percent",
                lambda x:
                int(
                    (x > 0).sum()
                ),
            ),
            win_rate=(
                "pnl_percent",
                lambda x:
                round(
                    (
                        x > 0
                    ).mean()
                    * 100,
                    2,
                ),
            ),
            avg_pnl=(
                "pnl_percent",
                "mean",
            ),
            total_pnl=(
                "pnl_percent",
                "sum",
            ),
            avg_mfe=(
                "mfe_percent",
                "mean",
            ),
            avg_mae=(
                "mae_percent",
                "mean",
            ),
        )
        .reset_index()
    )

    for col in [
        "avg_pnl",
        "total_pnl",
        "avg_mfe",
        "avg_mae",
    ]:

        summary[col] = (
            summary[col]
            .round(4)
        )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\n--- BY ENTRY HOUR ---"
    )

    result_df[
        "entry_time"
    ] = pd.to_datetime(
        result_df[
            "entry_time"
        ]
    )

    result_df[
        "hour"
    ] = (
        result_df[
            "entry_time"
        ].dt.hour
    )

    hourly = (
        result_df
        .groupby("hour")
        .agg(
            trades=(
                "pnl_percent",
                "count",
            ),
            win_rate=(
                "pnl_percent",
                lambda x:
                round(
                    (
                        x > 0
                    ).mean()
                    * 100,
                    2,
                ),
            ),
            avg_pnl=(
                "pnl_percent",
                "mean",
            ),
        )
    )

    print(hourly)

    print(
        "\nHistorical test complete."
    )


if __name__ == "__main__":
    run()
