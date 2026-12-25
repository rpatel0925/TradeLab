import os
import csv
import sys
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests
import pandas as pd
from dotenv import load_dotenv


# =========================================================
# MARKET STRUCTURE LAB
#
# Adds:
# 1. 1H 100 EMA higher-timeframe bias
# 2. First-hour trend bias
# 3. Previous-day high/low sweep + reclaim detector
#
# RESEARCH / SHADOW MODE ONLY
# =========================================================

VERSION = "MARKET_STRUCTURE_v1.0"

ET = ZoneInfo("America/New_York")

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(
    dotenv_path=BASE_DIR / ".env"
)

API_KEY = os.getenv("APCA_API_KEY_ID")
API_SECRET = os.getenv("APCA_API_SECRET_KEY")

DATA_BASE = "https://data.alpaca.markets/v2/stocks"

OBSERVATION_FILE = BASE_DIR / "structure_observations.csv"
SIGNAL_FILE = BASE_DIR / "structure_signals.csv"


# =========================================================
# PARAMETERS
# =========================================================

HTF_EMA_PERIOD = 100

# How much the EMA must be moving before we call the
# higher-timeframe trend clearly bullish/bearish.
EMA_SLOPE_THRESHOLD = 0.00020

# Liquidity sweep requirements
MIN_SWEEP_PERCENT = 0.00010

# Reject gigantic overshoots that are less likely to be
# a simple liquidity sweep.
MAX_SWEEP_PERCENT = 0.0040

MIN_SWEEP_VOLUME_RATIO = 1.10

# Require meaningful wick rejection.
MIN_REJECTION_WICK_RATIO = 0.35


# =========================================================
# BASIC HELPERS
# =========================================================

def notify(title, message):
    try:
        import bot
        bot.notify(title, message)
    except Exception:
        print(f"\n{title}\n{message}")


def headers():
    if not API_KEY or not API_SECRET:
        raise RuntimeError(
            "Missing Alpaca API credentials."
        )

    return {
        "APCA-API-KEY-ID": API_KEY,
        "APCA-API-SECRET-KEY": API_SECRET,
    }


def fetch_bars(
    symbol,
    timeframe,
    days_back,
    limit=10000,
):
    end = datetime.now(ET)
    start = end - timedelta(days=days_back)

    url = (
        f"{DATA_BASE}/"
        f"{symbol}/bars"
    )

    params = {
        "timeframe": timeframe,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "adjustment": "raw",
        "feed": "iex",
        "limit": limit,
    }

    all_bars = []
    page_token = None

    while True:

        if page_token:
            params["page_token"] = page_token

        response = requests.get(
            url,
            headers=headers(),
            params=params,
            timeout=30,
        )

        response.raise_for_status()

        payload = response.json()

        all_bars.extend(
            payload.get(
                "bars",
                []
            )
        )

        page_token = payload.get(
            "next_page_token"
        )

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

    df["timestamp"] = (
        pd.to_datetime(
            df["timestamp"],
            utc=True,
        )
        .dt
        .tz_convert(ET)
    )

    df = (
        df
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    return df


def regular_session_only(df):

    if df.empty:
        return df

    minutes = (
        df["timestamp"].dt.hour * 60
        +
        df["timestamp"].dt.minute
    )

    return df[
        (minutes >= 570)
        &
        (minutes < 960)
    ].copy()


# =========================================================
# HIGHER TIMEFRAME BIAS
#
# 5-year-old explanation:
#
# The 5-minute chart is asking:
# "What should I do RIGHT NOW?"
#
# The 1-hour chart is the parent saying:
# "Remember which direction we're walking."
# =========================================================

def get_1h_bias(symbol):

    df = fetch_bars(
        symbol,
        "1Hour",
        60,
    )

    if df.empty:
        return {
            "bias": "UNKNOWN",
        }

    df["ema100"] = (
        df["close"]
        .ewm(
            span=HTF_EMA_PERIOD,
            adjust=False,
        )
        .mean()
    )

    if len(df) < 10:
        return {
            "bias": "UNKNOWN",
        }

    latest = df.iloc[-1]

    close = float(
        latest["close"]
    )

    ema = float(
        latest["ema100"]
    )

    old_ema = float(
        df.iloc[-4]["ema100"]
    )

    if old_ema == 0:
        slope = 0
    else:
        slope = (
            ema - old_ema
        ) / old_ema

    if (
        close > ema
        and
        slope > EMA_SLOPE_THRESHOLD
    ):
        bias = "BULLISH"

    elif (
        close < ema
        and
        slope < -EMA_SLOPE_THRESHOLD
    ):
        bias = "BEARISH"

    else:
        bias = "NEUTRAL"

    return {
        "bias": bias,
        "close": close,
        "ema100": ema,
        "ema_slope": slope,
    }


# =========================================================
# FIRST-HOUR TREND
#
# 9:30 → 10:30
#
# We are NOT automatically trading it.
# We save it as a feature so later ML can tell us whether
# "first-hour trend lock" actually improves results.
# =========================================================

def get_first_hour_bias(df):

    if df.empty:
        return "UNKNOWN"

    today = datetime.now(ET).date()

    session = df[
        df[
            "timestamp"
        ].dt.date
        == today
    ].copy()

    if session.empty:
        return "UNKNOWN"

    minutes = (
        session["timestamp"].dt.hour
        * 60
        +
        session["timestamp"].dt.minute
    )

    first_hour = session[
        (minutes >= 570)
        &
        (minutes < 630)
    ]

    # Don't pretend we know the first-hour direction
    # until enough of the hour exists.
    if len(first_hour) < 6:
        return "FORMING"

    first_open = float(
        first_hour.iloc[0][
            "open"
        ]
    )

    last_close = float(
        first_hour.iloc[-1][
            "close"
        ]
    )

    move = (
        last_close
        - first_open
    ) / first_open

    if move > 0.001:
        return "BULLISH"

    if move < -0.001:
        return "BEARISH"

    return "NEUTRAL"


# =========================================================
# PREVIOUS DAY LEVELS
# =========================================================

def previous_day_levels(df):

    session = regular_session_only(
        df
    )

    if session.empty:
        return None

    session["date"] = (
        session[
            "timestamp"
        ].dt.date
    )

    today = datetime.now(ET).date()

    previous = session[
        session["date"] < today
    ]

    if previous.empty:
        return None

    previous_date = max(
        previous["date"]
    )

    yesterday = previous[
        previous["date"]
        == previous_date
    ]

    return {
        "date":
            previous_date,

        "high":
            float(
                yesterday[
                    "high"
                ].max()
            ),

        "low":
            float(
                yesterday[
                    "low"
                ].min()
            ),

        "close":
            float(
                yesterday.iloc[-1][
                    "close"
                ]
            ),
    }


# =========================================================
# PRIOR DAY SWEEP / RECLAIM
#
# CALL IDEA:
#
# Previous-day low
# ----------------------------
#             ↓ price pokes below
#             ↓
#             ↑ buyers snap it back
# ----------------------------
# Previous-day low reclaimed
#
#
# PUT IDEA = opposite at previous-day high.
# =========================================================

def detect_liquidity_sweep(
    df,
    levels,
):

    if df.empty or levels is None:
        return None

    latest = df.iloc[-1]

    price_open = float(
        latest["open"]
    )

    high = float(
        latest["high"]
    )

    low = float(
        latest["low"]
    )

    close = float(
        latest["close"]
    )

    volume = float(
        latest["volume"]
    )

    candle_range = (
        high - low
    )

    if candle_range <= 0:
        return None

    recent = df.tail(20)

    avg_volume = float(
        recent["volume"].mean()
    )

    if avg_volume <= 0:
        return None

    volume_ratio = (
        volume / avg_volume
    )

    previous_high = float(
        levels["high"]
    )

    previous_low = float(
        levels["low"]
    )

    # =====================================================
    # PREVIOUS DAY LOW SWEEP → CALL
    # =====================================================

    if (
        low < previous_low
        and
        close > previous_low
    ):

        sweep_depth = (
            previous_low - low
        ) / previous_low

        lower_wick = (
            min(
                price_open,
                close,
            )
            - low
        )

        lower_wick_ratio = (
            lower_wick
            / candle_range
        )

        if (
            MIN_SWEEP_PERCENT
            <= sweep_depth
            <= MAX_SWEEP_PERCENT
            and
            lower_wick_ratio
            >= MIN_REJECTION_WICK_RATIO
            and
            volume_ratio
            >= MIN_SWEEP_VOLUME_RATIO
        ):

            return {
                "signal":
                    "PDL_SWEEP_RECLAIM",

                "direction":
                    "CALL",

                "price":
                    close,

                "level":
                    previous_low,

                "sweep_percent":
                    sweep_depth,

                "wick_ratio":
                    lower_wick_ratio,

                "volume_ratio":
                    volume_ratio,

                "reason":
                    (
                        "Price swept previous-day low "
                        "and reclaimed it with rejection wick "
                        "and volume."
                    ),
            }

    # =====================================================
    # PREVIOUS DAY HIGH SWEEP → PUT
    # =====================================================

    if (
        high > previous_high
        and
        close < previous_high
    ):

        sweep_depth = (
            high - previous_high
        ) / previous_high

        upper_wick = (
            high
            -
            max(
                price_open,
                close,
            )
        )

        upper_wick_ratio = (
            upper_wick
            / candle_range
        )

        if (
            MIN_SWEEP_PERCENT
            <= sweep_depth
            <= MAX_SWEEP_PERCENT
            and
            upper_wick_ratio
            >= MIN_REJECTION_WICK_RATIO
            and
            volume_ratio
            >= MIN_SWEEP_VOLUME_RATIO
        ):

            return {
                "signal":
                    "PDH_SWEEP_REJECT",

                "direction":
                    "PUT",

                "price":
                    close,

                "level":
                    previous_high,

                "sweep_percent":
                    sweep_depth,

                "wick_ratio":
                    upper_wick_ratio,

                "volume_ratio":
                    volume_ratio,

                "reason":
                    (
                        "Price swept previous-day high "
                        "and rejected it with upper wick "
                        "and volume."
                    ),
            }

    return None


# =========================================================
# DATASET LOGGING
# =========================================================

OBSERVATION_COLUMNS = [
    "version",
    "timestamp",
    "symbol",

    "price",

    "htf_bias",
    "htf_ema100",
    "htf_ema_slope",

    "first_hour_bias",

    "previous_day_high",
    "previous_day_low",
    "previous_day_close",

    "signal",
    "direction",

    "level",
    "sweep_percent",
    "wick_ratio",
    "volume_ratio",

    "htf_aligned",
]


def append_csv(
    path,
    row,
    columns,
):

    exists = path.exists()

    with open(
        path,
        "a",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns,
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def already_logged(
    timestamp,
    symbol,
):

    if not OBSERVATION_FILE.exists():
        return False

    try:
        df = pd.read_csv(
            OBSERVATION_FILE
        )

        if df.empty:
            return False

        matches = df[
            (
                df["timestamp"].astype(str)
                == str(timestamp)
            )
            &
            (
                df["symbol"].astype(str)
                == str(symbol)
            )
        ]

        return not matches.empty

    except Exception:
        return False


# =========================================================
# MAIN ANALYSIS
# =========================================================

def analyze(symbol="SPY"):

    symbol = (
        symbol
        .upper()
        .strip()
    )

    bars = fetch_bars(
        symbol,
        "5Min",
        10,
    )

    bars = regular_session_only(
        bars
    )

    if bars.empty:
        print(
            f"No 5-minute bars for {symbol}."
        )
        return

    htf = get_1h_bias(
        symbol
    )

    first_hour = (
        get_first_hour_bias(
            bars
        )
    )

    levels = (
        previous_day_levels(
            bars
        )
    )

    if not levels:
        print(
            "Could not determine previous-day levels."
        )
        return

    signal = (
        detect_liquidity_sweep(
            bars,
            levels,
        )
    )

    latest = bars.iloc[-1]

    timestamp = (
        latest[
            "timestamp"
        ]
    )

    price = float(
        latest[
            "close"
        ]
    )

    signal_name = (
        signal["signal"]
        if signal
        else "NONE"
    )

    direction = (
        signal["direction"]
        if signal
        else "NONE"
    )

    htf_bias = htf.get(
        "bias",
        "UNKNOWN",
    )

    htf_aligned = False

    if signal:

        if (
            direction == "CALL"
            and
            htf_bias == "BULLISH"
        ):
            htf_aligned = True

        elif (
            direction == "PUT"
            and
            htf_bias == "BEARISH"
        ):
            htf_aligned = True

    row = {
        "version":
            VERSION,

        "timestamp":
            timestamp,

        "symbol":
            symbol,

        "price":
            price,

        "htf_bias":
            htf_bias,

        "htf_ema100":
            htf.get(
                "ema100"
            ),

        "htf_ema_slope":
            htf.get(
                "ema_slope"
            ),

        "first_hour_bias":
            first_hour,

        "previous_day_high":
            levels[
                "high"
            ],

        "previous_day_low":
            levels[
                "low"
            ],

        "previous_day_close":
            levels[
                "close"
            ],

        "signal":
            signal_name,

        "direction":
            direction,

        "level":
            (
                signal.get(
                    "level"
                )
                if signal
                else None
            ),

        "sweep_percent":
            (
                signal.get(
                    "sweep_percent"
                )
                if signal
                else None
            ),

        "wick_ratio":
            (
                signal.get(
                    "wick_ratio"
                )
                if signal
                else None
            ),

        "volume_ratio":
            (
                signal.get(
                    "volume_ratio"
                )
                if signal
                else None
            ),

        "htf_aligned":
            htf_aligned,
    }

    if not already_logged(
        timestamp,
        symbol,
    ):

        append_csv(
            OBSERVATION_FILE,
            row,
            OBSERVATION_COLUMNS,
        )

    print(
        "\n--- MARKET STRUCTURE ---"
    )

    print(
        "Symbol:",
        symbol,
    )

    print(
        "Price:",
        round(
            price,
            2,
        ),
    )

    print(
        "\n1H 100 EMA bias:",
        htf_bias,
    )

    if htf.get(
        "ema100"
    ):

        print(
            "1H EMA100:",
            round(
                htf[
                    "ema100"
                ],
                2,
            ),
        )

    print(
        "First-hour bias:",
        first_hour,
    )

    print(
        "\nPrevious-day high:",
        round(
            levels["high"],
            2,
        ),
    )

    print(
        "Previous-day low:",
        round(
            levels["low"],
            2,
        ),
    )

    if signal:

        signal_row = {
            **row,
        }

        append_csv(
            SIGNAL_FILE,
            signal_row,
            OBSERVATION_COLUMNS,
        )

        print(
            "\n*** LIQUIDITY SWEEP SIGNAL ***"
        )

        print(
            "Direction:",
            signal[
                "direction"
            ],
        )

        print(
            signal[
                "reason"
            ]
        )

        print(
            "Volume ratio:",
            round(
                signal[
                    "volume_ratio"
                ],
                2,
            ),
        )

        print(
            "HTF aligned:",
            htf_aligned,
        )

        notify(
            (
                f"{symbol} "
                f"{signal['direction']} "
                f"Liquidity Sweep"
            ),
            (
                f"{signal['signal']}\n"
                f"Price: ${price:.2f}\n"
                f"Level: ${signal['level']:.2f}\n"
                f"Volume: {signal['volume_ratio']:.2f}x\n"
                f"1H bias: {htf_bias}\n"
                f"First-hour bias: {first_hour}\n"
                f"HTF aligned: {htf_aligned}\n\n"
                "RESEARCH SIGNAL ONLY"
            ),
        )

    else:

        print(
            "\nNo previous-day liquidity sweep right now."
        )


if __name__ == "__main__":

    symbol = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "SPY"
    )

    try:
        analyze(symbol)

    except Exception as e:

        print(
            "Market structure error:",
            e,
        )
