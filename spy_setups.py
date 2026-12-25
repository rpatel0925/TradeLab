import os
import csv
import requests

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv

from candidate_recorder import record_candidate


# =========================================================
# SPY STRATEGY RESEARCH ENGINE V2
#
# Strategies:
#   1. VWAP / SMA retest
#   2. 15-minute ORB retest
#
# Research behavior:
#   ACCEPTED setup -> candidate dataset
#   REJECTED setup -> shadow candidate dataset
#
# PAPER / RESEARCH ONLY
# =========================================================

SPY = "SPY"

ET = ZoneInfo("America/New_York")

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(
    dotenv_path=BASE_DIR / ".env"
)

API_KEY = os.getenv(
    "APCA_API_KEY_ID"
)

API_SECRET = os.getenv(
    "APCA_API_SECRET_KEY"
)

DATA_URL = (
    "https://data.alpaca.markets/"
    "v2/stocks/SPY/bars"
)

SIGNAL_LOG = (
    BASE_DIR /
    "spy_setup_signals.csv"
)

REJECTION_LOG = (
    BASE_DIR /
    "spy_setup_rejections.csv"
)

DATASET_FILE = (
    BASE_DIR /
    "candidate_dataset_v2.csv"
)


# =========================================================
# STRATEGY PARAMETERS
# =========================================================

# -------------------------
# VWAP / SMA
# -------------------------

RETEST_TOLERANCE = 0.0015

MAX_VWAP_EXTENSION = 0.0040

MIN_VWAP_EXTENSION = 0.0002

MIN_VOLUME_RATIO = 1.10

MAX_VOLUME_RATIO = 4.00

MIN_RSI = 45

MAX_RSI = 68

MAX_SMA20_VWAP_DISTANCE = 0.0040


# -------------------------
# ORB
# -------------------------

ORB_RETEST_TOLERANCE = 0.0015

MIN_ORB_WIDTH_PERCENT = 0.0015

MAX_ORB_WIDTH_PERCENT = 0.0090

MIN_ORB_BREAKOUT_VOLUME = 1.15

MAX_ORB_BREAKOUT_EXTENSION = 0.0040

MAX_ORB_REENTRY_PERCENT = 0.0015


# -------------------------
# Timing
# -------------------------

NO_NEW_SIGNAL_AFTER_HOUR = 15

NO_NEW_SIGNAL_AFTER_MINUTE = 35

EARLIEST_ORB_ENTRY_HOUR = 9

EARLIEST_ORB_ENTRY_MINUTE = 55


# =========================================================
# NOTIFICATIONS
# =========================================================

def notify(title, message):

    try:

        import bot

        bot.notify(
            title,
            message,
        )

    except Exception:

        print(
            f"\n{title}\n{message}"
        )


# =========================================================
# OLD REJECTION LOG
#
# We keep this because your historical research already
# uses spy_setup_rejections.csv.
# =========================================================

def log_rejection(
    strategy,
    direction,
    reason,
    extra="",
):

    now = datetime.now(ET)

    row = {

        "date":
            str(now.date()),

        "time":
            now.strftime(
                "%H:%M:%S"
            ),

        "strategy":
            strategy,

        "direction":
            direction,

        "reason":
            reason,

        "extra":
            extra,
    }

    exists = (
        REJECTION_LOG.exists()
    )

    with open(
        REJECTION_LOG,
        "a",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=row.keys(),
        )

        if not exists:

            writer.writeheader()

        writer.writerow(row)


# =========================================================
# MARKET DATA
# =========================================================

def fetch_spy_bars():

    if (
        not API_KEY
        or
        not API_SECRET
    ):

        raise RuntimeError(
            "Missing Alpaca API credentials."
        )

    headers = {

        "APCA-API-KEY-ID":
            API_KEY,

        "APCA-API-SECRET-KEY":
            API_SECRET,
    }

    params = {

        "timeframe":
            "5Min",

        "limit":
            1000,

        "adjustment":
            "raw",

        "feed":
            "iex",
    }

    response = requests.get(
        DATA_URL,
        headers=headers,
        params=params,
        timeout=20,
    )

    response.raise_for_status()

    bars = (
        response
        .json()
        .get(
            "bars",
            [],
        )
    )

    if not bars:

        return pd.DataFrame()

    df = pd.DataFrame(
        bars
    )

    df = df.rename(

        columns={

            "t":
                "timestamp",

            "o":
                "open",

            "h":
                "high",

            "l":
                "low",

            "c":
                "close",

            "v":
                "volume",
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

    return (

        df
        .sort_values(
            "timestamp"
        )
        .reset_index(
            drop=True
        )

    )


# =========================================================
# INDICATORS
# =========================================================

def add_indicators(df):

    df = df.copy()

    df["sma20"] = (

        df["close"]

        .rolling(20)

        .mean()

    )

    df["sma200"] = (

        df["close"]

        .rolling(200)

        .mean()

    )

    delta = (
        df["close"]
        .diff()
    )

    gain = (
        delta
        .clip(
            lower=0
        )
    )

    loss = (
        -delta
        .clip(
            upper=0
        )
    )

    avg_gain = (

        gain
        .rolling(14)
        .mean()

    )

    avg_loss = (

        loss
        .rolling(14)
        .mean()

    )

    rs = (

        avg_gain

        /

        avg_loss.replace(
            0,
            pd.NA,
        )

    )

    df["rsi"] = (

        100

        -

        (
            100
            /
            (1 + rs)
        )

    )

    df[
        "session_date"
    ] = (

        df["timestamp"]
        .dt
        .date

    )

    typical_price = (

        df["high"]

        +

        df["low"]

        +

        df["close"]

    ) / 3.0

    df["tp_volume"] = (

        typical_price

        *

        df["volume"]

    )

    df[
        "cum_tp_volume"
    ] = (

        df

        .groupby(
            "session_date"
        )

        ["tp_volume"]

        .cumsum()

    )

    df[
        "cum_volume"
    ] = (

        df

        .groupby(
            "session_date"
        )

        ["volume"]

        .cumsum()

    )

    df["vwap"] = (

        df["cum_tp_volume"]

        /

        df[
            "cum_volume"
        ].replace(
            0,
            pd.NA,
        )

    )

    df[
        "avg_volume"
    ] = (

        df["volume"]

        .rolling(20)

        .mean()

    )

    df[
        "volume_ratio"
    ] = (

        df["volume"]

        /

        df[
            "avg_volume"
        ].replace(
            0,
            pd.NA,
        )

    )

    return df


# =========================================================
# BASIC HELPERS
# =========================================================

def near(
    value,
    level,
    tolerance,
):

    if level <= 0:

        return False

    return (

        abs(
            value - level
        )

        /

        level

        <=

        tolerance

    )


def percent_distance(
    a,
    b,
):

    if b == 0:

        return 999

    return (

        abs(a - b)

        /

        abs(b)

    )


def signal_allowed_now():

    now = datetime.now(ET)

    cutoff = (

        NO_NEW_SIGNAL_AFTER_HOUR
        * 60

        +

        NO_NEW_SIGNAL_AFTER_MINUTE

    )

    current = (

        now.hour
        * 60

        +

        now.minute

    )

    return (
        current < cutoff
    )


# =========================================================
# STRUCTURE CONTEXT
# =========================================================

def get_previous_day_levels(df):

    if df.empty:

        return {
            "previous_day_high":
                None,

            "previous_day_low":
                None,

            "previous_day_close":
                None,
        }

    today = (
        datetime
        .now(ET)
        .date()
    )

    previous = (

        df[
            df["timestamp"]
            .dt
            .date
            <
            today
        ]

        .copy()

    )

    if previous.empty:

        return {
            "previous_day_high":
                None,

            "previous_day_low":
                None,

            "previous_day_close":
                None,
        }

    previous[
        "session_date"
    ] = (

        previous[
            "timestamp"
        ]
        .dt
        .date

    )

    latest_day = (

        previous[
            "session_date"
        ]
        .max()

    )

    session = (

        previous[
            previous[
                "session_date"
            ]
            ==
            latest_day
        ]

    )

    if session.empty:

        return {}

    return {

        "previous_day_high":
            float(
                session[
                    "high"
                ].max()
            ),

        "previous_day_low":
            float(
                session[
                    "low"
                ].min()
            ),

        "previous_day_close":
            float(
                session.iloc[-1][
                    "close"
                ]
            ),
    }


def get_first_hour_bias(df):

    today = (
        datetime
        .now(ET)
        .date()
    )

    session = (

        df[
            df["timestamp"]
            .dt
            .date
            ==
            today
        ]

        .copy()

    )

    if session.empty:

        return "UNKNOWN"

    minutes = (

        session[
            "timestamp"
        ]
        .dt
        .hour
        * 60

        +

        session[
            "timestamp"
        ]
        .dt
        .minute

    )

    first_hour = (

        session[
            (minutes >= 570)
            &
            (minutes < 630)
        ]

    )

    if len(first_hour) < 2:

        return "UNKNOWN"

    opening = float(
        first_hour.iloc[0][
            "open"
        ]
    )

    closing = float(
        first_hour.iloc[-1][
            "close"
        ]
    )

    change = (

        closing - opening

    ) / opening

    if change > 0.001:

        return "BULLISH"

    if change < -0.001:

        return "BEARISH"

    return "NEUTRAL"


def get_htf_context():

    try:

        import market_structure

        result = (
            market_structure
            .get_1h_bias(
                SPY
            )
        )

        return {

            "htf_bias":
                result.get(
                    "bias",
                    "UNKNOWN",
                ),

            "htf_ema100":
                result.get(
                    "ema100"
                ),

            "htf_ema_slope":
                result.get(
                    "ema_slope"
                ),
        }

    except Exception:

        return {

            "htf_bias":
                "UNKNOWN",

            "htf_ema100":
                None,

            "htf_ema_slope":
                None,
        }


def build_structure_context(df):

    context = {}

    context.update(
        get_previous_day_levels(
            df
        )
    )

    context.update(
        get_htf_context()
    )

    context[
        "first_hour_bias"
    ] = (

        get_first_hour_bias(
            df
        )

    )

    return context


# =========================================================
# CANDIDATE BUILDERS
# =========================================================

def make_candidate(
    latest,
    strategy,
    direction,
    **extra,
):

    signal = {

        "symbol":
            SPY,

        "strategy":
            strategy,

        "direction":
            direction,

        "candle_timestamp":
            latest[
                "timestamp"
            ],

        "price":
            float(
                latest[
                    "close"
                ]
            ),

        "vwap":
            (
                float(
                    latest[
                        "vwap"
                    ]
                )
                if
                not pd.isna(
                    latest[
                        "vwap"
                    ]
                )
                else
                None
            ),

        "sma20":
            (
                float(
                    latest[
                        "sma20"
                    ]
                )
                if
                not pd.isna(
                    latest[
                        "sma20"
                    ]
                )
                else
                None
            ),

        "sma200":
            (
                float(
                    latest[
                        "sma200"
                    ]
                )
                if
                not pd.isna(
                    latest[
                        "sma200"
                    ]
                )
                else
                None
            ),

        "rsi":
            (
                float(
                    latest[
                        "rsi"
                    ]
                )
                if
                not pd.isna(
                    latest[
                        "rsi"
                    ]
                )
                else
                None
            ),

        "volume":
            float(
                latest[
                    "volume"
                ]
            ),

        "avg_volume":
            (
                float(
                    latest[
                        "avg_volume"
                    ]
                )
                if
                not pd.isna(
                    latest[
                        "avg_volume"
                    ]
                )
                else
                None
            ),

        "volume_ratio":
            (
                float(
                    latest[
                        "volume_ratio"
                    ]
                )
                if
                not pd.isna(
                    latest[
                        "volume_ratio"
                    ]
                )
                else
                None
            ),
    }

    signal.update(
        extra
    )

    return signal


def record_rejected_candidate(
    signal,
    reason,
    structure_context,
):

    signal[
        "reason"
    ] = reason

    record_candidate(
        signal,
        accepted=False,
        rejection_reason=reason,
        structure=structure_context,
    )


def record_accepted_candidate(
    signal,
    structure_context,
):

    record_candidate(
        signal,
        accepted=True,
        rejection_reason="",
        structure=structure_context,
    )


# =========================================================
# SETUP 1
#
# VWAP + SMA20 / SMA200 RETEST
# =========================================================

def detect_vwap_sma_retest(
    df,
    structure_context,
):

    strategy = (
        "kay_vwap_sma_retest"
    )

    if len(df) < 205:

        return None

    latest = (
        df.iloc[-1]
    )

    previous = (
        df.iloc[-2]
    )

    needed = [

        "close",
        "open",
        "low",
        "high",
        "vwap",
        "sma20",
        "sma200",
        "volume_ratio",
        "rsi",
    ]

    if any(
        pd.isna(
            latest[x]
        )
        for x in needed
    ):

        return None

    price = float(
        latest["close"]
    )

    open_price = float(
        latest["open"]
    )

    vwap = float(
        latest["vwap"]
    )

    sma20 = float(
        latest["sma20"]
    )

    sma200 = float(
        latest["sma200"]
    )

    rsi = float(
        latest["rsi"]
    )

    volume_ratio = float(
        latest[
            "volume_ratio"
        ]
    )

    sma_vwap_distance = (
        percent_distance(
            sma20,
            vwap,
        )
    )


    # =====================================================
    # CALL STRUCTURE
    # =====================================================

    bullish_structure = (

        price > vwap

        and

        price > sma20

        and

        price > sma200

        and

        sma20 > sma200

    )

    if bullish_structure:

        candidate = (
            make_candidate(
                latest,
                strategy,
                "CALL",
            )
        )

        if (
            sma_vwap_distance
            >
            MAX_SMA20_VWAP_DISTANCE
        ):

            reason = (
                "VWAP and SMA20 "
                "not in useful confluence"
            )

            log_rejection(
                strategy,
                "CALL",
                reason,
                (
                    f"distance="
                    f"{sma_vwap_distance:.3%}"
                ),
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        extension = (

            price - vwap

        ) / vwap

        if (
            extension
            >
            MAX_VWAP_EXTENSION
        ):

            reason = (
                "Price too extended "
                "above VWAP"
            )

            log_rejection(
                strategy,
                "CALL",
                reason,
                (
                    f"extension="
                    f"{extension:.3%}"
                ),
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        # Not really a trade candidate yet.
        if (
            extension
            <
            MIN_VWAP_EXTENSION
        ):

            return None


        if not (
            MIN_RSI
            <=
            rsi
            <=
            MAX_RSI
        ):

            reason = (
                "RSI outside "
                "acceptable range"
            )

            log_rejection(
                strategy,
                "CALL",
                reason,
                f"RSI={rsi:.1f}",
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        if not (
            MIN_VOLUME_RATIO
            <=
            volume_ratio
            <=
            MAX_VOLUME_RATIO
        ):

            reason = (
                "Volume ratio outside "
                "acceptable range"
            )

            log_rejection(
                strategy,
                "CALL",
                reason,
                (
                    f"volume_ratio="
                    f"{volume_ratio:.2f}"
                ),
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        retest = (

            near(
                float(
                    latest[
                        "low"
                    ]
                ),
                vwap,
                RETEST_TOLERANCE,
            )

            or

            near(
                float(
                    latest[
                        "low"
                    ]
                ),
                sma20,
                RETEST_TOLERANCE,
            )

            or

            near(
                float(
                    latest[
                        "low"
                    ]
                ),
                sma200,
                RETEST_TOLERANCE,
            )

        )

        # Price never performed a retest,
        # so don't pollute the candidate dataset.
        if not retest:

            return None


        confirmation = (

            price
            >
            open_price

            and

            price
            >
            float(
                previous[
                    "close"
                ]
            )

        )

        if not confirmation:

            reason = (
                "Retest occurred but "
                "bullish confirmation failed"
            )

            log_rejection(
                strategy,
                "CALL",
                reason,
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        candidate[
            "reason"
        ] = (

            "VWAP/SMA bullish structure "
            "+ controlled retest "
            "+ confirmation candle"
        )

        return candidate


    # =====================================================
    # PUT STRUCTURE
    # =====================================================

    bearish_structure = (

        price < vwap

        and

        price < sma20

        and

        price < sma200

        and

        sma20 < sma200

    )

    if bearish_structure:

        candidate = (

            make_candidate(
                latest,
                strategy,
                "PUT",
            )

        )


        if (
            sma_vwap_distance
            >
            MAX_SMA20_VWAP_DISTANCE
        ):

            reason = (
                "VWAP and SMA20 "
                "not in useful confluence"
            )

            log_rejection(
                strategy,
                "PUT",
                reason,
                (
                    f"distance="
                    f"{sma_vwap_distance:.3%}"
                ),
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        extension = (

            vwap - price

        ) / vwap


        if (
            extension
            >
            MAX_VWAP_EXTENSION
        ):

            reason = (
                "Price too extended "
                "below VWAP"
            )

            log_rejection(
                strategy,
                "PUT",
                reason,
                (
                    f"extension="
                    f"{extension:.3%}"
                ),
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        if (
            extension
            <
            MIN_VWAP_EXTENSION
        ):

            return None


        if not (
            MIN_RSI
            <=
            rsi
            <=
            MAX_RSI
        ):

            reason = (
                "RSI outside "
                "acceptable range"
            )

            log_rejection(
                strategy,
                "PUT",
                reason,
                f"RSI={rsi:.1f}",
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        if not (
            MIN_VOLUME_RATIO
            <=
            volume_ratio
            <=
            MAX_VOLUME_RATIO
        ):

            reason = (
                "Volume ratio outside "
                "acceptable range"
            )

            log_rejection(
                strategy,
                "PUT",
                reason,
                (
                    f"volume_ratio="
                    f"{volume_ratio:.2f}"
                ),
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        retest = (

            near(
                float(
                    latest[
                        "high"
                    ]
                ),
                vwap,
                RETEST_TOLERANCE,
            )

            or

            near(
                float(
                    latest[
                        "high"
                    ]
                ),
                sma20,
                RETEST_TOLERANCE,
            )

            or

            near(
                float(
                    latest[
                        "high"
                    ]
                ),
                sma200,
                RETEST_TOLERANCE,
            )

        )

        if not retest:

            return None


        confirmation = (

            price
            <
            open_price

            and

            price
            <
            float(
                previous[
                    "close"
                ]
            )

        )

        if not confirmation:

            reason = (
                "Retest occurred but "
                "bearish confirmation failed"
            )

            log_rejection(
                strategy,
                "PUT",
                reason,
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        candidate[
            "reason"
        ] = (

            "VWAP/SMA bearish structure "
            "+ controlled retest "
            "+ confirmation candle"
        )

        return candidate


    return None


# =========================================================
# SETUP 2
#
# 15-MIN ORB
# BREAKOUT -> TWO HOLDS -> RETEST
# =========================================================

def detect_orb_retest(
    df,
    structure_context,
):

    strategy = (
        "kay_orb_retest"
    )

    now = datetime.now(ET)

    earliest = (

        EARLIEST_ORB_ENTRY_HOUR
        * 60

        +

        EARLIEST_ORB_ENTRY_MINUTE

    )

    if (
        now.hour * 60
        +
        now.minute
        <
        earliest
    ):

        return None


    today = now.date()

    today_df = (

        df[
            df["timestamp"]
            .dt
            .date
            ==
            today
        ]

        .copy()

    )

    if today_df.empty:

        return None


    opening_range = (

        today_df[

            (
                today_df[
                    "timestamp"
                ]
                .dt
                .hour
                ==
                9
            )

            &

            (
                today_df[
                    "timestamp"
                ]
                .dt
                .minute
                >=
                30
            )

            &

            (
                today_df[
                    "timestamp"
                ]
                .dt
                .minute
                <
                45
            )

        ]

    )


    if len(opening_range) < 3:

        return None


    orb_high = float(
        opening_range[
            "high"
        ].max()
    )

    orb_low = float(
        opening_range[
            "low"
        ].min()
    )

    midpoint = (
        orb_high
        +
        orb_low
    ) / 2


    orb_width_percent = (

        orb_high
        -
        orb_low

    ) / midpoint


    # ORB width is market context,
    # not a directional candidate yet.
    if (
        orb_width_percent
        <
        MIN_ORB_WIDTH_PERCENT
    ):

        log_rejection(
            strategy,
            "NONE",
            (
                "ORB too narrow "
                "/ likely chop"
            ),
            (
                f"width="
                f"{orb_width_percent:.3%}"
            ),
        )

        return None


    if (
        orb_width_percent
        >
        MAX_ORB_WIDTH_PERCENT
    ):

        log_rejection(
            strategy,
            "NONE",
            (
                "ORB too wide "
                "/ poor risk-reward"
            ),
            (
                f"width="
                f"{orb_width_percent:.3%}"
            ),
        )

        return None


    after_orb = (

        today_df[

            (
                today_df[
                    "timestamp"
                ]
                .dt
                .hour
                >
                9
            )

            |

            (
                (
                    today_df[
                        "timestamp"
                    ]
                    .dt
                    .hour
                    ==
                    9
                )

                &

                (
                    today_df[
                        "timestamp"
                    ]
                    .dt
                    .minute
                    >=
                    45
                )
            )

        ]

        .copy()

    )


    if len(after_orb) < 3:

        return None


    first = (
        after_orb.iloc[-3]
    )

    second = (
        after_orb.iloc[-2]
    )

    latest = (
        after_orb.iloc[-1]
    )


    # =====================================================
    # CALL
    # =====================================================

    first_above = (

        float(
            first["close"]
        )

        >

        orb_high

    )

    second_above = (

        float(
            second["close"]
        )

        >

        orb_high

    )


    if (
        first_above
        and
        second_above
    ):

        candidate = (

            make_candidate(
                latest,
                strategy,
                "CALL",

                orb_high=
                    orb_high,

                orb_low=
                    orb_low,

                orb_width_percent=
                    orb_width_percent,
            )

        )


        breakout_extension = (

            max(
                float(
                    first[
                        "close"
                    ]
                ),
                float(
                    second[
                        "close"
                    ]
                ),
            )

            -

            orb_high

        ) / orb_high


        candidate[
            "orb_breakout_extension"
        ] = breakout_extension


        if (
            breakout_extension
            >
            MAX_ORB_BREAKOUT_EXTENSION
        ):

            reason = (
                "ORB breakout too "
                "extended to chase"
            )

            log_rejection(
                strategy,
                "CALL",
                reason,
                (
                    f"extension="
                    f"{breakout_extension:.3%}"
                ),
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        if (

            float(
                first[
                    "volume_ratio"
                ]
            )
            <
            MIN_ORB_BREAKOUT_VOLUME

            and

            float(
                second[
                    "volume_ratio"
                ]
            )
            <
            MIN_ORB_BREAKOUT_VOLUME

        ):

            reason = (
                "ORB breakout lacks "
                "volume confirmation"
            )

            log_rejection(
                strategy,
                "CALL",
                reason,
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        penetration = (

            orb_high

            -

            float(
                latest[
                    "low"
                ]
            )

        ) / orb_high


        if (
            penetration
            >
            MAX_ORB_REENTRY_PERCENT
        ):

            reason = (
                "ORB retest fell too "
                "far back inside range"
            )

            log_rejection(
                strategy,
                "CALL",
                reason,
                (
                    f"penetration="
                    f"{penetration:.3%}"
                ),
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        retest_touch = (

            float(
                latest["low"]
            )

            <=

            orb_high
            *
            (
                1
                +
                ORB_RETEST_TOLERANCE
            )

        )


        holds_level = (

            float(
                latest["close"]
            )

            >

            orb_high

        )


        bullish_candle = (

            float(
                latest["close"]
            )

            >

            float(
                latest["open"]
            )

        )


        if not retest_touch:

            return None


        if not holds_level:

            reason = (
                "Fakeout: retest candle "
                "closed back inside ORB"
            )

            log_rejection(
                strategy,
                "CALL",
                reason,
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        if not bullish_candle:

            reason = (
                "Retest held but "
                "confirmation candle "
                "was bearish"
            )

            log_rejection(
                strategy,
                "CALL",
                reason,
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        if (

            float(
                latest["close"]
            )

            <=

            float(
                latest["vwap"]
            )

        ):

            reason = (
                "ORB breakout above "
                "range but below VWAP"
            )

            log_rejection(
                strategy,
                "CALL",
                reason,
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        candidate[
            "reason"
        ] = (

            "15m ORB breakout "
            "+ two 5m closes above "
            "+ controlled retest "
            "+ VWAP confirmation"
        )

        return candidate


    # =====================================================
    # PUT
    # =====================================================

    first_below = (

        float(
            first["close"]
        )

        <

        orb_low

    )

    second_below = (

        float(
            second["close"]
        )

        <

        orb_low

    )


    if (
        first_below
        and
        second_below
    ):

        candidate = (

            make_candidate(
                latest,
                strategy,
                "PUT",

                orb_high=
                    orb_high,

                orb_low=
                    orb_low,

                orb_width_percent=
                    orb_width_percent,
            )

        )


        breakout_extension = (

            orb_low

            -

            min(
                float(
                    first[
                        "close"
                    ]
                ),
                float(
                    second[
                        "close"
                    ]
                ),
            )

        ) / orb_low


        candidate[
            "orb_breakout_extension"
        ] = breakout_extension


        if (
            breakout_extension
            >
            MAX_ORB_BREAKOUT_EXTENSION
        ):

            reason = (
                "ORB breakdown too "
                "extended to chase"
            )

            log_rejection(
                strategy,
                "PUT",
                reason,
                (
                    f"extension="
                    f"{breakout_extension:.3%}"
                ),
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        if (

            float(
                first[
                    "volume_ratio"
                ]
            )
            <
            MIN_ORB_BREAKOUT_VOLUME

            and

            float(
                second[
                    "volume_ratio"
                ]
            )
            <
            MIN_ORB_BREAKOUT_VOLUME

        ):

            reason = (
                "ORB breakdown lacks "
                "volume confirmation"
            )

            log_rejection(
                strategy,
                "PUT",
                reason,
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        penetration = (

            float(
                latest[
                    "high"
                ]
            )

            -

            orb_low

        ) / orb_low


        if (
            penetration
            >
            MAX_ORB_REENTRY_PERCENT
        ):

            reason = (
                "ORB retest moved too "
                "far back inside range"
            )

            log_rejection(
                strategy,
                "PUT",
                reason,
                (
                    f"penetration="
                    f"{penetration:.3%}"
                ),
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        retest_touch = (

            float(
                latest["high"]
            )

            >=

            orb_low
            *
            (
                1
                -
                ORB_RETEST_TOLERANCE
            )

        )


        holds_level = (

            float(
                latest["close"]
            )

            <

            orb_low

        )


        bearish_candle = (

            float(
                latest["close"]
            )

            <

            float(
                latest["open"]
            )

        )


        if not retest_touch:

            return None


        if not holds_level:

            reason = (
                "Fakeout: retest candle "
                "closed back inside ORB"
            )

            log_rejection(
                strategy,
                "PUT",
                reason,
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        if not bearish_candle:

            reason = (
                "Retest held but "
                "confirmation candle "
                "was bullish"
            )

            log_rejection(
                strategy,
                "PUT",
                reason,
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        if (

            float(
                latest["close"]
            )

            >=

            float(
                latest["vwap"]
            )

        ):

            reason = (
                "ORB breakdown below "
                "range but above VWAP"
            )

            log_rejection(
                strategy,
                "PUT",
                reason,
            )

            record_rejected_candidate(
                candidate,
                reason,
                structure_context,
            )

            return None


        candidate[
            "reason"
        ] = (

            "15m ORB breakdown "
            "+ two 5m closes below "
            "+ controlled retest "
            "+ VWAP confirmation"
        )

        return candidate


    return None


# =========================================================
# SIGNAL LOGGING
# =========================================================

def already_logged(signal):

    if not SIGNAL_LOG.exists():

        return False

    try:

        df = pd.read_csv(
            SIGNAL_LOG
        )

        if df.empty:

            return False

        today = str(
            datetime
            .now(ET)
            .date()
        )

        matches = (

            df[

                (
                    df["date"]
                    .astype(str)
                    ==
                    today
                )

                &

                (
                    df["strategy"]
                    ==
                    signal[
                        "strategy"
                    ]
                )

                &

                (
                    df["direction"]
                    ==
                    signal[
                        "direction"
                    ]
                )

            ]

        )

        return (
            not matches.empty
        )

    except Exception:

        return False


def log_signal(signal):

    now = datetime.now(ET)

    row = {

        "date":
            str(now.date()),

        "time":
            now.strftime(
                "%H:%M:%S"
            ),

        "strategy":
            signal.get(
                "strategy"
            ),

        "direction":
            signal.get(
                "direction"
            ),

        "spy_price":
            signal.get(
                "price"
            ),

        "vwap":
            signal.get(
                "vwap"
            ),

        "sma20":
            signal.get(
                "sma20"
            ),

        "sma200":
            signal.get(
                "sma200"
            ),

        "orb_high":
            signal.get(
                "orb_high"
            ),

        "orb_low":
            signal.get(
                "orb_low"
            ),

        "orb_width_percent":
            signal.get(
                "orb_width_percent"
            ),

        "volume_ratio":
            signal.get(
                "volume_ratio"
            ),

        "rsi":
            signal.get(
                "rsi"
            ),

        "reason":
            signal.get(
                "reason"
            ),
    }

    exists = (
        SIGNAL_LOG.exists()
    )

    with open(
        SIGNAL_LOG,
        "a",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=row.keys(),
        )

        if not exists:

            writer.writeheader()

        writer.writerow(row)


# =========================================================
# LABELER
# =========================================================

def run_labeler():

    try:

        import candidate_labeler

        candidate_labeler.label_candidates()

    except Exception as e:

        print(
            "V2 labeler warning:",
            e,
        )


# =========================================================
# HEARTBEAT
# =========================================================

def print_heartbeat(
    df,
    structure_context,
):

    now = datetime.now(ET)

    latest = (
        df.iloc[-1]
    )

    total = 0
    accepted = 0
    rejected = 0
    unlabeled = 0
    today_count = 0

    if DATASET_FILE.exists():

        try:

            data = pd.read_csv(
                DATASET_FILE
            )

            total = len(data)

            if not data.empty:

                accepted = (

                    data[
                        "accepted"
                    ]
                    .astype(str)
                    .str.lower()
                    .eq("true")
                    .sum()

                )

                rejected = (

                    total
                    -
                    accepted

                )

                unlabeled = (

                    ~data[
                        "label_complete"
                    ]
                    .astype(str)
                    .str.lower()
                    .eq("true")

                ).sum()

                today_count = (

                    data[
                        "date"
                    ]
                    .astype(str)
                    .eq(
                        str(
                            now.date()
                        )
                    )
                    .sum()

                )

        except Exception:

            pass


    print()
    print(
        "========== SPY V2 HEARTBEAT =========="
    )

    print(
        "Time:",
        now.strftime(
            "%Y-%m-%d %H:%M:%S ET"
        ),
    )

    print(
        "SPY:",
        f"${float(latest['close']):.2f}",
    )

    print(
        "VWAP:",
        (
            f"${float(latest['vwap']):.2f}"
            if
            not pd.isna(
                latest["vwap"]
            )
            else
            "N/A"
        ),
    )

    print(
        "RSI:",
        (
            f"{float(latest['rsi']):.1f}"
            if
            not pd.isna(
                latest["rsi"]
            )
            else
            "N/A"
        ),
    )

    print(
        "Volume ratio:",
        (
            f"{float(latest['volume_ratio']):.2f}"
            if
            not pd.isna(
                latest[
                    "volume_ratio"
                ]
            )
            else
            "N/A"
        ),
    )

    print(
        "HTF bias:",
        structure_context.get(
            "htf_bias",
            "UNKNOWN",
        ),
    )

    print(
        "First-hour bias:",
        structure_context.get(
            "first_hour_bias",
            "UNKNOWN",
        ),
    )

    print()
    print(
        f"Dataset rows: {total}"
    )

    print(
        f"Candidates today: {today_count}"
    )

    print(
        f"Accepted: {accepted}"
    )

    print(
        f"Rejected/shadow: {rejected}"
    )

    print(
        f"Waiting for labels: {unlabeled}"
    )

    print(
        "======================================="
    )


# =========================================================
# MAIN EVALUATION
# =========================================================

def evaluate():

    allow_new_signals = signal_allowed_now()

    if not allow_new_signals:

        print(
            "SPY setup engine: "
            "too late for new signals. "
            "Research/labeling mode only."
        )


    df = fetch_spy_bars()

    if df.empty:

        print(
            "No SPY bars received."
        )

        return []


    df = add_indicators(
        df
    )


    structure_context = (

        build_structure_context(
            df
        )

    )


    signals = []


    if allow_new_signals:

        candidates = [

            detect_vwap_sma_retest(
                df,
                structure_context,
            ),

            detect_orb_retest(
                df,
                structure_context,
            ),

        ]

    else:

        candidates = []


    for signal in candidates:

        if signal is None:

            continue


        # Record accepted candidate even if
        # the old signal log already contains
        # this strategy/direction.
        #
        # Dataset V2 handles candle-level
        # deduplication independently.

        record_accepted_candidate(
            signal,
            structure_context,
        )


        if already_logged(
            signal
        ):

            continue


        log_signal(
            signal
        )


        signals.append(
            signal
        )


        notify(

            (
                f"SPY "
                f"{signal['direction']} "
                f"SETUP"
            ),

            (

                f"{signal['strategy']}\n\n"

                f"SPY: "
                f"${signal['price']:.2f}\n"

                f"{signal['reason']}\n\n"

                "Paper research signal only."

            ),

        )


    run_labeler()


    print_heartbeat(
        df,
        structure_context,
    )


    return signals


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    print(
        "\n--- SPY Strategy Engine V2 ---"
    )

    try:

        signals = evaluate()

        if signals:

            for signal in signals:

                print()
                print(
                    "QUALIFYING SIGNAL:"
                )

                print(signal)

        else:

            print(
                "No qualifying "
                "SPY setup right now."
            )

    except Exception as e:

        print(
            "SPY setup engine error:",
            e,
        )
