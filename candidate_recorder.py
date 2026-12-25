import csv
import uuid
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd


# =========================================================
# SPY CANDIDATE DATASET V2
#
# Records BOTH:
#   - accepted setups
#   - rejected / shadow setups
#
# One candidate per:
# symbol + strategy + direction + candle timestamp
# =========================================================

ET = ZoneInfo("America/New_York")
BASE_DIR = Path(__file__).resolve().parent

CANDIDATE_FILE = BASE_DIR / "candidate_dataset_v2.csv"
DATASET_VERSION = "SPY_CANDIDATES_v2.0"


COLUMNS = [
    # Identity
    "candidate_id",
    "dataset_version",
    "timestamp",
    "candle_timestamp",
    "date",
    "time",

    # Setup
    "symbol",
    "strategy",
    "direction",
    "accepted",
    "rejection_reason",

    # Price / technical context
    "price",
    "vwap",
    "vwap_gap_percent",
    "sma20",
    "sma200",
    "rsi",
    "volume",
    "avg_volume",
    "volume_ratio",

    # ORB context
    "orb_high",
    "orb_low",
    "orb_width_percent",
    "orb_breakout_extension",

    # Higher-timeframe / market structure
    "htf_bias",
    "htf_ema100",
    "htf_ema_slope",
    "first_hour_bias",
    "previous_day_high",
    "previous_day_low",
    "previous_day_close",
    "distance_to_pdh_percent",
    "distance_to_pdl_percent",

    # Risk / setup metadata
    "stop_loss",
    "take_profit",
    "risk_per_share",
    "reason_text",

    # Future outcomes
    "return_5m",
    "return_15m",
    "return_30m",
    "return_60m",

    "directional_return_5m",
    "directional_return_15m",
    "directional_return_30m",
    "directional_return_60m",

    "mfe_60m",
    "mae_60m",

    "target_hit_60m",
    "stop_hit_60m",
    "target_hit_first",

    "label_complete",
]


def ensure_file():
    if not CANDIDATE_FILE.exists():
        pd.DataFrame(columns=COLUMNS).to_csv(
            CANDIDATE_FILE,
            index=False,
        )


def safe_number(value):
    try:
        if value is None:
            return None

        if pd.isna(value):
            return None

        return float(value)

    except Exception:
        return None


def safe_text(value, default=""):
    if value is None:
        return default

    try:
        if pd.isna(value):
            return default
    except Exception:
        pass

    return str(value)


def normalize_timestamp(value=None):
    if value is None or value == "":
        return datetime.now(ET)

    try:
        ts = pd.Timestamp(value)

        if ts.tzinfo is None:
            ts = ts.tz_localize(ET)
        else:
            ts = ts.tz_convert(ET)

        return ts.to_pydatetime()

    except Exception:
        return datetime.now(ET)


def percent_distance(price, level):
    price = safe_number(price)
    level = safe_number(level)

    if price is None or level is None or level == 0:
        return None

    return (price - level) / level


def candidate_already_exists(
    symbol,
    strategy,
    direction,
    candle_timestamp,
):
    ensure_file()

    try:
        df = pd.read_csv(CANDIDATE_FILE)
    except Exception:
        return False

    if df.empty:
        return False

    required = {
        "symbol",
        "strategy",
        "direction",
        "candle_timestamp",
    }

    if not required.issubset(df.columns):
        return False

    candle_string = pd.Timestamp(
        candle_timestamp
    ).isoformat()

    matches = (
        (df["symbol"].astype(str) == str(symbol))
        &
        (df["strategy"].astype(str) == str(strategy))
        &
        (df["direction"].astype(str) == str(direction))
        &
        (
            df["candle_timestamp"].astype(str)
            == candle_string
        )
    )

    return bool(matches.any())


def record_candidate(
    signal,
    accepted=False,
    rejection_reason="",
    structure=None,
):
    """
    Record one SPY setup candidate.

    signal can contain:
      symbol
      strategy
      direction
      price
      candle_timestamp
      vwap
      sma20
      sma200
      rsi
      volume
      avg_volume
      volume_ratio
      orb_high
      orb_low
      orb_width_percent
      orb_breakout_extension
      stop_loss
      take_profit
      reason / reasons

    structure can contain:
      htf_bias
      htf_ema100
      htf_ema_slope
      first_hour_bias
      previous_day_high
      previous_day_low
      previous_day_close
    """

    ensure_file()

    if structure is None:
        structure = {}

    now = datetime.now(ET)

    candle_time = normalize_timestamp(
        signal.get("candle_timestamp")
        or signal.get("timestamp")
    )

    symbol = safe_text(
        signal.get("symbol"),
        "SPY",
    ).upper()

    strategy = safe_text(
        signal.get("strategy"),
        "unknown",
    )

    direction = safe_text(
        signal.get("direction"),
        "NONE",
    ).upper()

    if candidate_already_exists(
        symbol,
        strategy,
        direction,
        candle_time,
    ):
        return None

    price = safe_number(
        signal.get("price")
    )

    vwap = safe_number(
        signal.get("vwap")
    )

    pdh = safe_number(
        structure.get(
            "previous_day_high",
            signal.get("previous_day_high"),
        )
    )

    pdl = safe_number(
        structure.get(
            "previous_day_low",
            signal.get("previous_day_low"),
        )
    )

    reasons = signal.get(
        "reasons",
        signal.get("reason", ""),
    )

    if isinstance(reasons, list):
        reason_text = " | ".join(
            str(x) for x in reasons
        )
    else:
        reason_text = safe_text(reasons)

    stop_loss = safe_number(
        signal.get("stop_loss")
    )

    take_profit = safe_number(
        signal.get("take_profit")
    )

    risk_per_share = None

    if price is not None and stop_loss is not None:
        risk_per_share = abs(
            price - stop_loss
        )

    orb_high = safe_number(
        signal.get("orb_high")
    )

    orb_low = safe_number(
        signal.get("orb_low")
    )

    orb_width = safe_number(
        signal.get("orb_width_percent")
    )

    if (
        orb_width is None
        and orb_high is not None
        and orb_low is not None
        and orb_low != 0
    ):
        orb_width = (
            orb_high - orb_low
        ) / orb_low

    row = {
        "candidate_id": str(uuid.uuid4()),
        "dataset_version": DATASET_VERSION,

        "timestamp": now.isoformat(),
        "candle_timestamp": candle_time.isoformat(),
        "date": str(candle_time.date()),
        "time": candle_time.strftime("%H:%M:%S"),

        "symbol": symbol,
        "strategy": strategy,
        "direction": direction,
        "accepted": bool(accepted),
        "rejection_reason": safe_text(
            rejection_reason
        ),

        "price": price,
        "vwap": vwap,
        "vwap_gap_percent": (
            percent_distance(price, vwap)
        ),

        "sma20": safe_number(
            signal.get("sma20")
        ),
        "sma200": safe_number(
            signal.get("sma200")
        ),
        "rsi": safe_number(
            signal.get("rsi")
        ),

        "volume": safe_number(
            signal.get("volume")
        ),
        "avg_volume": safe_number(
            signal.get("avg_volume")
        ),
        "volume_ratio": safe_number(
            signal.get("volume_ratio")
        ),

        "orb_high": orb_high,
        "orb_low": orb_low,
        "orb_width_percent": orb_width,
        "orb_breakout_extension":
            safe_number(
                signal.get(
                    "orb_breakout_extension"
                )
            ),

        "htf_bias": safe_text(
            structure.get(
                "htf_bias",
                signal.get(
                    "htf_bias",
                    "UNKNOWN",
                ),
            ),
            "UNKNOWN",
        ),

        "htf_ema100": safe_number(
            structure.get(
                "htf_ema100",
                signal.get("htf_ema100"),
            )
        ),

        "htf_ema_slope": safe_number(
            structure.get(
                "htf_ema_slope",
                signal.get(
                    "htf_ema_slope"
                ),
            )
        ),

        "first_hour_bias": safe_text(
            structure.get(
                "first_hour_bias",
                signal.get(
                    "first_hour_bias",
                    "UNKNOWN",
                ),
            ),
            "UNKNOWN",
        ),

        "previous_day_high": pdh,
        "previous_day_low": pdl,

        "previous_day_close":
            safe_number(
                structure.get(
                    "previous_day_close",
                    signal.get(
                        "previous_day_close"
                    ),
                )
            ),

        "distance_to_pdh_percent":
            percent_distance(price, pdh),

        "distance_to_pdl_percent":
            percent_distance(price, pdl),

        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "risk_per_share": risk_per_share,

        "reason_text": reason_text,

        # Filled by candidate_labeler.py later
        "return_5m": None,
        "return_15m": None,
        "return_30m": None,
        "return_60m": None,

        "directional_return_5m": None,
        "directional_return_15m": None,
        "directional_return_30m": None,
        "directional_return_60m": None,

        "mfe_60m": None,
        "mae_60m": None,

        "target_hit_60m": None,
        "stop_hit_60m": None,
        "target_hit_first": None,

        "label_complete": False,
    }

    with open(
        CANDIDATE_FILE,
        "a",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=COLUMNS,
        )

        writer.writerow(row)

    return row["candidate_id"]


if __name__ == "__main__":
    ensure_file()

    df = pd.read_csv(
        CANDIDATE_FILE
    )

    print(
        f"Candidate Dataset V2: "
        f"{len(df)} rows"
    )

    print(
        f"File: {CANDIDATE_FILE}"
    )
