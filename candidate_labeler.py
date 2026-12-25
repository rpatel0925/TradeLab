from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import os
import requests
import pandas as pd
from dotenv import load_dotenv


# =========================================================
# SPY CANDIDATE LABELER V2
#
# Labels accepted AND rejected/shadow candidates.
#
# Handles CALL and PUT correctly.
# =========================================================

ET = ZoneInfo("America/New_York")
BASE_DIR = Path(__file__).resolve().parent

FILE = BASE_DIR / "candidate_dataset_v2.csv"

load_dotenv(
    dotenv_path=BASE_DIR / ".env"
)

API_KEY = os.getenv("APCA_API_KEY_ID")
API_SECRET = os.getenv("APCA_API_SECRET_KEY")

DATA_URL = (
    "https://data.alpaca.markets/v2/"
    "stocks/{symbol}/bars"
)


def headers():
    if not API_KEY or not API_SECRET:
        raise RuntimeError(
            "Missing Alpaca API credentials."
        )

    return {
        "APCA-API-KEY-ID": API_KEY,
        "APCA-API-SECRET-KEY": API_SECRET,
    }


def normalize_time(value):
    ts = pd.Timestamp(value)

    if ts.tzinfo is None:
        ts = ts.tz_localize(ET)
    else:
        ts = ts.tz_convert(ET)

    return ts


def fetch_window(
    symbol,
    start_time,
    minutes=70,
):
    start_time = normalize_time(
        start_time
    )

    end_time = (
        start_time
        + pd.Timedelta(minutes=minutes)
    )

    params = {
        "timeframe": "5Min",
        "start": start_time.isoformat(),
        "end": end_time.isoformat(),
        "adjustment": "raw",
        "feed": "iex",
        "limit": 1000,
    }

    response = requests.get(
        DATA_URL.format(
            symbol=symbol
        ),
        headers=headers(),
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    bars = response.json().get(
        "bars",
        [],
    )

    if not bars:
        return pd.DataFrame()

    df = pd.DataFrame(bars)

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

    return (
        df
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def close_at_or_after(
    df,
    target_time,
):
    if df.empty:
        return None

    target_time = normalize_time(
        target_time
    )

    after = df[
        df["timestamp"] >= target_time
    ]

    if after.empty:
        return None

    return float(
        after.iloc[0]["close"]
    )


def calculate_directional_return(
    entry,
    future_price,
    direction,
):
    raw_return = (
        future_price - entry
    ) / entry

    direction = str(
        direction
    ).upper()

    if direction == "PUT":
        directional_return = (
            entry - future_price
        ) / entry
    else:
        directional_return = (
            future_price - entry
        ) / entry

    return (
        raw_return,
        directional_return,
    )


def get_mfe_mae(
    window,
    entry,
    direction,
):
    if window.empty:
        return None, None

    highest = float(
        window["high"].max()
    )

    lowest = float(
        window["low"].min()
    )

    direction = str(
        direction
    ).upper()

    if direction == "PUT":
        mfe = (
            entry - lowest
        ) / entry

        mae = (
            highest - entry
        ) / entry

    else:
        mfe = (
            highest - entry
        ) / entry

        mae = (
            entry - lowest
        ) / entry

    return mfe, mae


def target_stop_result(
    window,
    direction,
    stop_loss,
    take_profit,
):
    if window.empty:
        return (
            False,
            False,
            None,
        )

    try:
        stop_loss = float(
            stop_loss
        )
    except Exception:
        stop_loss = None

    try:
        take_profit = float(
            take_profit
        )
    except Exception:
        take_profit = None

    if (
        stop_loss is None
        or take_profit is None
        or pd.isna(stop_loss)
        or pd.isna(take_profit)
    ):
        return (
            None,
            None,
            None,
        )

    direction = str(
        direction
    ).upper()

    target_hit = False
    stop_hit = False
    first_hit = None

    for _, bar in window.iterrows():
        high = float(bar["high"])
        low = float(bar["low"])

        if direction == "PUT":
            target_now = (
                low <= take_profit
            )

            stop_now = (
                high >= stop_loss
            )

        else:
            target_now = (
                high >= take_profit
            )

            stop_now = (
                low <= stop_loss
            )

        if target_now:
            target_hit = True

        if stop_now:
            stop_hit = True

        if (
            first_hit is None
            and target_now
            and stop_now
        ):
            first_hit = "BOTH_SAME_BAR"
            break

        if (
            first_hit is None
            and target_now
        ):
            first_hit = "TARGET"
            break

        if (
            first_hit is None
            and stop_now
        ):
            first_hit = "STOP"
            break

    return (
        target_hit,
        stop_hit,
        first_hit,
    )


def label_candidates():
    if not FILE.exists():
        print(
            "candidate_dataset_v2.csv "
            "does not exist."
        )
        return

    df = pd.read_csv(
        FILE
    )

    if df.empty:
        print(
            "No V2 candidates yet."
        )
        return

    now = pd.Timestamp.now(
        tz=ET
    )

    changed = 0
    skipped_young = 0
    skipped_data = 0

    for i, row in df.iterrows():

        if str(
            row.get(
                "label_complete",
                ""
            )
        ).lower() == "true":
            continue

        candle_time = normalize_time(
            row["candle_timestamp"]
        )

        age = (
            now - candle_time
        )

        if age < pd.Timedelta(
            minutes=65
        ):
            skipped_young += 1
            continue

        try:
            entry = float(
                row["price"]
            )
        except Exception:
            skipped_data += 1
            continue

        if entry <= 0:
            skipped_data += 1
            continue

        symbol = str(
            row["symbol"]
        )

        direction = str(
            row["direction"]
        ).upper()

        try:
            bars = fetch_window(
                symbol,
                candle_time,
                minutes=70,
            )
        except Exception as e:
            print(
                f"Fetch failed for "
                f"{symbol}: {e}"
            )

            skipped_data += 1
            continue

        if bars.empty:
            skipped_data += 1
            continue

        prices = {}

        failed = False

        for minutes in [
            5,
            15,
            30,
            60,
        ]:
            price = close_at_or_after(
                bars,
                candle_time
                + pd.Timedelta(
                    minutes=minutes
                ),
            )

            if price is None:
                failed = True
                break

            prices[minutes] = price

        if failed:
            skipped_data += 1
            continue

        for minutes in [
            5,
            15,
            30,
            60,
        ]:
            (
                raw_return,
                directional_return,
            ) = calculate_directional_return(
                entry,
                prices[minutes],
                direction,
            )

            df.at[
                i,
                f"return_{minutes}m"
            ] = raw_return

            df.at[
                i,
                f"directional_return_{minutes}m"
            ] = directional_return

        end_time = (
            candle_time
            + pd.Timedelta(
                minutes=60
            )
        )

        window = bars[
            (
                bars["timestamp"]
                >= candle_time
            )
            &
            (
                bars["timestamp"]
                <= end_time
            )
        ]

        (
            mfe,
            mae,
        ) = get_mfe_mae(
            window,
            entry,
            direction,
        )

        df.at[
            i,
            "mfe_60m"
        ] = mfe

        df.at[
            i,
            "mae_60m"
        ] = mae

        (
            target_hit,
            stop_hit,
            first_hit,
        ) = target_stop_result(
            window,
            direction,
            row.get("stop_loss"),
            row.get("take_profit"),
        )

        df.at[
            i,
            "target_hit_60m"
        ] = target_hit

        df.at[
            i,
            "stop_hit_60m"
        ] = stop_hit

        df.at[
            i,
            "target_hit_first"
        ] = first_hit

        df.at[
            i,
            "label_complete"
        ] = True

        changed += 1

    df.to_csv(
        FILE,
        index=False,
    )

    print()
    print(
        "========== LABELER V2 =========="
    )

    print(
        f"Total candidates: {len(df)}"
    )

    print(
        f"Labeled this run: {changed}"
    )

    print(
        f"Too young (<65m): "
        f"{skipped_young}"
    )

    print(
        f"Missing future data: "
        f"{skipped_data}"
    )

    complete = (
        df["label_complete"]
        .astype(str)
        .str.lower()
        .eq("true")
        .sum()
    )

    print(
        f"Completed labels: "
        f"{complete}/{len(df)}"
    )


if __name__ == "__main__":
    label_candidates()
