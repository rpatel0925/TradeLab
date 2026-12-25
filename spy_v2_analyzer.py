from pathlib import Path

import pandas as pd


# =========================================================
# SPY V2 RESEARCH ANALYZER
#
# Analyzes:
# - accepted vs rejected candidates
# - rejection filters
# - strategy
# - CALL vs PUT
# - time of day
# - HTF bias
# - first-hour bias
# - 5/15/30/60m directional expectancy
#
# RESEARCH ONLY
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

FILE = (
    BASE_DIR /
    "candidate_dataset_v2.csv"
)

OUTPUT_DIR = (
    BASE_DIR /
    "spy_v2_analysis"
)


def bool_series(series):

    return (
        series
        .astype(str)
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes",
            ]
        )
    )


def clean_data():

    if not FILE.exists():

        return None

    df = pd.read_csv(
        FILE
    )

    if df.empty:

        return df

    df["accepted_bool"] = (
        bool_series(
            df["accepted"]
        )
    )

    df["label_bool"] = (
        bool_series(
            df["label_complete"]
        )
    )

    if "candle_timestamp" in df.columns:

        df[
            "candle_timestamp"
        ] = pd.to_datetime(
            df[
                "candle_timestamp"
            ],
            errors="coerce",
        )

        df["hour"] = (
            df[
                "candle_timestamp"
            ]
            .dt
            .hour
        )

    numeric = [
        "price",
        "vwap",
        "sma20",
        "sma200",
        "rsi",
        "volume_ratio",
        "orb_width_percent",
        "htf_ema100",
        "htf_ema_slope",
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
    ]

    for col in numeric:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

    return df


def print_header(title):

    print()

    print(
        "=" * 70
    )

    print(title)

    print(
        "=" * 70
    )


def summarize_group(
    df,
    group_columns,
):

    if df.empty:

        return pd.DataFrame()

    needed = [
        c
        for c
        in group_columns
        if c in df.columns
    ]

    if len(needed) != len(
        group_columns
    ):

        return pd.DataFrame()

    labeled = df[
        df["label_bool"]
    ].copy()

    if labeled.empty:

        return pd.DataFrame()

    grouped = (

        labeled

        .groupby(
            group_columns,
            dropna=False,
        )

        .agg(

            observations=(
                "candidate_id",
                "size"
            ),

            avg_5m=(
                "directional_return_5m",
                "mean"
            ),

            avg_15m=(
                "directional_return_15m",
                "mean"
            ),

            avg_30m=(
                "directional_return_30m",
                "mean"
            ),

            avg_60m=(
                "directional_return_60m",
                "mean"
            ),

            avg_mfe=(
                "mfe_60m",
                "mean"
            ),

            avg_mae=(
                "mae_60m",
                "mean"
            ),

        )

        .reset_index()

    )

    return grouped


def print_percent_table(df):

    if df.empty:

        print(
            "Not enough labeled data yet."
        )

        return

    out = df.copy()

    for col in [
        "avg_5m",
        "avg_15m",
        "avg_30m",
        "avg_60m",
        "avg_mfe",
        "avg_mae",
    ]:

        if col in out.columns:

            out[col] = (
                out[col]
                * 100
            ).round(4)

    print(
        out.to_string(
            index=False
        )
    )


def rejection_analysis(df):

    print_header(
        "FILTER / REJECTION ANALYSIS"
    )

    rejected = df[
        ~df["accepted_bool"]
    ].copy()

    if rejected.empty:

        print(
            "No rejected candidates yet."
        )

        return pd.DataFrame()

    print(
        "\nMost common rejection reasons:"
    )

    print(
        rejected[
            "rejection_reason"
        ]
        .fillna("UNKNOWN")
        .value_counts()
        .head(30)
        .to_string()
    )

    labeled = rejected[
        rejected["label_bool"]
    ].copy()

    if labeled.empty:

        print()
        print(
            "Rejected candidates exist, "
            "but none are labeled yet."
        )

        return pd.DataFrame()

    summary = (

        labeled

        .groupby(
            "rejection_reason",
            dropna=False,
        )

        .agg(

            observations=(
                "candidate_id",
                "size"
            ),

            positive_60m=(
                "directional_return_60m",
                lambda x:
                    (
                        x > 0
                    ).sum()
            ),

            negative_60m=(
                "directional_return_60m",
                lambda x:
                    (
                        x < 0
                    ).sum()
            ),

            avg_5m=(
                "directional_return_5m",
                "mean"
            ),

            avg_15m=(
                "directional_return_15m",
                "mean"
            ),

            avg_30m=(
                "directional_return_30m",
                "mean"
            ),

            avg_60m=(
                "directional_return_60m",
                "mean"
            ),

            avg_mfe=(
                "mfe_60m",
                "mean"
            ),

            avg_mae=(
                "mae_60m",
                "mean"
            ),

        )

        .reset_index()

        .sort_values(
            "observations",
            ascending=False,
        )

    )

    summary[
        "positive_rate_60m"
    ] = (

        summary[
            "positive_60m"
        ]

        /

        summary[
            "observations"
        ]

    )

    display = (
        summary.copy()
    )

    for col in [
        "avg_5m",
        "avg_15m",
        "avg_30m",
        "avg_60m",
        "avg_mfe",
        "avg_mae",
        "positive_rate_60m",
    ]:

        display[col] = (
            display[col]
            * 100
        ).round(3)

    print()
    print(
        display.to_string(
            index=False
        )
    )

    return summary


def accepted_vs_rejected(df):

    print_header(
        "ACCEPTED VS REJECTED"
    )

    labeled = df[
        df["label_bool"]
    ].copy()

    if labeled.empty:

        print(
            "No labeled candidates yet."
        )

        return pd.DataFrame()

    labeled[
        "decision"
    ] = labeled[
        "accepted_bool"
    ].map(
        {
            True:
                "ACCEPTED",

            False:
                "REJECTED",
        }
    )

    summary = (
        summarize_group(
            labeled,
            ["decision"],
        )
    )

    print_percent_table(
        summary
    )

    return summary


def strategy_analysis(df):

    print_header(
        "STRATEGY + DIRECTION"
    )

    summary = (
        summarize_group(
            df,
            [
                "strategy",
                "direction",
            ],
        )
    )

    print_percent_table(
        summary
    )

    return summary


def hour_analysis(df):

    print_header(
        "TIME OF DAY"
    )

    summary = (
        summarize_group(
            df,
            ["hour"],
        )
    )

    print_percent_table(
        summary
    )

    return summary


def htf_analysis(df):

    print_header(
        "HIGHER-TIMEFRAME BIAS"
    )

    summary = (
        summarize_group(
            df,
            [
                "htf_bias",
                "direction",
            ],
        )
    )

    print_percent_table(
        summary
    )

    return summary


def first_hour_analysis(df):

    print_header(
        "FIRST-HOUR BIAS"
    )

    summary = (
        summarize_group(
            df,
            [
                "first_hour_bias",
                "direction",
            ],
        )
    )

    print_percent_table(
        summary
    )

    return summary


def dataset_health(df):

    print_header(
        "DATASET HEALTH"
    )

    if df.empty:

        print(
            "Rows: 0"
        )

        print(
            "Dataset is ready, but "
            "no real V2 observations "
            "have been collected yet."
        )

        return

    total = len(df)

    accepted = int(
        df[
            "accepted_bool"
        ].sum()
    )

    rejected = (
        total - accepted
    )

    labeled = int(
        df[
            "label_bool"
        ].sum()
    )

    waiting = (
        total - labeled
    )

    print(
        f"Total candidates:     {total}"
    )

    print(
        f"Accepted:             {accepted}"
    )

    print(
        f"Rejected / shadow:    {rejected}"
    )

    print(
        f"Labeled:              {labeled}"
    )

    print(
        f"Waiting for outcome:  {waiting}"
    )

    if (
        "date"
        in df.columns
    ):

        print(
            f"Trading days:         "
            f"{df['date'].nunique()}"
        )

    print()
    print(
        "ML readiness:"
    )

    if labeled < 100:

        print(
            "NOT READY — need much "
            "more labeled forward data."
        )

    elif labeled < 500:

        print(
            "EARLY RESEARCH — enough "
            "for basic statistical analysis, "
            "still small for ML."
        )

    elif labeled < 2000:

        print(
            "DEVELOPING — potentially "
            "enough for simple models with "
            "careful walk-forward testing."
        )

    else:

        print(
            "SUBSTANTIAL DATASET — "
            "ML research becomes more useful, "
            "but out-of-sample testing is "
            "still required."
        )


def save_output(
    name,
    df,
):

    if df is None:

        return

    if df.empty:

        return

    OUTPUT_DIR.mkdir(
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_DIR /
        f"{name}.csv",
        index=False,
    )


def main():

    df = clean_data()

    print(
        "\nSPY V2 Research Analyzer"
    )

    if df is None:

        print(
            "candidate_dataset_v2.csv "
            "not found."
        )

        return

    dataset_health(
        df
    )

    if df.empty:

        return

    accepted = (
        accepted_vs_rejected(
            df
        )
    )

    rejection = (
        rejection_analysis(
            df
        )
    )

    strategy = (
        strategy_analysis(
            df
        )
    )

    hours = (
        hour_analysis(
            df
        )
    )

    htf = (
        htf_analysis(
            df
        )
    )

    first_hour = (
        first_hour_analysis(
            df
        )
    )

    save_output(
        "accepted_vs_rejected",
        accepted,
    )

    save_output(
        "rejection_filter_analysis",
        rejection,
    )

    save_output(
        "strategy_direction_analysis",
        strategy,
    )

    save_output(
        "hour_analysis",
        hours,
    )

    save_output(
        "htf_analysis",
        htf,
    )

    save_output(
        "first_hour_analysis",
        first_hour,
    )

    print_header(
        "ANALYSIS COMPLETE"
    )

    print(
        "Reports saved in:"
    )

    print(
        OUTPUT_DIR
    )


if __name__ == "__main__":

    main()
