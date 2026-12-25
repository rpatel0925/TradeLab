# TradeLab

A Python-based paper-trading and quantitative market research project. TradeLab combines an automated stock scanner and simulated execution through Alpaca with a separate SPY strategy-research and outcome-labeling pipeline.

**Status:** In active development. Rule-based signals and performance-driven filters are implemented; the labeled dataset is groundwork for future machine-learning experiments, not evidence of a trained predictive model. This is a research prototype, not a profitable or production-ready trading system.

## What it does

- Retrieves market data and evaluates technical indicators, including moving averages, RSI, volume and VWAP.
- Uses Alpaca paper trading for simulated stock orders, with position sizing, trading windows, end-of-day closing and trade journals.
- Studies SPY VWAP/SMA retests, opening-range breakouts and market-structure context separately from automated stock execution.
- Records accepted and rejected candidates in a 51-column schema and labels subsequent directional outcomes at 5, 15, 30 and 60 minutes, along with favorable/adverse excursions and target/stop outcomes.
- Summarizes trade performance and signal rejection patterns and generates diagnostic charts for strategy iteration.
- Supports optional Telegram and ntfy notifications.

## Research workflow

Market data → indicator and market-structure calculations → setup evaluation → candidate recording → forward outcome labeling → strategy analysis

The paper-trading loop is separate: stock scan → rule-based score → risk checks → paper order → journal and performance reports.

| File | Responsibility |
| --- | --- |
| `bot.py` | Stock scanner, paper execution, trade management and reporting |
| `spy_setups.py` | SPY setup research and accepted/rejected candidate evaluation |
| `market_structure.py` | Market context and liquidity-sweep observations |
| `spy_backtest.py` | Historical SPY setup simulation |
| `candidate_recorder.py` | Candidate schema, deduplication and recording |
| `candidate_labeler.py` | Forward-return and target/stop labeling |
| `spy_v2_analyzer.py` | Candidate quality, rejection and strategy analysis |
| `analysis_charts.py` | Visual diagnostics from closed-trade CSV output |

## Local setup (paper trading only)

Requires Python 3.10+ and Alpaca paper-trading credentials for market-data and execution features.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
cp trading_control.example.json trading_control.json
cp trading_config.example.json trading_config.json
```

Enter your own paper account credentials into the local `.env`. Keep it out of Git. Run commands from the project directory. New paper entries are disabled in the example control file; enabling them is an explicit local decision. The execution client is configured for Alpaca's paper environment.

Research and diagnostic scripts:

```bash
python spy_backtest.py
python spy_setups.py
python candidate_labeler.py
python spy_v2_analyzer.py
python bot.py analyze
python analysis_charts.py
```

The labeler and analyzer need candidate data from prior runs; the chart script needs the closed-trades CSV. Optional local command `python bot.py` starts the paper-trading loop; it is not required to review the research code.

## Limitations and next steps

- Historical underlying-price simulations are not options-contract returns or proof of performance.
- Strategy filters and labeling need further testing for temporal leakage, fill assumptions, transaction costs and out-of-sample reliability.
- Future work: build time-aware train/validation splits, compare simple baselines with learned classifiers, report precision/recall and risk-adjusted results, and add automated tests.

This public code snapshot excludes private credentials, account-specific settings, historical trading journals, generated CSVs, and local backups. No capital allocation or profitability is claimed.
