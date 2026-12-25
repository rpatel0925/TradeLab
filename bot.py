from pathlib import Path
import json
import os
import time
import csv
import sys
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dotenv import load_dotenv

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame


# =========================
# LOAD SETTINGS
# =========================

load_dotenv()

API_KEY = os.getenv("APCA_API_KEY_ID")
API_SECRET = os.getenv("APCA_API_SECRET_KEY")
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "")
STARTING_BALANCE = float(os.getenv("STARTING_BALANCE", "50"))

PAPER = True

trading_client = TradingClient(API_KEY, API_SECRET, paper=PAPER)
data_client = StockHistoricalDataClient(API_KEY, API_SECRET)


# =========================
# VERSION 3 SETTINGS
# =========================

USE_REAL_ALPACA_EQUITY = True

# Scanner
WATCHLIST = []
SCAN_ALL_STOCKS = True
SCAN_CHUNK_SIZE = 1000
SCAN_POINTER = 0

# Paper-training mode: helps collect data faster without trading penny stocks.
TRAINING_MODE = True
EXPLORATION_MODE = True
EXPLORATION_MIN_SCORE = 1

# These get scanned every cycle before the full-market chunk.
PRIORITY_SYMBOLS = [
    "SPY", "QQQ", "DIA", "IWM", "XLK", "SMH", "TQQQ", "SQQQ",
    "AAPL", "MSFT", "NVDA", "AMD", "TSLA", "META", "GOOGL", "AMZN",
    "NFLX", "AVGO", "SMCI", "ARM", "MU", "INTC", "QCOM", "PLTR",
    "COIN", "HOOD", "SOFI", "RIVN", "DKNG", "RBLX", "UBER", "SHOP",
    "JPM", "BAC", "V", "MA", "XOM", "CVX", "LLY", "UNH", "WMT", "COST"
]

# Risk / trading settings

# Extra safety after bad-loss day
MAX_ALLOWED_STOP_PERCENT = 0.0125  # skip trades where stop is more than 0.8% away
MAX_RISK_PER_TRADE_PERCENT = 0.0025    # 0.25% risk per trade
MAX_DAILY_LOSS_PERCENT = 0.001          # 2% max daily loss
MAX_TRADES_PER_DAY = 8

# Chart-review risk controls

# Market health filter
ENABLE_MARKET_HEALTH_FILTER = True
MARKET_HEALTH_SYMBOL = "SPY"
MARKET_HEALTH_LOOKBACK = 20
MIN_MARKET_HEALTH_RETURN = -0.002
REQUIRE_MARKET_ABOVE_EMA20 = True

MARKET_EMA_TOLERANCE_PERCENT = 0.001  # allow SPY to be up to 0.1% below EMA20


MAX_DAILY_DOLLAR_LOSS = 30.00
MAX_CONSECUTIVE_SELL_LOSSES = 2
NO_NEW_BUYS_AFTER_HOUR = 15
NO_NEW_BUYS_AFTER_MINUTE = 0
BLOCKED_STRATEGIES_MANUAL = ["momentum"]

MAX_OPEN_POSITIONS = 3

# Relative strength strategy

# Strategy-based sizing
ENABLE_STRATEGY_SIZING = True
VWAP_TREND_SIZE_MULTIPLIER = 1.00
MOMENTUM_SIZE_MULTIPLIER = 0.00
EXPLORATION_SIZE_MULTIPLIER = 0.05


# News/social intelligence
ENABLE_NEWS_INTEL = True
NEWS_WATCHLIST_FILE = "news_watchlist.csv"
MARKET_REGIME_FILE = "market_regime.csv"
NEWS_PRIORITY_LIMIT = 40

# News freshness protection
NEWS_MAX_AGE_HOURS = 6
NEWS_SCORE_BONUS_THRESHOLD = 2.0
NEWS_SCORE_BONUS = 1
BLOCK_BUYS_IN_BEARISH_MARKET = False

ENABLE_RELATIVE_STRENGTH = True
MARKET_REFERENCE_SYMBOL = "SPY"
RELATIVE_STRENGTH_LOOKBACK = 30
MIN_RELATIVE_STRENGTH_TO_TRADE = -0.006
MARKET_RETURN_CACHE = {
    "time": None,
    "value": 0
}

MIN_SIGNAL_SCORE = 6

# Stock filters

# Trading-universe quality filter
EXCLUDED_SYMBOLS_MANUAL = {
    "QYLD", "XYLD", "RYLD", "JEPI", "JEPQ",
    "TQQQ", "SQQQ", "UPRO", "SPXU", "SOXL", "SOXS",
    "UVXY", "VXX", "SVXY",
}

EXCLUDED_SYMBOL_KEYWORDS = (
    "2X", "3X", "ULTRA", "INVERSE", "SHORT",
    "LEVERAGED", "COVERED CALL",
)

MIN_STOCK_PRICE = 10.00                # no penny stocks
MIN_AVG_VOLUME = 5_000             # no low-volume junk

# Position sizing
MAX_TRADE_VALUE_PERCENT = 0.05         # max 5% of account per trade
MIN_TRADE_NOTIONAL = 50.00
MAX_TRADE_NOTIONAL = 1000.00

# End-of-day safety
FORCE_SELL_BEFORE_CLOSE = True
FORCE_SELL_HOUR = 15
FORCE_SELL_MINUTE = 55

# Automatic shutdown after market close
AUTO_SHUTDOWN_AFTER_CLOSE = True
AUTO_SHUTDOWN_HOUR = 16
AUTO_SHUTDOWN_MINUTE = 5


# Position rotation: frees weak positions when max slots are full
ENABLE_WEAK_POSITION_ROTATION = True
WEAK_POSITION_MIN_LOSS_PERCENT = -0.0025   # -0.25%
WEAK_POSITION_SCORE_EXIT = 2

# Files
JOURNAL_FILE = "trade_journal.csv"
LEARNING_FILE = "learning_journal.csv"

# Auto-learning files created by the analyzer
STRATEGY_PERFORMANCE_FILE = "strategy_performance.csv"
CLOSED_TRADES_FILE = "closed_trades_analysis.csv"
POSITION_RULES_FILE = "position_rules.csv"

# Auto-learning controls
AUTO_LEARNING_ENABLED = True
MIN_TRADES_TO_BLOCK_STRATEGY = 3
MIN_TRADES_TO_TRUST_STRATEGY = 5
BAD_SYMBOL_LOOKBACK_LIMIT = 5
MAX_BLOCKED_SYMBOLS = 10

SESSION_START_EQUITY = None


# =========================
# NOTIFICATIONS
# =========================


# Time-of-day entry filter


# Time-of-day entry filter
ENABLE_BUY_TIME_WINDOWS = True
BUY_TIME_WINDOWS = [
    (9, 30, 10, 0),
    (13, 0, 14, 0),
    (15, 0, 15, 40),
]

def notify(title, message):
    """
    Sends notification.
    Uses Telegram first if configured and working.
    If Telegram fails, falls back to ntfy.
    """
    full_message = f"{title}\n\n{message}"

    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if telegram_token and telegram_chat_id:
        try:
            url = f"https://api.telegram.org/bot{telegram_token}/sendMessage"
            response = requests.post(
                url,
                data={
                    "chat_id": telegram_chat_id,
                    "text": full_message,
                },
                timeout=10,
            )

            if response.status_code == 200:
                print("Telegram notification sent.")
                return
            else:
                print(f"Telegram failed: {response.text}")

        except Exception as e:
            print(f"Telegram notification failed: {e}")

    if not NTFY_TOPIC:
        return

    try:
        url = f"https://ntfy.sh/{NTFY_TOPIC}"
        response = requests.post(
            url,
            data=message.encode("utf-8"),
            headers={
                "Title": title,
                "Priority": "default",
                "Tags": "chart_with_upwards_trend",
            },
            timeout=10,
        )

        if response.status_code == 200:
            print("ntfy notification sent.")
        else:
            print(f"ntfy failed: {response.text}")

    except Exception as e:
        print(f"ntfy notification failed: {e}")

def send_telegram_photo(image_path, caption=""):
    """
    Sends a chart image to Telegram.
    """
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not telegram_token or not telegram_chat_id:
        print("Telegram not configured for photo sending.")
        return False

    try:
        url = f"https://api.telegram.org/bot{telegram_token}/sendPhoto"

        with open(image_path, "rb") as img:
            response = requests.post(
                url,
                data={
                    "chat_id": telegram_chat_id,
                    "caption": caption,
                },
                files={
                    "photo": img
                },
                timeout=20,
            )

        if response.status_code == 200:
            print("Telegram chart sent.")
            return True
        else:
            print(f"Telegram chart failed: {response.text}")
            return False

    except Exception as e:
        print(f"Telegram photo send failed: {e}")
        return False


def create_trade_chart(symbol, action, signal=None, position=None):
    """
    Creates a price chart image for a buy/sell alert.
    """
    try:
        if not symbol_is_allowed_for_trading(symbol):
            return None

        bars = get_bars(symbol)

        if bars is None or len(bars) < 30:
            return None

        df = add_indicators(bars).tail(60).copy()

        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111)

        ax.plot(df["timestamp"], df["close"], label="Close")
        ax.plot(df["timestamp"], df["ema9"], label="EMA 9")
        ax.plot(df["timestamp"], df["ema20"], label="EMA 20")
        ax.plot(df["timestamp"], df["vwap"], label="VWAP")

        latest_time = df["timestamp"].iloc[-1]
        latest_price = float(df["close"].iloc[-1])

        if action == "BUY":
            ax.scatter([latest_time], [latest_price], s=120, marker="^", label="BUY")

            if signal:
                stop_loss = signal.get("stop_loss")
                take_profit = signal.get("take_profit")

                if stop_loss:
                    ax.axhline(stop_loss, linestyle="--", label=f"Stop {stop_loss:.2f}")

                if take_profit:
                    ax.axhline(take_profit, linestyle="--", label=f"Target {take_profit:.2f}")

        elif action == "SELL":
            ax.scatter([latest_time], [latest_price], s=120, marker="v", label="SELL")

            if position:
                try:
                    avg_entry = float(position.avg_entry_price)
                    ax.axhline(avg_entry, linestyle="--", label=f"Entry {avg_entry:.2f}")
                except Exception:
                    pass

        ax.set_title(f"{symbol} - {action} Signal")
        ax.set_xlabel("Time")
        ax.set_ylabel("Price")
        ax.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()

        file_name = f"{symbol}_{action.lower()}_chart.png"
        plt.savefig(file_name, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return file_name

    except Exception as e:
        print(f"Could not create chart for {symbol}: {e}")
        return None


def notify_trade(action, symbol, message, signal=None, position=None):
    """
    Sends trade text + chart image to Telegram.
    Falls back to normal text notification.
    """
    title = f"{action} PAPER TRADE: {symbol}"

    # always send text first
    notify(title, message)

    # then try sending a chart image to Telegram
    chart_path = create_trade_chart(symbol, action, signal=signal, position=position)

    if chart_path:
        caption = f"{title}\n\n{message}"
        send_telegram_photo(chart_path, caption=caption)

        try:
            os.remove(chart_path)
        except Exception:
            pass
# =========================
# TIME HELPERS
# =========================

def is_market_hours():
    """
    Regular market hours only: 9:30 AM - 4:00 PM New York time.
    """
    now = datetime.now(ZoneInfo("America/New_York"))

    if now.weekday() >= 5:
        return False

    market_open = dtime(9, 30)
    market_close = dtime(16, 0)

    return market_open <= now.time() <= market_close


def is_force_sell_time():
    """
    Sells near the end of the regular trading day.
    """
    if not FORCE_SELL_BEFORE_CLOSE:
        return False

    now = datetime.now(ZoneInfo("America/New_York"))

    if now.weekday() >= 5:
        return False

    force_time = dtime(FORCE_SELL_HOUR, FORCE_SELL_MINUTE)

    return now.time() >= force_time


# =========================
# ACCOUNT HELPERS
# =========================

def get_account_info():
    account = trading_client.get_account()

    return {
        "equity": float(account.equity),
        "cash": float(account.cash),
        "buying_power": float(account.buying_power),
    }


def get_positions():
    try:
        return trading_client.get_all_positions()
    except Exception:
        return []


def get_open_symbols():
    return set(position.symbol for position in get_positions())


def get_daily_pnl():
    """
    Tracks P/L from when the bot started.
    """
    global SESSION_START_EQUITY

    account = get_account_info()
    equity = account["equity"]

    if SESSION_START_EQUITY is None:
        SESSION_START_EQUITY = equity

    return equity - SESSION_START_EQUITY


def count_today_trades():
    if not os.path.exists(JOURNAL_FILE):
        return 0

    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    count = 0

    with open(JOURNAL_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row.get("date") == today and row.get("action") == "BUY":
                count += 1

    return count


# =========================
# MARKET UNIVERSE
# =========================

def load_tradeable_stock_universe():
    """
    Loads tradable symbols from Alpaca.
    The bot later filters out cheap stocks and low-volume stocks.
    """
    try:
        assets = trading_client.get_all_assets()

        symbols = []

        for asset in assets:
            symbol = asset.symbol

            if not asset.tradable:
                continue

            if "." in symbol or "/" in symbol or "-" in symbol:
                continue

            # Avoid super weird long symbols.
            if len(symbol) > 5:
                continue

            symbols.append(symbol)

        symbols = sorted(list(set(symbols)))

        print(f"Loaded {len(symbols)} tradable symbols from Alpaca.")
        notify(
            "TradeBot Universe Loaded",
            f"Loaded {len(symbols)} tradable symbols from Alpaca."
        )

        return symbols

    except Exception as e:
        print(f"Could not load full stock universe: {e}")
        notify("Universe Load Error", str(e))

        return [
            "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMD", "TSLA",
            "META", "GOOGL", "AMZN", "PLTR", "COIN", "HOOD", "SOFI"
        ]


def get_scan_batch():
    """
    Scans priority symbols every cycle, plus a rotating full-market chunk.
    This avoids waiting too long for the bot to reach liquid/trending names.
    """
    global SCAN_POINTER
    global WATCHLIST

    if not WATCHLIST:
        WATCHLIST = load_tradeable_stock_universe()

    if not WATCHLIST:
        return []

    start = SCAN_POINTER
    end = SCAN_POINTER + SCAN_CHUNK_SIZE

    market_batch = WATCHLIST[start:end]

    if end >= len(WATCHLIST):
        SCAN_POINTER = 0
    else:
        SCAN_POINTER = end

    combined = PRIORITY_SYMBOLS + market_batch

    # Remove duplicates while keeping order
    seen = set()
    batch = []
    for symbol in combined:
        if symbol not in seen:
            seen.add(symbol)
            batch.append(symbol)

    print(
        f"Scanning priority list + stocks {start} to {min(end, len(WATCHLIST))} "
        f"out of {len(WATCHLIST)} | Total this cycle: {len(batch)}"
    )

    return batch


# =========================
# DATA + INDICATORS
# =========================

def get_bars(symbol):
    """
    Pulls recent 1-minute bars for one symbol.
    """
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Minute,
        limit=120,
    )

    bars = data_client.get_stock_bars(request).df

    if bars.empty:
        return None

    if isinstance(bars.index, pd.MultiIndex):
        try:
            bars = bars.xs(symbol)
        except Exception:
            return None

    bars = bars.reset_index()

    return bars


def add_indicators(df):
    """
    Adds technical indicators.
    """
    df = df.copy()

    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()

    delta = df["close"].diff()

    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()

    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()

    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    df["vwap"] = (typical_price * df["volume"]).cumsum() / df["volume"].cumsum()

    df["avg_volume"] = df["volume"].rolling(20).mean()

    return df


def get_market_return():
    """
    Gets recent SPY return and caches it so the bot does not request SPY data for every symbol.
    """
    try:
        now = datetime.now(ZoneInfo("America/New_York"))

        cached_time = MARKET_RETURN_CACHE.get("time")
        cached_value = MARKET_RETURN_CACHE.get("value", 0)

        if cached_time is not None:
            age_seconds = (now - cached_time).total_seconds()

            if age_seconds < 60:
                return cached_value

        bars = get_bars(MARKET_REFERENCE_SYMBOL)

        if bars is None or len(bars) <= RELATIVE_STRENGTH_LOOKBACK:
            return 0

        start_price = float(bars["close"].iloc[-RELATIVE_STRENGTH_LOOKBACK])
        end_price = float(bars["close"].iloc[-1])

        if start_price <= 0:
            return 0

        market_return = (end_price - start_price) / start_price

        MARKET_RETURN_CACHE["time"] = now
        MARKET_RETURN_CACHE["value"] = market_return

        return market_return

    except Exception as e:
        print(f"Could not calculate market return: {e}")
        return 0


def symbol_is_allowed_for_trading(symbol):
    """
    Prevents known ETFs, leveraged/inverse products and manually
    excluded instruments from entering the stock strategy.
    """
    symbol = str(symbol).upper().strip()

    if symbol in EXCLUDED_SYMBOLS_MANUAL:
        return False

    try:
        asset = trading_client.get_asset(symbol)
        name = str(getattr(asset, "name", "") or "").upper()

        if any(keyword in name for keyword in EXCLUDED_SYMBOL_KEYWORDS):
            return False

    except Exception:
        # Do not reject solely because metadata lookup failed.
        pass

    return True


def score_symbol(symbol):
    """
    Quality-gated VWAP trend setup.

    Historical results showed that stacking RSI, MACD, green-candle,
    EMA and VWAP points created inflated scores without better results.

    New behavior:
    - EMA/VWAP/RSI/volume/extension checks are requirements.
    - MACD and green candle are recorded, but do not automatically add points.
    - Avoids chasing stocks that are too far above VWAP.
    - Uses a tighter, capped stop distance.
    """
    try:
        bars = get_bars(symbol)

        if bars is None or len(bars) < 50:
            return None

        df = add_indicators(bars)

        latest = df.iloc[-1]
        previous = df.iloc[-2]

        price = float(latest["close"])

        if pd.isna(price) or price < MIN_STOCK_PRICE:
            return None

        avg_volume = (
            float(latest["avg_volume"])
            if not pd.isna(latest["avg_volume"])
            else 0
        )

        if avg_volume < MIN_AVG_VOLUME:
            return None

        ema9 = float(latest["ema9"])
        ema20 = float(latest["ema20"])
        vwap = float(latest["vwap"])
        rsi = float(latest["rsi"])
        macd = float(latest["macd"])
        macd_signal = float(latest["macd_signal"])
        current_volume = float(latest["volume"])

        if avg_volume <= 0 or vwap <= 0:
            return None

        volume_ratio = current_volume / avg_volume
        vwap_gap_percent = (price - vwap) / vwap

        reasons = []

        # ---------------------------------
        # Relative-strength quality check
        # ---------------------------------
        relative_strength = 0.0

        if ENABLE_RELATIVE_STRENGTH and len(df) > RELATIVE_STRENGTH_LOOKBACK:
            symbol_start = float(
                df["close"].iloc[-RELATIVE_STRENGTH_LOOKBACK]
            )
            symbol_end = float(df["close"].iloc[-1])

            if symbol_start <= 0:
                return None

            symbol_return = (
                symbol_end - symbol_start
            ) / symbol_start

            market_return = get_market_return()
            relative_strength = symbol_return - market_return

            # Stronger requirement than the old -0.6% allowance.
            # The stock may slightly lag SPY, but not meaningfully.
            if relative_strength < -0.002:
                return None

            if relative_strength > 0:
                reasons.append("relative strength vs SPY")

        # ---------------------------------
        # Baseline trend requirements
        # ---------------------------------
        if ema9 <= ema20:
            return None

        reasons.append("EMA trend bullish")

        if price <= vwap:
            return None

        reasons.append("price above VWAP")

        # Avoid buying after the stock has already stretched too far.
        # Maximum allowed extension is 0.45% above VWAP.
        if vwap_gap_percent > 0.0045:
            return None

        reasons.append(
            f"controlled VWAP extension {vwap_gap_percent:.2%}"
        )

        # Tighter RSI range to avoid weak and overextended entries.
        if not 48 <= rsi <= 64:
            return None

        reasons.append("RSI controlled")

        # Require useful volume, but reject extreme spikes that may be chasing.
        if volume_ratio < 1.20:
            return None

        if volume_ratio > 4.00:
            return None

        reasons.append(
            f"controlled volume ratio {volume_ratio:.2f}"
        )

        # ---------------------------------
        # New quality score
        # ---------------------------------
        # A trade passing every gate begins at score 6.
        # Historical scores are not directly comparable after this rebuild.
        score = 6

        # Strong-but-not-crazy volume receives one additional point.
        if 1.50 <= volume_ratio <= 3.00:
            score += 1
            reasons.append("high-quality volume")

        # Positive relative strength receives one additional point.
        if relative_strength >= 0.002:
            score += 1
            reasons.append("strong relative strength")

        # Record MACD, but do not give it a point.
        if macd > macd_signal:
            reasons.append("MACD bullish confirmation")
        else:
            reasons.append("MACD not confirmed")

        # Record candle direction, but do not give it a point.
        if price > float(previous["close"]):
            reasons.append("latest candle green")
        else:
            reasons.append("latest candle not green")

        # News can add only one point.
        news_score = get_news_score_for_symbol(symbol)

        if news_score >= NEWS_SCORE_BONUS_THRESHOLD:
            score += min(NEWS_SCORE_BONUS, 1)
            reasons.append(
                f"news/social watchlist bonus {news_score:.1f}"
            )

        # ---------------------------------
        # Tighter risk structure
        # ---------------------------------
        recent_low = float(df["low"].tail(10).min())

        # Technical stop, capped at no more than 0.75% below entry.
        stop_floor = price * 0.9925
        stop_ceiling = price * 0.999

        stop_loss = max(recent_low, stop_floor)
        stop_loss = min(stop_loss, stop_ceiling)

        risk_per_share = price - stop_loss

        if risk_per_share <= 0:
            return None

        stop_distance_percent = risk_per_share / price

        if stop_distance_percent > MAX_ALLOWED_STOP_PERCENT:
            return None

        # Use a 1.5R target rather than the former 2R target.
        take_profit = price + (risk_per_share * 1.5)

        strategy = "vwap_trend"

        return {
            "symbol": symbol,
            "price": price,
            "score": score,
            "reasons": reasons,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "risk_per_share": risk_per_share,
            "rsi": rsi,
            "macd": macd,
            "macd_signal": macd_signal,
            "vwap": vwap,
            "ema9": ema9,
            "ema20": ema20,
            "volume": current_volume,
            "avg_volume": avg_volume,
            "volume_ratio": round(volume_ratio, 3),
            "strategy": strategy,
            "relative_strength": round(relative_strength, 4),
            "vwap_gap_percent": round(vwap_gap_percent, 5),
            "news_score": round(news_score, 2),
        }

    except Exception as e:
        print(f"Error scoring {symbol}: {e}")
        return None

def log_trade(action, symbol, qty, price, reason):
    file_exists = os.path.exists(JOURNAL_FILE)
    now = datetime.now(ZoneInfo("America/New_York"))

    with open(JOURNAL_FILE, "a", newline="") as file:
        fieldnames = ["date", "time", "action", "symbol", "qty", "price", "reason"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "date": now.date().isoformat(),
            "time": now.time().strftime("%H:%M:%S"),
            "action": action,
            "symbol": symbol,
            "qty": qty,
            "price": round(float(price), 4),
            "reason": reason,
        })


def log_learning_event(action, signal_or_position, reason, pnl=None):
    """
    Saves detailed learning data.
    """
    file_exists = os.path.exists(LEARNING_FILE)
    now = datetime.now(ZoneInfo("America/New_York"))

    fieldnames = [
        "date",
        "time",
        "action",
        "symbol",
        "price",
        "score",
        "strategy",
        "rsi",
        "macd",
        "macd_signal",
        "vwap",
        "ema9",
        "ema20",
        "volume",
        "avg_volume",
        "volume_ratio",
        "stop_loss",
        "take_profit",
        "reason",
        "pnl",
    ]

    with open(LEARNING_FILE, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        if isinstance(signal_or_position, dict):
            row = {
                "date": now.date().isoformat(),
                "time": now.time().strftime("%H:%M:%S"),
                "action": action,
                "symbol": signal_or_position.get("symbol", ""),
                "price": round(float(signal_or_position.get("price", 0)), 4),
                "score": signal_or_position.get("score", ""),
                "strategy": signal_or_position.get("strategy", ""),
                "rsi": round(float(signal_or_position.get("rsi", 0)), 3),
                "macd": round(float(signal_or_position.get("macd", 0)), 4),
                "macd_signal": round(float(signal_or_position.get("macd_signal", 0)), 4),
                "vwap": round(float(signal_or_position.get("vwap", 0)), 4),
                "ema9": round(float(signal_or_position.get("ema9", 0)), 4),
                "ema20": round(float(signal_or_position.get("ema20", 0)), 4),
                "volume": signal_or_position.get("volume", ""),
                "avg_volume": signal_or_position.get("avg_volume", ""),
                "volume_ratio": signal_or_position.get("volume_ratio", ""),
                "stop_loss": round(float(signal_or_position.get("stop_loss", 0)), 4),
                "take_profit": round(float(signal_or_position.get("take_profit", 0)), 4),
                "reason": reason,
                "pnl": pnl,
            }
        else:
            row = {
                "date": now.date().isoformat(),
                "time": now.time().strftime("%H:%M:%S"),
                "action": action,
                "symbol": signal_or_position.symbol,
                "price": float(signal_or_position.current_price),
                "score": "",
                "strategy": "",
                "rsi": "",
                "macd": "",
                "macd_signal": "",
                "vwap": "",
                "ema9": "",
                "ema20": "",
                "volume": "",
                "avg_volume": "",
                "volume_ratio": "",
                "stop_loss": "",
                "take_profit": "",
                "reason": reason,
                "pnl": pnl,
            }

        writer.writerow(row)


def load_auto_learning_rules():
    """
    Reads analyzer output and creates simple rules:
    - block strategies that are clearly losing
    - boost strategies that are winning
    - block worst symbols from recent closed trade analysis
    """
    rules = {
        "blocked_strategies": set(),
        "boosted_strategies": set(),
        "blocked_symbols": set(),
        "boosted_symbols": set(),
    }

    if not AUTO_LEARNING_ENABLED:
        return rules

    try:
        if os.path.exists(STRATEGY_PERFORMANCE_FILE):
            strategy_df = pd.read_csv(STRATEGY_PERFORMANCE_FILE)

            for _, row in strategy_df.iterrows():
                strategy = str(row.get("strategy", "")).strip()
                trades = int(row.get("trades", 0))
                total_pnl = float(row.get("total_pnl", 0))
                win_rate = float(row.get("win_rate", 0))

                if not strategy or strategy == "nan":
                    continue

                # Block clearly weak strategies after enough evidence
                if trades >= MIN_TRADES_TO_BLOCK_STRATEGY and total_pnl < 0 and win_rate < 40:
                    rules["blocked_strategies"].add(strategy)

                # Boost strong strategies after enough evidence
                if trades >= MIN_TRADES_TO_TRUST_STRATEGY and total_pnl > 0 and win_rate >= 55:
                    rules["boosted_strategies"].add(strategy)

        if os.path.exists(CLOSED_TRADES_FILE):
            trades_df = pd.read_csv(CLOSED_TRADES_FILE)

            if not trades_df.empty and "symbol" in trades_df.columns and "pnl" in trades_df.columns:
                symbol_pnl = (
                    trades_df.groupby("symbol")["pnl"]
                    .sum()
                    .sort_values()
                )

                worst_symbols = symbol_pnl.head(MAX_BLOCKED_SYMBOLS)
                best_symbols = symbol_pnl.tail(5)

                for symbol, pnl in worst_symbols.items():
                    if pnl < 0:
                        rules["blocked_symbols"].add(str(symbol))

                for symbol, pnl in best_symbols.items():
                    if pnl > 0:
                        rules["boosted_symbols"].add(str(symbol))

    except Exception as e:
        print(f"Auto-learning rules load error: {e}")

    return rules


def diagnose_trading_blockers():
    """
    Shows why the bot may not be taking trades.
    """
    print("\n--- TradeBot Diagnose ---")

    checks = [
        "MIN_SIGNAL_SCORE",
        "MAX_OPEN_POSITIONS",
        "MAX_TRADES_PER_DAY",
        "MAX_DAILY_DOLLAR_LOSS",
        "MAX_ALLOWED_STOP_PERCENT",
        "NO_NEW_BUYS_AFTER_HOUR",
        "ENABLE_MARKET_HEALTH_FILTER",
        "MIN_MARKET_HEALTH_RETURN",
        "REQUIRE_MARKET_ABOVE_EMA20",
        "ENABLE_RELATIVE_STRENGTH",
        "MIN_RELATIVE_STRENGTH_TO_TRADE",
    ]

    for name in checks:
        print(f"{name}:", globals().get(name, "MISSING"))

    try:
        positions = get_positions()
        orders = trading_client.get_orders()
        print("\nOpen positions:", len(positions))
        print("Open orders:", len(orders))
    except Exception as e:
        print("Could not check account positions/orders:", e)

    try:
        print("\nMarket healthy?", is_market_healthy_for_new_buys())
    except Exception as e:
        print("Market health error:", e)

    can_trade = False

    try:
        can_trade = can_open_new_trades_now()
        print("Can open new trades?", can_trade)
    except Exception as e:
        print("Can-open-trades error:", e)

    if not can_trade:
        print("\nSkipping signal scan because new trades are currently blocked.")
        return

    try:
        print("\nFinding best signal...")
        signal = find_best_signal()

        if signal:
            print("Best signal found:")
            print(signal)
        else:
            print("No signal found.")
    except Exception as e:
        print("Find-best-signal error:", e)


def explain_auto_learning_rules():
    """
    Prints the current auto-learning rules.
    """
    rules = load_auto_learning_rules()

    print("\n--- Auto-Learning Rules ---")
    print(f"Blocked strategies: {sorted(list(rules['blocked_strategies']))}")
    print(f"Boosted strategies: {sorted(list(rules['boosted_strategies']))}")
    print(f"Blocked symbols: {sorted(list(rules['blocked_symbols']))}")
    print(f"Boosted symbols: {sorted(list(rules['boosted_symbols']))}")

    notify(
        "TradeBot Auto-Learning Rules",
        f"Blocked strategies: {sorted(list(rules['blocked_strategies']))}\n"
        f"Boosted strategies: {sorted(list(rules['boosted_strategies']))}\n"
        f"Blocked symbols: {sorted(list(rules['blocked_symbols']))}\n"
        f"Boosted symbols: {sorted(list(rules['boosted_symbols']))}"
    )


def save_position_rule(symbol, stop_loss, take_profit, strategy, score):
    """
    Saves the original stop/target for each open position.
    This lets the bot exit based on the actual trade plan instead of generic 1% / 2%.
    """
    file_exists = os.path.exists(POSITION_RULES_FILE)

    rows = []

    if file_exists:
        try:
            existing = pd.read_csv(POSITION_RULES_FILE)
            existing = existing[existing["symbol"] != symbol]
            rows = existing.to_dict("records")
        except Exception:
            rows = []

    rows.append({
        "symbol": symbol,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "strategy": strategy,
        "score": score,
        "created_at": datetime.now(ZoneInfo("America/New_York")).isoformat()
    })

    pd.DataFrame(rows).to_csv(POSITION_RULES_FILE, index=False)


def load_position_rule(symbol):
    """
    Loads saved stop/target for a symbol.
    """
    if not os.path.exists(POSITION_RULES_FILE):
        return None

    try:
        df = pd.read_csv(POSITION_RULES_FILE)

        if df.empty:
            return None

        match = df[df["symbol"] == symbol]

        if match.empty:
            return None

        row = match.iloc[-1]

        return {
            "stop_loss": float(row["stop_loss"]),
            "take_profit": float(row["take_profit"]),
            "strategy": str(row["strategy"]),
            "score": float(row["score"]),
        }

    except Exception as e:
        print(f"Could not load position rule for {symbol}: {e}")
        return None


def remove_position_rule(symbol):
    """
    Removes a position rule after the position is sold.
    """
    if not os.path.exists(POSITION_RULES_FILE):
        return

    try:
        df = pd.read_csv(POSITION_RULES_FILE)

        if df.empty:
            return

        df = df[df["symbol"] != symbol]
        df.to_csv(POSITION_RULES_FILE, index=False)

    except Exception as e:
        print(f"Could not remove position rule for {symbol}: {e}")


def get_strategy_size_multiplier(strategy):
    """
    Adjusts position size based on strategy quality.
    Current data says vwap_trend is strongest, momentum is weak, exploration should stay smaller.
    """
    if not ENABLE_STRATEGY_SIZING:
        return 1.0

    strategy = str(strategy).lower()

    if "exploration" in strategy:
        return EXPLORATION_SIZE_MULTIPLIER

    if "vwap_trend" in strategy:
        return VWAP_TREND_SIZE_MULTIPLIER

    if "momentum" in strategy:
        return MOMENTUM_SIZE_MULTIPLIER

    return 0.75


def free_weakest_position_if_needed():
    """
    If max positions are reached, sell the weakest losing position
    only when its trend is weak. This frees a slot for better signals.
    """
    if not ENABLE_WEAK_POSITION_ROTATION:
        return False

    positions = get_positions()

    if len(positions) < MAX_OPEN_POSITIONS:
        return False

    weakest_position = None
    weakest_loss_percent = 0
    weakest_score = None

    for position in positions:
        try:
            symbol = position.symbol
            current_price = float(position.current_price)
            avg_entry = float(position.avg_entry_price)

            pnl_percent = (current_price - avg_entry) / avg_entry

            signal = score_symbol(symbol)
            score = signal["score"] if signal else 0

            if pnl_percent < weakest_loss_percent:
                weakest_loss_percent = pnl_percent
                weakest_position = position
                weakest_score = score

        except Exception as e:
            print(f"Could not evaluate weak position: {e}")

    if weakest_position is None:
        return False

    if weakest_loss_percent <= WEAK_POSITION_MIN_LOSS_PERCENT and weakest_score <= WEAK_POSITION_SCORE_EXIT:
        reason = (
            f"weak position rotation: loss {weakest_loss_percent:.2%}, "
            f"score {weakest_score}"
        )

        print(f"Freeing weak slot: selling {weakest_position.symbol} | {reason}")
        place_sell_order(weakest_position, reason)
        notify(
            "Weak Slot Freed",
            f"Sold {weakest_position.symbol}\n{reason}"
        )
        return True

    print(
        f"Max positions reached, but no weak position qualified for rotation. "
        f"Weakest loss: {weakest_loss_percent:.2%}, score: {weakest_score}"
    )

    return False


def is_market_healthy_for_new_buys():
    """
    Blocks new buys when SPY is weak.
    This is a market-regime filter so the bot does not keep buying during broad selloffs.
    """
    if not ENABLE_MARKET_HEALTH_FILTER:
        return True

    try:
        df = get_bars(MARKET_HEALTH_SYMBOL)

        if df is None or len(df) < MARKET_HEALTH_LOOKBACK + 5:
            print("Market health check skipped: not enough SPY data.")
            return True

        df = df.copy()
        df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()

        start_price = float(df["close"].iloc[-MARKET_HEALTH_LOOKBACK])
        current_price = float(df["close"].iloc[-1])
        ema20 = float(df["ema20"].iloc[-1])

        market_return = (current_price - start_price) / start_price

        if market_return < MIN_MARKET_HEALTH_RETURN:
            print(f"No new buys: SPY weak over lookback ({market_return:.2%}).")
            return False

        ema_gap_percent = (current_price - ema20) / ema20

        if REQUIRE_MARKET_ABOVE_EMA20 and ema_gap_percent < -MARKET_EMA_TOLERANCE_PERCENT:
            print(
                f"No new buys: SPY too far below EMA20. "
                f"SPY={current_price:.2f}, EMA20={ema20:.2f}, gap={ema_gap_percent:.2%}"
            )
            return False

        return True

    except Exception as e:
        print(f"Market health check failed: {e}")
        return True


def is_in_buy_time_window():
    """
    Allows new entries only during selected Eastern-time windows.
    The settings are local so missing global variables cannot break the bot.
    """
    enabled = True

    buy_time_windows = [
        (9, 30, 10, 0),
        (13, 0, 14, 0),
        (15, 0, 15, 40),
    ]

    if not enabled:
        return True

    now = datetime.now(ZoneInfo("America/New_York"))
    current_minutes = now.hour * 60 + now.minute

    for start_h, start_m, end_h, end_m in buy_time_windows:
        start_minutes = start_h * 60 + start_m
        end_minutes = end_h * 60 + end_m

        if start_minutes <= current_minutes < end_minutes:
            return True

    return False

def can_open_new_trades_now():
    if not is_in_buy_time_window():
        print("No new buys: outside allowed buy time windows.")
        return False

    """
    Extra safety layer:
    - no new buys after 2 PM
    - no new buys if daily realized P/L is too negative
    - no new buys after too many consecutive losing sells
    - no new buys when market health is weak
    """
    now = datetime.now(ZoneInfo("America/New_York"))

    if not is_market_healthy_for_new_buys():
        return False

    market_bias = get_market_bias_from_intel()

    if market_bias == "bearish":
        print("Warning: market_intel says market bias is bearish, but live market health is still allowed.")

    if now.hour > NO_NEW_BUYS_AFTER_HOUR or (
        now.hour == NO_NEW_BUYS_AFTER_HOUR and now.minute >= NO_NEW_BUYS_AFTER_MINUTE
    ):
        print("No new buys: after allowed buying window.")
        return False

    # Check realized P/L from today's learning journal
    try:
        if os.path.exists(LEARNING_FILE):
            df = pd.read_csv(LEARNING_FILE)

            if not df.empty and "date" in df.columns and "action" in df.columns and "pnl" in df.columns:
                today = now.strftime("%Y-%m-%d")
                sells = df[(df["date"].astype(str) == today) & (df["action"].astype(str).str.upper() == "SELL")].copy()
                sells["pnl"] = pd.to_numeric(sells["pnl"], errors="coerce")
                today_pnl = sells["pnl"].fillna(0).sum()

                if today_pnl <= -MAX_DAILY_DOLLAR_LOSS:
                    print(f"No new buys: daily realized loss limit hit (${today_pnl:.2f}).")
                    notify("Daily Loss Brake", f"No new buys. Realized P/L today: ${today_pnl:.2f}")
                    return False

                recent_sells = sells.dropna(subset=["pnl"]).tail(MAX_CONSECUTIVE_SELL_LOSSES)

                if len(recent_sells) >= MAX_CONSECUTIVE_SELL_LOSSES and (recent_sells["pnl"] < 0).all():
                    print("No new buys: consecutive losing sells brake triggered.")
                    notify("Loss Streak Brake", f"No new buys after {MAX_CONSECUTIVE_SELL_LOSSES} losing sells.")
                    return False

    except Exception as e:
        print(f"Could not check new-trade brakes: {e}")

    return True


def news_watchlist_is_fresh():
    """
    Prevents old headlines from continuing to influence new trades.
    """
    if not os.path.exists(NEWS_WATCHLIST_FILE):
        return False

    try:
        age_seconds = time.time() - os.path.getmtime(NEWS_WATCHLIST_FILE)
        return age_seconds <= NEWS_MAX_AGE_HOURS * 3600
    except Exception:
        return False

def load_news_watchlist():
    if not ENABLE_NEWS_INTEL:
        return []

    if not news_watchlist_is_fresh():
        print("News watchlist is stale or missing; ignoring news priority.")
        return []

    if not os.path.exists(NEWS_WATCHLIST_FILE):
        return []

    try:
        df = pd.read_csv(NEWS_WATCHLIST_FILE)

        if df.empty or "symbol" not in df.columns:
            return []

        if "news_score" in df.columns:
            df["news_score"] = pd.to_numeric(df["news_score"], errors="coerce").fillna(0)
            df = df.sort_values("news_score", ascending=False)

        symbols = (
            df["symbol"]
            .astype(str)
            .str.upper()
            .head(NEWS_PRIORITY_LIMIT)
            .tolist()
        )

        return [s for s in symbols if s and len(s) <= 5]

    except Exception as e:
        print(f"Could not load news watchlist: {e}")
        return []


def get_news_score_for_symbol(symbol):
    if not ENABLE_NEWS_INTEL:
        return 0

    if not news_watchlist_is_fresh():
        return 0

    if not os.path.exists(NEWS_WATCHLIST_FILE):
        return 0

    try:
        df = pd.read_csv(NEWS_WATCHLIST_FILE)

        if df.empty or "symbol" not in df.columns or "news_score" not in df.columns:
            return 0

        match = df[df["symbol"].astype(str).str.upper() == symbol.upper()]

        if match.empty:
            return 0

        return float(match.iloc[0]["news_score"])

    except Exception:
        return 0


def get_market_bias_from_intel():
    if not ENABLE_NEWS_INTEL:
        return "unknown"

    if not os.path.exists(MARKET_REGIME_FILE):
        return "unknown"

    try:
        df = pd.read_csv(MARKET_REGIME_FILE)

        if df.empty or "market_bias" not in df.columns:
            return "unknown"

        return str(df.iloc[0]["market_bias"]).lower()

    except Exception:
        return "unknown"


# =========================
# TRADING
# =========================


JARVIS_CONTROL_FILE = Path(__file__).resolve().parent / "trading_control.json"


def load_jarvis_control():
    default = {
        "new_trades_allowed": False,
        "pause_requested": False,
        "emergency_stop": False,
        "close_all_positions": False
    }

    try:
        if not JARVIS_CONTROL_FILE.exists():
            JARVIS_CONTROL_FILE.write_text(json.dumps(default, indent=2))
            return default

        data = json.loads(JARVIS_CONTROL_FILE.read_text())
        if not isinstance(data, dict):
            return default

        merged = default.copy()
        merged.update(data)
        return merged

    except Exception as e:
        print(f"Jarvis control read error: {e}")
        return default


def jarvis_allows_new_buys():
    control = load_jarvis_control()

    if control.get("emergency_stop"):
        print("Jarvis emergency stop is active. Blocking new BUY orders.")
        return False

    if control.get("pause_requested"):
        print("Jarvis pause is active. Blocking new BUY orders.")
        return False

    if not control.get("new_trades_allowed", True):
        print("Jarvis control disabled new trades. Blocking new BUY orders.")
        return False

    return True


def jarvis_close_all_requested():
    control = load_jarvis_control()
    return bool(control.get("close_all_positions", False))


def clear_jarvis_close_all_request():
    try:
        control = load_jarvis_control()
        control["close_all_positions"] = False
        JARVIS_CONTROL_FILE.write_text(json.dumps(control, indent=2))
    except Exception as e:
        print(f"Jarvis close-all reset error: {e}")


def place_buy_order(signal):
    if signal.get("strategy") in BLOCKED_STRATEGIES_MANUAL:
        print(f"Skipping {signal['symbol']}: manually blocked strategy {signal.get('strategy')}")
        return

    if not can_open_new_trades_now():
        return

    account = get_account_info()
    equity = account["equity"] if USE_REAL_ALPACA_EQUITY else STARTING_BALANCE

    max_dollar_risk = equity * MAX_RISK_PER_TRADE_PERCENT

    if signal["risk_per_share"] <= 0:
        return

    stop_distance_percent = signal["risk_per_share"] / signal["price"]

    if stop_distance_percent > MAX_ALLOWED_STOP_PERCENT:
        print(
            f"Skipping {signal['symbol']}: stop too wide "
            f"{stop_distance_percent:.2%}"
        )
        notify(
            "Trade Skipped",
            f"{signal['symbol']} stop too wide: {stop_distance_percent:.2%}"
        )
        return

    risk_based_qty = max_dollar_risk / signal["risk_per_share"]
    risk_based_trade_value = risk_based_qty * signal["price"]

    max_trade_value_by_account = equity * MAX_TRADE_VALUE_PERCENT

    trade_notional = min(
        risk_based_trade_value,
        max_trade_value_by_account,
        MAX_TRADE_NOTIONAL
    )

    trade_notional = max(trade_notional, MIN_TRADE_NOTIONAL)
    trade_notional = round(trade_notional, 2)

    if trade_notional > account["buying_power"]:
        print("Not enough buying power.")
        return

    order = MarketOrderRequest(
        symbol=signal["symbol"],
        notional=trade_notional,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.DAY,
    )

    trading_client.submit_order(order)

    reason = ", ".join(signal["reasons"])

    log_trade("BUY", signal["symbol"], "notional", trade_notional, reason)
    log_learning_event("BUY", signal, reason)

    buy_message = (
        f"Invested ${trade_notional:.2f} around ${signal['price']:.2f}\n"
        f"Score: {signal['score']}\n"
        f"Strategy: {signal['strategy']}\n"
        f"Stop: ${signal['stop_loss']:.2f}\n"
        f"Target: ${signal['take_profit']:.2f}\n"
        f"Reason: {reason}"
    )

    notify_trade("BUY", signal["symbol"], buy_message, signal=signal)

def place_sell_order(position, reason):
    symbol = position.symbol
    qty = abs(float(position.qty))
    price = float(position.current_price)

    if qty <= 0:
        return

    order = MarketOrderRequest(
        symbol=symbol,
        qty=qty,
        side=OrderSide.SELL,
        time_in_force=TimeInForce.DAY,
    )

    trading_client.submit_order(order)

    pnl = 0

    try:
        pnl = float(position.unrealized_pl)
    except Exception:
        pnl = None

    log_trade("SELL", symbol, qty, price, reason)
    log_learning_event("SELL", position, reason, pnl)

    sell_message = (
        f"Sold {qty} shares around ${price:.2f}\n"
        f"Reason: {reason}\n"
        f"P/L: {pnl}"
    )

    notify_trade("SELL", symbol, sell_message, position=position)


def safe_close_all_positions(reason="safe close-all"):
    """
    Cancels old open orders first, waits, then sells remaining positions.
    Prevents duplicate sell errors where shares are already held by old orders.
    """
    import time

    print("Cancelling open orders first...")
    try:
        trading_client.cancel_orders()
        time.sleep(5)
    except Exception as e:
        print(f"Cancel orders error: {e}")

    positions = get_positions()
    print(f"Remaining positions to close: {len(positions)}")

    for position in positions:
        try:
            place_sell_order(position, reason)
        except Exception as e:
            print(f"Could not close {position.symbol}: {e}")

    notify("Safe Close-All", f"Close-all attempted. Positions found: {len(positions)}")


def sell_all_positions(reason):
    """
    Sells every open position.
    """
    positions = get_positions()

    if not positions:
        print("No positions to sell.")
        return

    for position in positions:
        try:
            place_sell_order(position, reason)
            time.sleep(1)
        except Exception as e:
            print(f"Could not sell {position.symbol}: {e}")
            notify("Sell Error", f"Could not sell {position.symbol}: {e}")


def free_weakest_position_if_needed():
    """
    If max positions are reached, sell the weakest losing position
    only when its trend is weak. This frees a slot for better signals.
    """
    if not ENABLE_WEAK_POSITION_ROTATION:
        return False

    positions = get_positions()

    if len(positions) < MAX_OPEN_POSITIONS:
        return False

    weakest_position = None
    weakest_loss_percent = 0
    weakest_score = None

    for position in positions:
        try:
            symbol = position.symbol
            current_price = float(position.current_price)
            avg_entry = float(position.avg_entry_price)

            pnl_percent = (current_price - avg_entry) / avg_entry

            signal = score_symbol(symbol)
            score = signal["score"] if signal else 0

            if pnl_percent < weakest_loss_percent:
                weakest_loss_percent = pnl_percent
                weakest_position = position
                weakest_score = score

        except Exception as e:
            print(f"Could not evaluate weak position: {e}")

    if weakest_position is None:
        return False

    if weakest_loss_percent <= WEAK_POSITION_MIN_LOSS_PERCENT and weakest_score <= WEAK_POSITION_SCORE_EXIT:
        reason = (
            f"weak position rotation: loss {weakest_loss_percent:.2%}, "
            f"score {weakest_score}"
        )

        print(f"Freeing weak slot: selling {weakest_position.symbol} | {reason}")
        place_sell_order(weakest_position, reason)
        notify(
            "Weak Slot Freed",
            f"Sold {weakest_position.symbol}\n{reason}"
        )
        return True

    print(
        f"Max positions reached, but no weak position qualified for rotation. "
        f"Weakest loss: {weakest_loss_percent:.2%}, score: {weakest_score}"
    )

    return False


def manage_open_positions():
    positions = get_positions()

    for position in positions:
        symbol = position.symbol
        current_price = float(position.current_price)
        avg_entry = float(position.avg_entry_price)

        gain_percent = (current_price - avg_entry) / avg_entry
        loss_percent = (current_price - avg_entry) / avg_entry

        rule = load_position_rule(symbol)

        if rule:
            saved_stop = rule["stop_loss"]
            saved_target = rule["take_profit"]

            if current_price <= saved_stop:
                place_sell_order(position, f"saved stop-loss hit at ${saved_stop:.2f}")
                continue

            if current_price >= saved_target:
                place_sell_order(position, f"saved take-profit hit at ${saved_target:.2f}")
                continue

        # Backup exit rules
        if loss_percent <= -0.005:
            place_sell_order(position, "0.5% backup stop-loss hit")

        elif gain_percent >= 0.02:
            place_sell_order(position, "2% backup take-profit hit")

        else:
            signal = score_symbol(symbol)

            if signal and signal["score"] <= 2:
                place_sell_order(position, "trend weakened")


def find_best_signal():
    results = []

    scan_batch = get_scan_batch() if SCAN_ALL_STOCKS else WATCHLIST
    open_symbols = get_open_symbols()
    learning_rules = load_auto_learning_rules()

    scanned = 0
    skipped_open = 0
    skipped_blocked_symbol = 0
    skipped_blocked_strategy = 0

    for symbol in scan_batch:
        scanned += 1

        if symbol in open_symbols:
            skipped_open += 1
            continue

        if symbol in learning_rules["blocked_symbols"]:
            skipped_blocked_symbol += 1
            continue

        signal = score_symbol(symbol)

        if not signal:
            continue

        strategy = signal.get("strategy", "")

        if strategy in learning_rules["blocked_strategies"]:
            skipped_blocked_strategy += 1
            continue

        # Boost winning strategies/symbols slightly so they rank higher
        learning_bonus = 0

        if strategy in learning_rules["boosted_strategies"]:
            learning_bonus += 1
            signal["reasons"].append("auto-learning boosted strategy")

        if symbol in learning_rules["boosted_symbols"]:
            learning_bonus += 1
            signal["reasons"].append("auto-learning boosted symbol")

        signal["learning_bonus"] = learning_bonus
        signal["adjusted_score"] = signal["score"] + learning_bonus

        results.append(signal)

    print(
        f"Scan summary: scanned={scanned}, candidates={len(results)}, "
        f"already_open_skipped={skipped_open}, "
        f"blocked_symbols_skipped={skipped_blocked_symbol}, "
        f"blocked_strategies_skipped={skipped_blocked_strategy}"
    )

    if not results:
        print("No candidates passed filters and auto-learning rules.")
        return None

    results = sorted(
        results,
        key=lambda x: (x.get("adjusted_score", x["score"]), x["volume_ratio"]),
        reverse=True
    )

    best = results[0]

    print("\nTop signals from this batch:")

    for item in results[:10]:
        print(
            f"{item['symbol']} | Score: {item['score']} | "
            f"Adjusted: {item.get('adjusted_score', item['score'])} | "
            f"Strategy: {item['strategy']} | "
            f"Price: ${item['price']:.2f} | "
            f"VolRatio: {item['volume_ratio']} | "
            f"Stop: ${item['stop_loss']:.2f} | "
            f"Target: ${item['take_profit']:.2f} | "
            f"{', '.join(item['reasons'])}"
        )

    if best.get("adjusted_score", best["score"]) >= MIN_SIGNAL_SCORE:
        print(
            f"Strong signal found: {best['symbol']} "
            f"score {best['score']} adjusted {best.get('adjusted_score', best['score'])}"
        )
        return best

    if TRAINING_MODE and EXPLORATION_MODE and best["score"] >= EXPLORATION_MIN_SCORE:
        print(
            f"TRAINING MODE: taking exploration trade on {best['symbol']} "
            f"with score {best['score']}."
        )
        best["reasons"].append("TRAINING MODE exploration trade")
        best["strategy"] = "exploration_" + best.get("strategy", "mixed_signal")
        return best

    print(
        f"Best signal was {best['symbol']} score {best['score']}, "
        f"adjusted {best.get('adjusted_score', best['score'])}, below threshold."
    )
    return None


# =========================
# REPORTS
# =========================

def generate_learning_report():
    """
    Reads learning_journal.csv and creates a simple learning report.
    """
    if not os.path.exists(LEARNING_FILE):
        print("No learning journal found yet.")
        notify("Learning Report", "No learning journal found yet.")
        return

    try:
        df = pd.read_csv(LEARNING_FILE)

        if df.empty:
            print("Learning journal is empty.")
            notify("Learning Report", "Learning journal is empty.")
            return

        buys = df[df["action"] == "BUY"]
        sells = df[df["action"] == "SELL"]

        total_buys = len(buys)
        total_sells = len(sells)

        total_pnl = 0

        if "pnl" in sells.columns:
            total_pnl = pd.to_numeric(sells["pnl"], errors="coerce").fillna(0).sum()

        strategy_summary = "Not enough strategy data yet."

        if not buys.empty and "strategy" in buys.columns:
            strategy_counts = buys["strategy"].value_counts().head(5)
            strategy_summary = "\n".join(
                [f"{strategy}: {count} buys" for strategy, count in strategy_counts.items()]
            )

        recent_rows = df.tail(5).to_string(index=False)

        report = (
            f"Learning Report\n\n"
            f"Total buys logged: {total_buys}\n"
            f"Total sells logged: {total_sells}\n"
            f"Total exit P/L logged: ${total_pnl:.2f}\n\n"
            f"Most used strategies:\n{strategy_summary}\n\n"
            f"Recent rows:\n{recent_rows}"
        )

        print(report)
        notify("TradeBot Learning Report", report)

    except Exception as e:
        print(f"Could not generate learning report: {e}")
        notify("Learning Report Error", str(e))


# =========================
# MAIN BOT LOOP
# =========================


def handle_end_of_day_close():
    """
    From 3:55 PM until 4:00 PM Eastern:
    repeatedly cancel conflicting orders and submit sells for every
    remaining position. Returns True when the end-of-day window is active.
    """
    now_et = datetime.now(ZoneInfo("America/New_York"))

    close_window_started = (
        now_et.hour > FORCE_SELL_HOUR
        or (
            now_et.hour == FORCE_SELL_HOUR
            and now_et.minute >= FORCE_SELL_MINUTE
        )
    )

    regular_market_finished = now_et.hour >= 16

    if not close_window_started:
        return False

    if regular_market_finished:
        return True

    try:
        positions = get_positions()

        if not positions:
            print("End-of-day check: no positions remain.")
            return True

        print(
            f"End-of-day close: {len(positions)} positions remain. "
            "Submitting close orders..."
        )

        safe_close_all_positions("automatic end-of-day exit")
        time.sleep(10)

        remaining = get_positions()

        if remaining:
            print(
                f"End-of-day retry required: "
                f"{len(remaining)} positions still remain."
            )
        else:
            print("End-of-day close completed. All positions are closed.")

    except Exception as e:
        print(f"End-of-day close error: {e}")

    return True

def should_shutdown_after_market_close():
    """
    Stops the bot after the market closes so caffeinate also exits
    and the Mac is allowed to sleep normally.
    """
    if not AUTO_SHUTDOWN_AFTER_CLOSE:
        return False

    now = datetime.now(ZoneInfo("America/New_York"))

    return (
        now.hour > AUTO_SHUTDOWN_HOUR
        or (
            now.hour == AUTO_SHUTDOWN_HOUR
            and now.minute >= AUTO_SHUTDOWN_MINUTE
        )
    )

def run_bot():
    notify(
        "TradeBot Started",
        "Your Alpaca paper trading bot is running."
    )

    eod_close_attempted_date = None

    while True:
        try:
            now_et = datetime.now(ZoneInfo("America/New_York"))

            eod_window_active = handle_end_of_day_close()

            if eod_window_active and now_et.hour < 16:
                # Retry once per minute until all positions disappear.
                time.sleep(60)
                continue

            force_close_time_reached = (
                now_et.hour > FORCE_SELL_HOUR
                or (
                    now_et.hour == FORCE_SELL_HOUR
                    and now_et.minute >= FORCE_SELL_MINUTE
                )
            )

            if (
                force_close_time_reached
                and eod_close_attempted_date != now_et.date()
            ):
                print("End-of-day close time reached. Closing all positions...")
                safe_close_all_positions("automatic end-of-day exit")
                eod_close_attempted_date = now_et.date()
                time.sleep(10)

            if should_shutdown_after_market_close():
                print("Automatic shutdown time reached. Checking positions before exit...")

                try:
                    positions = get_positions()
                    orders = trading_client.get_orders()

                    if positions:
                        print(f"Warning: {len(positions)} positions remain after market close.")
                        notify(
                            "TradeBot Shutdown Warning",
                            f"Bot is shutting down, but {len(positions)} positions still remain."
                        )

                    if orders:
                        print(f"Warning: {len(orders)} open orders remain after market close.")

                except Exception as e:
                    print(f"Shutdown account check failed: {e}")

                notify(
                    "TradeBot Stopped",
                    "Market is closed. TradeBot shut down automatically."
                )

                print("Market closed. Bot shutting down.")
                break

            if not is_market_hours():
                print("Market closed. Waiting...")
                time.sleep(300)
                continue

            account = get_account_info()
            positions = get_positions()
            daily_pnl = get_daily_pnl()
            today_trades = count_today_trades()

            equity_for_risk = account["equity"] if USE_REAL_ALPACA_EQUITY else STARTING_BALANCE
            max_daily_loss = equity_for_risk * MAX_DAILY_LOSS_PERCENT

            print("\n--- TradeBot Status ---")
            print(f"Equity: ${account['equity']:.2f}")
            print(f"Cash: ${account['cash']:.2f}")
            print(f"Daily P/L estimate: ${daily_pnl:.2f}")
            print(f"Open positions: {len(positions)}")
            print(f"Trades today: {today_trades}")

            if daily_pnl <= -max_daily_loss:
                notify(
                    "TradeBot Paused",
                    f"Daily loss limit hit. P/L: ${daily_pnl:.2f}"
                )
                time.sleep(900)
                continue

            if is_force_sell_time():
                print("Force sell time reached. Closing open positions.")
                sell_all_positions("forced end-of-day exit")
                time.sleep(300)
                continue

            manage_open_positions()

            positions = get_positions()

            if len(positions) >= MAX_OPEN_POSITIONS:
                print("Max open positions reached.")

                freed_slot = free_weakest_position_if_needed()

                if freed_slot:
                    time.sleep(10)
                    positions = get_positions()
                else:
                    time.sleep(60)
                    continue

            if today_trades >= MAX_TRADES_PER_DAY:
                print("Max trades today reached.")
                time.sleep(60)
                continue

            best_signal = find_best_signal()

            if best_signal:
                place_buy_order(best_signal)
            else:
                print("No strong signal found.")

            time.sleep(60)

        except KeyboardInterrupt:
            notify("TradeBot Stopped", "Bot stopped manually.")
            print("Bot stopped.")
            break

        except Exception as e:
            print(f"Bot error: {e}")
            notify("TradeBot Error", str(e))
            time.sleep(60)


def analyze_strategy_performance():
    """
    Pairs BUY and SELL rows from learning_journal.csv and analyzes performance.
    This helps the bot learn which strategies and symbols are working.
    """
    if not os.path.exists(LEARNING_FILE):
        print("No learning journal found yet.")
        notify("Strategy Analyzer", "No learning journal found yet.")
        return

    try:
        df = pd.read_csv(LEARNING_FILE)

        if df.empty:
            print("Learning journal is empty.")
            notify("Strategy Analyzer", "Learning journal is empty.")
            return

        df["date_time"] = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), errors="coerce")
        df = df.sort_values("date_time")

        open_buys = {}
        closed_trades = []

        for _, row in df.iterrows():
            action = str(row.get("action", "")).upper()
            symbol = str(row.get("symbol", ""))

            if not symbol or symbol == "nan":
                continue

            if action == "BUY":
                open_buys.setdefault(symbol, []).append(row)

            elif action == "SELL":
                if symbol in open_buys and open_buys[symbol]:
                    buy = open_buys[symbol].pop(0)

                    pnl = pd.to_numeric(row.get("pnl"), errors="coerce")
                    if pd.isna(pnl):
                        pnl = 0

                    closed_trades.append({
                        "symbol": symbol,
                        "strategy": buy.get("strategy", "unknown"),
                        "buy_time": buy.get("time", ""),
                        "sell_time": row.get("time", ""),
                        "buy_price": buy.get("price", ""),
                        "sell_price": row.get("price", ""),
                        "score": buy.get("score", ""),
                        "volume_ratio": buy.get("volume_ratio", ""),
                        "pnl": float(pnl),
                        "result": "WIN" if float(pnl) > 0 else "LOSS",
                        "exit_reason": row.get("reason", ""),
                    })

        if not closed_trades:
            print("No completed buy/sell pairs found yet.")
            notify("Strategy Analyzer", "No completed buy/sell pairs found yet.")
            return

        trades = pd.DataFrame(closed_trades)
        trades.to_csv("closed_trades_analysis.csv", index=False)

        total_trades = len(trades)
        wins = trades[trades["pnl"] > 0]
        losses = trades[trades["pnl"] <= 0]

        total_pnl = trades["pnl"].sum()
        win_rate = (len(wins) / total_trades) * 100 if total_trades else 0
        avg_win = wins["pnl"].mean() if not wins.empty else 0
        avg_loss = losses["pnl"].mean() if not losses.empty else 0

        strategy_report = []

        for strategy, group in trades.groupby("strategy"):
            strategy_trades = len(group)
            strategy_pnl = group["pnl"].sum()
            strategy_wins = len(group[group["pnl"] > 0])
            strategy_win_rate = (strategy_wins / strategy_trades) * 100 if strategy_trades else 0

            strategy_report.append({
                "strategy": strategy,
                "trades": strategy_trades,
                "wins": strategy_wins,
                "win_rate": round(strategy_win_rate, 2),
                "total_pnl": round(strategy_pnl, 2),
                "avg_pnl": round(group["pnl"].mean(), 2),
            })

        strategy_df = pd.DataFrame(strategy_report).sort_values("total_pnl", ascending=False)
        strategy_df.to_csv("strategy_performance.csv", index=False)

        best_symbols = trades.groupby("symbol")["pnl"].sum().sort_values(ascending=False).head(5)
        worst_symbols = trades.groupby("symbol")["pnl"].sum().sort_values(ascending=True).head(5)

        strategy_text = strategy_df.to_string(index=False)
        best_text = best_symbols.to_string()
        worst_text = worst_symbols.to_string()

        warning = ""
        if total_trades < 30:
            warning = "\n\nWarning: Not enough closed trades yet. Treat this as early data only."

        report = (
            f"Strategy Analyzer Report\n\n"
            f"Closed trades analyzed: {total_trades}\n"
            f"Total P/L: ${total_pnl:.2f}\n"
            f"Win rate: {win_rate:.2f}%\n"
            f"Average win: ${avg_win:.2f}\n"
            f"Average loss: ${avg_loss:.2f}\n\n"
            f"Strategy performance:\n{strategy_text}\n\n"
            f"Best symbols:\n{best_text}\n\n"
            f"Worst symbols:\n{worst_text}"
            f"{warning}"
        )

        print(report)
        notify("TradeBot Strategy Analyzer", report)

    except Exception as e:
        print(f"Strategy analyzer error: {e}")
        notify("Strategy Analyzer Error", str(e))


# =========================
# COMMANDS
# =========================


# =========================
# EARLY COMMAND HANDLER
# =========================
if __name__ == "__main__" and len(sys.argv) > 1:
    command = sys.argv[1].lower()

    if command == "diagnose":
        diagnose_trading_blockers()
        raise SystemExit

    elif command == "rules":
        explain_auto_learning_rules()
        raise SystemExit

    elif command == "report":
        generate_learning_report()
        raise SystemExit

    elif command == "analyze":
        analyze_strategy_performance()
        raise SystemExit

    elif command == "close-all":
        try:
            safe_close_all_positions("manual safe close-all command")
        except NameError:
            sell_all_positions("manual close-all command")
        print("Close-all command sent.")
        raise SystemExit

    elif command == "test-notify":
        notify("TradeBot Test", "Telegram notification test.")
        print("Test notification sent.")
        raise SystemExit


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test-notify":
        notify(
            "TradeBot Test",
            "Notifications are working. Your bot can send alerts."
        )

    elif len(sys.argv) > 1 and sys.argv[1] == "report":
        generate_learning_report()

    elif len(sys.argv) > 1 and sys.argv[1] == "analyze":
        analyze_strategy_performance()

    elif len(sys.argv) > 1 and sys.argv[1] == "rules":
        explain_auto_learning_rules()

    else:
        run_bot()

