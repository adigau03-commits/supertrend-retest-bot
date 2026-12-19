import time
import requests
from datetime import datetime, timezone

# ================= SETTINGS =================

BASE_URL = "https://fapi.binance.com"

TIMEFRAME = "1h"
TOP_COINS = 100
CANDLE_LIMIT = 150
SCAN_INTERVAL = 300

ATR_PERIOD = 10
ST_MULTIPLIER = 3.0

TOUCH_PCT = 0.05
NEAR_PCT = 0.40
SL_ATR_BUFFER = 0.1

RR_RATIO = 2.0

LONG_ONLY = True
DRY_RUN = True

# =============================================

session = requests.Session()
session.headers.update({"User-Agent": "Supertrend-Retest-Bot"})


def get_json(url, params=None):
    response = session.get(url, params=params, timeout=20)
    response.raise_for_status()
    return response.json()


def get_top_coins():
    info = get_json(BASE_URL + "/fapi/v1/exchangeInfo")
    tickers = get_json(BASE_URL + "/fapi/v1/ticker/24hr")

    volumes = {
        t["symbol"]: float(t["quoteVolume"])
        for t in tickers
    }

    symbols = []

    for item in info["symbols"]:
        symbol = item["symbol"]

        if (
            item["status"] == "TRADING"
            and item["contractType"] == "PERPETUAL"
            and item["quoteAsset"] == "USDT"
            and symbol in volumes
        ):
            symbols.append((symbol, volumes[symbol]))

    symbols.sort(key=lambda x: x[1], reverse=True)

    return [x[0] for x in symbols[:TOP_COINS]]


def get_candles(symbol):
    data = get_json(
        BASE_URL + "/fapi/v1/klines",
        {
            "symbol": symbol,
            "interval": TIMEFRAME,
            "limit": CANDLE_LIMIT
        }
    )

    # Remove currently forming candle
    data = data[:-1]

    candles = []

    for row in data:
        candles.append({
            "time": int(row[0]),
            "open": float(row[1]),
            "high": float(row[2]),
            "low": float(row[3]),
            "close": float(row[4])
        })

    return candles


def calculate_supertrend(candles):
    count = len(candles)

    if count < ATR_PERIOD + 5:
        return None

    high = [c["high"] for c in candles]
    low = [c["low"] for c in candles]
    close = [c["close"] for c in candles]

    tr = [0.0] * count

    for i in range(1, count):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1])
        )

    atr = [None] * count

    atr[ATR_PERIOD] = sum(
        tr[1:ATR_PERIOD + 1]
    ) / ATR_PERIOD

    for i in range(ATR_PERIOD + 1, count):
        atr[i] = (
            atr[i - 1] * (ATR_PERIOD - 1) + tr[i]
        ) / ATR_PERIOD

    upper = [None] * count
    lower = [None] * count
    st = [None] * count
    direction = [None] * count

    for i in range(ATR_PERIOD, count):
        if atr[i] is None:
            continue

        mid = (high[i] + low[i]) / 2

        basic_upper = mid + ST_MULTIPLIER * atr[i]
        basic_lower = mid - ST_MULTIPLIER * atr[i]

        if i == ATR_PERIOD:
            upper[i] = basic_upper
            lower[i] = basic_lower
            direction[i] = 1
            st[i] = lower[i]
            continue

        upper[i] = (
            min(basic_upper, upper[i - 1])
            if close[i - 1] <= upper[i - 1]
            else basic_upper
        )

        lower[i] = (
            max(basic_lower, lower[i - 1])
            if close[i - 1] >= lower[i - 1]
            else basic_lower
        )

        if direction[i - 1] == -1:
            direction[i] = (
                1 if close[i] > upper[i - 1] else -1
            )
        else:
            direction[i] = (
                -1 if close[i] < lower[i - 1] else 1
            )

        st[i] = lower[i] if direction[i] == 1 else upper[i]

    return {
        "atr": atr,
        "st": st,
        "direction": direction
    }


def check_setup(symbol, candles):
    result = calculate_supertrend(candles)

    if result is None:
        return None

    atr = result["atr"]
    st = result["st"]
    direction = result["direction"]

    n = len(candles)

    # First check: latest closed candle is a retest
    retest_index = n - 1
    confirmation_index = None

    retest = candles[retest_index]

    if (
        direction[retest_index] != 1
        or direction[retest_index - 1] != 1
        or retest["close"] >= retest["open"]
    ):
        # Check previous candle as retest
        retest_index = n - 2
        confirmation_index = n - 1
        retest = candles[retest_index]

        if (
            direction[retest_index] != 1
            or direction[retest_index - 1] != 1
            or direction[confirmation_index] != 1
            or retest["close"] >= retest["open"]
        ):
            return None

        confirmation = candles[confirmation_index]

        if not (
            confirmation["close"] > confirmation["open"]
            and confirmation["close"] > retest["high"]
        ):
            return None

    retest_st = st[retest_index]
    retest_atr = atr[retest_index]

    if retest_st is None or retest_atr is None:
        return None

    distance = abs(retest["low"] - retest_st) / retest_st * 100

    if retest["low"] < retest_st:
        setup_type = "SWEEP"
    elif distance <= TOUCH_PCT:
        setup_type = "TOUCH"
    elif distance <= NEAR_PCT:
        setup_type = "NEAR"
    else:
        return None

    if confirmation_index is None:
        entry = retest["close"]

        stop_loss = (
            min(retest["low"], retest_st)
            - SL_ATR_BUFFER * retest_atr
        )

        status = "PENDING"
        signal_time = retest["time"]

    else:
        confirmation = candles[confirmation_index]
        confirmation_atr = atr[confirmation_index]

        entry = confirmation["close"]

        stop_loss = (
            min(
                retest["low"],
                confirmation["low"],
                retest_st
            )
            - SL_ATR_BUFFER * confirmation_atr
        )

        status = "CONFIRMED"
        signal_time = confirmation["time"]

    risk = entry - stop_loss

    if risk <= 0:
        return None

    take_profit = entry + (risk * RR_RATIO)

    return {
        "symbol": symbol,
        "side": "LONG",
        "setup": setup_type,
        "status": status,
        "entry": round(entry, 8),
        "stop_loss": round(stop_loss, 8),
        "take_profit": round(take_profit, 8),
        "risk_reward": "1:2",
        "time": datetime.fromtimestamp(
            signal_time / 1000,
            timezone.utc
        ).strftime("%Y-%m-%d %H:%M UTC")
    }


def scan():
    print("\n====================================")
    print("SUPERTREND RETEST BOT - DRY RUN")
    print("Time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("====================================")

    try:
        symbols = get_top_coins()
        print("Total coins:", len(symbols))

    except Exception as e:
        print("Coin list error:", e)
        return

    for index, symbol in enumerate(symbols, 1):
        try:
            candles = get_candles(symbol)

            signal = check_setup(symbol, candles)

            if signal:
                print("\nSIGNAL FOUND:")
                for key, value in signal.items():
                    print(f"{key}: {value}")

                print("DRY RUN: No real order placed.")

            if index % 10 == 0:
                print(f"Scanned {index}/{len(symbols)} coins")

            time.sleep(0.15)

        except Exception as e:
            print(f"{symbol} error: {e}")
            time.sleep(1)


if __name__ == "__main__":
    print("Bot started successfully.")
    print("Mode: DRY RUN - NO REAL TRADES")
    print("Strategy: Supertrend Retest")
    print("Timeframe: 1H")
    print("Direction: LONG ONLY")
    print("Risk Reward: 1:2")

    while True:
        scan()
        print(f"\nNext scan in {SCAN_INTERVAL} seconds.")
        time.sleep(SCAN_INTERVAL)
