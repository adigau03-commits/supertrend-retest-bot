"""Supertrend Retest - Binance USDT-M Futures scanner + PAPER TRADING.
Scans active USDT-M perpetual contracts. Never places real orders.
Paper trades open only on CONFIRMED signals and are tracked in SQLite.
For persistence on Railway, attach a Volume mounted at /data.
"""
import logging
import math
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Tuple

import requests

BASE_URL = "https://fapi.binance.com"
INTERVAL = "1h"
ATR_PERIOD = 10
ST_MULTIPLIER = 3.0
NEAR_PCT = 0.4
TOUCH_PCT = 0.05
SL_ATR_BUFFER = 0.1
RR = 2.0
SCAN_EVERY_SECONDS = 300
MAX_WORKERS = 4
REQUEST_TIMEOUT = 20
UNIVERSE_REFRESH_SECONDS = 6 * 60 * 60
DRY_RUN = True

# Paper-account assumptions. Change only if you want a different test size.
PAPER_NOTIONAL_USDT = 6.0       # position value, not margin; 1x reference
PAPER_FEE_RATE = 0.0005         # assumed taker fee per side (0.05%); actual fee tier varies
DB_PATH = os.getenv("PAPER_DB_PATH", "/data/paper_trading.db")
if not os.path.isdir(os.path.dirname(DB_PATH) or "."):
    DB_PATH = "paper_trading.db"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

_thread_local = threading.local()
_universe_cache: List[str] = []
_universe_loaded_at = 0.0
_seen_signals = set()
_seen_lock = threading.Lock()
_db_lock = threading.Lock()


def db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _db_lock, db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                setup_type TEXT NOT NULL,
                signal_time INTEGER NOT NULL,
                entry REAL NOT NULL,
                sl REAL NOT NULL,
                tp REAL NOT NULL,
                qty REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'OPEN',
                exit_price REAL,
                exit_time INTEGER,
                result TEXT,
                gross_pnl REAL,
                fees REAL,
                net_pnl REAL,
                last_checked_candle INTEGER NOT NULL DEFAULT 0,
                UNIQUE(symbol, side, signal_time)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_paper_status ON paper_trades(status)")
        conn.commit()


def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "SupertrendRetest-Paper/3.0"})
        _thread_local.session = s
    return _thread_local.session


def get_json(path: str, params: Optional[dict] = None):
    url = BASE_URL + path
    for attempt in range(5):
        try:
            response = get_session().get(url, params=params, timeout=REQUEST_TIMEOUT)
            if response.status_code in (418, 429):
                wait = min(60, float(response.headers.get("Retry-After", 2 ** attempt)))
                logging.warning("Binance rate limit (%s); waiting %.1fs", response.status_code, wait)
                time.sleep(wait)
                continue
            response.raise_for_status()
            return response.json()
        except (requests.Timeout, requests.ConnectionError) as exc:
            if attempt == 4:
                raise
            wait = min(20, 2 ** attempt)
            logging.warning("Network error; retrying in %ss: %s", wait, exc)
            time.sleep(wait)
    raise RuntimeError("Binance request failed after retries: " + path)


def get_all_symbols(force: bool = False) -> List[str]:
    global _universe_cache, _universe_loaded_at
    now = time.time()
    if _universe_cache and not force and now - _universe_loaded_at < UNIVERSE_REFRESH_SECONDS:
        return list(_universe_cache)
    info = get_json("/fapi/v1/exchangeInfo")
    eligible = [
        item["symbol"] for item in info.get("symbols", [])
        if item.get("quoteAsset") == "USDT"
        and item.get("contractType") == "PERPETUAL"
        and item.get("status") == "TRADING"
        and item.get("symbol")
    ]
    _universe_cache = sorted(set(eligible))
    _universe_loaded_at = now
    return list(_universe_cache)


def get_closed_candles(symbol: str) -> List[dict]:
    raw = get_json("/fapi/v1/klines", {"symbol": symbol, "interval": INTERVAL, "limit": 150})
    candles = [{"t": int(k[0]), "o": float(k[1]), "h": float(k[2]),
                "l": float(k[3]), "c": float(k[4])} for k in raw]
    return candles[:-1]  # ignore the still-forming candle


def calculate_supertrend(candles: List[dict]) -> Tuple[list, list, list]:
    n = len(candles)
    tr = [0.0] * n
    atr = [float("nan")] * n
    st = [float("nan")] * n
    direction = [0] * n
    upper = [float("nan")] * n
    lower = [float("nan")] * n
    for i, c in enumerate(candles):
        pc = candles[i - 1]["c"] if i else c["c"]
        tr[i] = max(c["h"] - c["l"], abs(c["h"] - pc), abs(c["l"] - pc))
    total = 0.0
    for i in range(n):
        if i < ATR_PERIOD - 1:
            total += tr[i]
            continue
        if i == ATR_PERIOD - 1:
            total += tr[i]
            atr[i] = total / ATR_PERIOD
        else:
            atr[i] = (atr[i - 1] * (ATR_PERIOD - 1) + tr[i]) / ATR_PERIOD
    for i in range(ATR_PERIOD - 1, n):
        hl2 = (candles[i]["h"] + candles[i]["l"]) / 2
        up = hl2 - ST_MULTIPLIER * atr[i]
        down = hl2 + ST_MULTIPLIER * atr[i]
        if i > ATR_PERIOD - 1:
            if candles[i - 1]["c"] > upper[i - 1]:
                up = max(up, upper[i - 1])
            if candles[i - 1]["c"] < lower[i - 1]:
                down = min(down, lower[i - 1])
            direction[i] = direction[i - 1]
            if direction[i] == -1 and candles[i]["c"] > lower[i - 1]:
                direction[i] = 1
            elif direction[i] == 1 and candles[i]["c"] < upper[i - 1]:
                direction[i] = -1
        else:
            direction[i] = 1
        upper[i], lower[i] = up, down
        st[i] = up if direction[i] == 1 else down
    return st, direction, atr


def classify(side: str, candle: dict, st_line: float):
    if side == "SHORT":
        if candle["c"] <= candle["o"]:
            return None
        if candle["h"] > st_line:
            return "SWEEP", (candle["h"] - st_line) / st_line * 100
        distance = (st_line - candle["h"]) / st_line * 100
    else:
        if candle["c"] >= candle["o"]:
            return None
        if candle["l"] < st_line:
            return "SWEEP", (st_line - candle["l"]) / st_line * 100
        distance = (candle["l"] - st_line) / st_line * 100
    if distance <= TOUCH_PCT:
        return "TOUCH", distance
    if distance <= NEAR_PCT:
        return "NEAR", distance
    return None


def find_setup(candles: List[dict]):
    if len(candles) < ATR_PERIOD + 3:
        return None
    st, direction, atr = calculate_supertrend(candles)
    last = len(candles) - 1
    if not direction[last]:
        return None
    for i in range(max(ATR_PERIOD + 1, last - 3), last + 1):
        if not direction[i] or direction[i - 1] != direction[i]:
            continue
        side = "SHORT" if direction[i] == -1 else "LONG"
        retest = classify(side, candles[i], st[i])
        if not retest:
            continue
        retest_type, distance = retest
        if i == last:
            entry = candles[i]["c"]
            sl = (max(candles[i]["h"], st[i]) + SL_ATR_BUFFER * atr[i]
                  if side == "SHORT" else
                  min(candles[i]["l"], st[i]) - SL_ATR_BUFFER * atr[i])
            risk = (sl - entry) if side == "SHORT" else (entry - sl)
            if risk <= 0:
                continue
            tp = entry - RR * risk if side == "SHORT" else entry + RR * risk
            return {"status": "PENDING", "side": side, "type": retest_type,
                    "distance_pct": distance, "entry": entry, "sl": sl, "tp": tp,
                    "candle_time": candles[i]["t"]}
        if i + 1 <= last and direction[i + 1] == direction[i]:
            confirm = candles[i + 1]
            confirmed = ((confirm["c"] < confirm["o"] and confirm["c"] < candles[i]["l"])
                         if side == "SHORT" else
                         (confirm["c"] > confirm["o"] and confirm["c"] > candles[i]["h"]))
            if not confirmed or i + 1 < last - 1:
                continue
            entry = confirm["c"]
            sl = (max(candles[i]["h"], confirm["h"], st[i]) + SL_ATR_BUFFER * atr[i + 1]
                  if side == "SHORT" else
                  min(candles[i]["l"], confirm["l"], st[i]) - SL_ATR_BUFFER * atr[i + 1])
            risk = (sl - entry) if side == "SHORT" else (entry - sl)
            if risk <= 0:
                continue
            tp = entry - RR * risk if side == "SHORT" else entry + RR * risk
            return {"status": "CONFIRMED", "side": side, "type": retest_type,
                    "distance_pct": distance, "entry": entry, "sl": sl, "tp": tp,
                    "candle_time": confirm["t"]}
    return None


def log_setup(symbol: str, setup: dict):
    key = (symbol, setup["side"], setup["status"], setup["type"], setup["candle_time"])
    with _seen_lock:
        if key in _seen_signals:
            return
        _seen_signals.add(key)
        if len(_seen_signals) > 10000:
            _seen_signals.clear()
            _seen_signals.add(key)
    logging.info("SIGNAL FOUND: %s | %s | %s | %s",
                 symbol, setup["side"], setup["type"], setup["status"])
    logging.info("entry=%.10g | stop_loss=%.10g | take_profit=%.10g | RR=1:%.1f",
                 setup["entry"], setup["sl"], setup["tp"], RR)
    logging.info("DRY RUN: no real order placed.")


def open_paper_trade(symbol: str, setup: dict):
    if setup["status"] != "CONFIRMED":
        return
    qty = PAPER_NOTIONAL_USDT / setup["entry"]
    with _db_lock, db() as conn:
        cur = conn.execute("""
            INSERT OR IGNORE INTO paper_trades
            (symbol, side, setup_type, signal_time, entry, sl, tp, qty, last_checked_candle)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (symbol, setup["side"], setup["type"], setup["candle_time"],
              setup["entry"], setup["sl"], setup["tp"], qty, setup["candle_time"]))
        if cur.rowcount:
            logging.info("PAPER OPEN: %s %s | entry=%.10g SL=%.10g TP=%.10g | notional=%.2f USDT",
                         symbol, setup["side"], setup["entry"], setup["sl"], setup["tp"],
                         PAPER_NOTIONAL_USDT)


def update_paper_trades(symbol: str, candles: List[dict]):
    if not candles:
        return
    latest = candles[-1]
    with _db_lock, db() as conn:
        rows = conn.execute(
            "SELECT * FROM paper_trades WHERE status='OPEN' AND symbol=?", (symbol,)
        ).fetchall()
        for trade in rows:
            if latest["t"] <= trade["last_checked_candle"]:
                continue
            side = trade["side"]
            if side == "LONG":
                sl_hit = latest["l"] <= trade["sl"]
                tp_hit = latest["h"] >= trade["tp"]
            else:
                sl_hit = latest["h"] >= trade["sl"]
                tp_hit = latest["l"] <= trade["tp"]
            # If both levels occur inside one 1H candle, assume SL first (conservative).
            if not sl_hit and not tp_hit:
                conn.execute("UPDATE paper_trades SET last_checked_candle=? WHERE id=?",
                             (latest["t"], trade["id"]))
                continue
            result = "SL" if sl_hit else "TP"
            exit_price = trade["sl"] if sl_hit else trade["tp"]
            direction = 1 if side == "LONG" else -1
            gross = (exit_price - trade["entry"]) * trade["qty"] * direction
            fees = PAPER_NOTIONAL_USDT * PAPER_FEE_RATE + trade["qty"] * exit_price * PAPER_FEE_RATE
            net = gross - fees
            conn.execute("""
                UPDATE paper_trades SET status='CLOSED', exit_price=?, exit_time=?,
                result=?, gross_pnl=?, fees=?, net_pnl=?, last_checked_candle=? WHERE id=?
            """, (exit_price, latest["t"], result, gross, fees, net, latest["t"], trade["id"]))
            logging.info("PAPER CLOSED: %s %s | %s | net P&L=%+.4f USDT",
                         symbol, side, result, net)
        conn.commit()


def paper_report():
    with _db_lock, db() as conn:
        row = conn.execute("""
            SELECT COUNT(*) total,
                   SUM(CASE WHEN status='OPEN' THEN 1 ELSE 0 END) open_count,
                   SUM(CASE WHEN result='TP' THEN 1 ELSE 0 END) wins,
                   SUM(CASE WHEN result='SL' THEN 1 ELSE 0 END) losses,
                   COALESCE(SUM(net_pnl),0) net_pnl,
                   COALESCE(SUM(fees),0) fees
            FROM paper_trades
        """).fetchone()
        closed = (row["wins"] or 0) + (row["losses"] or 0)
        win_rate = (row["wins"] or 0) / closed * 100 if closed else 0
        logging.info("PAPER REPORT | total=%s | open=%s | TP=%s | SL=%s | win_rate=%.1f%% | net_P&L=%+.4f USDT | fees=%.4f",
                     row["total"] or 0, row["open_count"] or 0, row["wins"] or 0,
                     row["losses"] or 0, win_rate, row["net_pnl"], row["fees"])
        return row


def scan_one(symbol: str):
    candles = get_closed_candles(symbol)
    update_paper_trades(symbol, candles)
    setup = find_setup(candles)
    if setup:
        log_setup(symbol, setup)
        open_paper_trade(symbol, setup)
    return setup is not None


def scan_once():
    symbols = get_all_symbols()
    total = len(symbols)
    logging.info("SUPERTREND RETEST BOT | %s | Direction=LONG+SHORT | DRY RUN / PAPER ONLY", INTERVAL)
    logging.info("Total eligible USDT-M perpetual coins: %s | RR=1:%.1f", total, RR)
    completed = 0
    found = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(scan_one, symbol): symbol for symbol in symbols}
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                if future.result():
                    found += 1
            except requests.RequestException as exc:
                logging.warning("%s API/network error: %s", symbol, exc)
            except Exception:
                logging.exception("%s scan error", symbol)
            completed += 1
            if completed % 10 == 0 or completed == total:
                logging.info("Scanned %s/%s coins", completed, total)
    logging.info("Scan complete. Setups found this scan: %s", found)
    paper_report()


def main():
    init_db()
    logging.info("Starting scanner in DRY RUN + PAPER TRADING mode. Real orders are impossible.")
    logging.info("Settings: all active USDT-M perpetuals | 1H | LONG+SHORT | ATR=10 | Multiplier=3 | Near=0.4%% | Touch=0.05%% | SL buffer=0.1 ATR | RR=1:2")
    logging.info("Paper assumptions: notional=%.2f USDT | leverage reference=1x | assumed fee=%.3f%% per side | DB=%s",
                 PAPER_NOTIONAL_USDT, PAPER_FEE_RATE * 100, DB_PATH)
    while True:
        started = time.time()
        try:
            scan_once()
        except requests.RequestException as exc:
            logging.error("Scan failed: %s", exc)
        except Exception:
            logging.exception("Unexpected scan failure")
        elapsed = time.time() - started
        wait = max(5, SCAN_EVERY_SECONDS - int(elapsed))
        logging.info("Next scan in %s seconds.", wait)
        time.sleep(wait)


if __name__ == "__main__":
    main()
