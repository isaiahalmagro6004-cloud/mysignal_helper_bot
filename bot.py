"""
Indicator Signal Bot (Telegram) - Up / Down lean from 4 indicators.

How it works: four indicators each vote UP (+1), DOWN (-1) or neutral (0).
The votes are added up. If at least 2 more votes point one way, the bot
shows that direction. This is a rule-based reading of PAST price action.
It is NOT a prediction, and the bot never shows a made-up "confidence %".
The /stats button backtests the exact same rule so you can see its real
hit rate against the break-even rate.

Data is real market data (Yahoo Finance). A broker's own prices, and
especially its "OTC" prices, can differ from it.
"""
import asyncio
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
import yfinance as yf
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import (Application, CallbackQueryHandler, CommandHandler,
                          ContextTypes)

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
PAYOUT = float(os.environ.get("PAYOUT", "0.90"))  # 0.90 = broker pays 90%

PAIRS = {
    "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X", "USDCAD": "USDCAD=X", "EURJPY": "EURJPY=X",
}
# expiry -> (candle size, history to download). Expiry = one candle.
EXPIRIES = {"1m": ("1m", "5d"), "5m": ("5m", "55d"), "15m": ("15m", "55d")}

LINE = "━━━━━━━━━━━━━━━━"
WARN = ("⚠️ <i>Not a prediction. Indicators describe the past and short "
        "expiries are close to coin flips. Never risk money you can't lose.</i>")


# ------------------------------------------------------------- data
_cache: dict = {}


def fetch(symbol: str, interval: str, period: str) -> pd.DataFrame:
    key = (symbol, interval)
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < 45:
        return hit[1]
    df = yf.download(symbol, period=period, interval=interval,
                     progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    _cache[key] = (time.time(), df)
    return df


# ------------------------------------------------------- indicators
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def true_range(df):
    p = df["Close"].shift()
    return pd.concat([df["High"] - df["Low"], (df["High"] - p).abs(),
                      (df["Low"] - p).abs()], axis=1).max(axis=1)


def adx(df, n=14):
    up, dn = df["High"].diff(), -df["Low"].diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    a = true_range(df).ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * mdm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def build_votes(df):
    """Return (votes dataframe incl. 'score', rsi series, adx series)."""
    c = df["Close"]
    v = pd.DataFrame(index=df.index)
    v["ema"] = np.where(ema(c, 9) > ema(c, 21), 1, -1)
    r = rsi(c)
    v["rsi"] = np.select([r < 30, r > 70], [1, -1], 0)  # oversold=UP
    macd = ema(c, 12) - ema(c, 26)
    v["macd"] = np.where(macd - ema(macd, 9) > 0, 1, -1)
    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    pb = (c - (ma - 2 * sd)) / (4 * sd)
    v["bb"] = np.select([pb < 0.05, pb > 0.95], [1, -1], 0)
    v["score"] = v.sum(axis=1)
    return v, r, adx(df)


# ---------------------------------------------------------- views
def arrow(x):
    return "▲ up" if x > 0 else "▼ down" if x < 0 else "● neutral"


def meter(score):
    dot = "🟢" if score > 0 else "🔴" if score < 0 else "⚪"
    return "".join(dot if i == score + 4 else "▫️" for i in range(9))


def signal_text(name, exp):
    interval, period = EXPIRIES[exp]
    df = fetch(PAIRS[name], interval, period).iloc[:-1]  # drop open candle
    if len(df) < 60:
        return None
    v, r, a = build_votes(df)
    row = v.iloc[-1]
    score = int(row["score"])
    if score >= 2:
        head, side = "🟢 <b>UP</b>", 1
    elif score <= -2:
        head, side = "🔴 <b>DOWN</b>", -1
    else:
        head, side = "⚪ <b>NO CLEAR LEAN</b>", 0
    agree = int(sum(row[k] == side for k in ("ema", "rsi", "macd", "bb"))) if side else 0
    adx_v = float(a.iloc[-1])
    adx_note = ("trending" if adx_v >= 25 else
                "ranging" if adx_v < 20 else "developing")
    rsi_v = float(r.iloc[-1])
    t = df.index[-1].strftime("%H:%M")
    agree_line = f"Indicators agreeing: <b>{agree} of 4</b>\n" if side else ""
    return (
        f"📡 <b>{name}</b>  ·  ⏱ {exp} expiry\n{LINE}\n"
        f"Lean: {head}\n{agree_line}"
        f"DOWN ◀ {meter(score)} ▶ UP\n{LINE}\n"
        f"<code>EMA 9/21   {arrow(row['ema'])}</code>\n"
        f"<code>RSI 14     {rsi_v:5.1f} · {arrow(row['rsi'])}</code>\n"
        f"<code>MACD       {arrow(row['macd'])}</code>\n"
        f"<code>Bollinger  {arrow(row['bb'])}</code>\n"
        f"<code>ADX 14     {adx_v:5.1f} · {adx_note}</code>\n{LINE}\n"
        f"Price <code>{df['Close'].iloc[-1]:.5f}</code> (candle {t} UTC)\n\n"
        f"Tap 📊 Stats to see how this rule actually performed.\n{WARN}"
    )


def stats_text(name, exp):
    interval, period = EXPIRIES[exp]
    df = fetch(PAIRS[name], interval, period).iloc[:-1]
    if len(df) < 150:
        return None
    v, _, _ = build_votes(df)
    c = df["Close"]
    nxt = c.shift(-1)  # expiry = one candle ahead
    mask = (v["score"].abs() >= 2) & nxt.notna() & (np.arange(len(df)) >= 30)
    sig = np.sign(v.loc[mask, "score"])
    move = np.sign((nxt - c)[mask])
    ok = move != 0
    n = int(ok.sum())
    if n < 20:
        return "Not enough signals in the data to measure."
    wins = int((sig[ok] == move[ok]).sum())
    hit = wins / n
    ci = 1.96 * math.sqrt(hit * (1 - hit) / n)
    be = 1 / (1 + PAYOUT)
    ev = hit * PAYOUT - (1 - hit)
    verdict = ("✅ above break-even (could still be luck, see the range)"
               if hit - ci > be else
               "❌ below break-even: this rule loses money on average"
               if hit + ci < be else
               "🟡 statistically indistinguishable from break-even")
    return (
        f"📊 <b>Backtest · {name} · {exp}</b>\n{LINE}\n"
        f"Same rule, past data (~{len(df)} candles)\n"
        f"Signals tested: <b>{n}</b>\n"
        f"Hit rate: <b>{hit*100:.1f}%</b>  (±{ci*100:.1f}%)\n"
        f"Break-even at {PAYOUT*100:.0f}% payout: <b>{be*100:.1f}%</b>\n"
        f"Avg result per $1 staked: <b>{ev:+.3f}</b>\n{LINE}\n"
        f"{verdict}\n\n"
        f"<i>Uses real-market candles; broker prices and OTC feeds "
        f"differ, and spreads/slippage aren't included. A past result "
        f"doesn't promise a future one.</i>"
    )


# --------------------------------------------------------- buttons
def btn(label, data):
    return InlineKeyboardButton(label, callback_data=data)


def main_kb():
    names = list(PAIRS)
    rows = [[btn(n, f"p:{n}") for n in names[i:i + 3]]
            for i in range(0, len(names), 3)]
    return InlineKeyboardMarkup(rows)


def expiry_kb(name):
    return InlineKeyboardMarkup([
        [btn(f"⏱ {e}", f"g:{name}:{e}") for e in EXPIRIES],
        [btn("⬅️ Back", "m")]])


def signal_kb(name, exp):
    return InlineKeyboardMarkup([
        [btn("🔄 Refresh", f"g:{name}:{exp}"), btn("📊 Stats", f"s:{name}:{exp}")],
        [btn("⏱ Expiry", f"p:{name}"), btn("🏠 Menu", "m")]])


def stats_kb(name, exp):
    return InlineKeyboardMarkup([
        [btn("⬅️ Signal", f"g:{name}:{exp}"), btn("🏠 Menu", "m")]])


MENU = ("🤖 <b>Indicator Signal Bot</b>\n"
        "Pick a pair. You'll get an UP / DOWN lean from RSI, EMA, MACD "
        "and Bollinger Bands, plus a backtest of how that rule really did.\n\n"
        + WARN)


# -------------------------------------------------------- handlers
async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(MENU, parse_mode=ParseMode.HTML,
                                    reply_markup=main_kb())


async def on_button(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    parts = q.data.split(":")
    kind = parts[0]
    try:
        if kind == "m":
            text, kb = MENU, main_kb()
        elif kind == "p":
            text, kb = f"<b>{parts[1]}</b>\nChoose your expiry:", expiry_kb(parts[1])
        else:
            name, exp = parts[1], parts[2]
            fn = signal_text if kind == "g" else stats_text
            text = await asyncio.to_thread(fn, name, exp)
            kb = signal_kb(name, exp) if kind == "g" else stats_kb(name, exp)
            if text is None:
                text = "No data right now (market may be closed). Try later."
    except Exception as e:  # network / data errors
        text, kb = f"Couldn't get data: {e}", main_kb()
    try:
        await q.edit_message_text(text, parse_mode=ParseMode.HTML, reply_markup=kb)
    except BadRequest:
        pass  # message unchanged


# ---------------------------------------------- health page (Render)
class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(b"ok")

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


def start_health_server():
    port = int(os.environ.get("PORT", "10000"))
    srv = HTTPServer(("0.0.0.0", port), Health)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


def main():
    if not TOKEN:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN first (get one from @BotFather).")
    start_health_server()
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler(["start", "menu"], start))
    app.add_handler(CallbackQueryHandler(on_button))
    app.run_polling()


if __name__ == "__main__":
    main()
