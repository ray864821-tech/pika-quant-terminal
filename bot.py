import io
import json
import math
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

STATE_PATH = "data/state.json"
NY_TZ = ZoneInfo("America/New_York")
HK_TZ = ZoneInfo("Asia/Hong_Kong")

UNIVERSE = {
    "NVDA": {"type": "stock", "spread_bps": 4.0},
    "MSFT": {"type": "stock", "spread_bps": 3.0},
    "META": {"type": "stock", "spread_bps": 4.0},
    "AMD": {"type": "stock", "spread_bps": 5.0},
    "TSLA": {"type": "stock", "spread_bps": 5.0},
    "QQQ": {"type": "etf", "spread_bps": 2.0},
    "SPY": {"type": "etf", "spread_bps": 2.0},
    "GLD": {"type": "etf", "spread_bps": 2.5},
}

MAX_POSITION_WEIGHT = 0.25
MAX_LEVERAGE = 1.80
IDLE_CASH_APY = 0.040
MARGIN_APY = 0.068
SHORT_BORROW_APY = 0.015
US_DIV_TAX_RATE = 0.30


def load_state():
    with open(STATE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state):
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def is_us_market_open(now_ny):
    if now_ny.weekday() >= 5:
        return False
    mins = now_ny.hour * 60 + now_ny.minute
    return (9 * 60 + 30) <= mins <= (16 * 60)


def calc_futu_fees(side, qty, price):
    qty = abs(int(qty))
    notional = qty * price
    commission = max(0.99, min(0.0049 * qty, notional * 0.005))
    platform_fee = max(1.00, min(0.005 * qty, notional * 0.005))
    settlement = 0.003 * qty
    sec_fee = 0.0
    taf_fee = 0.0
    if side in ("SELL", "SHORT"):
        sec_fee = max(0.01, notional * 0.0000278)
        taf_fee = min(8.30, max(0.01, 0.000166 * qty))
    reg_total = settlement + sec_fee + taf_fee
    return {
        "commission": round(commission, 4),
        "platformFee": round(platform_fee, 4),
        "regulatoryAndSettlement": round(reg_total, 4),
        "totalFee": round(commission + platform_fee + reg_total, 4),
    }


def calc_execution_price(sym, side, mark_price, atr_val):
    spread_rate = UNIVERSE[sym]["spread_bps"] / 10000.0
    vol_ratio = (atr_val / mark_price) if mark_price > 0 else 0.01
    slippage_rate = min(0.0008, max(0.0002, vol_ratio * 0.03))
    half_spread = spread_rate / 2.0
    friction_rate = half_spread + slippage_rate
    if side in ("BUY", "COVER"):
        exec_price = mark_price * (1.0 + friction_rate)
    else:
        exec_price = mark_price * (1.0 - friction_rate)
    return round(exec_price, 4), round(friction_rate, 6)


def fetch_stooq_df(sym):
    url = f"https://stooq.com/q/d/l/?s={sym.lower()}.us&i=d"
    resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    if df is None or df.empty or "Close" not in df.columns:
        return None
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"]).sort_values("Date")
    df = df.set_index("Date")
    if "Volume" not in df.columns:
        df["Volume"] = 0
    return df.tail(160)


def fetch_symbol_df(sym):
    try:
        tk = yf.Ticker(sym)
        df = tk.history(period="60d", interval="1h", auto_adjust=False)
        if df is not None and len(df) >= 55:
            return df, "yfinance-1h", tk
    except Exception as e:
        print(f"[WARN] yfinance 1h failed for {sym}: {e}")

    try:
        tk = yf.Ticker(sym)
        df = tk.history(period="9mo", interval="1d", auto_adjust=False)
        if df is not None and len(df) >= 55:
            return df, "yfinance-1d", tk
    except Exception as e:
        print(f"[WARN] yfinance 1d failed for {sym}: {e}")

    try:
        df = fetch_stooq_df(sym)
        if df is not None and len(df) >= 55:
            return df, "stooq-1d", None
    except Exception as e:
        print(f"[WARN] stooq failed for {sym}: {e}")

    return None, None, None


def fetch_market_data():
    quotes = {}
    candles = {}
    indicators = {}
    dividends_map = {}
    sources = set()

    for sym in UNIVERSE:
        df, src, tk = fetch_symbol_df(sym)
        if df is None:
            print(f"[WARN] No data for {sym}")
            continue

        sources.add(src)
        df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
        close = df["Close"].astype(float)
        high = df["High"].astype(float)
        low = df["Low"].astype(float)
        vol = df["Volume"].fillna(0).astype(float) if "Volume" in df.columns else pd.Series(0.0, index=df.index)

        ema20 = close.ewm(span=20, adjust=False).mean()
        ema50 = close.ewm(span=50, adjust=False).mean()

        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rs = gain / loss.replace(0, float("nan"))
        rsi14 = (100 - (100 / (1 + rs))).fillna(50.0)

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        macd_sig = macd.ewm(span=9, adjust=False).mean()

        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean()

        vol_sma20 = vol.rolling(20).mean().replace(0, float("nan"))
        vol_ratio = (vol / vol_sma20).fillna(1.0)

        last_price = float(close.iloc[-1])
        prev_bar_close = float(close.iloc[-2]) if len(close) >= 2 else last_price
        change_pct = ((last_price / prev_bar_close) - 1.0) * 100.0 if prev_bar_close else 0.0

        quotes[sym] = {
            "price": round(last_price, 4),
            "changePct": round(change_pct, 2),
            "ema20": round(float(ema20.iloc[-1]), 4),
            "ema50": round(float(ema50.iloc[-1]), 4),
            "rsi14": round(float(rsi14.iloc[-1]), 2),
            "atr14": round(float(atr14.iloc[-1]), 4),
            "macd": round(float(macd.iloc[-1]), 4),
            "macdSignal": round(float(macd_sig.iloc[-1]), 4),
            "volRatio": round(float(vol_ratio.iloc[-1]), 2),
        }
        indicators[sym] = quotes[sym]

        recent = df.tail(60)
        bar_list = []
        for idx, row in recent.iterrows():
            ts = idx.isoformat() if hasattr(idx, "isoformat") else str(idx)
            bar_list.append(
                {
                    "t": ts,
                    "o": round(float(row["Open"]), 2),
                    "h": round(float(row["High"]), 2),
                    "l": round(float(row["Low"]), 2),
                    "c": round(float(row["Close"]), 2),
                    "v": int(row["Volume"]) if "Volume" in row and not pd.isna(row["Volume"]) else 0,
                    "ema20": round(float(ema20.loc[idx]), 2),
                    "ema50": round(float(ema50.loc[idx]), 2),
                }
            )
        candles[sym] = bar_list

        if tk is not None:
            try:
                divs = tk.dividends
                if divs is not None and len(divs) > 0:
                    dividends_map[sym] = [
                        (d.strftime("%Y-%m-%d"), float(v)) for d, v in divs.tail(3).items()
                    ]
            except Exception:
                pass

    print(f"[INFO] Fetched {len(quotes)}/{len(UNIVERSE)} symbols via {sorted(sources)}")
    return quotes, candles, indicators, dividends_map


def recompute_account(state, quotes):
    cash = float(state["account"]["cash"])
    pos_value = 0.0
    gross_exposure = 0.0
    unrealized = 0.0

    for sym, pos in state["positions"].items():
        price = quotes.get(sym, {}).get("price", pos["avgPrice"])
        qty = pos["qty"]
        mv = qty * price
        pos_value += mv
        gross_exposure += abs(mv)
        upnl = (price - pos["avgPrice"]) * qty
        pos["markPrice"] = round(price, 4)
        pos["unrealizedPnl"] = round(upnl, 2)
        pos["returnPct"] = round(
            ((price - pos["avgPrice"]) / pos["avgPrice"]) * (100.0 if qty > 0 else -100.0), 2
        )
        unrealized += upnl

    equity = cash + pos_value
    leverage = (gross_exposure / equity) if equity > 0 else 0.0

    state["account"]["equity"] = round(equity, 2)
    state["account"]["grossExposure"] = round(gross_exposure, 2)
    state["account"]["leverage"] = round(leverage, 3)
    state["account"]["unrealizedPnl"] = round(unrealized, 2)

    if equity > state["meta"]["peakEquity"]:
        state["meta"]["peakEquity"] = round(equity, 2)
    dd = (state["meta"]["peakEquity"] - equity) / state["meta"]["peakEquity"] if state["meta"]["peakEquity"] > 0 else 0.0
    if dd > state["meta"]["maxDrawdown"]:
        state["meta"]["maxDrawdown"] = round(dd, 5)
    return equity, dd


def update_pikachu_mood(state, current_dd, new_ath=False):
    last_ret = state["pikachu"].get("lastClosedReturnPct")
    if current_dd > 0.10 or (last_ret is not None and last_ret < -3.0):
        mood = "cry"
        reason = (
            f"組合回撤達 {current_dd*100:.2f}% 觸發風控警報！"
            if current_dd > 0.10
            else f"上一單平倉蝕咗 {last_ret:.2f}%，比卡超心痛到趴地喊！"
        )
    elif new_ath or (last_ret is not None and last_ret > 5.0):
        mood = "ecstatic"
        reason = (
            "總資產創出歷史新高 ATH！戴返副黑超放電慶祝先！"
            if new_ath
            else f"上一單大賺 +{last_ret:.2f}%！全場放閃電慶祝！"
        )
    elif last_ret is not None and last_ret > 0:
        mood = "happy"
        reason = f"上一單穩陣落袋 +{last_ret:.2f}%，繼續跟實量化紀律！"
    elif last_ret is not None and last_ret < 0:
        mood = "sweat"
        reason = f"上一單小蝕 {last_ret:.2f}%，嚴守止蝕已經避開大鑊，冷靜再戰。"
    else:
        mood = "neutral"
        reason = "暫時未有平倉戰績，托住腮幫等高勝率訊號出現..."

    state["pikachu"]["mood"] = mood
    state["pikachu"]["reason"] = reason


def append_journal(state, entry):
    state["journal"].insert(0, entry)
    state["journal"] = state["journal"][:120]


def make_entry_journal(now_hk_str, sym, direction, qty, exec_price, stop_price, ind, fees, slip_cost, risk_dollar, reason_text):
    is_long = direction == "LONG"
    action_zh = "買入開倉（Long）" if is_long else "借貨做空（Short）"
    glossary = (
        "【EMA20 / EMA50】指數移動平均線，較重視近期價格。EMA20 高過 EMA50 代表短中期買盤佔優；相反則偏弱。"
        "【ATR（平均真實波幅）】量度隻股平時郁幾大，ATR 越大代表波動越勁，系統會自動買少啲股數去控制風險。"
    )
    psych = (
        "新手見到大陽燭突破通常會出現 FOMO（驚執輸心態），一嘢 All-in 追貨，結果一震倉就驚到亂斬。"
        "量化系統相反：未落盤已經計好止蝕位（Stop-Loss）同最多蝕總資金 1.5%，買入前已經接受到最壞結果，自然唔會心慌。"
        if is_long
        else "新手對「做空（Short）」容易有恐懼或者過度貪心，忘記做空遇到挾淡倉（Short Squeeze）時升幅理論上無上限。"
        "所以系統做空時必須同時掛實 2 倍 ATR 止蝕位，兼且限制倉位上限，絕唔會同大市硬撼。"
    )
    return {
        "id": f"J-{int(datetime.now(timezone.utc).timestamp()*1000)}-{sym}",
        "time": now_hk_str,
        "type": "OPEN",
        "symbol": sym,
        "title": f"{action_zh} {sym} {abs(qty)} 股 @ ${exec_price:.2f}",
        "marketDecode": (
            f"{reason_text} 現時 {sym} 報 ${exec_price:.2f}，EMA20 (${ind['ema20']:.2f}) 與 EMA50 (${ind['ema50']:.2f}) 呈現明顯方向，"
            f"RSI14 為 {ind['rsi14']:.1f}，MACD 訊號配合，成交量倍數為 {ind['volRatio']:.2f}x。"
        ),
        "sizingAndFutu": (
            f"今轉系統用 ATR14（${ind['atr14']:.2f}）去定風險：初始止蝕位設喺 ${stop_price:.2f}（距離 2×ATR），"
            f"將最大潛在虧損鎖定喺約 ${risk_dollar:,.0f}，所以先計出 {abs(qty)} 股。"
            f"富途真實摩擦成本：佣金 ${fees['commission']:.2f} ＋ 平台費 ${fees['platformFee']:.2f} ＋ 交收／監管費 ${fees['regulatoryAndSettlement']:.2f}，"
            f"連同估計 Spread 同滑價約 ${slip_cost:.2f}，開倉一刻已經即時喺現金扣除。"
        ),
        "psychology": psych,
        "glossary": glossary,
        "review": None,
    }


def make_exit_journal(now_hk_str, sym, was_long, qty, entry_price, exec_price, realized_pnl, ret_pct, fees, slip_cost, trigger_reason):
    action_zh = "平長倉賣出" if was_long else "平空倉買回（Cover）"
    outcome_zh = "獲利離場" if realized_pnl >= 0 else "紀律止蝕離場"
    review = (
        f"今筆交易最終錄得已實現盈虧 ${realized_pnl:+,.2f}（回報 {ret_pct:+.2f}%）。"
        + (
            "今次成功食到趨勢波段，靠 Trailing Stop 鎖住利潤，唔使靠估頂。"
            if realized_pnl >= 0
            else "記住新手最重要一課：跟足事前定好嘅止蝕位而小蝕，一樣係一筆 100 分嘅好 Trade！"
        )
    )
    return {
        "id": f"J-{int(datetime.now(timezone.utc).timestamp()*1000)}-{sym}",
        "time": now_hk_str,
        "type": "CLOSE",
        "symbol": sym,
        "title": f"{action_zh} {sym} {abs(qty)} 股 @ ${exec_price:.2f}（{outcome_zh}）",
        "marketDecode": f"觸發原因：{trigger_reason}。由開倉均價 ${entry_price:.2f} 走到平倉價 ${exec_price:.2f}。",
        "sizingAndFutu": (
            f"全數平倉 {abs(qty)} 股，扣除富途佣金 ${fees['commission']:.2f}、平台費 ${fees['platformFee']:.2f}、"
            f"SEC／FINRA／交收費 ${fees['regulatoryAndSettlement']:.2f} 及滑價差價約 ${slip_cost:.2f}。"
        ),
        "psychology": "賺緊錢時唔好亂賣飛，蝕緊錢時唔好凹單溝貨，交俾規則執行先可以守住本金。",
        "glossary": "【Trailing Stop（移動止蝕）】順住趨勢上移止蝕線鎖定利潤；【Slippage（滑價）】預期成交價與實際成交價差距。",
        "review": review,
    }


def apply_daily_interest_and_dividends(state, quotes, dividends_map, now_ny, now_hk_str):
    today_str = now_ny.strftime("%Y-%m-%d")
    if state["meta"].get("lastInterestDate") != today_str:
        cash = state["account"]["cash"]
        if cash > 0:
            daily_yield = round(cash * (IDLE_CASH_APY / 365.0), 2)
            if daily_yield > 0:
                state["account"]["cash"] = round(cash + daily_yield, 2)
                state["costs"]["cashInterestEarned"] = round(
                    state["costs"]["cashInterestEarned"] + daily_yield, 2
                )
        elif cash < 0:
            daily_margin = round(abs(cash) * (MARGIN_APY / 365.0), 2)
            state["account"]["cash"] = round(cash - daily_margin, 2)
            state["costs"]["marginAndBorrowPaid"] = round(
                state["costs"]["marginAndBorrowPaid"] + daily_margin, 2
            )

        short_borrow_total = 0.0
        for sym, pos in state["positions"].items():
            if pos["qty"] < 0:
                mark = quotes.get(sym, {}).get("price", pos["avgPrice"])
                short_borrow_total += abs(pos["qty"]) * mark * (SHORT_BORROW_APY / 365.0)
        if short_borrow_total > 0.01:
            short_borrow_total = round(short_borrow_total, 2)
            state["account"]["cash"] = round(state["account"]["cash"] - short_borrow_total, 2)
            state["costs"]["marginAndBorrowPaid"] = round(
                state["costs"]["marginAndBorrowPaid"] + short_borrow_total, 2
            )
        state["meta"]["lastInterestDate"] = today_str

    last_div_date = state["meta"].get("lastDivCheckDate") or today_str
    for sym, pos in state["positions"].items():
        if pos["qty"] <= 0:
            continue
        for ex_date, div_per_share in dividends_map.get(sym, []):
            if last_div_date < ex_date <= today_str:
                gross_div = pos["qty"] * div_per_share
                tax = round(gross_div * US_DIV_TAX_RATE, 2)
                net_div = round(gross_div - tax, 2)
                state["account"]["cash"] = round(state["account"]["cash"] + net_div, 2)
                state["costs"]["dividendTax"] = round(state["costs"]["dividendTax"] + tax, 2)
                append_journal(
                    state,
                    {
                        "id": f"DIV-{ex_date}-{sym}",
                        "time": now_hk_str,
                        "type": "DIVIDEND",
                        "symbol": sym,
                        "title": f"{sym} 派息實收 ${net_div:.2f}（已扣 30% 美股稅 ${tax:.2f}）",
                        "marketDecode": f"{sym} 於 {ex_date} 除淨，每股派息 ${div_per_share:.4f}。",
                        "sizingAndFutu": f"富途代扣 30% 美股股息預扣稅 ${tax:.2f}，實收 ${net_div:.2f}。",
                        "psychology": "計美股總回報要扣埋 30% 股息稅，唔好淨睇表面息率。",
                        "glossary": "【US 30% Dividend Withholding Tax】非美國居民美股派息預扣稅。",
                        "review": None,
                    },
                )
    state["meta"]["lastDivCheckDate"] = today_str


def main():
    state = load_state()
    now_utc = datetime.now(timezone.utc)
    now_ny = now_utc.astimezone(NY_TZ)
    now_hk = now_utc.astimezone(HK_TZ)
    now_hk_str = now_hk.strftime("%Y-%m-%d %H:%M HKT")

    if not state["meta"].get("startDate"):
        state["meta"]["startDate"] = now_utc.isoformat()

    force_run = os.environ.get("FORCE_EVAL", "false").lower() == "true"
    market_open = is_us_market_open(now_ny)

    quotes, candles, indicators, dividends_map = fetch_market_data()
    if not quotes:
        print("[ERROR] No market data retrieved; aborting without overwriting state.")
        return

    state["quotes"] = quotes
    state["candles"] = candles
    state["meta"]["lastUpdated"] = now_utc.isoformat()
    state["meta"]["marketStatus"] = (
        "LIVE REAL-TIME"
        if market_open
        else ("US MARKET CLOSED · MANUAL TEST RUN" if force_run else "US MARKET CLOSED · LAST REAL SESSION")
    )

    prev_peak = state["meta"]["peakEquity"]
    apply_daily_interest_and_dividends(state, quotes, dividends_map, now_ny, now_hk_str)
    equity, current_dd = recompute_account(state, quotes)

    if market_open or force_run:
        if current_dd > 0.10 and state["positions"]:
            for sym in list(state["positions"].keys()):
                pos = state["positions"][sym]
                trim_qty = abs(pos["qty"]) // 2
                if trim_qty < 1:
                    continue
                was_long = pos["qty"] > 0
                side = "SELL" if was_long else "COVER"
                ind = indicators.get(sym)
                if not ind:
                    continue
                exec_price, fric_rate = calc_execution_price(sym, side, ind["price"], ind["atr14"])
                fees = calc_futu_fees(side, trim_qty, exec_price)
                slip_cost = round(trim_qty * ind["price"] * fric_rate, 2)
                if was_long:
                    state["account"]["cash"] = round(state["account"]["cash"] + trim_qty * exec_price - fees["totalFee"], 2)
                    rpnl = round((exec_price - pos["avgPrice"]) * trim_qty - fees["totalFee"], 2)
                    ret_pct = round(((exec_price - pos["avgPrice"]) / pos["avgPrice"]) * 100.0, 2)
                    pos["qty"] -= trim_qty
                else:
                    state["account"]["cash"] = round(state["account"]["cash"] - trim_qty * exec_price - fees["totalFee"], 2)
                    rpnl = round((pos["avgPrice"] - exec_price) * trim_qty - fees["totalFee"], 2)
                    ret_pct = round(((pos["avgPrice"] - exec_price) / pos["avgPrice"]) * 100.0, 2)
                    pos["qty"] += trim_qty
                state["account"]["realizedPnl"] = round(state["account"]["realizedPnl"] + rpnl, 2)
                state["costs"]["commission"] = round(state["costs"]["commission"] + fees["commission"], 2)
                state["costs"]["platformFee"] = round(state["costs"]["platformFee"] + fees["platformFee"], 2)
                state["costs"]["regulatoryAndSettlement"] = round(state["costs"]["regulatoryAndSettlement"] + fees["regulatoryAndSettlement"], 2)
                state["costs"]["spreadAndSlippage"] = round(state["costs"]["spreadAndSlippage"] + slip_cost, 2)
                if rpnl >= 0: state["account"]["winCount"] += 1
                else: state["account"]["lossCount"] += 1
                state["pikachu"]["lastClosedReturnPct"] = ret_pct
                state["trades"].insert(0, {"time": now_hk_str, "symbol": sym, "side": side, "qty": trim_qty, "price": exec_price, "fees": fees["totalFee"], "slippage": slip_cost, "realizedPnl": rpnl, "returnPct": ret_pct, "note": "MDD > 10% 自動減倉保護"})
                append_journal(state, make_exit_journal(now_hk_str, sym, was_long, trim_qty, pos["avgPrice"], exec_price, rpnl, ret_pct, fees, slip_cost, f"組合回撤達 {current_dd*100:.2f}% 減倉保護"))

        for sym in list(state["positions"].keys()):
            pos = state["positions"][sym]
            ind = indicators.get(sym)
            if not ind:
                continue
            price, atr = ind["price"], ind["atr14"]
            was_long = pos["qty"] > 0
            exit_reason = None
            if was_long:
                new_stop = round(price - 2.0 * atr, 2)
                if new_stop > pos["stopLoss"]: pos["stopLoss"] = new_stop
                if price <= pos["stopLoss"]: exit_reason = f"跌穿移動止蝕線 ${pos['stopLoss']:.2f}"
                elif ind["ema20"] < ind["ema50"] and ind["macd"] < ind["macdSignal"]: exit_reason = "EMA20 跌穿 EMA50 兼 MACD 轉弱"
            else:
                new_stop = round(price + 2.0 * atr, 2)
                if new_stop < pos["stopLoss"]: pos["stopLoss"] = new_stop
                if price >= pos["stopLoss"]: exit_reason = f"升穿空倉移動止蝕線 ${pos['stopLoss']:.2f}"
                elif ind["ema20"] > ind["ema50"] and ind["macd"] > ind["macdSignal"]: exit_reason = "EMA20 升穿 EMA50 兼 MACD 轉強"

            if exit_reason:
                qty = abs(pos["qty"])
                side = "SELL" if was_long else "COVER"
                exec_price, fric_rate = calc_execution_price(sym, side, price, atr)
                fees = calc_futu_fees(side, qty, exec_price)
                slip_cost = round(qty * price * fric_rate, 2)
                if was_long:
                    state["account"]["cash"] = round(state["account"]["cash"] + qty * exec_price - fees["totalFee"], 2)
                    rpnl = round((exec_price - pos["avgPrice"]) * qty - fees["totalFee"], 2)
                    ret_pct = round(((exec_price - pos["avgPrice"]) / pos["avgPrice"]) * 100.0, 2)
                else:
                    state["account"]["cash"] = round(state["account"]["cash"] - qty * exec_price - fees["totalFee"], 2)
                    rpnl = round((pos["avgPrice"] - exec_price) * qty - fees["totalFee"], 2)
                    ret_pct = round(((pos["avgPrice"] - exec_price) / pos["avgPrice"]) * 100.0, 2)
                state["account"]["realizedPnl"] = round(state["account"]["realizedPnl"] + rpnl, 2)
                state["costs"]["commission"] = round(state["costs"]["commission"] + fees["commission"], 2)
                state["costs"]["platformFee"] = round(state["costs"]["platformFee"] + fees["platformFee"], 2)
                state["costs"]["regulatoryAndSettlement"] = round(state["costs"]["regulatoryAndSettlement"] + fees["regulatoryAndSettlement"], 2)
                state["costs"]["spreadAndSlippage"] = round(state["costs"]["spreadAndSlippage"] + slip_cost, 2)
                if rpnl >= 0: state["account"]["winCount"] += 1
                else: state["account"]["lossCount"] += 1
                state["pikachu"]["lastClosedReturnPct"] = ret_pct
                state["trades"].insert(0, {"time": now_hk_str, "symbol": sym, "side": side, "qty": qty, "price": exec_price, "fees": fees["totalFee"], "slippage": slip_cost, "realizedPnl": rpnl, "returnPct": ret_pct, "note": exit_reason})
                append_journal(state, make_exit_journal(now_hk_str, sym, was_long, qty, pos["avgPrice"], exec_price, rpnl, ret_pct, fees, slip_cost, exit_reason))
                del state["positions"][sym]

        equity, current_dd = recompute_account(state, quotes)
        risk_pct = 0.0075 if current_dd > 0.08 else 0.015

        for sym, ind in indicators.items():
            if sym in state["positions"]:
                continue
            price, atr = ind["price"], ind["atr14"]
            if price <= 0 or atr <= 0:
                continue
            long_sig = ind["ema20"] > ind["ema50"] and ind["macd"] > ind["macdSignal"] and 42.0 <= ind["rsi14"] <= 68.0
            short_sig = ind["ema20"] < ind["ema50"] and ind["macd"] < ind["macdSignal"] and 32.0 <= ind["rsi14"] <= 58.0 and sym not in ("SPY", "GLD")
            if not (long_sig or short_sig):
                continue

            direction = "LONG" if long_sig else "SHORT"
            side = "BUY" if long_sig else "SHORT"
            risk_dollar = equity * risk_pct
            stop_dist = 2.0 * atr
            raw_qty = math.floor(risk_dollar / stop_dist)
            max_pos_val = equity * MAX_POSITION_WEIGHT
            remaining_gross = max(0.0, equity * MAX_LEVERAGE - state["account"]["grossExposure"])
            qty = min(raw_qty, math.floor(min(max_pos_val, remaining_gross) / price))
            if qty < 1:
                continue

            exec_price, fric_rate = calc_execution_price(sym, side, price, atr)
            fees = calc_futu_fees(side, qty, exec_price)
            slip_cost = round(qty * price * fric_rate, 2)
            stop_price = round(exec_price - stop_dist, 2) if long_sig else round(exec_price + stop_dist, 2)

            if long_sig:
                state["account"]["cash"] = round(state["account"]["cash"] - qty * exec_price - fees["totalFee"], 2)
                signed_qty = qty
                reason_text = "上升趨勢確認（EMA20 > EMA50 ＋ MACD 轉強）。"
            else:
                state["account"]["cash"] = round(state["account"]["cash"] + qty * exec_price - fees["totalFee"], 2)
                signed_qty = -qty
                reason_text = "下跌趨勢確認（EMA20 < EMA50 ＋ MACD 轉淡），執行做空。"

            state["positions"][sym] = {
                "symbol": sym, "qty": signed_qty, "avgPrice": exec_price, "markPrice": price,
                "stopLoss": stop_price, "openedAt": now_hk_str, "unrealizedPnl": 0.0, "returnPct": 0.0,
            }
            state["costs"]["commission"] = round(state["costs"]["commission"] + fees["commission"], 2)
            state["costs"]["platformFee"] = round(state["costs"]["platformFee"] + fees["platformFee"], 2)
            state["costs"]["regulatoryAndSettlement"] = round(state["costs"]["regulatoryAndSettlement"] + fees["regulatoryAndSettlement"], 2)
            state["costs"]["spreadAndSlippage"] = round(state["costs"]["spreadAndSlippage"] + slip_cost, 2)
            state["trades"].insert(0, {"time": now_hk_str, "symbol": sym, "side": side, "qty": qty, "price": exec_price, "fees": fees["totalFee"], "slippage": slip_cost, "realizedPnl": None, "returnPct": None, "note": reason_text})
            append_journal(state, make_entry_journal(now_hk_str, sym, direction, qty, exec_price, stop_price, ind, fees, slip_cost, risk_dollar, reason_text))
            equity, current_dd = recompute_account(state, quotes)

    equity, current_dd = recompute_account(state, quotes)
    new_ath = equity > prev_peak and equity > state["meta"]["initialCapital"]
    update_pikachu_mood(state, current_dd, new_ath=new_ath)

    spy_price = quotes.get("SPY", {}).get("price")
    state["equityHistory"].append({"t": now_utc.isoformat(), "equity": equity, "spy": spy_price})
    state["equityHistory"] = state["equityHistory"][-500:]
    state["trades"] = state["trades"][:300]

    save_state(state)
    print(f"[OK] Updated state | Status={state['meta']['marketStatus']} | Equity=${equity:,.2f} | Positions={len(state['positions'])}")


if __name__ == "__main__":
    main()
