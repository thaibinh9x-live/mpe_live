"""
MPE Backtest - kiểm tra chiến lược order-flow TỪNG GIÂY trên dữ liệu lịch sử Binance
(dữ liệu miễn phí từ data.binance.vision, có tính phí + trượt giá, chia in-sample / out-of-sample)

Cài:   pip install requests pandas numpy matplotlib
Chạy thử logic bằng dữ liệu ngẫu nhiên (KHÔNG có lợi thế -> kết quả phải lỗ ~ bằng phí):
       python mpe_backtest.py --synthetic
Chạy dữ liệu thật (mỗi ngày tải ~vài chục MB, lần sau dùng cache):
       python mpe_backtest.py --start 2026-12-01 --end 2026-12-14 --strategy flow_breakout
       python mpe_backtest.py --start 2026-12-01 --end 2026-12-14 --strategy absorption_reversal
       python mpe_backtest.py --start 2026-12-01 --end 2026-12-14 --grid
"""
import argparse
import io
import itertools
import os
import zipfile
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import requests

TZ = "Asia/Ho_Chi_Minh"
CACHE = "mpe_cache"
MINTICK = 0.01


# =====================================================================
# 1) DỮ LIỆU: aggTrades theo ngày -> bảng từng giây
# =====================================================================
def _parse_agg_zip(content):
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        name = z.namelist()[0]
        with z.open(name) as f:
            first = f.readline().decode()
        has_header = not first[:1].isdigit()
        with z.open(name) as f:
            df = pd.read_csv(f, header=0 if has_header else None, usecols=[1, 2, 5, 6])
    df.columns = ["p", "q", "T", "m"]
    df["m"] = df["m"].astype(str).str.lower().eq("true")
    t = df["T"].astype("int64")
    df["sec"] = np.where(t > 10**14, t // 1_000_000, t // 1000)   # spot 2025+: micro giây
    return df


def _agg_seconds(df):
    usd = df["p"] * df["q"]
    df = df.assign(buy=usd.where(~df["m"], 0.0), sell=usd.where(df["m"], 0.0))
    S = df.groupby("sec").agg(open=("p", "first"), high=("p", "max"), low=("p", "min"),
                              close=("p", "last"), vol=("q", "sum"),
                              buy=("buy", "sum"), sell=("sell", "sum"))
    S.index = (pd.to_datetime(S.index, unit="s", utc=True)
               .tz_convert(TZ).tz_localize(None))
    return S


def load_day(symbol, day, market="spot"):
    os.makedirs(CACHE, exist_ok=True)
    cache = os.path.join(CACHE, f"{market}_{symbol}_{day}.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    path = "spot" if market == "spot" else "futures/um"
    url = (f"https://data.binance.vision/data/{path}/daily/aggTrades/{symbol}/"
           f"{symbol}-aggTrades-{day}.zip")
    r = requests.get(url, timeout=120)
    if r.status_code == 404:
        print(f"  {day}: chưa có file (404) - bỏ qua")
        return None
    r.raise_for_status()
    S = _agg_seconds(_parse_agg_zip(r.content))
    S.to_pickle(cache)
    return S


def load_range(symbol, start, end, market="spot"):
    parts = []
    for d in pd.date_range(start, end):
        day = d.strftime("%Y-%m-%d")
        print(f"Tải {symbol} {day} ...")
        S = load_day(symbol, day, market)
        if S is not None:
            parts.append(S)
    if not parts:
        raise SystemExit("Không có dữ liệu nào.")
    S = pd.concat(parts).sort_index()
    S = S[~S.index.duplicated()]
    return fill_gaps(S)


def fill_gaps(S):
    S = S.reindex(pd.date_range(S.index.min(), S.index.max(), freq="s"))
    S["close"] = S["close"].ffill()
    for c in ("open", "high", "low"):
        S[c] = S[c].fillna(S["close"])
    S[["vol", "buy", "sell"]] = S[["vol", "buy", "sell"]].fillna(0.0)
    return S


def synthetic_seconds(days=5, seed=1):
    """Dữ liệu ngẫu nhiên KHÔNG có lợi thế nào - dùng để kiểm tra logic & chi phí."""
    rng = np.random.default_rng(seed)
    n = days * 86400
    ret = rng.normal(0, 0.7e-4, n)
    close = 90000 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    wick = np.abs(rng.normal(0, 0.3e-4, (2, n)))
    high = np.maximum(open_, close) * (1 + wick[0])
    low = np.minimum(open_, close) * (1 - wick[1])
    vol = rng.gamma(2.0, 0.3, n)
    usd = vol * close
    share = rng.beta(5, 5, n)
    idx = pd.date_range("2026-12-01", periods=n, freq="s")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "vol": vol, "buy": usd * share, "sell": usd * (1 - share)}, index=idx)


# =====================================================================
# 2) CHỈ BÁO (giống hệt app.py: mỗi giây = 1 thanh OHLCV)
# =====================================================================
def sdiv(a, b):
    out = a / b.where(b > 0)
    return out.where(~(b == 0), 0.0)


def build_features(S, smooth, lookback):
    S = S.copy()
    S["net"] = S["buy"] - S["sell"]
    S["cvd"] = S["net"].cumsum()
    S["buy_ma"] = S["buy"].rolling(smooth, min_periods=1).mean()
    S["sell_ma"] = S["sell"].rolling(smooth, min_periods=1).mean()
    tot = S["buy_ma"] + S["sell_ma"]
    S["buy_pct"] = np.where(tot > 0, S["buy_ma"] / tot * 100, 50.0)

    sma = lambda x: x.rolling(lookback, min_periods=lookback).mean()
    spread = (S["high"] - S["low"]).clip(lower=MINTICK)
    body = (S["close"] - S["open"]).abs()
    rvol = sdiv(S["vol"], sma(S["vol"]))
    raw_ier = S["vol"] / spread
    S["ier_ratio"] = sdiv(raw_ier, sma(raw_ier))
    S["ier_ma"] = S["ier_ratio"].rolling(smooth, min_periods=1).mean()
    S["absorption"] = rvol * S["ier_ratio"] * (1 - body / spread)
    S["absorption_ma"] = sma(S["absorption"])
    return S


# =====================================================================
# 3) CHIẾN LƯỢC (tín hiệu chỉ dùng dữ liệu đến hết giây t; vào lệnh ở giá MỞ giây t+1)
# =====================================================================
@dataclass
class Params:
    strategy: str = "flow_breakout"   # flow_breakout | absorption_reversal
    smooth: int = 10        # làm mượt mua/bán, IER (giây)
    lookback: int = 30      # lookback IER/Absorption (giây)
    dom: float = 60.0       # ngưỡng áp đảo phe mua (%); phe bán = 100 - dom
    ier_min: float = 1.5    # IER tối thiểu (flow_breakout)
    abs_min: float = 1.5    # Absorption MA tối thiểu (absorption_reversal)
    brk_n: int = 30         # số giây nhìn lại (phá đỉnh/đáy, giá giữ được)
    hold_bps: float = 1.0   # absorption: giá không được giảm/tăng quá số bps này
    min_range_bps: float = 10.0   # bộ lọc: biên độ 5 phút phải >= số bps này
    tp_bps: float = 15.0
    sl_bps: float = 8.0
    max_hold: int = 300     # giây
    cooldown: int = 60      # giây nghỉ sau mỗi lệnh
    fee_bps: float = 5.0    # phí taker mỗi chiều (0.05% = 5 bps - USDⓈ-M futures, user thường)
    slip_bps: float = 1.0   # trượt giá mỗi chiều


def make_signals(S, p):
    c, h, l = S["close"], S["high"], S["low"]
    rng5 = (h.rolling(300).max() - l.rolling(300).min()) / c * 1e4
    ok = rng5 >= p.min_range_bps
    if p.strategy == "flow_breakout":
        prev_hi = h.rolling(p.brk_n).max().shift(1)
        prev_lo = l.rolling(p.brk_n).min().shift(1)
        cvd_avg = S["cvd"].rolling(p.brk_n).mean()
        long_ = ((S["buy_pct"] > p.dom) & (S["ier_ma"] > p.ier_min) &
                 (c > prev_hi) & (S["cvd"] > cvd_avg))
        short_ = ((S["buy_pct"] < 100 - p.dom) & (S["ier_ma"] > p.ier_min) &
                  (c < prev_lo) & (S["cvd"] < cvd_avg))
    elif p.strategy == "absorption_reversal":
        ret = (c / c.shift(p.brk_n) - 1) * 1e4
        long_ = ((S["buy_pct"] < 100 - p.dom) & (S["absorption_ma"] > p.abs_min) &
                 (ret > -p.hold_bps))        # bán mạnh nhưng giá không giảm -> bị hấp thụ
        short_ = ((S["buy_pct"] > p.dom) & (S["absorption_ma"] > p.abs_min) &
                  (ret < p.hold_bps))        # mua mạnh nhưng giá không tăng
    else:
        raise ValueError(p.strategy)
    long_, short_ = long_ & ok, short_ & ok
    # chỉ lấy thời điểm tín hiệu MỚI xuất hiện
    long_ = long_ & ~long_.shift(1, fill_value=False)
    short_ = short_ & ~short_.shift(1, fill_value=False)
    both = long_ & short_
    return (long_ & ~both).to_numpy(), (short_ & ~both).to_numpy()


def simulate(S, long_sig, short_sig, p):
    o, h, l, c = (S[k].to_numpy() for k in ("open", "high", "low", "close"))
    n, times = len(S), S.index
    cost = 2 * (p.fee_bps + p.slip_bps)
    tp, sl = p.tp_bps / 1e4, p.sl_bps / 1e4
    trades, next_free = [], 0
    for i in np.flatnonzero(long_sig | short_sig):
        if i < next_free or i + 1 >= n:
            continue
        side = 1 if long_sig[i] else -1
        e = i + 1
        entry = o[e]
        end = min(n - 1, e + p.max_hold)
        hi, lo = h[e:end + 1], l[e:end + 1]
        if side == 1:
            tp_px, sl_px = entry * (1 + tp), entry * (1 - sl)
            tp_hit, sl_hit = hi >= tp_px, lo <= sl_px
        else:
            tp_px, sl_px = entry * (1 - tp), entry * (1 + sl)
            tp_hit, sl_hit = lo <= tp_px, hi >= sl_px
        big = 10**9
        k_tp = int(np.argmax(tp_hit)) if tp_hit.any() else big
        k_sl = int(np.argmax(sl_hit)) if sl_hit.any() else big
        if k_sl <= k_tp and k_sl < big:          # cùng giây chạm cả hai -> tính SL (thận trọng)
            k, px, why = k_sl, sl_px, "SL"
        elif k_tp < big:
            k, px, why = k_tp, tp_px, "TP"
        else:
            k, px, why = end - e, c[end], "TIME"
        gross = side * (px / entry - 1) * 1e4
        trades.append((times[e], "LONG" if side == 1 else "SHORT", entry, px, why,
                       k + 1, gross, gross - cost))
        next_free = e + k + 1 + p.cooldown
    return pd.DataFrame(trades, columns=["time", "side", "entry", "exit", "reason",
                                         "hold_s", "gross_bps", "net_bps"])


# =====================================================================
# 4) BÁO CÁO
# =====================================================================
def stats(tr, label=""):
    if tr.empty:
        return {"label": label, "n": 0}
    net = tr["net_bps"].to_numpy()
    eq = np.cumprod(1 + net / 1e4)
    dd = (eq / np.maximum.accumulate(eq) - 1).min() * 100
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    t = net.mean() / (net.std(ddof=1) / np.sqrt(len(net))) if len(net) > 2 and net.std() > 0 else 0.0
    return {"label": label, "n": len(net), "win%": (net > 0).mean() * 100,
            "gross_bps": tr["gross_bps"].mean(), "net_bps": net.mean(),
            "PF": wins / losses if losses > 0 else np.inf, "t_stat": t,
            "total%": (eq[-1] - 1) * 100, "maxDD%": dd}


def show(rows):
    df = pd.DataFrame([r for r in rows if r["n"] > 0])
    if df.empty:
        print("Không có lệnh nào.")
        return
    print(df.round(2).to_string(index=False))


def run(S, p, split=0.6, verbose=True):
    F = build_features(S, p.smooth, p.lookback)
    ls, ss = make_signals(F, p)
    tr = simulate(F, ls, ss, p)
    cut = F.index[int(len(F) * split)]
    ins, oos = tr[tr["time"] < cut], tr[tr["time"] >= cut]
    if verbose:
        print(f"\n=== {p.strategy} | phí {p.fee_bps}bps + trượt {p.slip_bps}bps mỗi chiều "
              f"(chi phí khứ hồi {2 * (p.fee_bps + p.slip_bps):.0f} bps) ===")
        show([stats(tr, "TOÀN BỘ"), stats(ins, "in-sample"), stats(oos, "out-of-sample")])
        if not tr.empty:
            print("\nTheo lý do thoát:\n", tr.groupby("reason")["net_bps"].agg(["count", "mean"]).round(2))
            print("Theo phía:\n", tr.groupby("side")["net_bps"].agg(["count", "mean"]).round(2))
    return F, tr, ins, oos


def grid(S, base, split=0.6):
    F_cache, rows = {}, []
    combos = itertools.product([55, 60, 65], [1.0, 1.5, 2.0], [(10, 6), (15, 8), (25, 12)], [120, 300])
    for dom, thr, (tp, sl), mh in combos:
        p = replace(base, dom=dom, ier_min=thr, abs_min=thr, tp_bps=tp, sl_bps=sl, max_hold=mh)
        key = (p.smooth, p.lookback)
        if key not in F_cache:
            F_cache[key] = build_features(S, *key)
        F = F_cache[key]
        tr = simulate(F, *make_signals(F, p), p)
        cut = F.index[int(len(F) * split)]
        a, b = stats(tr[tr["time"] < cut]), stats(tr[tr["time"] >= cut])
        if a["n"] >= 30 and b["n"] >= 10:
            rows.append({"dom": dom, "thr": thr, "tp/sl": f"{tp}/{sl}", "hold": mh,
                         "IS_n": a["n"], "IS_net_bps": a["net_bps"],
                         "OOS_n": b["n"], "OOS_net_bps": b["net_bps"], "OOS_t": b["t_stat"]})
    if not rows:
        print("Không có tổ hợp nào đủ số lệnh.")
        return
    df = pd.DataFrame(rows).sort_values("IS_net_bps", ascending=False)
    print("\n=== Top 8 theo in-sample, kèm kết quả out-of-sample (dữ liệu chưa từng thấy) ===")
    print(df.head(8).round(2).to_string(index=False))
    print(f"\nSố tổ hợp thử: {len(rows)}. Tổ hợp tốt nhất in-sample thường chỉ là may mắn - "
          f"chỉ tin khi out-of-sample cũng dương và t_stat > 2.")


def plot_equity(tr, path="mpe_backtest_equity.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4.5))
    if not tr.empty:
        eq = np.cumprod(1 + tr["net_bps"].to_numpy() / 1e4) * 100
        ax.plot(tr["time"], eq, color="#26d97a")
        ax.axhline(100, color="gray", lw=0.8)
    ax.set_title("Vốn theo thời gian (bắt đầu = 100, 1x không đòn bẩy, đã trừ phí + trượt giá)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# =====================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--market", default="spot", choices=["spot", "futures"])
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--strategy", default="flow_breakout",
                    choices=["flow_breakout", "absorption_reversal"])
    ap.add_argument("--fee-bps", type=float, default=5.0)
    ap.add_argument("--slip-bps", type=float, default=1.0)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    S = synthetic_seconds() if a.synthetic else load_range(a.symbol, a.start, a.end, a.market)
    print(f"Dữ liệu: {S.index[0]} -> {S.index[-1]} ({len(S):,} giây)")
    base = Params(strategy=a.strategy, fee_bps=a.fee_bps, slip_bps=a.slip_bps)
    if a.grid:
        grid(S, base)
    else:
        F, tr, ins, oos = run(S, base)
        tr.to_csv("mpe_backtest_trades.csv", index=False)
        print("\nĐã lưu:", plot_equity(tr), "và mpe_backtest_trades.csv")
