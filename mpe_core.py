"""MPE core - tính toán & biểu đồ dùng chung cho app Streamlit và các script (không phụ thuộc streamlit)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def sdiv(a, b):
    """a / b, trả 0 khi b == 0 (giống Pine), giữ NaN khi chưa đủ dữ liệu."""
    out = a / b.where(b > 0)
    return out.where(~(b == 0), 0.0)


def per_second(trades, smooth, lookback, mintick):
    """Mỗi GIÂY là một 'thanh' OHLCV dựng từ giao dịch thật (không dùng nến phút)."""
    t = trades.copy()
    t["sec"] = t["time"].dt.floor("s")
    g = t.groupby("sec")
    buys, sells = t[t["side"] == "BUY"], t[t["side"] == "SELL"]
    S = pd.DataFrame({
        "open": g["p"].first(), "high": g["p"].max(),
        "low": g["p"].min(), "close": g["p"].last(),
        "vol": g["q"].sum(),
        "buy": buys.groupby("sec")["usd"].sum(),
        "sell": sells.groupby("sec")["usd"].sum(),
    })
    S = S.reindex(pd.date_range(S.index.min(), S.index.max(), freq="s"))
    S["close"] = S["close"].ffill()
    for c in ("open", "high", "low"):
        S[c] = S[c].fillna(S["close"])
    S[["vol", "buy", "sell"]] = S[["vol", "buy", "sell"]].fillna(0.0)
    S["price"] = S["close"]

    S["net"] = S["buy"] - S["sell"]
    S["cvd"] = S["net"].cumsum()
    S["buy_ma"] = S["buy"].rolling(smooth, min_periods=1).mean()
    S["sell_ma"] = S["sell"].rolling(smooth, min_periods=1).mean()
    S["net_ma"] = S["net"].rolling(smooth, min_periods=1).mean()

    sma = lambda x: x.rolling(lookback, min_periods=lookback).mean()
    spread = (S["high"] - S["low"]).clip(lower=mintick)
    body = (S["close"] - S["open"]).abs()
    rvol = sdiv(S["vol"], sma(S["vol"]))
    raw_ier = S["vol"] / spread
    S["ier_ratio"] = sdiv(raw_ier, sma(raw_ier))
    S["absorption"] = rvol * S["ier_ratio"] * (1 - body / spread)
    S["absorption_ma"] = sma(S["absorption"])
    S["ier_ma"] = S["ier_ratio"].rolling(smooth, min_periods=1).mean()
    return S


def add_impact(S, win=60, fit=300):
    """Tác động giá của dòng tiền ròng.
    - flow_win : dòng tiền ròng (mua - bán, USD) trong `win` giây gần nhất
    - act_move : giá THỰC SỰ đã đi (USD) trong `win` giây đó
    - lam_usd  : hệ số tác động λ = giá đi bao nhiêu USD cho mỗi 1 triệu $ dòng tiền ròng,
                 hồi quy qua gốc trên `fit` giây NGAY TRƯỚC cửa sổ hiện tại (không nhìn trước tương lai)
    - exp_move : giá ĐÁNG LẼ đi = λ × dòng tiền ròng
    - gap      : thực tế - kỳ vọng (USD)
    - flow_eff_z : (thực tế - kỳ vọng) / độ lệch chuẩn thường lệ, nhân với hướng dòng tiền
                   < 0: dòng tiền lớn nhưng giá đi ÍT hơn kỳ vọng (bị hấp thụ)
                   > 0: giá đi NHIỀU hơn kỳ vọng (thanh khoản mỏng / lan truyền)
    """
    S = S.copy()
    net = S["net"] if "net" in S else S["buy"] - S["sell"]
    c = S["close"]
    ref = c.shift(win)
    flow = net.rolling(win, min_periods=win).sum()
    x = flow / 1e6                                       # triệu USD
    dP = c - ref
    y = dP / ref * 1e4                                   # bps
    mp = max(30, fit // 3)
    sxy = (x * y).rolling(fit, min_periods=mp).sum()
    sxx = (x * x).rolling(fit, min_periods=mp).sum()
    lam = (sxy / sxx.where(sxx > 0)).shift(win)          # bps cho mỗi 1 triệu $
    exp_bps = lam * x
    resid = y - exp_bps
    sigma = resid.rolling(fit, min_periods=mp).std().shift(win)
    S["flow_win"] = flow
    S["act_move"] = dP
    S["exp_move"] = exp_bps / 1e4 * ref
    S["gap"] = S["act_move"] - S["exp_move"]
    S["lam_usd"] = lam / 1e4 * c
    S["impact_z"] = resid / sigma.where(sigma > 0)
    S["flow_eff_z"] = S["impact_z"] * np.sign(flow)
    return S



def fmt(x):
    for d, s in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= d:
            return f"{x / d:.2f}{s} $"
    return f"{x:.0f} $"


# ---------------- Biểu đồ ----------------
def make_fig(S, big, whale_usd, smooth, lookback, win=None):
    has_imp = "flow_eff_z" in S.columns
    n = 8 if has_imp else 6
    heights = ([0.16, 0.11, 0.08, 0.08, 0.11, 0.11, 0.18, 0.17] if has_imp
               else [0.26, 0.17, 0.12, 0.12, 0.16, 0.17])
    titles = ["Giá & giao dịch lớn", f"Mua/s vs Bán/s (SMA {smooth})",
              "Net mua - bán / giây", "CVD thật",
              f"IER Ratio (Vol/Spread so với TB {lookback}s)",
              "Absorption Score = RVOL × IER × (1 - progress)"]
    if has_imp:
        titles += [f"Giá ĐÃ đi (trắng) vs giá ĐÁNG LẼ đi (xanh dương) theo dòng tiền ròng {win}s (USD)",
                   "Hiệu quả dòng tiền (z): < -2 bị hấp thụ | > +2 giá đi quá mức"]
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=heights, subplot_titles=tuple(titles))
    fig.add_trace(go.Scatter(x=S.index, y=S["price"], line=dict(color="white", width=1),
                             name="Giá"), 1, 1)
    w = big[big["usd"] >= whale_usd]
    for side, color, sym in (("BUY", "lime", "triangle-up"), ("SELL", "red", "triangle-down")):
        x = w[w["side"] == side]
        if len(x):
            fig.add_trace(go.Scatter(
                x=x["time"], y=x["p"], mode="markers", name=f"Taker {side}",
                marker=dict(color=color, symbol=sym,
                            size=np.clip(x["usd"] / whale_usd * 9, 9, 32)),
                text=[fmt(v) for v in x["usd"]], hovertemplate="%{text}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=S.index, y=S["buy_ma"], line=dict(color="lime"), name="Mua/s"), 2, 1)
    fig.add_trace(go.Scatter(x=S.index, y=S["sell_ma"], line=dict(color="red"), name="Bán/s"), 2, 1)
    fig.add_trace(go.Bar(x=S.index, y=S["net_ma"], name="Net",
                         marker_color=np.where(S["net_ma"] >= 0, "lime", "red")), 3, 1)
    fig.add_trace(go.Scatter(x=S.index, y=S["cvd"], line=dict(color="cyan"), name="CVD"), 4, 1)
    fig.add_trace(go.Scatter(x=S.index, y=S["ier_ratio"], line=dict(color="rgba(80,160,255,0.35)", width=1),
                             name="IER thô"), 5, 1)
    fig.add_trace(go.Scatter(x=S.index, y=S["ier_ma"], line=dict(color="#4da3ff", width=2),
                             name=f"IER (SMA {smooth})"), 5, 1)
    for lvl, col in ((1, "gray"), (2, "red"), (4, "fuchsia")):
        fig.add_hline(y=lvl, line=dict(color=col, dash="dot", width=1), row=5, col=1)
    fig.add_trace(go.Scatter(x=S.index, y=S["absorption"], line=dict(color="rgba(255,235,59,0.35)", width=1),
                             name="Absorption thô"), 6, 1)
    fig.add_trace(go.Scatter(x=S.index, y=S["absorption_ma"], line=dict(color="orange", width=2),
                             name=f"Absorption MA {lookback}s"), 6, 1)
    if has_imp:
        fig.add_trace(go.Scatter(x=S.index, y=S["exp_move"], line=dict(color="#4da3ff", width=1.5),
                                 name="Đáng lẽ đi"), 7, 1)
        fig.add_trace(go.Scatter(x=S.index, y=S["act_move"], line=dict(color="white", width=1.5),
                                 fill="tonexty", fillcolor="rgba(255,255,255,0.10)", name="Đã đi"), 7, 1)
        z = S["flow_eff_z"]
        zc = np.where(z < -2, "#ff9800", np.where(z > 2, "lime", "#667"))
        fig.add_trace(go.Bar(x=S.index, y=z, marker_color=zc, name="Hiệu quả z"), 8, 1)
        for lvl in (-2, 2):
            fig.add_hline(y=lvl, line=dict(color="gray", dash="dot", width=1), row=8, col=1)
    fig.update_layout(template="plotly_dark", height=1550 if has_imp else 1150,
                      margin=dict(l=10, r=10, t=40, b=10),
                      showlegend=False, uirevision="keep", hovermode="x unified")
    return fig
