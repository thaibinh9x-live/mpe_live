"""MPE Live - dashboard tốc độ mua/bán từng giây từ Binance aggTrades (miễn phí)."""
import time
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

TZ = "Asia/Ho_Chi_Minh"
HOSTS = ["https://data-api.binance.vision", "https://api.binance.com"]


# ---------------- Dữ liệu ----------------
class GeoBlocked(Exception):
    pass


def _get(path, params):
    err = None
    for host in HOSTS:
        try:
            r = requests.get(host + path, params=params, timeout=10)
            if r.status_code in (403, 451):
                err = GeoBlocked(f"{host} chặn IP máy chủ (HTTP {r.status_code})")
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            err = e
    raise err


def to_df(rows):
    df = pd.DataFrame(rows)
    df["p"] = df["p"].astype(float)
    df["q"] = df["q"].astype(float)
    df["usd"] = df["p"] * df["q"]
    df["time"] = (pd.to_datetime(df["T"], unit="ms", utc=True)
                  .dt.tz_convert(TZ).dt.tz_localize(None))
    df["side"] = np.where(df["m"], "SELL", "BUY")  # m=True: taker bán
    return df[["a", "time", "p", "q", "usd", "side"]]


def update_trades(symbol, window_min, state):
    """Tải lần đầu `window_min` phút, các lần sau chỉ tải phần mới (fromId)."""
    now_ms = int(time.time() * 1000)
    old = state.get("trades")
    rows = []
    if old is None or old.empty:
        batch = _get("/api/v3/aggTrades", {"symbol": symbol,
                     "startTime": now_ms - window_min * 60000, "limit": 1000})
    else:
        batch = _get("/api/v3/aggTrades", {"symbol": symbol,
                     "fromId": int(old["a"].iloc[-1]) + 1, "limit": 1000})
    pages = 0
    while batch:
        rows += batch
        pages += 1
        if len(batch) < 1000 or pages >= 40:
            break
        batch = _get("/api/v3/aggTrades", {"symbol": symbol,
                     "fromId": batch[-1]["a"] + 1, "limit": 1000})
    new = to_df(rows) if rows else None
    df = new if old is None or old.empty else (
        pd.concat([old, new]) if new is not None else old)
    cutoff = df["time"].iloc[-1] - pd.Timedelta(minutes=window_min)
    state["trades"] = df[df["time"] >= cutoff].reset_index(drop=True)
    return state["trades"]


# ---------------- Tính toán (chỗ để bạn thêm công thức MPE) ----------------
def per_second(trades, smooth):
    t = trades.copy()
    t["sec"] = t["time"].dt.floor("s")
    buys, sells = t[t["side"] == "BUY"], t[t["side"] == "SELL"]
    S = pd.DataFrame({
        "price": t.groupby("sec")["p"].last(),
        "buy": buys.groupby("sec")["usd"].sum(),
        "sell": sells.groupby("sec")["usd"].sum(),
    })
    S = S.reindex(pd.date_range(S.index.min(), S.index.max(), freq="s"))
    S["price"] = S["price"].ffill()
    S = S.fillna(0.0)
    S["net"] = S["buy"] - S["sell"]
    S["cvd"] = S["net"].cumsum()
    S["buy_ma"] = S["buy"].rolling(smooth, min_periods=1).mean()
    S["sell_ma"] = S["sell"].rolling(smooth, min_periods=1).mean()
    S["net_ma"] = S["net"].rolling(smooth, min_periods=1).mean()
    return S


def fmt(x):
    for d, s in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= d:
            return f"{x / d:.2f}{s} $"
    return f"{x:.0f} $"


# ---------------- Biểu đồ ----------------
def make_fig(S, trades, whale_usd, smooth):
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.35, 0.25, 0.2, 0.2],
                        subplot_titles=("Giá & giao dịch lớn", f"Mua/s vs Bán/s (SMA {smooth})",
                                        "Net mua - bán / giây", "CVD thật"))
    fig.add_trace(go.Scatter(x=S.index, y=S["price"], line=dict(color="white", width=1),
                             name="Giá"), 1, 1)
    w = trades[trades["usd"] >= whale_usd]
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
    fig.update_layout(template="plotly_dark", height=820, margin=dict(l=10, r=10, t=40, b=10),
                      showlegend=False, uirevision="keep")
    return fig


# ---------------- Giao diện ----------------
def main():
    st.set_page_config(page_title="MPE Live", layout="wide")
    st.title("MPE Live - Tốc độ mua/bán từng giây")

    with st.sidebar:
        symbol = st.selectbox("Cặp", ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"])
        window = st.slider("Cửa sổ (phút)", 3, 30, 10)
        smooth = st.slider("Làm mượt (giây)", 1, 30, 10)
        whale = st.number_input("Ngưỡng cá voi (USD)", 10_000, 5_000_000, 100_000, 10_000)
        refresh = st.slider("Tự cập nhật mỗi (giây)", 1, 10, 3)

    if st.session_state.get("symbol") != symbol:
        st.session_state["symbol"] = symbol
        st.session_state["state"] = {}
    state = st.session_state["state"]

    @st.fragment(run_every=refresh)
    def live():
        try:
            trades = update_trades(symbol, window, state)
        except GeoBlocked as e:
            st.error(f"Binance chặn máy chủ này: {e}. Cần đổi nguồn dữ liệu (Bybit/OKX) hoặc chạy ở máy khác.")
            return
        except Exception as e:
            st.warning(f"Lỗi tải dữ liệu, sẽ thử lại: {e}")
            return
        if trades.empty:
            st.info("Chưa có giao dịch.")
            return
        S = per_second(trades, smooth)
        recent = S.tail(smooth)
        c = st.columns(5)
        c[0].metric("Giá", f"{S['price'].iloc[-1]:,.2f}")
        c[1].metric("Mua/s", fmt(recent["buy"].mean()))
        c[2].metric("Bán/s", fmt(recent["sell"].mean()))
        c[3].metric("Net/s", fmt(recent["net"].mean()))
        c[4].metric("CVD", fmt(S["cvd"].iloc[-1]))
        st.plotly_chart(make_fig(S, trades, whale, smooth), width="stretch")
        st.caption(f"{len(trades):,} giao dịch | cập nhật {S.index[-1]:%H:%M:%S} (giờ VN)")

    live()


main()
