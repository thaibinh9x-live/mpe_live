"""MPE Live - Mua/Bán từng giây + IER + Absorption (Binance aggTrades, miễn phí).
Bản công khai: dữ liệu được chia sẻ giữa mọi người dùng để không vượt giới hạn của Binance."""
import os
import threading
import time
import numpy as np
import pandas as pd
import requests
import streamlit as st

from mpe_core import per_second, add_impact, make_fig, fmt

# ======================= CẤU HÌNH CỦA BẠN =======================
# Điền link ủng hộ của bạn (để trống {} nếu chưa có). Ví dụ:
# SPONSOR_LINKS = {"GitHub Sponsors": "https://github.com/sponsors/ten-ban",
#                  "Ko-fi": "https://ko-fi.com/ten-ban"}
SPONSOR_LINKS = {}
QR_IMAGE = "assets/qr.png"     # (tùy chọn) ảnh mã QR ngân hàng/ví, đặt trong thư mục assets/
CONTACT = ""                   # (tùy chọn) email hoặc link liên hệ
# ================================================================

TZ = "Asia/Ho_Chi_Minh"
MAX_WINDOW = 30          # phút dữ liệu giữ chung trên máy chủ
MIN_INTERVAL = 2.0       # tối thiểu giây giữa 2 lần gọi Binance (dùng chung cho mọi người)
BIG_MIN_USD = 10_000     # chỉ giữ giao dịch lớn từ ngưỡng này để vẽ cá voi


# ---------------- Dữ liệu ----------------
class GeoBlocked(Exception):
    pass


# mã: (thị trường, tick size). "futures" = Binance USDⓈ-M, "spot" = giao ngay
SYMBOLS = {
    "BTCUSDT": ("spot", 0.01), "ETHUSDT": ("spot", 0.01),
    "SOLUSDT": ("spot", 0.01), "BNBUSDT": ("spot", 0.01),
    "XAUUSDT": ("futures", 0.01),    # vàng - Binance TradFi perpetual, chạy 24/7
    "PAXGUSDT": ("spot", 0.01),      # vàng token hóa (PAXG)
}
ENDPOINTS = {
    "spot": (["https://data-api.binance.vision", "https://api.binance.com"], "/api/v3/aggTrades"),
    "futures": (["https://fapi.binance.com"], "/fapi/v1/aggTrades"),
}


def _get(market, params):
    hosts, path = ENDPOINTS[market]
    err = None
    for host in hosts:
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


def update_trades(symbol, window_min, state, max_pages=60):
    """Lần đầu tải `window_min` phút, các lần sau chỉ tải phần mới (fromId)."""
    market = SYMBOLS[symbol][0]
    now_ms = int(time.time() * 1000)
    old = state.get("trades")
    if old is None or old.empty:
        batch = _get(market, {"symbol": symbol,
                     "startTime": now_ms - window_min * 60000, "limit": 1000})
    else:
        batch = _get(market, {"symbol": symbol,
                     "fromId": int(old["a"].iloc[-1]) + 1, "limit": 1000})
    rows, pages = [], 0
    while batch:
        rows += batch
        pages += 1
        if len(batch) < 1000 or pages >= max_pages:
            break
        batch = _get(market, {"symbol": symbol,
                     "fromId": batch[-1]["a"] + 1, "limit": 1000})
    new = to_df(rows) if rows else None
    df = new if old is None or old.empty else (
        pd.concat([old, new]) if new is not None else old)
    if df is None or df.empty:
        return
    cutoff = df["time"].iloc[-1] - pd.Timedelta(minutes=window_min)
    state["trades"] = df[df["time"] >= cutoff].reset_index(drop=True)   # gán đối tượng mới (an toàn đa luồng)


# ---------------- Kho dữ liệu DÙNG CHUNG cho mọi người dùng ----------------
@st.cache_resource
def get_store():
    return {}


def _new_entry():
    return {"lock": threading.Lock(), "trades": None, "last": 0.0, "ver": 0, "err": None}


def refresh_shared(symbol):
    """Dù có 1 hay 1000 người xem, mỗi cặp chỉ gọi Binance tối đa 1 lần / MIN_INTERVAL giây."""
    e = get_store().setdefault(symbol, _new_entry())
    first = e["trades"] is None
    if not first and time.time() - e["last"] < MIN_INTERVAL:
        return e
    if not e["lock"].acquire(blocking=first):    # người khác đang cập nhật -> dùng dữ liệu hiện có
        return e
    try:
        if e["trades"] is not None and time.time() - e["last"] < MIN_INTERVAL:
            return e
        try:
            update_trades(symbol, MAX_WINDOW, e)
            e["ver"] += 1
            e["err"] = None
        except Exception as ex:
            e["err"] = ex
        e["last"] = time.time()
    finally:
        e["lock"].release()
    return e


# ---------------- Tính toán ----------------
@st.cache_data(ttl=30, max_entries=100, show_spinner=False)
def compute(symbol, version, window, smooth, lookback, tick, win, fit):
    """Tính một lần, dùng chung cho mọi người có cùng thiết lập."""
    trades = get_store()[symbol]["trades"]
    cutoff = trades["time"].iloc[-1] - pd.Timedelta(minutes=window)
    tw = trades[trades["time"] >= cutoff]
    S = add_impact(per_second(tw, smooth, lookback, tick), win, fit)
    big = tw[tw["usd"] >= BIG_MIN_USD].reset_index(drop=True)
    return S, big, len(tw)


# ---------------- Giao diện ----------------
def sidebar_support():
    st.sidebar.divider()
    st.sidebar.markdown("**Ủng hộ dự án**")
    st.sidebar.caption("MPE Live miễn phí. Nếu thấy hữu ích, bạn có thể ủng hộ để mình tiếp tục phát triển.")
    for name, url in SPONSOR_LINKS.items():
        st.sidebar.link_button(name, url, width="stretch")
    if os.path.exists(QR_IMAGE):
        st.sidebar.image(QR_IMAGE, caption="Quét mã để ủng hộ")
    if CONTACT:
        st.sidebar.caption(f"Liên hệ: {CONTACT}")


def main():
    st.set_page_config(page_title="MPE Live", layout="wide")
    st.title("MPE Live - Mua/Bán từng giây + IER + Absorption")
    st.caption("Miễn phí • dữ liệu giao dịch thật từ Binance • công cụ tham khảo, "
               "KHÔNG phải lời khuyên đầu tư")

    with st.sidebar:
        symbol = st.selectbox("Cặp", list(SYMBOLS))
        window = st.slider("Cửa sổ (phút)", 5, MAX_WINDOW, 20)
        smooth = st.slider("Làm mượt (giây)", 1, 30, 10)
        lookback = st.slider("Lookback IER/Absorption (giây)", 10, 120, 30)
        win = st.slider("Cửa sổ tác động giá (giây)", 15, 300, 60)
        fit_min = st.slider("Học hệ số λ từ (phút)", 2, 15, 5)
        whale = st.number_input("Ngưỡng cá voi (USD)", BIG_MIN_USD, 5_000_000, 100_000, 10_000)
        refresh = st.slider("Tự cập nhật mỗi (giây)", 2, 10, 3)
    sidebar_support()

    @st.fragment(run_every=refresh)
    def live():
        e = refresh_shared(symbol)
        if e["trades"] is None or e["trades"].empty:
            if isinstance(e["err"], GeoBlocked):
                st.error(f"Binance chặn máy chủ này: {e['err']}. Cần đổi nguồn dữ liệu.")
            elif e["err"]:
                st.warning(f"Lỗi tải dữ liệu, sẽ thử lại: {e['err']}")
            else:
                st.info("Đang tải dữ liệu lần đầu, vui lòng chờ vài giây...")
            return
        S, big, n = compute(symbol, e["ver"], window, smooth, lookback, SYMBOLS[symbol][1], win, fit_min * 60)
        recent, last = S.tail(smooth), S.iloc[-1]
        c = st.columns(5)
        c[0].metric("Giá", f"{last['price']:,.2f}")
        c[1].metric("Mua/s", fmt(recent["buy"].mean()))
        c[2].metric("Bán/s", fmt(recent["sell"].mean()))
        c[3].metric("Net/s", fmt(recent["net"].mean()))
        c[4].metric("CVD", fmt(last["cvd"]))
        d = st.columns(5)
        d[0].metric("IER", f"{recent['ier_ratio'].mean():.2f}")
        d[1].metric("Absorption", f"{last['absorption_ma']:.2f}" if pd.notna(last["absorption_ma"]) else "-")
        d[2].metric(f"Dòng ròng {win}s", fmt(last["flow_win"]) if pd.notna(last["flow_win"]) else "-")
        d[3].metric("λ: $ giá / 1M$ ròng", f"{last['lam_usd']:.2f}" if pd.notna(last["lam_usd"]) else "-")
        if pd.notna(last["flow_eff_z"]):
            z = last["flow_eff_z"]
            tag = "bị hấp thụ" if z < -2 else ("đi quá mức" if z > 2 else "bình thường")
            d[4].metric("Hiệu quả dòng tiền", f"{z:+.1f}", tag, delta_color="off")
        else:
            d[4].metric("Hiệu quả dòng tiền", "-")
        st.plotly_chart(make_fig(S, big, whale, smooth, lookback, win), width="stretch")
        note = f"{n:,} giao dịch | cập nhật {S.index[-1]:%H:%M:%S} (giờ VN)"
        if e["err"]:
            note += " | đang dùng dữ liệu cũ do lỗi kết nối"
        st.caption(note)

    live()

    with st.expander("Lưu ý quan trọng & cách đọc chỉ báo"):
        st.markdown(
            "- **Không phải lời khuyên đầu tư.** Giao dịch tiền mã hóa có rủi ro cao, bạn có thể mất toàn bộ vốn. "
            "Chỉ báo không đảm bảo lợi nhuận.\n"
            "- **Mua/Bán:** phân loại theo phía taker của từng giao dịch thật (không ước lượng từ nến).\n"
            "- **IER** = (Khối lượng / Biên độ giá) so với trung bình; **Absorption** = RVOL × IER × (1 − tiến triển giá). "
            "Mỗi giây được coi là một thanh dữ liệu.\n"
            "- **Tác động giá:** λ = giá thường đi bao nhiêu USD cho mỗi 1 triệu $ dòng tiền ròng (học từ quá khứ gần). 'Đáng lẽ đi' = λ × dòng tiền ròng; 'Hiệu quả dòng tiền' < -2 nghĩa là dòng tiền lớn nhưng giá đi ít hơn hẳn kỳ vọng (bị hấp thụ). Đây là mô tả cái ĐÃ xảy ra, chưa phải dự báo.\n"
            "- Dữ liệu từ API công khai của Binance, có thể trễ hoặc gián đoạn.")


main()
