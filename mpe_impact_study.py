"""
KIỂM CHỨNG: khi dòng tiền ròng lớn nhưng giá đi ÍT hơn kỳ vọng (bị hấp thụ) hoặc NHIỀU hơn kỳ vọng,
giá SAU ĐÓ có đi tiếp / đảo chiều một cách đáng kể không?

Cài:  pip install requests pandas numpy
Chạy thử logic bằng dữ liệu ngẫu nhiên (kết quả phải ~0, không có "lợi thế"):
      python mpe_impact_study.py --synthetic
Dữ liệu thật (Binance, miễn phí):
      python mpe_impact_study.py --market futures --start 2026-12-01 --end 2026-12-14
"""
import argparse
import numpy as np
import pandas as pd
import mpe_backtest as bt
from mpe_core import add_impact


def groups(S, qflow, zthr):
    flow = S["flow_win"].abs()
    thr = flow.rolling(3600, min_periods=600).quantile(qflow).shift(1)   # ngưỡng "dòng tiền lớn" chỉ dùng quá khứ
    big = flow >= thr
    z = S["flow_eff_z"]
    return {
        "BỊ HẤP THỤ (z < -thr)": big & (z < -zthr),
        "ĐI QUÁ MỨC (z > +thr)": big & (z > zthr),
        "BÌNH THƯỜNG (|z| <= thr)": big & (z.abs() <= zthr),
    }


def study(S, win, fit, horizons, qflow=0.9, zthr=2.0, split=0.6):
    S = add_impact(S, win, fit)
    c, sign = S["close"], np.sign(S["flow_win"])
    cut = int(len(S) * split)
    rows = []
    for name, mask in groups(S, qflow, zthr).items():
        for h in horizons:
            # lợi suất tương lai (bps), nhân với hướng dòng tiền: dương = giá ĐI TIẾP theo hướng dòng tiền
            fwd = ((c.shift(-h) / c - 1) * 1e4 * sign)
            step = max(h, win)                                   # lấy mẫu thưa để các quan sát gần như độc lập
            pos = np.arange(len(S))
            pick = mask.to_numpy() & fwd.notna().to_numpy() & (pos % step == 0)
            r = {"nhóm": name, "sau (giây)": h}
            for tag, sel in (("IS", pick & (pos < cut)), ("OOS", pick & (pos >= cut))):
                v = fwd.to_numpy()[sel]
                r[f"{tag}_n"] = len(v)
                r[f"{tag}_TB_bps"] = v.mean() if len(v) else np.nan
                if tag == "OOS":
                    r["OOS_t"] = v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 2 and v.std() > 0 else np.nan
            rows.append(r)
    return S, pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--market", default="futures", choices=["spot", "futures"])
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--win", type=int, default=60, help="cửa sổ đo dòng tiền & giá đi (giây)")
    ap.add_argument("--fit", type=int, default=1800, help="số giây học λ")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    S = bt.synthetic_seconds(days=3) if a.synthetic else bt.load_range(a.symbol, a.start, a.end, a.market)
    S["net"] = S["buy"] - S["sell"]
    print(f"Dữ liệu: {S.index[0]} -> {S.index[-1]} ({len(S):,} giây)")
    S, res = study(S, a.win, a.fit, horizons=[30, 60, 300, 900])
    lam = (S["lam_usd"] / S["close"] * 1e4).dropna()
    print(f"\nλ (bps cho mỗi 1 triệu $ ròng): trung vị {lam.median():.2f}, "
          f"% thời gian λ>0: {(lam > 0).mean():.0%}  (λ phải dương và ổn định thì mô hình mới có nghĩa)")
    print("\nTB lợi suất TƯƠNG LAI theo hướng dòng tiền (bps; dương = giá đi tiếp, âm = đảo chiều):\n")
    print(res.round(2).to_string(index=False))
    print("\nĐọc kết quả: chỉ có ý nghĩa khi OOS_t > 2 (hoặc < -2) VÀ |OOS_TB_bps| lớn hơn chi phí giao dịch ~12 bps.")
    print("OOS = phần dữ liệu cuối chưa từng dùng để chọn gì cả. Số nhóm x mốc thời gian là 12 phép thử,")
    print("nên một ô lẻ loi 'đẹp' có thể chỉ là may mắn.")
