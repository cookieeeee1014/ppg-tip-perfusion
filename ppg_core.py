# -*- coding: utf-8 -*-
"""
ppg_core.py — 指尖 PPG / qCRT 分析核心

輸入：一段手機錄影（mp4 / avi），依現場操作：
    先讓指尖輕放幾秒（量 PI）→ 用指尖往下壓到秤讀數 500 g（壓白）→ 放開（回血）
    程式自動找出按壓起點與放開起點，**不要求**精準的 15 / 5 / 10 秒。

輸出：時間序列、PI、心率、qCRT90，以及兩手比較後的燈號。

設計原則
  1. 只用綠光通道的平均亮度（血氧吸收變化在綠光最明顯）。
  2. 每一次按壓都重新定義 0 % 與 100 %，所以不需要絕對亮度。
  3. 所有門檻集中在 CFG / LIGHT_CFG，現場要改只改這兩個 dict。

這個檔案不 import streamlit，可以直接寫成 CLI 或跑自我測試：
    python ppg_core.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import butter, filtfilt, find_peaks, medfilt

try:  # OpenCV 只在讀影片時需要，讓自我測試可以在沒裝的環境跑
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


# ---------------------------------------------------------------- 參數
# 影像與訊號處理參數
CFG = {
    "roi": 0.40,          # 取畫面正中央 40% 的正方形
    "roi_max_px": 160,    # ROI 先縮到 160 px 再平均（快 10 倍，平均值幾乎不變）
    "sat_hi": 245,        # 過曝：像素 > 這個值就算爆掉
    "sat_lo": 15,         # 過暗
    "sat_frac": 0.15,     # 爆掉或全黑的像素超過 15% → 要求重拍
    "band": (0.7, 4.0),   # Hz，對應心率 42–240 bpm
    "rest_sec": 15.0,     # 按壓前最多取幾秒當靜止段（建議至少 5 秒）
    "press_sec": 5.0,     # 建議壓白長度（只當提示，不再用來硬對齊）
    "release_sec": 10.0,  # 建議放開後錄多久（程式會用到片尾，自動裁切）
    "min_fps": 24.0,      # 低於這個 frame rate 會漏掉脈波
}

# 燈號門檻 —— ⚠ 這些是「暫定值」，不是文獻值。
# 必須等你們用自己的受試者資料（健側 vs 包紮側）回頭校正，
# 校正方式：把所有樣本的 ratio_pi / ratio_qcrt 畫散佈圖，看健康組落在哪。
LIGHT_CFG = {
    "ratio_pi_red": 0.60,      # 患側 PI / 健側 PI 低於此 → 血流明顯被壓掉
    "ratio_pi_yellow": 0.80,
    "ratio_qcrt_red": 1.50,    # 患側 qCRT / 健側 qCRT 高於此 → 回血明顯變慢
    "ratio_qcrt_yellow": 1.20,
}


class VideoError(RuntimeError):
    """影片打不開或解碼失敗（最常見：iPhone 的 HEVC / .mov）。"""


# ---------------------------------------------------------------- 影片
def read_video(path: str, cfg: dict = CFG, progress=None) -> dict:
    """
    逐格讀影片，回傳綠光通道平均亮度的時間序列。

    回傳 dict:
        t         (N,) 秒
        sig       (N,) 綠光平均亮度（0–255）
        fps       float
        frames    int
        sat_bad   爆掉/全黑的像素比例（整段的最大值）
        width/height  原始畫面尺寸
    """
    if cv2 is None:
        raise VideoError("這個環境沒有 opencv，請 pip install opencv-python-headless")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(
            "影片打不開或無法解碼。iPhone 預設可能是 HEVC，"
            "請在相機設定改成「最相容」（H.264），或用 Open Camera 錄 mp4。"
        )

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1.0:  # 少數容器讀不到 fps
        fps = 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    sig, sat_bad = [], []
    width = height = 0
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if k == 0:
            height, width = frame.shape[:2]

        # 中央正方形 ROI（排除邊緣雜光）
        side = max(8, int(min(height, width) * cfg["roi"]))
        y0 = (height - side) // 2
        x0 = (width - side) // 2
        roi = frame[y0:y0 + side, x0:x0 + side]

        # 縮小再平均：1080p 的 ROI 縮到 160 px，速度快一個數量級
        if side > cfg["roi_max_px"]:
            roi = cv2.resize(roi, (cfg["roi_max_px"], cfg["roi_max_px"]),
                             interpolation=cv2.INTER_AREA)

        g = roi[:, :, 1].astype(np.float32)          # OpenCV 是 BGR
        sig.append(float(g.mean()))
        sat_bad.append(float(np.mean((g > cfg["sat_hi"]) | (g < cfg["sat_lo"]))))

        k += 1
        if progress and k % 30 == 0:
            progress(k, n_total)

    cap.release()
    if len(sig) < 10:
        raise VideoError("只讀到很少的畫面，影片可能損毀或不是影片檔。")

    return {
        "t": np.arange(len(sig), dtype=float) / fps,
        "sig": np.asarray(sig, dtype=float),
        "fps": fps,
        "frames": len(sig),
        # 用中位數判「整段是不是壞的」：單一幀的過曝（例如按壓那一下整片變白）
        # 不該讓整支影片退件，只該提醒。
        "sat_bad": float(np.median(sat_bad)),
        "sat_bad_max": float(np.max(sat_bad)),
        "width": width,
        "height": height,
    }


# ---------------------------------------------------------------- 濾波
def bandpass(x: np.ndarray, fs: float, band=(0.7, 4.0), order: int = 3) -> np.ndarray:
    """零相位帶通（filtfilt），去掉呼吸漂移與高頻雜訊。"""
    lo, hi = band
    nyq = fs / 2.0
    lo_n, hi_n = max(lo / nyq, 1e-6), min(hi / nyq, 0.99)
    b, a = butter(order, [lo_n, hi_n], btype="band")
    if len(x) < 3 * max(len(a), len(b)):
        return x - np.mean(x)
    return filtfilt(b, a, x)


def heart_rate(x_filt: np.ndarray, fs: float) -> float | None:
    """從帶通後的波形估心率（bpm）；估不到回 None。"""
    if len(x_filt) < fs:
        return None
    prom = 0.35 * np.std(x_filt)
    if prom <= 0:
        return None
    peaks, _ = find_peaks(x_filt, distance=int(fs * 60 / 240), prominence=prom)
    if len(peaks) < 3:
        return None
    return float(60.0 * fs / np.median(np.diff(peaks)))


def beat_cv(x_filt: np.ndarray, fs: float) -> float | None:
    """峰間隔的變異係數：0.05–0.12 是正常竇性心律，> 0.25 多半是雜訊不是心跳。"""
    if len(x_filt) < fs:
        return None
    prom = 0.35 * np.std(x_filt)
    if prom <= 0:
        return None
    peaks, _ = find_peaks(x_filt, distance=int(fs * 60 / 240), prominence=prom)
    if len(peaks) < 4:
        return None
    d = np.diff(peaks) / fs
    return float(np.std(d) / np.mean(d)) if np.mean(d) > 0 else None


# ---------------------------------------------------------------- 段落
def rhythm_stats(x_filt: np.ndarray, fs: float) -> dict:
    """心跳節律的完整統計：心率、峰間隔變異、SDNN、RMSSD。"""
    empty = {"hr": None, "cv": None, "sdnn_ms": None, "rmssd_ms": None,
             "n_beats": 0, "rr": None, "peaks": None}
    if len(x_filt) < fs:
        return empty
    prom = 0.35 * np.std(x_filt)
    if prom <= 0:
        return empty
    peaks, _ = find_peaks(x_filt, distance=int(fs * 60 / 240), prominence=prom)
    if len(peaks) < 3:
        return empty
    rr = np.diff(peaks) / fs
    out = {
        "hr": float(60.0 / np.median(rr)),
        "cv": float(np.std(rr) / np.mean(rr)),
        "sdnn_ms": float(np.std(rr) * 1000.0),
        "rmssd_ms": float(np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000.0) if len(rr) > 1 else None,
        "n_beats": int(len(peaks)),
        "rr": rr,
        "peaks": peaks,
    }
    return out


def _detect_press_detail(t: np.ndarray, sig: np.ndarray, cfg: dict = CFG) -> dict | None:
    """
    自動找「壓白」事件。只認變亮（指尖被壓 → 血被擠走 → 更透光 → 亮度上升），
    不假設 15 / 5 / 10 秒，起點與放開點都由訊號決定。

    回傳 dict：p0（壓白起點）、p1（放開起點＝回血起點）、base、plateau、step；
    找不到回 None。
    """
    fs = 1.0 / float(t[1] - t[0])
    n = len(sig)
    if n < max(4, int(1.0 * fs)):
        return None
    k = int(round(0.4 * fs)) | 1
    x = medfilt(sig, kernel_size=(k,))
    n_base = max(int(round(3.0 * fs)), 3)
    base = float(np.median(x[: min(n, n_base)]))
    d = x - base
    peak = float(d.max())
    if not np.isfinite(peak) or peak <= 1e-6:
        return None

    # 1) 高於 60% 峰值的連續段（至少 1 秒），取面積最大者＝壓白平台
    thr = 0.6 * peak
    idx = np.where(d >= thr)[0]
    if len(idx) == 0:
        return None
    runs, a0, prev = [], int(idx[0]), int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i == prev + 1:
            prev = i
            continue
        runs.append((a0, prev))
        a0 = prev = i
    runs.append((a0, prev))
    min_len = max(1, int(round(1.0 * fs)))
    runs = [rb for rb in runs if rb[1] - rb[0] + 1 >= min_len]
    if not runs:
        return None
    a, b = max(runs, key=lambda rb: float(np.sum(d[rb[0]: rb[1] + 1])))
    plateau = float(np.median(x[a: b + 1]))
    step = plateau - base
    if not np.isfinite(step) or step <= 1e-6:
        return None

    # 2) 壓白起點：從平台往回走，直到低於 8% 幅度
    p0 = a
    tol0 = 0.08 * step
    while p0 > 0 and d[p0 - 1] > tol0:
        p0 -= 1

    # 3) 放開起點＝壓白平台最後一次還在 P − 5% 幅度以上的點
    #    （壓白中間可能會有小凹陷／手指微動，不能取「第一次掉下去」）
    b_ext = min(n - 1, b + int(round(0.5 * fs)))
    above = np.where(x[a: b_ext + 1] >= plateau - 0.05 * step)[0]
    if len(above) == 0:
        return None
    r = int(a + above[-1] + 1)
    r = min(r, n - 1)
    if r <= p0 + 2:
        return None
    return {
        "p0": int(p0), "p1": int(r),
        "base": base, "plateau": plateau, "step": float(step),
        "peak": peak, "a": int(a), "b": int(b),
    }


def detect_press(t: np.ndarray, sig: np.ndarray, cfg: dict = CFG) -> tuple[int, int]:
    """回傳 (壓白起點, 放開起點) 的幀索引；找不到時回 (0, 0)。"""
    det = _detect_press_detail(t, sig, cfg)
    if det is None:
        return 0, 0
    return det["p0"], det["p1"]


def split_segments(t: np.ndarray, sig: np.ndarray, press: tuple[int, int], cfg: dict = CFG):
    """回傳 (靜止段, 壓白段, 回血段) 的切片索引。
    靜止段：按壓前最多 rest_sec 秒；回血段：放開後到片尾（擬合時會自動裁切）。"""
    fs = 1.0 / float(t[1] - t[0])
    p0, p1 = press
    r0 = max(0, p0 - int(round(cfg["rest_sec"] * fs)))
    return slice(r0, p0), slice(p0, p1), slice(p1, len(sig))


# ---------------------------------------------------------------- 指標
def perfusion_index(i_rest: np.ndarray, fs: float, cfg: dict = CFG) -> dict:
    """
    PI = AC / DC × 100 %
      DC：靜止期原始綠光平均（皮膚 + 靜態組織的吸光基準）
      AC：帶通後的振幅，取第 95 與第 5 百分位數的差
          （比 peak-to-peak 抗單次微晃）
    """
    dc = float(np.median(i_rest))
    f = bandpass(i_rest, fs, cfg["band"])
    ac = float(np.percentile(f, 95) - np.percentile(f, 5))
    pi = ac / dc * 100.0 if dc > 0 else float("nan")
    return {
        "dc": dc,
        "ac": ac,
        "pi": pi,
        "hr": rhythm_stats(f, fs)["hr"],
        "rhythm": rhythm_stats(f, fs),
        "hr_legacy": heart_rate(f, fs),
        "beat_cv": beat_cv(f, fs),
        "wave": f,
        "noise": float(np.std(np.diff(f))) if len(f) > 2 else float("nan"),
    }


def recovery_curve(i_sig: np.ndarray, segs, fs: float,
                   i_base: float | None = None,
                   i_blanch: float | None = None) -> dict | None:
    """
    把回血段（放開後）擬合一階回復模型，輸出 qCRT90。

        P  = 壓白平台亮度（i_blanch，放開瞬間的亮度）
        C  = 回血完成後的穩定亮度（自由擬合，不必等於按壓前基準）
        y(t) = C + (P − C)·exp(−max(t − t0, 0)/τ)
        qCRT90 = τ · ln 10 ≈ 2.303 τ        （t0 另外回報）

    與舊版相比：
      - 視窗自動裁切：剪尾 0.3 s、切掉穩定期之後的位移/干擾、找到穩定後就停。
      - C 限制在「視窗尾段中位數 ±15% 壓白幅度」內（避免不可辨識的超長 τ）。
      - 不再用「放開後前 2.5 秒最暗點」跳過回血（那會把慢放的回血整個切掉）。
    i_base / i_blanch 可由事件偵測直接傳入；不傳就從靜止段/壓白段自己估。
    """
    s_rest, s_press, s_rel = segs
    rest = np.asarray(i_sig[s_rest], dtype=float)
    press = np.asarray(i_sig[s_press], dtype=float)
    rel = np.asarray(i_sig[s_rel], dtype=float)
    if len(press) < 3 or len(rel) < max(5, int(1.5 * fs)):
        return None

    if i_base is None:
        i_base = float(np.median(rest[-max(1, int(3 * fs)):]))
    if i_blanch is None:
        dev = press - i_base
        sign = 1.0 if abs(dev.max()) >= abs(dev.min()) else -1.0
        b_ext = press[sign * dev >= 0]
        if len(b_ext) == 0:
            return None
        i_blanch = float(np.percentile(b_ext, 95 if sign > 0 else 5))
    i_base = float(i_base)
    i_blanch = float(i_blanch)
    step = i_blanch - i_base
    if abs(step) < 1e-6:
        return None
    direction = 1.0 if step > 0 else -1.0   # 回復時亮度變化的方向（壓白變亮→往下降）
    amp = abs(step)

    # 尾巴 0.3 秒常是手離開畫面／碰到手機，剪掉
    if len(rel) > max(6, int(1.0 * fs)):
        rel = rel[: max(6, len(rel) - int(0.3 * fs))]

    # 切掉「穩定期之後又出現的移動／干擾」：前 1 秒很平、接著 0.3 秒朝基準方向掉 >10% 幅度
    y_sm = medfilt(rel, kernel_size=(int(round(0.2 * fs)) | 1,)) if len(rel) > 2 else rel.copy()
    cut = len(rel)
    i = int(round(1.5 * fs))
    win = max(1, int(round(1.0 * fs)))
    kstep = max(1, int(round(0.3 * fs)))
    while i < len(rel) - kstep:
        lo = max(0, i - win)
        win_rng = float(np.max(y_sm[lo: i + 1]) - np.min(y_sm[lo: i + 1]))
        move = direction * float(y_sm[i] - y_sm[i + kstep])
        if win_rng <= 0.10 * amp and move > 0.10 * amp:
            cut = i
            break
        i += 1
    if cut < len(rel):
        rel = rel[:cut]
    if len(rel) < max(5, int(0.8 * fs)):
        return None

    tt_all = np.arange(len(rel), dtype=float) / fs
    tail_n = max(1, int(round(0.5 * fs)))

    def _fit(tt_, yy_):
        tmax = min(3.0, 0.6 * float(tt_[-1])) if len(tt_) else 3.0
        tail_med = float(np.median(yy_[-tail_n:]))
        lo_c = tail_med - 0.15 * amp
        hi_c = tail_med + 0.15 * amp
        try:
            popt_, _ = curve_fit(_model, tt_, yy_, p0=[0.0, 1.0, tail_med],
                                 bounds=([0.0, 0.05, lo_c], [tmax, 20.0, hi_c]),
                                 maxfev=20000)
        except Exception:
            return None
        return [float(popt_[0]), float(popt_[1]), float(popt_[2])]

    def _model(tt_, t0_, tau_, c_):
        return c_ + (i_blanch - c_) * np.exp(-np.clip(tt_ - t0_, 0.0, None) / tau_)

    popt = _fit(tt_all, rel)
    if popt is None:
        return None

    # 穩定後就停：找第一個連續 0.8 秒都在 C ± 5% 幅度內的位置，往後延 0.5 秒
    k_hold = max(1, int(round(0.8 * fs)))
    k_ext = max(1, int(round(0.5 * fs)))
    tt = tt_all
    for _ in range(2):
        t0c, tauc, cc = popt
        within = np.abs(rel - cc) <= 0.05 * amp
        j_settle, run = None, 0
        for j in range(len(rel)):
            if within[j]:
                run += 1
                if run >= k_hold:
                    j_settle = j - k_hold + 1
                    break
            else:
                run = 0
        if j_settle is None:
            break
        end = min(len(rel), j_settle + k_hold + k_ext)
        if end >= len(rel) or end < max(int(1.0 * fs), int(0.15 * len(rel))):
            break
        rel_cut = rel[:end]
        if float(np.std(rel_cut)) < 1e-9:
            break
        popt_new = _fit(tt[:end], rel_cut)
        if popt_new is None:
            break
        rel, tt, popt = rel_cut, tt[:end], popt_new

    t0, tau, c_asym = popt
    if not np.isfinite(tau) or tau <= 0 or tau > 20:
        return None
    c_span = c_asym - i_blanch
    if abs(c_span) < 0.05 * amp:
        return None
    r = np.clip((rel - i_blanch) / c_span, 0.0, 1.0)
    r_fit = _model(tt, t0, tau, c_asym)
    r_fit_norm = np.clip((r_fit - i_blanch) / c_span, -0.5, 2.0)
    ss_res = float(np.sum((rel - r_fit) ** 2))
    ss_tot = float(np.sum((rel - rel.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    return {
        "t": tt,
        "r": r,
        "i_rel": rel,
        "r_fit": r_fit,
        "r_fit_norm": r_fit_norm,
        "tau": tau,
        "t0": t0,
        "qcrt90": tau * np.log(10.0),
        "r2": r2,
        "i_base": i_base,
        "i_blanch": i_blanch,
        "y0": i_blanch,
        "c_asym": c_asym,
        "baseline_shift": float((c_asym - i_base) / step),
        "step": float(step),
        "window_sec": float(len(rel) / fs),
    }


def analyze_hand(path: str, cfg: dict = CFG, progress=None) -> dict:
    """跑完一隻手（一個影片檔）的完整分析；自動找按壓與放開時刻。"""
    v = read_video(path, cfg, progress=progress)
    fs = v["fps"]
    sig = v["sig"]
    t = v["t"]
    n = len(t)

    if fs < cfg["min_fps"]:
        return {"ok": False, "reason": f"frame rate 只有 {fs:.0f} fps，"
                                       f"至少要 {cfg['min_fps']:.0f} fps 才抓得到脈波", **v}
    if v["sat_bad"] > cfg["sat_frac"]:
        return {"ok": False,
                "reason": f"整段有 {v['sat_bad']*100:.0f}% 的像素過曝或全黑（門檻 "
                          f"{cfg['sat_frac']*100:.0f}%），請調整遮光罩重拍",
                **v}

    have_sec = n / fs
    if have_sec < 6.0:
        return {"ok": False,
                "reason": f"影片只有 {have_sec:.1f} 秒，太短了：至少要 6 秒"
                          f"（先輕放幾秒 → 壓一次 → 放開後再錄 1.5 秒以上；建議整段 15–30 秒）。",
                **v}

    det = _detect_press_detail(t, sig, cfg)
    if det is None:
        # 給方向性的提示：只看到變暗事件 vs 完全沒有事件
        x = medfilt(sig, kernel_size=(max(3, int(round(0.4 * fs)) | 1),))
        base = float(np.median(x[: max(int(3 * fs), 3)]))
        d = x - base
        dark = float(-d.min()) if d.size else 0.0
        bright = float(d.max()) if d.size else 0.0
        if base > 1e-6 and dark > 0.03 * base and dark > 1.5 * bright:
            hint = ("只看到「變暗」的事件。壓白在物理上會變亮（血被擠走→更透光），所以可能是："
                    "① 錄影開始前手指就已經壓著（缺未按壓的基準）；② 壓與放的順序反了；③ 中途光線變了。")
        else:
            hint = ("請確認：① 手指完整蓋住鏡頭與閃光燈、不漏光；"
                    "② 有真的把指尖壓到發白（整台裝置放秤上歸零，用指尖往下壓到 500 g）；"
                    "③ 壓完後放開，手指留在原位。")
        return {"ok": False, "reason": f"偵測不到壓白事件：亮度沒有明顯變亮。{hint}", **v}

    press = (det["p0"], det["p1"])
    segs = split_segments(t, sig, press, cfg)
    rest_sec_avail = float(press[0] - segs[0].start) / fs
    if rest_sec_avail < 3.0:
        return {"ok": False,
                "reason": f"按壓前只有 {rest_sec_avail:.1f} 秒的靜止段，至少要 3 秒"
                          f"（建議 10 秒以上，PI 會比較穩）。",
                "press": press, **v}
    rel_avail = float(n - press[1]) / fs
    if rel_avail < 1.5:
        return {"ok": False,
                "reason": f"放開後只有 {rel_avail:.1f} 秒的影片，至少要 1.5 秒的回血畫面"
                          f"（建議放開後再錄 8–10 秒）。",
                "press": press, **v}

    pi = perfusion_index(sig[segs[0]], fs, cfg)
    rec = recovery_curve(sig, segs, fs, i_base=det["base"], i_blanch=det["plateau"])

    if not np.isfinite(pi["pi"]) or pi["pi"] < 0.05:
        return {"ok": False, "reason": "AC 幾乎是 0，訊號太弱（可能沒對到鏡頭或遮光不足）",
                "press": press, "pi": pi, **v}
    if rec is None:
        return {"ok": False,
                "reason": "回血曲線擬合失敗（放開後亮度沒有朝基準回復，或回血段太短）",
                "press": press, "pi": pi, **v}

    span_frac = abs(rec["i_base"] - rec["i_blanch"]) / max(1e-9, rec["i_base"])
    if span_frac < 0.03:
        return {"ok": False,
                "reason": f"偵測不到明顯的壓白（亮度只變了 {span_frac*100:.1f}%）。"
                          f"通常是沒壓到指尖發白（整台裝置放秤上歸零、指尖壓到 500 g），或壓了但沒有遮光。",
                "press": press, "pi": pi, "recovery": rec, **v}

    rel_sec = rel_avail
    rec["rel_sec"] = float(rel_sec)
    rec["censored"] = bool(rec["qcrt90"] > 0.9 * rel_sec)

    if rec["r2"] < 0.60:
        return {"ok": False,
                "reason": f"回血曲線不平順（R² = {rec['r2']:.2f}）：放開後亮度不是單純的回復曲線，"
                          f"通常是指尖在放開後移動、或遮光罩漏光。可看「回血曲線」圖確認。",
                "press": press, "pi": pi, "recovery": rec, **v}

    warn = []
    press_sec = float(press[1] - press[0]) / fs
    if not (2.0 <= press_sec <= 10.0):
        warn.append(f"自動偵測的按壓時間是 {press_sec:.1f} 秒（建議 2–10 秒，不必抓準 5 秒）。")
    if rest_sec_avail < 8.0:
        warn.append(f"按壓前的靜止段只有 {rest_sec_avail:.1f} 秒（建議 10 秒以上，PI 會比較穩）。")
    if pi["hr"] is None:
        warn.append("抓不到穩定心跳，PI 可能被雜訊干擾。")
    elif pi.get("beat_cv") is not None and pi["beat_cv"] > 0.25:
        warn.append(f"心跳間隔忽長忽短（變異係數 {pi['beat_cv']:.2f}）："
                    f"這段抓到的可能不是穩定脈波，PI 請對照血氧機的 PI。")
    if rel_sec < 5.0:
        warn.append(f"放開後只錄了 {rel_sec:.1f} 秒（qCRT 建議至少 8–10 秒）。")
    if rec.get("censored"):
        warn.append(f"回血在 {rel_sec:.1f} 秒時還沒回到 9 成（擬合估計需 {rec['qcrt90']:.0f} 秒）："
                    f"qCRT90 只能當下限，建議回血段拉到 15–20 秒，或壓小力一點。")

    step_signed = rec["i_blanch"] - rec["i_base"]
    blanch_frac = abs(step_signed) / max(1e-9, rec["i_base"])
    if step_signed < -0.10 * rec["i_base"]:
        warn.insert(0,
                    f"偵測到的「按壓」比前段基準還暗 {blanch_frac*100:.0f}%，"
                    f"但壓白在物理上一定變亮。這一組數字請直接丟掉，請照新做法重拍："
                    f"先輕放幾秒 → 指尖壓到秤讀數 500 g → 放開並讓手指留在原位。")
    elif blanch_frac > 0.60:
        warn.append(f"按壓時亮度變化 {blanch_frac*100:.0f}%，比血流能造成的還大，"
                    f"可能同時有位移或漏光；回血曲線請保守看待。")
    if abs(rec["baseline_shift"]) > 0.25:
        warn.append(f"回血後的穩定亮度與按壓前差 {rec['baseline_shift']*100:+.0f}% 的壓白幅度，"
                    f"放開後手指可能停在不同的位置；PI 沒問題，qCRT 建議重拍一次。")

    return {"ok": True, "reason": "", "warn": warn,
            "press": press, "segs": segs, "pi": pi, "recovery": rec,
            "quality": {
                "blanch_frac": float(blanch_frac),
                "baseline_shift": float(rec["baseline_shift"]),
                "release_sec": float(rel_sec),
                "press_sec": float(press_sec),
                "rest_sec": float(rest_sec_avail),
                "window_sec": float(rec.get("window_sec", rel_sec)),
            },
            **v}


# ---------------------------------------------------------------- 比較
def decide(healthy: dict, tight: dict, light: dict = LIGHT_CFG) -> dict:
    """
    兩隻手比一比：比率比絕對值可靠（抵銷不同手機的閃光燈亮度與膚色）。

        ratio_pi   = PI(患側) / PI(健側)     被壓住 → 變小
        ratio_qcrt = qCRT90(患側) / qCRT90(健側)   回血變慢 → 變大
    """
    pi_h, pi_t = healthy["pi"]["pi"], tight["pi"]["pi"]
    qc_h, qc_t = healthy["recovery"]["qcrt90"], tight["recovery"]["qcrt90"]
    r_pi = pi_t / pi_h if pi_h else float("nan")
    r_qc = qc_t / qc_h if qc_h else float("nan")

    red = (r_pi < light["ratio_pi_red"]) or (r_qc > light["ratio_qcrt_red"])
    yellow = (r_pi < light["ratio_pi_yellow"]) or (r_qc > light["ratio_qcrt_yellow"])
    if red:
        level, name = 0, "紅燈：疑似包紮過緊"
    elif yellow:
        level, name = 1, "黃燈：注意"
    else:
        level, name = 2, "綠燈：正常"

    return {
        "level": level,
        "name": name,
        "ratio_pi": float(r_pi),
        "ratio_qcrt": float(r_qc),
        "pi_healthy": float(pi_h),
        "pi_tight": float(pi_t),
        "qcrt_healthy": float(qc_h),
        "qcrt_tight": float(qc_t),
    }


# ---------------------------------------------------------------- 自我測試
def _synth(fs=30.0, pi=2.0, tau=2.0, dc=120.0, hr_bpm=72.0, noise=0.15, seed=7):
    """造一段有已知 PI 與已知 qCRT 的假訊號（順便給影片產生器用）。"""
    rng = np.random.default_rng(seed)
    n_rest, n_press = int(15 * fs), int(5 * fs)
    n_rel = int(10 * fs)
    n = n_rest + n_press + n_rel
    t = np.arange(n) / fs

    # 靜止期：心跳正弦 + 微雜訊
    ac_amp = dc * pi / 100.0 / 1.9          # 讓 P95−P5 剛好等於 pi × DC
    heart = ac_amp * np.sin(2 * np.pi * hr_bpm / 60.0 * t[:n_rest])
    rest = dc + heart + rng.normal(0, noise, n_rest)

    # 壓白：亮度往 +40 偏（變白），5 秒平台
    press = np.full(n_press, dc + 40.0) + rng.normal(0, noise, n_press)

    # 放開：用一階模型回到基準（回到 dc）
    tt = np.arange(n_rel) / fs
    rel = (dc + 40.0) + (dc - (dc + 40.0)) * (1.0 - np.exp(-tt / tau))
    rel = rel + ac_amp * np.sin(2 * np.pi * hr_bpm / 60.0 * (tt + 15.0)) * (tt > 1.0)
    rel = rel + rng.normal(0, noise, n_rel)

    return np.concatenate([rest, press, rel]), t, dict(pi=pi, tau=tau, dc=dc)


def _check(name, got, want, tol):
    ok = abs(got - want) <= tol * abs(want)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {got:.3f} (期望 {want:.3f} ±{tol*100:.0f}%)")
    return ok


def self_test() -> int:
    """不碰影片，只驗數學：PI、qCRT、壓白偵測、比率比較。"""
    print("== self_test：合成訊號 ==")
    fs = 30.0
    sig, t, truth = _synth(fs=fs, pi=2.0, tau=2.0)

    press = detect_press(t, sig)
    ok = True
    ok &= _check("壓白起點 (s)", press[0] / fs, 15.0, 0.05)
    ok &= _check("壓白終點 (s)", press[1] / fs, 20.0, 0.05)

    segs = split_segments(t, sig, press)
    pi = perfusion_index(sig[segs[0]], fs)
    ok &= _check("PI (%)", pi["pi"], truth["pi"], 0.15)
    ok &= _check("心率 (bpm)", pi["hr"], 72.0, 0.10)

    rec = recovery_curve(sig, segs, fs)
    ok &= _check("qCRT90 (s)", rec["qcrt90"], truth["tau"] * np.log(10.0), 0.15)

    # 真實錄影的「放開」常常是一次陡降（血液瞬間回充），確認陡邊路徑也抓得準
    idx = np.arange(len(sig))
    m = idx >= int(20.0 * fs)
    sig_step = sig.copy()
    sig_step[m] = sig[m] - 32.0 * np.exp(-(idx[m] - int(20.0 * fs)) / (fs * 0.15))
    b_step = detect_press(t, sig_step)[1] / fs
    ok &= _check("陡降型放開 (s)", b_step, 20.0, 0.02)

    # 兩手比較：患側 PI 打 5 折、qCRT 變 1.6 倍 → 應該亮紅燈
    sig_h, t2, _ = _synth(fs=fs, pi=2.0, tau=2.0, seed=11)
    sig_t, t3, _ = _synth(fs=fs, pi=1.0, tau=3.2, seed=12)
    h = {"pi": perfusion_index(sig_h[split_segments(t2, sig_h, detect_press(t2, sig_h))[0]], fs),
         "recovery": recovery_curve(sig_h, split_segments(t2, sig_h, detect_press(t2, sig_h)), fs)}
    g = {"pi": perfusion_index(sig_t[split_segments(t3, sig_t, detect_press(t3, sig_t))[0]], fs),
         "recovery": recovery_curve(sig_t, split_segments(t3, sig_t, detect_press(t3, sig_t)), fs)}
    d = decide(h, g)
    print(f"  [{'PASS' if d['level'] == 0 else 'FAIL'}] 燈號: {d['name']} "
          f"(ratio_pi={d['ratio_pi']:.2f}, ratio_qcrt={d['ratio_qcrt']:.2f})")
    ok &= d["level"] == 0

    print("== self_test 結束：", "全部通過 ==" if ok else "有失敗項 ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(self_test())
