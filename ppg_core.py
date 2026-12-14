# -*- coding: utf-8 -*-
"""
ppg_core.py — 指尖 PPG / qCRT 分析核心

輸入：一段手機錄影（mp4 / avi），依現場 SOP 拍成
    0 – 15 s   靜止（手指輕貼，量 PI）
    15 – 20 s  壓白 5 s（qCRT 的起點）
    20 – 30 s  放開 10 s（量回血曲線）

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
    "rest_sec": 15.0,     # 靜止期長度
    "press_sec": 5.0,     # 壓白長度
    "release_sec": 10.0,  # 放開後錄多久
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


def detect_press(t: np.ndarray, sig: np.ndarray, cfg: dict = CFG) -> tuple[int, int]:
    """
    自動找「壓白」區間（回傳幀索引 start, end，end 不含）。

    做法：把訊號平滑、扣掉開頭 3 秒的基準，然後在「長度固定 5 秒」的視窗上
    掃一遍，找平均偏移量最大的位置（壓白會是持續 5 秒的平台，短暫的雜訊不會贏）。
    找不到合理結果時，退回「15 秒 → 20 秒」的固定位置。
    """
    fs = 1.0 / float(t[1] - t[0])
    n = len(sig)
    x = medfilt(sig, kernel_size=(int(round(0.4 * fs)) | 1))
    base = np.median(x[: max(int(3 * fs), 3)])
    x = x - base

    dur = int(round(cfg["press_sec"] * fs))
    lo = int(round(3 * fs))
    hi = n - dur - int(round(2 * fs))
    if hi <= lo:
        i0 = min(int(round(cfg["rest_sec"] * fs)), max(0, n - dur - 1))
        return i0, min(i0 + dur, n)

    # 滑動平均（累積和，O(n)）
    c = np.concatenate([[0.0], np.cumsum(x)])
    step = (c[dur:] - c[:-dur]) / dur          # step[i] = mean(x[i:i+dur])
    seg = step[lo:hi]
    if len(seg) == 0:
        return lo, lo + dur
    i_best = lo + int(np.argmax(np.abs(seg)))

    # 用半高把起點收緊（壓白是方形波，收邊比固定 5 秒準）
    half = 0.5 * abs(step[i_best])
    a = i_best
    while a > lo and abs(x[a]) > half:
        a -= 1

    # 終點＝「放開」那一瞬間。壓白是平台，真的放開會在 0.1–0.4 秒內掉掉一大段，
    # 所以只有在找到「夠陡的邊」時才採用；否則退回 SOP 的固定 5 秒。
    # （有些錄影放開是漸進的，硬抓最大斜率會抓到脈波，這是實測踩過的坑。）
    dur_guess = a + dur
    w0 = a + int(0.5 * dur)
    w1 = min(n - 2, a + int(1.8 * dur))
    b = dur_guess
    if w1 > w0 + 2:
        d = np.abs(np.diff(x[w0:w1]))
        k = int(np.argmax(d))
        plateau = abs(step[i_best]) + 1e-9
        if d[k] >= 0.08 * plateau:      # 一格掉 8 % 以上 = 真正的邊
            b = w0 + k
    if b <= a + 2:
        b = dur_guess
    return int(a), int(min(b, n))


def split_segments(t: np.ndarray, sig: np.ndarray, press: tuple[int, int], cfg: dict = CFG):
    """回傳 (靜止段, 壓白段, 回血段) 的切片索引。"""
    fs = 1.0 / float(t[1] - t[0])
    p0, p1 = press
    r0 = max(0, p0 - int(round(cfg["rest_sec"] * fs)))
    rel_end = min(len(sig), p1 + int(round(cfg["release_sec"] * fs)))
    return slice(r0, p0), slice(p0, p1), slice(p1, rel_end)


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


def recovery_curve(i_sig: np.ndarray, segs, fs: float) -> dict | None:
    """
    把回血段正規化成 R(t) ∈ [0, 1] 並擬合一階模型（漸近線自由）。

        B  = 壓白時最極端的亮度（被擠乾血的那一點）
        Y0 = 放開瞬間的亮度
        C  = 回血完成後的穩定亮度（**不強制等於按壓前的基準**）
        R(t) = (I(t) − Y0) / (C − Y0)
        qCRT90 = τ · ln 10 ≈ 2.303 τ

    為什麼 C 要放自由：手指被壓過之後，常常停在跟按壓前「略微不同的位置」，
    回血後的亮度就跟著偏移。硬把舊基準當成 1，整條曲線會歪掉、τ 被拉長，
    甚至像實測那樣直接擬合失敗。放自由之後，C 就是資料自己說的終點；
    C 跟舊基準差多少，另外用 baseline_shift 回報（>0.25 就代表按壓改變了位置）。
    """
    s_rest, s_press, s_rel = segs
    i_base = float(np.median(i_sig[s_rest][-int(3 * fs):]))
    press = i_sig[s_press]
    rel = i_sig[s_rel]
    if len(press) < 3 or len(rel) < max(5, int(1.5 * fs)):
        return None

    # 壓白是往哪邊偏？取偏得最多的那一點當 0 %
    dev = press - i_base
    sign = 1.0 if abs(dev.max()) >= abs(dev.min()) else -1.0
    b_ext = press[sign * dev >= 0]
    if len(b_ext) == 0:
        return None
    i_blanch = float(np.percentile(b_ext, 95 if sign > 0 else 5))

    span = i_base - i_blanch
    if abs(span) < 1e-6:
        return None

    # 尾巴 0.3 秒常是手離開畫面／碰到手機，剪掉
    rel = rel[: max(6, len(rel) - int(0.3 * fs))]

    # 放開不是瞬間：手上還有殘壓，亮度會再掉一下才真的開始回血。
    # 真正的回血起點＝放開後 1.5 秒內最暗的那一點（血最多＝最不透光＝最暗）。
    k = min(len(rel), max(4, int(2.5 * fs)))
    sm = medfilt(rel[:k], kernel_size=(min(k, 5) | 1))
    j0 = min(int(np.argmin(sm)), int(0.35 * len(rel)))
    if j0 > 0:
        rel = rel[j0:]

    tt = np.arange(len(rel), dtype=float) / fs
    y0 = float(np.median(rel[: max(1, int(0.2 * fs))]))

    # 一階模型 R(t) = C − (C − Y0)·exp(−(t−t0)/τ)
    # t0 吸收「放開到真的開始回血」的延遲；C 是自由漸近線。
    def model(t, t0, tau, c):
        return c - (c - y0) * np.exp(-np.clip(t - t0, 0.0, None) / tau)

    # 漸近線 C 只給「按壓前的基準」附近一個小窗口：
    # 完全不設限時，慢速上升的資料可以用「τ 很大 + C 很高」擬合得更好（R² 0.97），
    # 但那是不可辨識的解，qCRT90 會被算成 40 秒以上。
    span_abs = abs(span)
    lo_c = i_base - 0.25 * span_abs
    hi_c = i_base + 0.10 * span_abs
    t_max = min(3.0, float(tt[-1]) / 2.0)
    try:
        popt, _ = curve_fit(model, tt, rel, p0=[0.0, 2.0, i_base],
                            bounds=([-1.0, 0.2, lo_c], [t_max, 15.0, hi_c]),
                            maxfev=20000)
    except Exception:
        return None

    t0, tau, c_asym = float(popt[0]), float(popt[1]), float(popt[2])
    if not np.isfinite(tau) or tau <= 0 or tau > 20:
        return None

    c_span = c_asym - y0
    if abs(c_span) < 1e-6:
        return None
    r = np.clip((rel - y0) / c_span, 0.0, 1.0)
    r_fit = model(tt, t0, tau, c_asym)          # 原始亮度（畫在亮度軸上）
    r_fit_norm = np.clip((r_fit - y0) / c_span, -0.5, 2.0)   # 同一條曲線的正規化版

    ss_res = float(np.sum((rel - r_fit) ** 2))
    ss_tot = float(np.sum((rel - rel.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    return {
        "t": tt,
        "r": r,
        "i_rel": rel,                    # 實際拿去擬合的那一段原始亮度（已剪尾、已對齊）
        "r_fit": r_fit,
        "r_fit_norm": r_fit_norm,
        "tau": tau,
        "t0": t0,                        # 回血的實際起點（放開後幾秒才真的開始）
        "qcrt90": tau * np.log(10.0),
        "r2": r2,
        "i_base": i_base,
        "i_blanch": i_blanch,
        "y0": y0,                        # 放開瞬間的亮度
        "c_asym": c_asym,                # 回血完成後的亮度（自由擬合）
        # 回血後的穩定亮度跟按壓前差多少（以壓白幅度為單位）
        "baseline_shift": float((c_asym - i_base) / span),
    }


def analyze_hand(path: str, cfg: dict = CFG, progress=None) -> dict:
    """跑完一隻手（一個影片檔）的完整分析。"""
    v = read_video(path, cfg, progress=progress)
    fs = v["fps"]
    if fs < cfg["min_fps"]:
        return {"ok": False, "reason": f"frame rate 只有 {fs:.0f} fps，"
                                       f"至少要 {cfg['min_fps']:.0f} fps 才抓得到脈波", **v}
    if v["sat_bad"] > cfg["sat_frac"]:
        return {"ok": False,
                "reason": f"整段有 {v['sat_bad']*100:.0f}% 的像素過曝或全黑（門檻 "
                          f"{cfg['sat_frac']*100:.0f}%），請調整遮光罩重拍",
                **v}
    have_sec = len(v["t"]) / fs
    need_sec = cfg["rest_sec"] + cfg["press_sec"] + cfg["release_sec"]
    # 硬底線：至少要留 3 秒回血段，否則 qCRT 一定量不出來
    if have_sec < cfg["rest_sec"] + cfg["press_sec"] + 3.0:
        msg = (f"影片只有 {have_sec:.0f} 秒，至少要 "
               f"{cfg['rest_sec'] + cfg['press_sec'] + 3:.0f} 秒"
               f"（SOP 是 15 + 5 + 10 = 30 秒）")
        # 短片也要先看「按壓方向對不對」，否則使用者會用同一個習慣重拍一次
        try:
            _p0, _p1 = detect_press(v["t"], v["sig"], cfg)
            _base = float(np.median(v["sig"][: max(int(3 * fs), 3)]))
            _pm = float(np.median(v["sig"][_p0:_p1])) if _p1 > _p0 else _base
            if _base > 1e-6 and _pm < 0.90 * _base:
                msg += ("；而且偵測到的「按壓」比開頭還暗——"
                        "看起來錄影一開始手指就已經壓著了（缺「未按壓」的 15 秒基準）")
            elif _base > 1e-6:
                _depth = abs(_pm - _base) / _base
                if _depth < 0.03:
                    msg += (f"；而且整段亮度只變了 {_depth*100:.1f}%，"
                            f"完全沒有出現「變白」的按壓——這支影片裡沒有按壓事件，"
                            f"qCRT 無從計算")
        except Exception:
            pass
        return {"ok": False, "reason": msg, **v}
    short_release = have_sec < need_sec - 0.3

    press = detect_press(v["t"], v["sig"], cfg)
    segs = split_segments(v["t"], v["sig"], press, cfg)
    pi = perfusion_index(v["sig"][segs[0]], fs, cfg)
    rec = recovery_curve(v["sig"], segs, fs)

    if not np.isfinite(pi["pi"]) or pi["pi"] < 0.05:
        return {"ok": False, "reason": "AC 幾乎是 0，訊號太弱（可能沒對到鏡頭或遮光不足）",
                "press": press, "pi": pi, **v}
    if rec is None:
        return {"ok": False, "reason": "回血曲線擬合失敗（放開後訊號沒有單調回到基準）",
                "press": press, "pi": pi, **v}
    # 壓白幅度太小 → 根本沒有壓到（只是訊號起伏）
    span_frac = abs(rec["i_base"] - rec["i_blanch"]) / max(1e-9, rec["i_base"])
    if span_frac < 0.03:
        return {"ok": False,
                "reason": f"偵測不到明顯的壓白（亮度只變了 {span_frac*100:.1f}%）。"
                          f"通常是沒壓到指甲、針筒沒壓到紅線，或壓了但沒有遮光。",
                "press": press, "pi": pi, "recovery": rec, **v}

    # qCRT90 落在錄影範圍外 = 回血還沒結束，只能給下限
    rel_sec = (len(v["t"]) - press[1]) / fs
    rec["rel_sec"] = float(rel_sec)
    rec["censored"] = bool(rec["qcrt90"] > 0.9 * rel_sec)

    if rec["r2"] < 0.60:
        return {"ok": False,
                "reason": f"回血曲線不平順（R² = {rec['r2']:.2f}）：放開後亮度不是單調回升，"
                          f"通常是指還沒回到定位就抽手、或遮光罩漏光",
                "press": press, "pi": pi, "recovery": rec, **v}

    # 非致命提醒：不影響數字，但現場值得看一眼
    warn = []
    press_sec = (press[1] - press[0]) / fs
    if not (3.0 <= press_sec <= 7.5):
        warn.append(f"自動偵測的按壓時間是 {press_sec:.1f} 秒，SOP 是 5 秒；"
                    f"若數字怪異請手動指定按壓區間。")
    if pi["hr"] is None:
        warn.append("抓不到穩定心跳，PI 可能被雜訊干擾。")
    elif pi.get("beat_cv") is not None and pi["beat_cv"] > 0.25:
        warn.append(f"心跳間隔忽長忽短（變異係數 {pi['beat_cv']:.2f}）："
                    f"這段抓到的不是穩定脈波，PI 會偏高，請對照血氧機的 PI。")
    if short_release:
        warn.append(f"回血段只有 {have_sec - press[1]/fs:.1f} 秒（SOP 要 10 秒），"
                    f"qCRT 只看到前段，數字偏小、可信度低。")
    if rec.get("censored"):
        warn.append(f"回血在 {rel_sec:.0f} 秒時還沒回到 9 成（擬合說要 {rec['qcrt90']:.0f} 秒）："
                    f"qCRT90 只能當下限，建議把回血段拉到 20 秒，或壓小力一點。")

    # 物理事實：把血擠掉只會讓組織更透光 → 按壓一定變亮（反射式、透射式都一樣）。
    # 若「偵測到的按壓」比前段基準還暗，幾乎都是錄影結構錯了，不是訊號不好：
    #   ① 錄影一開始手指就已經壓著了 → 沒有「未按壓」的基準
    #   ② 按壓與放開的順序錄反了（先放開、才壓下去）
    #   ③ 中途光源或曝光變了
    step_signed = rec["i_blanch"] - rec["i_base"]
    blanch_frac = abs(step_signed) / max(1e-9, rec["i_base"])
    if step_signed < -0.10 * rec["i_base"]:
        warn.insert(0,
                    f"偵測到的「按壓」比前段基準還暗 {blanch_frac*100:.0f}%，"
                    f"但壓白在物理上一定變亮（血被擠走→更透光）。"
                    f"這一組數字請直接丟掉，通常是："
                    f"① 錄影一開始手指就已經壓著（缺「未按壓」的 15 秒基準）；"
                    f"② 按壓與放開的順序錄反了；③ 中途光源／曝光變了。"
                    f"請照 SOP 重拍：前 15 秒輕放不壓 → 針筒壓 5 秒 → 抽起後 10 秒。")
    elif blanch_frac > 0.60:
        warn.append(
            f"按壓時亮度變化 {blanch_frac*100:.0f}%，比血流能造成的還大，"
            f"可能同時有位移或漏光；回血曲線請保守看待。")
    if abs(rec["baseline_shift"]) > 0.25:
        warn.append(
            f"回血後的亮度與按壓前差 {rec['baseline_shift']*100:+.0f}% 的壓白幅度，"
            f"手指放開後停在不同的位置；PI 沒問題，qCRT 請重拍一次。")

    return {"ok": True, "reason": "", "warn": warn,
            "press": press, "segs": segs, "pi": pi, "recovery": rec,
            "quality": {
                "blanch_frac": float(blanch_frac),
                "baseline_shift": float(rec["baseline_shift"]),
                "release_sec": float(have_sec - press[1] / fs),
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
