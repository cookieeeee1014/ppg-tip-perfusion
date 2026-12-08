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
        "sat_bad": float(np.max(sat_bad)),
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


# ---------------------------------------------------------------- 段落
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
        "hr": heart_rate(f, fs),
        "wave": f,
        "noise": float(np.std(np.diff(f))) if len(f) > 2 else float("nan"),
    }


def recovery_curve(i_sig: np.ndarray, segs, fs: float) -> dict | None:
    """
    把回血期正規化成 R(t) ∈ [0, 1] 並擬合一階模型。

        B  = 壓白時最極端的亮度（被擠乾血的那一點）
        R(t) = (I(t) − B) / (I_base − B)      放開瞬間 0，回到基準 1
        R(t) = 1 − exp(−t / τ)
        qCRT90 = τ · ln 10 ≈ 2.303 τ          （回到 90 % 的時間）

    方向（壓白是變亮還是變暗）由資料自己判定，不寫死。
    """
    s_rest, s_press, s_rel = segs
    i_base = float(np.median(i_sig[s_rest][-int(3 * fs):]))
    press = i_sig[s_press]
    if len(press) < 3 or len(i_sig[s_rel]) < 5:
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

    rel = i_sig[s_rel]
    tt = np.arange(len(rel), dtype=float) / fs
    r = np.clip((rel - i_blanch) / span, 0.0, 1.0)

    # 一階模型 R(t) = 1 − exp(−(t−t0)/τ)，t0 吸收「放開到真的開始回血」的延遲。
    # 用曲線擬合而不是把 ln(1−R) 線性化：R 接近 1 時 ln(1−R) 會被微小誤差放大，
    # 加上脈波本身約 ±3% 的漣波，線性化會讓 τ 偏大 10–20%。
    def model(t, t0, tau):
        return 1.0 - np.exp(-np.clip(t - t0, 0.0, None) / tau)

    try:
        popt, _ = curve_fit(model, tt, r, p0=[0.0, 2.0],
                            bounds=([-1.0, 0.2], [min(3.0, float(tt[-1]) / 2.0), 20.0]),
                            maxfev=8000)
    except Exception:
        return None

    t0, tau = float(popt[0]), float(popt[1])
    if not np.isfinite(tau) or tau <= 0 or tau > 20:
        return None

    ss_res = float(np.sum((r - model(tt, t0, tau)) ** 2))
    ss_tot = float(np.sum((r - r.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    return {
        "t": tt,
        "r": r,
        "r_fit": model(tt, t0, tau),
        "tau": tau,
        "t0": t0,                        # 回血的實際起點（放開後幾秒才真的開始）
        "qcrt90": tau * np.log(10.0),
        "r2": r2,
        "i_base": i_base,
        "i_blanch": i_blanch,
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
                "reason": f"畫面有 {v['sat_bad']*100:.0f}% 的像素過曝或全黑（門檻 "
                          f"{cfg['sat_frac']*100:.0f}%），請調整遮光罩重拍",
                **v}
    if len(v["t"]) < (cfg["rest_sec"] + cfg["press_sec"] + 3) * fs:
        return {"ok": False, "reason": "影片長度不足（至少要 15 + 5 + 10 秒）", **v}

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
    if rec["r2"] < 0.60:
        return {"ok": False,
                "reason": f"回血曲線不平順（R² = {rec['r2']:.2f}），可能手指在放開後有移動",
                "press": press, "pi": pi, "recovery": rec, **v}

    # 非致命提醒：不影響數字，但現場值得看一眼
    warn = []
    press_sec = (press[1] - press[0]) / fs
    if not (3.0 <= press_sec <= 7.5):
        warn.append(f"自動偵測的按壓時間是 {press_sec:.1f} 秒，SOP 是 5 秒；"
                    f"若數字怪異請手動指定按壓區間。")
    if pi["hr"] is None:
        warn.append("抓不到穩定心跳，PI 可能被雜訊干擾。")

    return {"ok": True, "reason": "", "warn": warn,
            "press": press, "segs": segs, "pi": pi, "recovery": rec, **v}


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
