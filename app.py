# -*- coding: utf-8 -*-
"""
app.py — 指尖灌流（PI）與回血時間（qCRT）分析頁

跑法：
    pip install -r requirements.txt
    streamlit run app.py

現場流程：上傳健側與患側兩段影片 → 按「開始分析」→ 看波形與燈號。
"""

import hashlib
import os
import tempfile

import pandas as pd
import streamlit as st

from ppg_core import (CFG, LIGHT_CFG, VideoError, analyze_hand, decide,
                      perfusion_index, recovery_curve, split_segments)
from viz import pulse_fig, recovery_fig, waveform_fig

st.set_page_config(page_title="指尖灌流 × 回血時間", page_icon="🩺", layout="wide")


# ---------------------------------------------------------------- 工具
def save_upload(f) -> str:
    """把上傳的檔案存成暫存檔（OpenCV 需要路徑），用內容雜湊避免重複寫入。"""
    data = f.getvalue()
    h = hashlib.md5(data).hexdigest()[:16]
    ext = os.path.splitext(f.name)[1] or ".mp4"
    path = os.path.join(tempfile.gettempdir(), f"ppg_{h}{ext}")
    if not os.path.exists(path):
        with open(path, "wb") as fh:
            fh.write(data)
    return path


@st.cache_data(show_spinner=False)
def analyze_cached(path: str, cfg: dict, press: tuple | None):
    """分析單一影片；結果快取在 (檔案路徑, 參數) 上。"""
    r = analyze_hand(path, cfg)
    if press is None or "t" not in r:
        return r                       # 影片根本沒讀成功，手動區間也救不回來

    fs = r["fps"]
    p0, p1 = int(press[0] * fs), int(press[1] * fs)
    if p1 <= p0 + 2 or p1 >= len(r["t"]):
        r["ok"] = False
        r["reason"] = "手動指定的壓白區間不合理（放開時間必須大於按壓時間，且在影片長度內）"
        return r

    segs = split_segments(r["t"], r["sig"], (p0, p1), cfg)
    r.update(press=(p0, p1), segs=segs,
             pi=perfusion_index(r["sig"][segs[0]], fs, cfg),
             warn=["使用手動指定的壓白區間。"])
    rec = recovery_curve(r["sig"], segs, fs)
    if rec is None:
        r["ok"] = False
        r["reason"] = "用手動區間重算時，回血曲線擬合失敗（區間可能選錯）"
    else:
        r.update(ok=True, reason="", recovery=rec)
    return r


# ---------------------------------------------------------------- 側欄
with st.sidebar:
    st.header("① 上傳影片")
    f_h = st.file_uploader("健側（健康手）", type=["mp4", "mov", "m4v", "avi"])
    f_t = st.file_uploader("患側（模擬包紮手）", type=["mp4", "mov", "m4v", "avi"])

    st.header("② 參數")
    roi = st.slider("裁切比例（中央正方形）", 0.20, 0.80, CFG["roi"], 0.05,
                    help="小一點可以排除邊緣雜光；太大會吃進反光。")
    band_lo, band_hi = st.slider("帶通範圍 (Hz)", 0.3, 1.5, CFG["band"][0], 0.1), \
        st.slider("上限 (Hz)", 2.0, 8.0, CFG["band"][1], 0.5)

    manual = st.checkbox("手動指定壓白區間（自動偵測怪怪的時再用）")
    press = None
    if manual:
        c1, c2 = st.columns(2)
        p0 = c1.number_input("按壓開始 (s)", 0.0, 120.0, 15.0, 0.5)
        p1 = c2.number_input("放開 (s)", 0.5, 120.0, 20.0, 0.5)
        press = (p0, p1)

    st.header("③ 燈號門檻")
    pi_red = st.slider("PI 比率 < 此值 → 紅燈", 0.20, 1.00, LIGHT_CFG["ratio_pi_red"], 0.05)
    pi_yel = st.slider("PI 比率 < 此值 → 黃燈", 0.20, 1.00, LIGHT_CFG["ratio_pi_yellow"], 0.05)
    qc_red = st.slider("qCRT 比率 > 此值 → 紅燈", 1.00, 3.00, LIGHT_CFG["ratio_qcrt_red"], 0.05)
    qc_yel = st.slider("qCRT 比率 > 此值 → 黃燈", 1.00, 3.00, LIGHT_CFG["ratio_qcrt_yellow"], 0.05)

    st.caption("⚠ 門檻是暫定值，要用你們自己的受試者資料校正過才拿去判讀。")
    run = st.button("開始分析", type="primary", use_container_width=True)


# ---------------------------------------------------------------- 主畫面
st.title("指尖灌流 × 回血時間")
st.caption("手機鏡頭 + 閃光燈的反射式 PPG：量 PI 比值與 qCRT90，判斷包紮是否過緊。")

with st.expander("怎麼拍（現場 SOP）", expanded=False):
    st.markdown(
        "1. 手機鎖定曝光與白平衡，720p / 1080p、**30 fps**、關 HDR 與防手震。\n"
        "2. 手指**輕放**進 U 型槽，不要用力壓——重壓會把微血管壓扁，脈波會消失。\n"
        "3. 錄影節奏：**靜止 15 s → 從上方壓白 5 s → 瞬間放開、繼續錄 10 s**。\n"
        "4. 兩隻手各錄一段（健側、患側），檔名 `S01_healthy` / `S01_tight`。\n"
        "5. 影片**不要用 LINE 傳**（壓縮會把 1–2 % 的變化抹平），直接上傳原檔。"
    )

if not (f_h and f_t):
    st.info("👈 先在左邊上傳健側與患側兩段影片。想先試流程，可以用 `python tools/make_test_video.py`"
            " 產生的假影片（在 `demo/` 資料夾）。")
    st.stop()

cfg = dict(CFG)
cfg["roi"] = float(roi)
cfg["band"] = (float(band_lo), float(band_hi))
light = dict(LIGHT_CFG)
light.update(ratio_pi_red=pi_red, ratio_pi_yellow=pi_yel,
             ratio_qcrt_red=qc_red, ratio_qcrt_yellow=qc_yel)

if run:
    with st.spinner("解碼與分析中…（30 秒的 1080p 大約 5–15 秒）"):
        try:
            h = analyze_cached(save_upload(f_h), cfg, press)
            t_ = analyze_cached(save_upload(f_t), cfg, press)
        except VideoError as e:
            st.error(f"影片讀取失敗：{e}")
            st.stop()
    st.session_state["result"] = (h, t_, light)

if "result" not in st.session_state:
    st.info("按左邊的「開始分析」。")
    st.stop()

h, t_, light = st.session_state["result"]

if not (h.get("ok") and t_.get("ok")):
    for tag, r in (("健側", h), ("患側", t_)):
        if not r.get("ok"):
            st.error(f"{tag}影片沒通過品質檢查：{r.get('reason')}")
    st.stop()

d = decide(h, t_, light)
level_fn = {0: st.error, 1: st.warning, 2: st.success}[d["level"]]
level_fn(f"### {d['name']}\n"
         f"PI 比率 **{d['ratio_pi']:.2f}**　·　qCRT90 比率 **{d['ratio_qcrt']:.2f}**")

c1, c2, c3, c4 = st.columns(4)
c1.metric("健側 PI", f"{d['pi_healthy']:.2f} %")
c2.metric("患側 PI", f"{d['pi_tight']:.2f} %", delta=f"{(d['ratio_pi']-1)*100:+.0f} %",
          delta_color="normal")
c3.metric("健側 qCRT90", f"{d['qcrt_healthy']:.1f} s")
c4.metric("患側 qCRT90", f"{d['qcrt_tight']:.1f} s",
          delta=f"{d['ratio_qcrt']-1:+.0%}", delta_color="inverse")

tab1, tab2, tab3 = st.tabs(["原始波形", "靜止期脈波", "回血曲線"])
with tab1:
    a, b = st.columns(2)
    a.plotly_chart(waveform_fig(h, "健側"), use_container_width=True)
    b.plotly_chart(waveform_fig(t_, "患側"), use_container_width=True)
with tab2:
    a, b = st.columns(2)
    a.plotly_chart(pulse_fig(h), use_container_width=True)
    b.plotly_chart(pulse_fig(t_), use_container_width=True)
with tab3:
    a, b = st.columns(2)
    a.plotly_chart(recovery_fig(h), use_container_width=True)
    b.plotly_chart(recovery_fig(t_), use_container_width=True)

for tag, r in (("健側", h), ("患側", t_)):
    for w in r.get("warn", []):
        st.caption(f"⚠ {tag}：{w}")

with st.expander("看所有數字 / 下載 CSV"):
    rows = []
    for tag, r in (("健側", h), ("患側", t_)):
        fs = r["fps"]
        rows.append({
            "手別": tag,
            "影片長度 (s)": round(len(r["t"]) / fs, 1),
            "fps": round(fs, 1),
            "過曝/全黑比例 (%)": round(r["sat_bad"] * 100, 2),
            "壓白起 (s)": round(r["press"][0] / fs, 2),
            "壓白迄 (s)": round(r["press"][1] / fs, 2),
            "DC": round(r["pi"]["dc"], 2),
            "AC": round(r["pi"]["ac"], 3),
            "PI (%)": round(r["pi"]["pi"], 3),
            "心率 (bpm)": None if r["pi"]["hr"] is None else round(r["pi"]["hr"], 0),
            "τ (s)": round(r["recovery"]["tau"], 3),
            "qCRT90 (s)": round(r["recovery"]["qcrt90"], 3),
            "R²": round(r["recovery"]["r2"], 3),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("下載 CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="pi_qcrt_result.csv", mime="text/csv")

st.divider()
st.caption(
    "限制：這是反射式 PPG，拍到的是指尖表面的微血管灌流，不是血壓。"
    "PI 會受膚色、手指厚度、閃光燈亮度與壓迫位置影響，所以一律用**左右手比率**判讀，"
    "不要拿不同受試者、不同手機的絕對值互相比。燈號門檻需以你們的收案資料校正。"
)
