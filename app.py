# -*- coding: utf-8 -*-
"""
app.py — 指尖灌流（PI）與回血時間（qCRT）分析頁

跑法：
    pip install -r requirements.txt
    streamlit run app.py

第一次使用請看畫面上的「使用指南」分頁：照著三張圖拍、三個步驟跑，就會得到燈號與可下載的數據。
"""

import hashlib
import os
import tempfile

import pandas as pd
import streamlit as st

from ppg_core import (CFG, LIGHT_CFG, VideoError, analyze_hand, decide,
                      perfusion_index, recovery_curve, split_segments)
from viz import pulse_fig, recovery_fig, waveform_fig
import export

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")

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


@st.cache_data(show_spinner=False)
def bundle_cached(h: dict, t_: dict, verdict: dict | None, light: dict):
    """把下載檔（CSV/XLSX/PNG/PDF/ZIP）算一次存起來。"""
    hands = {}
    if h is not None:
        hands["健側"] = h
    if t_ is not None:
        hands["患側"] = t_
    return export.bundle_bytes(hands, verdict, light, dict(CFG))


def guide_html() -> str:
    """「第一次用」的完整說明（照順序讀完就會用）。"""
    return """
### 這個工具在做什麼？

用手機的**鏡頭 + 閃光燈**，貼著指尖錄一段影片（15–30 秒就好），量兩個數字：

1. **PI（灌流量）**：指尖的血流量相對大小。包紮太緊、血管被壓住 → PI 會變小。
2. **qCRT90（回血時間）**：放開按壓後，指尖顏色回到 90 % 要幾秒。血流不順 → 會變慢。

程式會比較你的**健側手**和**患側手**，最後給一個燈號：

| 燈號 | 意思 | 怎麼做 |
|---|---|---|
| 🟢 綠燈 | 兩手差不多 | 包紮力道正常 |
| 🟡 黃燈 | 有差，但還不到警戒 | 注意包紮位置，可以再量一次 |
| 🔴 紅燈 | 患側 PI 明顯變小、或回血明顯變慢 | 疑似包紮過緊，**請立刻放鬆包紮** |

> 這是參加醫療競賽用的示範系統，不是醫療器材，數字不能當診斷。
>
> 程式會**自動找出「壓白」與「放開」的時刻**，不必抓準 15 / 5 / 10 秒。

---

### 需要準備的三樣東西

1. **一支手機**（Android / iPhone 都可以），裝好遮光罩。
2. **兩段影片**：同一個人、同一支手機、同一天錄的
   - `S01_healthy`：**健側手**（沒有綁繃帶的那隻）
   - `S01_tight`：**患側手**（綁上彈性繃帶 2 分鐘後的那隻）
3. 每段約 **15–30 秒**：前面輕放至少 3 秒、壓白 2–10 秒、放開後再錄至少 5 秒（建議 8–10 秒）。
   檔名看得出來是哪一隻手就好。

---

### 怎麼拍

先準備一台**電子秤**：整台裝置（手機＋遮光罩）平放在秤上，按**歸零**。

| 階段 | 動作 | 程式拿來算什麼 |
|---|---|---|
| 0 – 輕放 | 手指輕放進 U 型槽，指腹貼著鏡頭但**不出力**；至少 3 秒（建議 5–10 秒） | 量 PI、量心率（基準） |
| 按壓 | **受試者用自己的指尖**垂直往下壓，壓到秤讀數 **500 g**（只有指尖出力，手肘撐在桌上），壓到指尖發白，維持約 3–5 秒 | 自動找「壓白」起點與平台 |
| 放開 | 瞬間放開，**手指留在槽裡不要移動或抽走**，至少再錄 5 秒（建議 8–10 秒） | 回血曲線 → τ、qCRT90 |

**秒數不用抓準**：程式會自動偵測按壓與放開的時刻。只要影片裡有「輕放 → 壓白 → 放開回血」三段就可以。

三個一定要做到的細節：

- **鎖定曝光與白平衡**（AE/AWB Lock），否則相機會把 1–2 % 的亮度變化修正掉。
- **720p / 1080p、30 fps**，關 HDR、關防手震。不要用 4K。
- **原檔上傳**，不能用 LINE 傳（壓縮會抹掉脈波）。

---

**下面的圖是「操作節奏」與「開拍前檢查表」——把檢查表印出來貼在桌上最好。**
"""


# ---------------------------------------------------------------- 側欄
with st.sidebar:
    st.header("① 上傳影片")
    f_h = st.file_uploader("健側（健康手）", type=["mp4", "mov", "m4v", "avi"])
    f_t = st.file_uploader("患側（模擬包紮手）", type=["mp4", "mov", "m4v", "avi"])

    st.header("② 參數")
    with st.expander("進階參數（一般不用動）", expanded=False):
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

# 進階參數沒被打開時給預設值
if "roi" not in dir():
    roi, band_lo, band_hi = CFG["roi"], CFG["band"][0], CFG["band"][1]
    press = None
    pi_red, pi_yel = LIGHT_CFG["ratio_pi_red"], LIGHT_CFG["ratio_pi_yellow"]
    qc_red, qc_yel = LIGHT_CFG["ratio_qcrt_red"], LIGHT_CFG["ratio_qcrt_yellow"]


# ---------------------------------------------------------------- 主畫面
st.title("指尖灌流 × 回血時間")
st.caption("手機鏡頭 + 閃光燈的反射式 PPG：量 PI 比值與 qCRT90，判斷包紮是否過緊。")

cfg = dict(CFG)
cfg["roi"] = float(roi)
cfg["band"] = (float(band_lo), float(band_hi))
light = dict(LIGHT_CFG)
light.update(ratio_pi_red=pi_red, ratio_pi_yellow=pi_yel,
             ratio_qcrt_red=qc_red, ratio_qcrt_yellow=qc_yel)

if run and f_h and f_t:
    with st.spinner("解碼與分析中…（30 秒的 1080p 大約 5–15 秒）"):
        try:
            h = analyze_cached(save_upload(f_h), cfg, press)
            t_ = analyze_cached(save_upload(f_t), cfg, press)
        except VideoError as e:
            st.error(f"影片讀取失敗：{e}")
            st.stop()
    st.session_state["result"] = (h, t_, light)

if "result" not in st.session_state:
    # ---------- 還沒有結果：直接顯示完整使用指南 ----------
    tab_g, tab_faq = st.tabs(["📖 使用指南（第一次用先看這裡）", "🆘 常見問題"])
    with tab_g:
        st.markdown(guide_html())
        if os.path.exists(os.path.join(STATIC, "圖2_三十秒時間軸.png")):
            st.image(os.path.join(STATIC, "圖2_三十秒時間軸.png"),
                     caption="圖 1：操作節奏（秒數只是建議，程式會自動找按壓與放開的時刻）")
        if os.path.exists(os.path.join(STATIC, "圖3_拍攝檢查表.png")):
            st.image(os.path.join(STATIC, "圖3_拍攝檢查表.png"), caption="圖 2：開拍前 60 秒檢查表")
        st.info("左邊上傳兩段影片後，按「開始分析」。想先試流程，可以用 `demo/` 資料夾裡的假影片"
                "（`S01_healthy.avi` 與 `S01_tight.avi`）。")
    with tab_faq:
        st.markdown("""
**Q：上傳後說「影片太短」？**
至少要 6 秒：前面輕放至少 3 秒、壓一次、放開後再錄 1.5 秒以上（建議整段 15–30 秒）。
秒數不必抓準，程式會自己找按壓與放開的時刻。

**Q：說「畫面有 X% 的像素過曝或全黑」？**
遮光罩漏光或沒對到鏡頭。確認指腹蓋住鏡頭與閃光燈兩個孔，重新拍。

**Q：說「偵測不到明顯的壓白」？**
整台裝置要先放秤上歸零，再用**受試者自己的指尖**垂直往下壓到秤讀數 500 g、壓到指尖發白，維持幾秒。
太輕或沒有壓下去都不行。

**Q：說「偵測不到壓白事件／只看到變暗」？**
壓白在物理上會讓指尖**變亮**。通常是錄影一開始手指就已經壓著（缺未按壓的基準）、壓與放的順序反了，
或中途光線／曝光變了。先讓手指輕放幾秒，再壓到 500 g，再放開；重新拍一次。

**Q：說「回血曲線不平順」？**
放開後手指移掉了，或遮光罩漏光。放開後手指要留在槽裡不動。

**Q：qCRT90 後面寫「未完成」？**
回血還沒回到 9 成。把放開後的影片錄長一點（15–20 秒），或壓小力一點。

**Q：數字每次都不一樣？**
PI 是相對值，會受手機、閃光燈、膚色影響。只看**同一支手機、同一個人、同一天**的左右手比率。

**Q：要怎麼拿到 Excel 和圖表？**
按「開始分析」之後，頁面最下面有下載按鈕：CSV、Excel、逐格資料、PNG 圖、PDF。
""")
    st.stop()

h, t_, light = st.session_state["result"]

# ---------- 品質檢查 ----------
if not (h.get("ok") and t_.get("ok")):
    for tag, r in (("健側", h), ("患側", t_)):
        if not r.get("ok"):
            st.error(f"**{tag}影片沒通過品質檢查**：{r.get('reason')}")
    st.info("照上面的訊息修正後重拍，或在上方「使用指南 → 常見問題」看對應解法。")
    st.divider()
    st.caption("常見原因：影片太短（<6 秒）、漏光過曝、偵測不到壓白、回血曲線不平順（手指放開後移動了）。")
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

# ---------- 更多數據（心率、透光率…） ----------
with st.expander("📋 完整數據（心率、透光率、心跳變異…）", expanded=True):
    sdf = export.summary_table({"健側": h, "患側": t_})
    keep = ["手別", "影片長度 (s)", "按壓時長 (s)", "回血段長度 (s)",
            "基準亮度 DC (0-255)", "按壓亮度變化", "按壓透光率變化 (%)",
            "相對透光率 靜止 (%)", "相對透光率 按壓 (%)", "相對透光率 回血 (%)",
            "PI (%)", "心率 (bpm)", "心跳數", "心跳間隔 CV", "SDNN (ms)", "RMSSD (ms)",
            "τ (s)", "qCRT90 (s)", "qCRT90 回血完成?", "擬合 R²"]
    st.dataframe(sdf[[c for c in keep if c in sdf.columns]].T, use_container_width=True)
    st.caption("點「下載」分頁可以把這張表和逐格時序（每秒 30 筆）存成 Excel / CSV。")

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

# ---------- 下載 ----------
st.divider()
st.subheader("⬇️ 下載數據與圖表")
with st.spinner("打包下載檔…"):
    files = bundle_cached(h, t_, d, light)

col = st.columns([1.2, 1, 1, 1])
col[0].download_button("📦 全部下載（一次拿齊）", files["全部下載.zip"],
                       file_name="PI_qCRT_全部.zip", mime="application/zip",
                       type="primary", use_container_width=True)
col[1].download_button("Excel", files["數據總表.xlsx"], file_name="數據總表.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)
col[2].download_button("CSV", files["數據總表.csv"], file_name="數據總表.csv",
                       mime="text/csv", use_container_width=True)
col[3].download_button("逐格 CSV", files["逐格資料_CSV.zip"], file_name="逐格資料_CSV.zip",
                       mime="application/zip", use_container_width=True)

col2 = st.columns([1, 1, 1, 1])
col2[0].download_button("📄 分析報告 PDF", files["分析報告.pdf"], file_name="分析報告.pdf",
                        mime="application/pdf", use_container_width=True)
col2[1].download_button("📈 圖表 PDF", files["圖表.pdf"], file_name="圖表.pdf",
                        mime="application/pdf", use_container_width=True)
pngs = {k: v for k, v in files.items() if k.endswith(".png")}
for i, name in enumerate(pngs):
    col2[2 + (i > 0)].download_button(f"🖼 {name}", pngs[name], file_name=name,
                                      mime="image/png", use_container_width=True,
                                      key=f"dl_{i}")

with st.expander("下載的檔案裡有什麼？"):
    st.markdown("""
- **數據總表.csv / .xlsx**：每隻手一列的總表（PI、qCRT、心率、透光率、R²、警告…），xlsx 還多「逐格」與「欄位說明」分頁。
- **逐格資料_CSV.zip**：每秒 30 筆的完整時序（時間、亮度、相對透光率、帶通 AC、屬於哪個區段）。
- **圖 1–4 .png**：原始波形、靜止期脈波、回血曲線、健側 vs 患側。
- **分析報告.pdf / 圖表.pdf**：同一批圖表＋總表的多頁 PDF，可直接放進簡報。
""")

st.divider()
st.caption(
    "限制：這是反射式 PPG，拍到的是指尖表面的微血管灌流，不是血壓。"
    "PI 會受膚色、手指厚度、閃光燈亮度與壓迫位置影響，所以一律用**左右手比率**判讀，"
    "不要拿不同受試者、不同手機的絕對值互相比。燈號門檻需以你們的收案資料校正。"
)
