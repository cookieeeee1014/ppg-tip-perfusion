# -*- coding: utf-8 -*-
"""
export.py — 把分析結果匯出成 CSV / XLSX / PNG / PDF

對外主要函式：
    summary_table(hands)                  → 一列一隻手的總表（DataFrame）
    series_table(r, tag)                  → 逐格時序（DataFrame）
    build_figures(hands, verdict)         → [(檔名, matplotlib Figure), ...]
    bundle_bytes(hands, verdict, light)   → {檔名: bytes}，給 Streamlit 下載按鈕

`hands` 是 {"健側": result, "患側": result}；只分析一隻手時給 {"測試": result} 也可以。
"""

from __future__ import annotations

import io
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GREEN = "#2E7D6B"
AMBER = "#B7791F"
RED = "#C0392B"
INK = "#1F2A2E"
MUTED = "#6B7B80"
BLUE = "#2C6FB7"

# 中文字型：Windows / macOS / Linux / Streamlit Cloud（packages.txt 裝 fonts-noto-cjk）
plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans CJK SC", "PingFang TC",
    "Heiti TC", "Noto Sans TC", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------- 資料表
def _phase_labels(r: dict) -> np.ndarray:
    fs = r["fps"]
    n = len(r["t"])
    p0, p1 = r.get("press", (n, n))
    lab = np.full(n, "回血", dtype=object)
    lab[: int(p0)] = "靜止"
    lab[int(p0): int(p1)] = "按壓"
    return lab


def series_table(r: dict, tag: str = "") -> pd.DataFrame:
    """逐格時序：時間、亮度、相對透光率、帶通 AC、區段。"""
    fs = r["fps"]
    sig = np.asarray(r["sig"], dtype=float)
    n = len(sig)
    rec = r.get("recovery") or {}
    base = float(rec.get("i_base") or np.median(sig[: max(3, int(3 * fs))]))
    rel = sig / base * 100.0 if base else np.full(n, np.nan)

    wave = np.full(n, np.nan)
    pi = r.get("pi") or {}
    if pi.get("wave") is not None:
        w = np.asarray(pi["wave"], dtype=float)
        wave[: len(w)] = w[:n]

    df = pd.DataFrame({
        "時間 (s)": np.round(r["t"], 4),
        "綠光亮度 (0-255)": np.round(sig, 2),
        "相對透光率 (%)": np.round(rel, 3),
        "帶通AC (0.7-4 Hz)": np.round(wave, 4),
        "區段": _phase_labels(r),
    })
    df.insert(0, "手別", tag)
    return df


def summary_table(hands: dict) -> pd.DataFrame:
    """每隻手一列的總表。"""
    rows = []
    for tag, r in hands.items():
        fs = r.get("fps", 30.0)
        n = len(r.get("t", []))
        dur = n / fs if fs else float("nan")
        pi = r.get("pi") or {}
        rec = r.get("recovery") or {}
        rhy = pi.get("rhythm") or {}
        p0, p1 = r.get("press", (0, 0))
        rec_sec = max(0.0, dur - p1 / fs) if fs else float("nan")

        sig = np.asarray(r.get("sig", []), dtype=float)
        base = rec.get("i_base")
        blanch = rec.get("i_blanch")
        bl_f = ((blanch - base) / base * 100.0) if (base and blanch is not None) else None

        def pm(mask):
            return float(np.mean(sig[mask])) if len(sig) and mask.any() else None

        idx = np.arange(n)
        m_rest, m_press, m_rel = idx < p0, (idx >= p0) & (idx < p1), idx >= p1
        rest_m, press_m, rel_m = pm(m_rest), pm(m_press), pm(m_rel)

        rows.append({
            "手別": tag,
            "影片長度 (s)": round(dur, 2),
            "fps": round(fs, 2),
            "解析度": f"{r.get('width', '')}x{r.get('height', '')}",
            "過曝/全黑比例 中位 (%)": round(r.get("sat_bad", 0) * 100, 2),
            "過曝/全黑比例 最大 (%)": round(r.get("sat_bad_max", r.get("sat_bad", 0)) * 100, 2),
            "靜止段長度 (s)": round(p0 / fs, 2),
            "按壓起 (s)": round(p0 / fs, 2),
            "按壓訖 (s)": round(p1 / fs, 2),
            "按壓時長 (s)": round((p1 - p0) / fs, 2),
            "回血段長度 (s)": round(rec_sec, 2),
            "基準亮度 DC (0-255)": round(base, 2) if base else None,
            "壓白亮度 (0-255)": round(blanch, 2) if blanch else None,
            "放開瞬間亮度 Y0": round(rec.get("y0"), 2) if rec.get("y0") else None,
            "按壓亮度變化": round(blanch - base, 2) if (base and blanch) else None,
            "按壓透光率變化 (%)": round(bl_f, 2) if bl_f is not None else None,
            "靜止平均亮度": round(rest_m, 2) if rest_m else None,
            "按壓平均亮度": round(press_m, 2) if press_m else None,
            "回血平均亮度": round(rel_m, 2) if rel_m else None,
            "相對透光率 靜止 (%)": round(rest_m / base * 100, 2) if (rest_m and base) else None,
            "相對透光率 按壓 (%)": round(press_m / base * 100, 2) if (press_m and base) else None,
            "相對透光率 回血 (%)": round(rel_m / base * 100, 2) if (rel_m and base) else None,
            "DC (靜止亮度)": round(pi.get("dc"), 2) if pi.get("dc") else None,
            "AC 振幅": round(pi.get("ac"), 3) if pi.get("ac") else None,
            "PI (%)": round(pi.get("pi"), 3) if pi.get("pi") else None,
            "心率 (bpm)": None if rhy.get("hr") is None else round(rhy["hr"], 1),
            "心跳數": rhy.get("n_beats"),
            "心跳間隔 CV": None if rhy.get("cv") is None else round(rhy["cv"], 3),
            "SDNN (ms)": None if rhy.get("sdnn_ms") is None else round(rhy["sdnn_ms"], 1),
            "RMSSD (ms)": None if rhy.get("rmssd_ms") is None else round(rhy["rmssd_ms"], 1),
            "τ (s)": round(rec.get("tau"), 3) if rec.get("tau") is not None else None,
            "qCRT90 (s)": round(rec.get("qcrt90"), 3) if rec.get("qcrt90") is not None else None,
            "qCRT90 回血完成?": ("否(下限)" if rec.get("censored") else "是") if rec else None,
            "擬合 R²": round(rec.get("r2"), 3) if rec.get("r2") is not None else None,
            "t0 延遲 (s)": round(rec.get("t0"), 3) if rec.get("t0") is not None else None,
            "回血終點亮度 C": round(rec.get("c_asym"), 2) if rec.get("c_asym") else None,
            "基線偏移 (%)": round(rec.get("baseline_shift", 0) * 100, 2) if rec else None,
            "分析成功": bool(r.get("ok")),
            "退件原因": r.get("reason", "") if not r.get("ok") else "",
            "警告": "；".join(r.get("warn", [])),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 圖表
def _phase_span(ax, r: dict):
    fs = r["fps"]
    p0, p1 = r.get("press", (0, 0))
    n = len(r["t"])
    ax.axvspan(0, p0 / fs, color=GREEN, alpha=0.07)
    ax.axvspan(p0 / fs, p1 / fs, color=AMBER, alpha=0.18)
    ax.axvspan(p1 / fs, n / fs, color=BLUE, alpha=0.07)
    ax.axvline(p0 / fs, color=AMBER, lw=1, ls="--")
    ax.axvline(p1 / fs, color=AMBER, lw=1, ls="--")
    ymax = ax.get_ylim()[1]
    for x, txt, c in ((p0 / fs / 2, "靜止", GREEN), ((p0 + p1) / 2 / fs, "按壓", AMBER),
                      ((p1 / fs + n / fs) / 2, "回血", BLUE)):
        ax.text(x, ymax, txt, ha="center", va="top", fontsize=9, color=c)


def fig_wave(r: dict, tag: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.0), dpi=110)
    fs = r["fps"]
    sig = np.asarray(r["sig"], dtype=float)
    ax.plot(r["t"], sig, color=GREEN, lw=1.2, label="綠光亮度")
    k = 9
    sm = np.convolve(np.pad(sig, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    ax.plot(r["t"], sm, color=INK, lw=1.8, label="平滑 (0.3 s)")
    _phase_span(ax, r)
    ax.set_xlabel("時間 (s)")
    ax.set_ylabel("綠光平均亮度 (0-255)")
    ax.set_title(f"{tag}：原始綠光波形與三個區段")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def fig_pulse(r: dict, tag: str) -> plt.Figure:
    pi = r["pi"]
    fs = r["fps"]
    rest = np.asarray(r["sig"][: r["press"][0]], dtype=float)
    tt = np.arange(len(rest)) / fs
    fig, ax = plt.subplots(figsize=(10, 4.0), dpi=110)
    ax.plot(tt, rest, color="#667", lw=0.9, alpha=0.8, label="原始亮度")
    ax.set_xlabel("時間 (s)")
    ax.set_ylabel("亮度", color="#667")
    ax2 = ax.twinx()
    f = np.asarray(pi["wave"], dtype=float)
    ax2.plot(tt[: len(f)], f, color=RED, lw=1.3, label="帶通 0.7-4 Hz")
    pk = (pi.get("rhythm") or {}).get("peaks")
    if pk is not None:
        ax2.scatter(np.asarray(pk) / fs, f[np.asarray(pk)], s=14, color=RED, zorder=3,
                    label="心跳峰")
    ax2.set_ylabel("AC 成分", color=RED)
    hr = (pi.get("rhythm") or {}).get("hr")
    ax.set_title(f"{tag}：靜止期脈波（PI = {pi['pi']:.2f} %、"
                 f"心率 = {'—' if hr is None else f'{hr:.0f}'} bpm）")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def fig_recovery(r: dict, tag: str) -> plt.Figure:
    rec = r["recovery"]
    fig, ax = plt.subplots(figsize=(10, 4.0), dpi=110)
    ax.plot(rec["t"], rec["r"], color=GREEN, lw=1.8, label="量到的回復度 R(t)")
    if rec.get("r_fit_norm") is not None:
        ax.plot(rec["t"], rec["r_fit_norm"], color=RED, lw=1.5, ls="--",
                label=f"一階擬合 τ={rec['tau']:.2f} s（R²={rec['r2']:.2f}）")
    ax.axhline(0.9, color=MUTED, lw=1, ls=":")
    ax.text(0.2, 0.92, "90 %", color=MUTED, fontsize=8)
    tagtxt = "（未完成，僅下限）" if rec.get("censored") else ""
    ax.axvline(rec["qcrt90"], color=AMBER, lw=1, ls="--")
    ax.set_xlabel("放開後時間 (s)")
    ax.set_ylabel("正規化回復度")
    ax.set_title(f"{tag}：回血曲線，qCRT90 = {rec['qcrt90']:.1f} s{tagtxt}")
    ax.set_ylim(-0.05, 1.15)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def fig_compare(verdict: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=110)
    labels = ["PI (%)", "qCRT90 (s)"]
    h = [verdict["pi_healthy"], verdict["qcrt_healthy"]]
    t = [verdict["pi_tight"], verdict["qcrt_tight"]]
    x = np.arange(2)
    w = 0.36
    b1 = ax.bar(x - w / 2, h, w, color=GREEN, label="健側")
    b2 = ax.bar(x + w / 2, t, w, color=RED, label="患側")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(f"健側 vs 患側　PI 比率 {verdict['ratio_pi']:.2f}、"
                 f"qCRT 比率 {verdict['ratio_qcrt']:.2f}\n{verdict['name']}")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def build_figures(hands: dict, verdict: dict | None = None):
    """回傳 [(檔名, Figure), ...]。"""
    out = []
    for tag, r in hands.items():
        if not (r.get("ok") and r.get("pi") and r.get("recovery")):
            continue
        out.append((f"圖1_原始波形_{tag}.png", fig_wave(r, tag)))
        out.append((f"圖2_靜止期脈波_{tag}.png", fig_pulse(r, tag)))
        out.append((f"圖3_回血曲線_{tag}.png", fig_recovery(r, tag)))
    if verdict:
        out.append(("圖4_健側vs患側.png", fig_compare(verdict)))
    return out


def _fig_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _fig_pdf(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _pdf_bundle(hands: dict, verdict: dict | None, figs) -> bytes:
    """多頁 PDF：圖表 + 總表。"""
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # 第一頁：總表
        df = summary_table(hands)
        fig = Figure(figsize=(11.7, 8.3), dpi=110)
        fig.suptitle("指尖灌流（PI）× 回血時間（qCRT）分析報告", fontsize=15, y=0.97)
        fig.text(0.5, 0.945, "手機鏡頭 + 閃光燈的反射式 PPG", ha="center", fontsize=9,
                 color=MUTED)
        if verdict:
            fig.text(0.5, 0.91, f"判定：{verdict['name']}　PI 比率 {verdict['ratio_pi']:.2f}"
                               f"　qCRT 比率 {verdict['ratio_qcrt']:.2f}",
                     ha="center", fontsize=11, color=INK)
        # 橫向太長 → 轉置成「項目 × 手別」，分左右兩欄；長文字（退件原因、警告）另外列在下面
        show = df.drop(columns=[c for c in ("退件原因", "警告", "分析成功") if c in df.columns])
        tt = show.set_index("手別").T
        tt.index.name = "項目"
        full = tt.reset_index()
        nrow = len(full)
        half = (nrow + 1) // 2
        cols = ["項目"] + list(tt.columns)
        for pos, part in ((0.015, full.iloc[:half]), (0.505, full.iloc[half:])):
            axp = fig.add_axes([pos, 0.10, 0.48, 0.78])
            axp.axis("off")
            axp.table(cellText=part.astype(str).values, colLabels=cols,
                      loc="upper center", cellLoc="center",
                      colWidths=[0.40, 0.30, 0.30], fontsize=8)
        fig.text(0.015, 0.085,
                 "欄位說明：相對透光率＝亮度 ÷ 靜止基準 × 100（越高＝越透光、血越少）；"
                 "PI＝AC/DC×100；qCRT90＝2.303τ；"
                 "「否(下限)」＝回血段內還沒回到 9 成，該值是外推下限。",
                 fontsize=8, color=MUTED)
        notes = []
        for tag, r in hands.items():
            for w in r.get("warn", []):
                notes.append(f"[{tag}] {w}")
        if notes:
            fig.text(0.02, 0.058, "注意：", fontsize=9, color=RED)
            for i, s_ in enumerate(notes[:4]):
                fig.text(0.02, 0.038 - i * 0.018, s_, fontsize=8, color=INK)
        pdf.savefig(fig)
        plt.close(fig)

        # 其餘頁：每張圖一頁（重新畫一次，避免已存 PNG 關掉 figure）
        for tag, r in hands.items():
            if not (r.get("ok") and r.get("pi") and r.get("recovery")):
                continue
            for fn in (fig_wave(r, tag), fig_pulse(r, tag), fig_recovery(r, tag)):
                pdf.savefig(fn)
                plt.close(fn)
        if verdict:
            f = fig_compare(verdict)
            pdf.savefig(f)
            plt.close(f)
    return buf.getvalue()


# ---------------------------------------------------------------- 打包
def _write_xlsx(hands: dict, verdict: dict | None, path: str, cfg: dict | None = None):
    df = summary_table(hands)
    with pd.ExcelWriter(path, engine="xlsxwriter") as xw:
        df.to_excel(xw, sheet_name="總表", index=False)
        if verdict:
            pd.DataFrame([{
                "判定": verdict["name"],
                "PI 比率": round(verdict["ratio_pi"], 3),
                "qCRT90 比率": round(verdict["ratio_qcrt"], 3),
                "健側 PI (%)": round(verdict["pi_healthy"], 3),
                "患側 PI (%)": round(verdict["pi_tight"], 3),
                "健側 qCRT90 (s)": round(verdict["qcrt_healthy"], 3),
                "患側 qCRT90 (s)": round(verdict["qcrt_tight"], 3),
            }]).to_excel(xw, sheet_name="判定", index=False)
        for tag, r in hands.items():
            if r.get("ok"):
                series_table(r, tag).to_excel(xw, sheet_name=f"逐格_{tag}", index=False)
        if cfg:
            pd.DataFrame([{"參數": k, "值": str(v)} for k, v in cfg.items()]) \
                .to_excel(xw, sheet_name="參數", index=False)
        # 欄位說明
        pd.DataFrame([
            {"欄位": "綠光亮度", "說明": "中央正方形 ROI 的綠光通道平均（0-255）"},
            {"欄位": "相對透光率 (%)", "說明": "亮度 ÷ 靜止期基準 × 100；越高＝越透光（血越少）"},
            {"欄位": "DC", "說明": "靜止期背景亮度，代表皮膚與組織的吸光基準"},
            {"欄位": "AC", "說明": "帶通 0.7-4 Hz 後，第 95 與第 5 百分位數之差"},
            {"欄位": "PI (%)", "說明": "AC / DC × 100，越小代表灌流越差"},
            {"欄位": "qCRT90 (s)", "說明": "回血到 90 % 的時間＝2.303 × τ"},
            {"欄位": "心跳間隔 CV", "說明": "峰間隔變異係數；>0.25 代表這段不是穩定脈波"},
            {"欄位": "SDNN / RMSSD (ms)", "說明": "心跳間隔標準差 / 連續差的均方根，心律變異性"},
        ]).to_excel(xw, sheet_name="欄位說明", index=False)
        # 簡易格式
        for name, sheet in xw.sheets.items():
            sheet.freeze_panes(1, 0)
            sheet.set_column(0, 0, 22)
            sheet.set_column(1, 40, 16)


def bundle_bytes(hands: dict, verdict: dict | None = None, light: dict | None = None,
                 cfg: dict | None = None) -> dict[str, bytes]:
    """回傳 {檔名: bytes}：CSV / XLSX / 逐格 CSV / PNG / PDF / ZIP。"""
    files: dict[str, bytes] = {}
    df = summary_table(hands)
    files["數據總表.csv"] = df.to_csv(index=False).encode("utf-8-sig")

    with io.BytesIO() as xb:
        _write_xlsx(hands, verdict, xb, cfg)
        files["數據總表.xlsx"] = xb.getvalue()

    csvz = io.BytesIO()
    with zipfile.ZipFile(csvz, "w", zipfile.ZIP_DEFLATED) as z:
        for tag, r in hands.items():
            if r.get("ok"):
                z.writestr(f"逐格資料_{tag}.csv",
                           series_table(r, tag).to_csv(index=False).encode("utf-8-sig"))
    files["逐格資料_CSV.zip"] = csvz.getvalue()

    figs = []
    for tag, r in hands.items():
        if r.get("ok") and r.get("pi") and r.get("recovery"):
            figs += [(f"圖1_原始波形_{tag}", fig_wave(r, tag)),
                     (f"圖2_靜止期脈波_{tag}", fig_pulse(r, tag)),
                     (f"圖3_回血曲線_{tag}", fig_recovery(r, tag))]
    if verdict:
        figs.append(("圖4_健側vs患側", fig_compare(verdict)))

    for name, fig in figs:
        files[name + ".png"] = _fig_png(fig)
    files["圖表.pdf"] = _pdf_bundle(hands, verdict, figs)
    files["分析報告.pdf"] = files["圖表.pdf"]

    z = io.BytesIO()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for k, v in files.items():
            zf.writestr(k, v)
    files["全部下載.zip"] = z.getvalue()
    return files
