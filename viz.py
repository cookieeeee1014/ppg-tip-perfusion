# -*- coding: utf-8 -*-
"""
viz.py — 畫圖用的函式（只依賴 plotly，不 import streamlit）

抽出來的原因：這樣就可以在沒有瀏覽器的環境直接測「分析結果能不能畫出來」，
見 tools/check_app.py。
"""

import pandas as pd
import plotly.graph_objects as go

GREEN = "#2E7D6B"
AMBER = "#B7791F"
RED = "#C0392B"
INK = "#1F2A2E"
MUTED = "#6B7B80"

_LAYOUT = dict(margin=dict(l=10, r=10, t=40, b=10), height=330)


def waveform_fig(r: dict, title: str) -> go.Figure:
    """原始綠光波形，壓白區間塗色。"""
    fs = r["fps"]
    t = r["t"]
    p0, p1 = r["press"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=r["sig"], mode="lines",
                             line=dict(color=GREEN, width=1.4), name="綠光亮度"))
    fig.add_trace(go.Scatter(x=t, y=pd.Series(r["sig"]).rolling(9, min_periods=1).mean(),
                             mode="lines", line=dict(color=INK, width=2), name="平滑"))
    fig.add_vrect(x0=p0 / fs, x1=p1 / fs, fillcolor=AMBER, opacity=0.18, line_width=0,
                  annotation_text="壓白", annotation_position="top left")
    fig.update_layout(title=title, xaxis_title="時間 (s)",
                      yaxis_title="綠光平均亮度 (0–255)",
                      legend=dict(orientation="h", y=1.12, x=0), **_LAYOUT)
    return fig


def pulse_fig(r: dict) -> go.Figure:
    """靜止期的帶通波形（看得到心跳週期）。"""
    fs = r["fps"]
    p0 = r["press"][0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["t"][:p0], y=r["pi"]["wave"], mode="lines",
                             line=dict(color=GREEN, width=1.4), name="帶通 0.7–4 Hz"))
    fig.update_layout(title=f"靜止期脈波（AC 振幅 = P95−P5 = {r['pi']['ac']:.2f}）",
                      xaxis_title="時間 (s)", yaxis_title="AC 成分",
                      showlegend=False, **_LAYOUT)
    return fig


def recovery_fig(r: dict) -> go.Figure:
    """回血曲線 R(t) 與一階擬合，標出 qCRT90。"""
    rec = r["recovery"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rec["t"], y=rec["r"], mode="lines",
                             line=dict(color=GREEN, width=2), name="量到的回復度"))
    fig.add_trace(go.Scatter(x=rec["t"], y=rec.get("r_fit_norm", rec["r"]), mode="lines",
                             line=dict(color=RED, width=1.6, dash="dash"), name="一階擬合"))
    fig.add_hline(y=0.9, line=dict(color=MUTED, width=1, dash="dot"),
                  annotation_text="90 %", annotation_position="bottom right")
    tag = "（未完成，僅下限）" if rec.get("censored") else ""
    fig.add_vline(x=rec["qcrt90"], line=dict(color=AMBER, width=1, dash="dot"),
                  annotation_text=f"qCRT90 = {rec['qcrt90']:.1f} s{tag}",
                  annotation_position="top right")
    fig.update_layout(title=f"回血曲線（τ = {rec['tau']:.2f} s、R² = {rec['r2']:.3f}{tag}）",
                      xaxis_title="放開後時間 (s)", yaxis_title="正規化回復度",
                      legend=dict(orientation="h", y=1.12, x=0), **_LAYOUT)
    return fig
