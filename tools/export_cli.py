# -*- coding: utf-8 -*-
"""
export_cli.py — 不用開網頁，直接把分析結果匯出成 CSV / XLSX / PNG / PDF

用法：
    python tools/export_cli.py 健側.mp4 患側.mp4 -o 匯出資料
    python tools/export_cli.py 單支.mp4               -o 匯出資料      # 只分析一隻手

輸出：數據總表.csv、數據總表.xlsx、逐格資料_CSV.zip、圖1~4 *.png、圖表.pdf、分析報告.pdf、全部下載.zip
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ppg_core import CFG, LIGHT_CFG, analyze_hand, decide  # noqa: E402
import export  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="匯出 PI / qCRT 分析結果")
    ap.add_argument("healthy", help="健側影片（或只給一支時＝要分析的那支）")
    ap.add_argument("tight", nargs="?", default=None, help="患側影片（可省略）")
    ap.add_argument("-o", "--out", default="匯出資料", help="輸出資料夾")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    hands = {}
    if a.tight:
        hands["健側"] = analyze_hand(a.healthy, CFG)
        hands["患側"] = analyze_hand(a.tight, CFG)
    else:
        hands["測試"] = analyze_hand(a.healthy, CFG)

    verdict = None
    if len(hands) == 2 and hands["健側"].get("ok") and hands["患側"].get("ok"):
        verdict = decide(hands["健側"], hands["患側"], LIGHT_CFG)

    files = export.bundle_bytes(hands, verdict, LIGHT_CFG, CFG)
    for name, data in files.items():
        if name == "全部下載.zip":
            continue
        with open(os.path.join(a.out, name), "wb") as f:
            f.write(data)
    with open(os.path.join(a.out, "全部下載.zip"), "wb") as f:
        f.write(files["全部下載.zip"])

    print("寫出：", a.out)
    for name in files:
        print("  -", name)
    for tag, r in hands.items():
        print(f"[{tag}] ok={r.get('ok')} {r.get('reason','')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
