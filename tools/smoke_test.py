# -*- coding: utf-8 -*-
"""
smoke_test.py — 端到端煙霧測試（含影片解碼）

用法：
    python tools/smoke_test.py                          # 用 demo/ 裡的假影片
    python tools/smoke_test.py 健側.mp4 患側.mp4        # 用真的收案影片

它會依序跑：解碼 → ROI → 偵測壓白 → PI / 心率 → qCRT → 兩手比較 → 燈號，
然後把每個數字印出來。任何一步失敗都會回傳非 0。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ppg_core import analyze_hand, decide  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def show(tag: str, r: dict) -> None:
    if not r.get("ok"):
        print(f"  [{tag}] ✗ {r.get('reason')}")
        return
    fs = r["fps"]
    p0, p1 = r["press"]
    print(f"  [{tag}] 影片 {r['duration'] if 'duration' in r else r['frames']/fs:.1f} s / "
          f"{fs:.0f} fps / 過曝比例 {r['sat_bad']*100:.1f}%")
    print(f"        壓白區間 {p0/fs:.1f} – {p1/fs:.1f} s（{(p1-p0)/fs:.1f} s）")
    print(f"        DC {r['pi']['dc']:.1f}  AC {r['pi']['ac']:.2f}  "
          f"PI {r['pi']['pi']:.2f} %  心率 {r['pi']['hr'] or float('nan'):.0f} bpm")
    rec = r["recovery"]
    print(f"        τ {rec['tau']:.2f} s  qCRT90 {rec['qcrt90']:.2f} s  "
          f"R² {rec['r2']:.3f}  t0 {rec['t0']:+.2f} s")
    for w in r.get("warn", []):
        print(f"        ⚠ {w}")


def main() -> int:
    if len(sys.argv) >= 3:
        healthy_path, tight_path = sys.argv[1], sys.argv[2]
    else:
        demo = os.path.join(ROOT, "demo")
        healthy_path = os.path.join(demo, "S01_healthy.avi")
        tight_path = os.path.join(demo, "S01_tight.avi")
        if not (os.path.exists(healthy_path) and os.path.exists(tight_path)):
            print("找不到 demo 影片，先跑： python tools/make_test_video.py")
            return 2

    print("=" * 60)
    print("健側：", os.path.basename(healthy_path))
    h = analyze_hand(healthy_path)
    show("健側", h)
    print("患側：", os.path.basename(tight_path))
    t = analyze_hand(tight_path)
    show("患側", t)

    if not (h.get("ok") and t.get("ok")):
        print("=" * 60)
        print("✗ 有影片沒通過品質檢查，上面的 reason 就是原因。")
        return 1

    d = decide(h, t)
    print("=" * 60)
    print(f"PI 健側 {d['pi_healthy']:.2f} % → 患側 {d['pi_tight']:.2f} %"
          f"   比率 {d['ratio_pi']:.2f}")
    print(f"qCRT90 健側 {d['qcrt_healthy']:.2f} s → 患側 {d['qcrt_tight']:.2f} s"
          f"   比率 {d['ratio_qcrt']:.2f}")
    print(f"判定：{d['name']}")
    print("=" * 60)

    # 假的患側（PI 減半、回血變慢）應該要亮紅燈，否則表示門檻或演算法有問題
    ok = d["level"] == 0
    print("✓ 通過" if ok else "✗ 燈號不如預期（假患側應該要是紅燈）")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
