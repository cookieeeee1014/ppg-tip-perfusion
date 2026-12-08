# -*- coding: utf-8 -*-
"""
check_app.py — 不開瀏覽器也要確認整個 UI 跑得起來

做兩件事：
  1. 用 streamlit 的 AppTest 跑一次 app.py 的空狀態（上傳前的畫面），
     確認 import、widget 建立、版面都沒炸。
  2. 拿 demo/ 的影片真正跑一次分析，再呼叫 viz.py 的三個畫圖函式，
     確認「分析結果 → 圖」這一段不會因為缺欄位而爆掉。

用法：
    python tools/check_app.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ppg_core import analyze_hand, decide  # noqa: E402
from viz import pulse_fig, recovery_fig, waveform_fig  # noqa: E402


def check_ui_shell() -> bool:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120)
    at.run()
    if at.exception:
        print("  [FAIL] app.py 空狀態有例外：")
        for e in at.exception:
            print("   ", e.value)
        return False
    n_widgets = (len(at.sidebar.slider) + len(at.sidebar.button)
                 + len(at.sidebar.checkbox))
    print(f"  [PASS] app.py 空狀態渲染成功（側欄 {n_widgets} 個 widget）")
    return True


def check_figures() -> bool:
    demo = os.path.join(ROOT, "demo")
    h_path = os.path.join(demo, "S01_healthy.avi")
    t_path = os.path.join(demo, "S01_tight.avi")
    if not (os.path.exists(h_path) and os.path.exists(t_path)):
        print("  [SKIP] 沒有 demo 影片，先跑 python tools/make_test_video.py")
        return True

    h = analyze_hand(h_path)
    t = analyze_hand(t_path)
    if not (h.get("ok") and t.get("ok")):
        print(f"  [FAIL] demo 影片分析失敗：{h.get('reason')} / {t.get('reason')}")
        return False

    figs = 0
    for tag, r in (("健側", h), ("患側", t)):
        for name, fig in (("原始波形", waveform_fig(r, tag)),
                          ("靜止脈波", pulse_fig(r)),
                          ("回血曲線", recovery_fig(r))):
            traces = len(fig.data)
            if traces == 0:
                print(f"  [FAIL] {tag} {name} 畫出來是空的")
                return False
            figs += 1
    d = decide(h, t)
    print(f"  [PASS] 三種圖 × 兩隻手共 {figs} 張都畫得出來；"
          f"燈號 {d['name']}（PI 比率 {d['ratio_pi']:.2f}、qCRT 比率 {d['ratio_qcrt']:.2f}）")
    return True


def main() -> int:
    print("== check_app ==")
    ok = check_ui_shell()
    ok &= check_figures()
    print("== 結束：", "全部通過 ==" if ok else "有失敗 ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
