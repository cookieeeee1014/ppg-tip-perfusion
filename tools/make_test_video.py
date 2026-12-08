# -*- coding: utf-8 -*-
"""
make_test_video.py — 造假的測試影片

用途：在還沒收案（還沒有真的 S01_healthy.mp4）之前，先把整條流程跑通，
包含 OpenCV 解碼、ROI 裁切、偵測壓白、PI、qCRT、燈號。

用法：
    python tools/make_test_video.py                 # 產生 demo/S01_healthy.avi + S01_tight.avi
    python tools/make_test_video.py --out demo --fps 30

影片內容是「綠色亮度隨已知訊號變化的方塊」，所以分析結果可以直接跟
已知的 PI / τ 對照（見 README 的驗證章節）。
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2  # noqa: E402

from ppg_core import _synth  # noqa: E402


def render(sig: np.ndarray, path: str, fps: float = 30.0, size=(320, 240)) -> None:
    """把亮度序列畫成影片。綠光通道 = 訊號，其他通道做一點色偏增加真實感。"""
    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    out = cv2.VideoWriter(path, fourcc, float(fps), (w, h))
    if not out.isOpened():
        raise SystemExit(f"無法建立影片：{path}（這個 OpenCV 版本可能沒有 MJPG）")

    cy, cx = h // 2, w // 2
    r = int(min(w, h) * 0.32)
    yy, xx = np.mgrid[0:h, 0:w]
    vignette = 1.0 - 0.15 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (cx ** 2 + cy ** 2))

    for v in sig:
        g = np.clip(v * vignette, 0, 255).astype(np.uint8)
        frame = np.dstack([(g * 0.45).astype(np.uint8), g, (g * 0.55).astype(np.uint8)])
        # 中央圓＝指尖，稍微亮一點（綠光通道保持一致，避免污染平均值）
        frame[:, :, 2] = np.where((xx - cx) ** 2 + (yy - cy) ** 2 < r * r,
                                  (g * 0.75).astype(np.uint8), frame[:, :, 2])
        out.write(frame)
    out.release()
    print(f"  寫出 {path}  （{len(sig)} 格 / {len(sig)/fps:.1f} 秒）")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo", help="輸出資料夾")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print("產生測試影片：")
    # 健側：PI 2 %、τ 2 s（qCRT90 ≈ 4.6 s）
    sig, _, _ = _synth(fs=args.fps, pi=2.0, tau=2.0, seed=11)
    render(sig, os.path.join(args.out, "S01_healthy.avi"), args.fps)
    # 患側（包紮過緊）：PI 1 %、τ 3.2 s（qCRT90 ≈ 7.4 s）
    sig, _, _ = _synth(fs=args.fps, pi=1.0, tau=3.2, seed=12)
    render(sig, os.path.join(args.out, "S01_tight.avi"), args.fps)
    print("完成。接著跑： python tools/smoke_test.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
