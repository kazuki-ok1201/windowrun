"""景色が横にどれだけ速く流れているか（画面上の速さ）を測る。

方法：位相相関（phase correlation）
    前のコマと今のコマを比べて、画面全体が横に何ピクセルずれたかを求める。
    特定の物（電柱など）を見つけるのではなく、映像全体の動きを1つの数にするので、
    細かい形の判定より安定する。

使い方：
    meter = FlowMeter()
    speed = meter.update(frame_bgr)   # 1コマあたり、元の画面の幅に対する割合（0.01 = 1%/コマ）
"""

import cv2
import numpy as np


class FlowMeter:
    def __init__(self, width=192, band=(0.25, 0.85), smooth=0.25, min_response=0.05):
        """
        width        : 計算用に縮小する横幅（小さいほど速い）
        band         : 画面のどの高さの帯を見るか（上から 0〜1）。空ばかりの上端と、窓枠の多い下端を外す
        smooth       : 指数移動平均の強さ（0〜1、小さいほどなめらか）
        min_response : 位相相関の信頼度（0〜1）がこれ未満のコマは、ずれを 0 とみなす（暗い・模様がない）
        """
        self.width = width
        self.band = band
        self.smooth = smooth
        self.min_response = min_response
        self.prev = None
        self.window = None
        self.speed = 0.0        # なめらかにした速さ（画面幅に対する割合 / コマ）
        self.raw = 0.0          # そのコマの生の値
        self.direction = 0      # 景色が流れる向き（-1 = 左へ, +1 = 右へ, 0 = 不明）
        self._dir_votes = 0.0

    def _prepare(self, frame):
        h, w = frame.shape[:2]
        y0, y1 = int(h * self.band[0]), int(h * self.band[1])
        roi = frame[y0:y1]
        scale = self.width / w
        small = cv2.resize(roi, (self.width, max(8, int(roi.shape[0] * scale))),
                           interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # 明るさのむらを減らす（トンネルや逆光で全体の明るさが変わっても動きを拾えるように）
        gray -= cv2.GaussianBlur(gray, (0, 0), 6)
        if self.window is None or self.window.shape != gray.shape:
            self.window = cv2.createHanningWindow((gray.shape[1], gray.shape[0]), cv2.CV_32F)
        return gray

    def update(self, frame):
        gray = self._prepare(frame)
        if self.prev is None or self.prev.shape != gray.shape:
            self.prev = gray
            return self.speed
        (dx, dy), response = cv2.phaseCorrelate(self.prev, gray, self.window)
        self.prev = gray

        if response < self.min_response:
            dx = 0.0
        self.raw = dx / self.width

        # 向きは多数決でゆっくり決める（一瞬の逆向きのノイズで反転しないように）
        if abs(self.raw) > 0.002:
            self._dir_votes = 0.98 * self._dir_votes + 0.02 * np.sign(self.raw)
            self.direction = int(np.sign(self._dir_votes)) if abs(self._dir_votes) > 0.2 else self.direction

        self.speed = self.smooth * abs(self.raw) + (1 - self.smooth) * self.speed
        return self.speed
