"""Window Run：車窓の景色の速さで遊ぶ、横スクロールのジャンプゲーム。

背景は車窓のカメラ映像（または録画した動画）。景色が流れる速さを測り、
その速さでゲームのスクロールが進む。電車が加速すればゲームも速くなり、
駅で止まればゲームも止まる。障害物はプログラムが出し、スペースキーでジャンプしてよける。

使い方：
    python game.py --video train.mp4      # 録画した車窓の動画で遊ぶ
    python game.py --camera 0             # カメラの映像で遊ぶ（カメラの前で物を横に動かしても速くなる）

操作キー：
    space / w : ジャンプ（タイトル・ゲームオーバー画面では開始）
    s         : しゃがむ（空を飛ぶ障害物をよける）
    p         : 一時停止
    [ / ]     : 速さの倍率を下げる / 上げる
    d         : 速さの測定値を表示する
    q / Esc   : 終了
"""

import argparse
import os
import random
import time

import cv2
import numpy as np

from flow import FlowMeter
from sounds import Sounds

DISPLAY_W, DISPLAY_H = 960, 540
GROUND_Y = int(DISPLAY_H * 0.86)       # 地面の高さ
PLAYER_X = int(DISPLAY_W * 0.18)       # キャラクターの位置（進む向きの手前側）
GRAVITY = 1.1
JUMP_V = -19.0
STOP_SPEED = 0.8                       # これ未満のスクロール速度（px/コマ）は「停車中」
DUCK_FRAMES = 22                       # しゃがむキーを1回押すと、しゃがんでいるコマ数
SAFE_SPEED = 3.0                       # これ未満は「徐行」。ジャンプで越えられないほど遅いので、障害物に当たらない
PX_PER_METER = 40                      # 点数（m）への換算

# 色（BGR）
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
CORAL, TEAL = (48, 90, 216), (117, 158, 29)
AMBER, GRAY = (23, 117, 186), (120, 120, 120)


def put(img, text, pos, scale=0.8, color=WHITE, thick=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class Obstacle:
    KINDS = ["cone", "box", "tall"]

    def __init__(self, x, flying=False):
        self.kind = "flying" if flying else random.choice(self.KINDS)
        self.w, self.h = {"cone": (34, 46), "box": (52, 40), "tall": (26, 74), "flying": (46, 22)}[self.kind]
        self.x = x                     # ゲーム座標（右へ進むほど大きい）。左端の x
        self.lift = 34 if flying else 0   # 地面からの高さ（飛ぶ障害物だけ）

    def rect(self):
        return self.x, GROUND_Y - self.lift - self.h, self.w, self.h

    def draw(self, img, flip):
        x, y, w, h = (int(v) for v in self.rect())
        if flip:
            x = DISPLAY_W - x - w
        if self.kind == "flying":
            # 空を飛ぶ障害物（鳥）。しゃがむとくぐれる高さ
            cy = y + h // 2
            flap = 8 if (x // 20) % 2 else -8
            cv2.ellipse(img, (x + w // 2, cy), (w // 2 - 6, h // 2 - 4), 0, 0, 360, (90, 60, 160), -1, cv2.LINE_AA)
            wx = x + w - 16 if flip else x + 16
            cv2.line(img, (x + w // 2 - 10, cy), (x + w // 2, cy - 12 + flap), (90, 60, 160), 4, cv2.LINE_AA)
            cv2.line(img, (x + w // 2 + 10, cy), (x + w // 2, cy - 12 + flap), (90, 60, 160), 4, cv2.LINE_AA)
            cv2.circle(img, (wx, cy - 2), 3, WHITE, -1, cv2.LINE_AA)
        elif self.kind == "cone":
            pts = np.array([[x, y + h], [x + w // 2, y], [x + w, y + h]], np.int32)
            cv2.fillPoly(img, [pts], AMBER, cv2.LINE_AA)
            cv2.line(img, (x + w // 4, y + h // 2), (x + 3 * w // 4, y + h // 2), WHITE, 4)
        elif self.kind == "box":
            cv2.rectangle(img, (x, y), (x + w, y + h), (40, 80, 140), -1)
            cv2.rectangle(img, (x, y), (x + w, y + h), (20, 40, 70), 2)
            cv2.line(img, (x, y), (x + w, y + h), (20, 40, 70), 2)
        else:
            cv2.rectangle(img, (x + w // 2 - 4, y), (x + w // 2 + 4, y + h), (60, 60, 60), -1)
            cv2.rectangle(img, (x, y), (x + w, y + 14), (40, 40, 200), -1)
            cv2.rectangle(img, (x, y + 18), (x + w, y + 32), WHITE, -1)


class Player:
    W, H = 34, 46

    DUCK_H = 24

    def __init__(self):
        self.y = GROUND_Y - self.H
        self.vy = 0.0
        self.on_ground = True
        self.duck = 0                  # しゃがんでいる残りコマ数

    def jump(self):
        if self.on_ground:
            self.vy = JUMP_V
            self.on_ground = False
            self.duck = 0
            return True
        return False

    def crouch(self):
        if self.on_ground:
            self.duck = DUCK_FRAMES

    def update(self):
        if self.duck > 0:
            self.duck -= 1
        self.vy += GRAVITY
        self.y += self.vy
        if self.y >= GROUND_Y - self.H:
            self.y = GROUND_Y - self.H
            self.vy = 0.0
            self.on_ground = True

    def rect(self):
        # 当たり判定は見た目より少し小さくする（理不尽に当たらないように）
        if self.duck:
            return PLAYER_X + 4, GROUND_Y - self.DUCK_H + 4, self.W - 8, self.DUCK_H - 6
        return PLAYER_X + 6, int(self.y) + 6, self.W - 12, self.H - 8

    def draw(self, img, flip, distance, moving):
        x, y = PLAYER_X, int(self.y)
        if self.duck:
            if flip:
                x = DISPLAY_W - x - self.W
            gy = GROUND_Y - self.DUCK_H
            cv2.ellipse(img, (x + self.W // 2, gy + 14), (self.W // 2 + 2, 11), 0, 0, 360, CORAL, -1, cv2.LINE_AA)
            cv2.circle(img, (x + self.W // 2 + (-12 if flip else 12), gy + 8), 9, CORAL, -1, cv2.LINE_AA)
            cv2.circle(img, (x + self.W // 2 + (-15 if flip else 15), gy + 6), 3, WHITE, -1, cv2.LINE_AA)
            return
        if flip:
            x = DISPLAY_W - x - self.W
        cv2.rectangle(img, (x + 6, y + 16), (x + self.W - 6, y + 38), CORAL, -1)       # 胴
        cv2.circle(img, (x + self.W // 2, y + 10), 11, CORAL, -1, cv2.LINE_AA)       # 頭
        eye_dx = -4 if flip else 4
        cv2.circle(img, (x + self.W // 2 + eye_dx, y + 8), 3, WHITE, -1, cv2.LINE_AA)
        phase = (distance // 12) % 2 if (moving and self.on_ground) else 0            # 足の動き
        legs = [(x + 10, x + 6), (x + self.W - 10, x + self.W - 4)] if phase else \
               [(x + 10, x + 12), (x + self.W - 10, x + self.W - 12)]
        for top, bottom in legs:
            cv2.line(img, (top, y + 38), (bottom, y + self.H), CORAL, 5, cv2.LINE_AA)


def overlaps(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


class Game:
    def __init__(self, gain, max_speed, sounds=None):
        self.gain = gain
        self.max_speed = max_speed
        self.sounds = sounds
        self.best = 0
        self.reset()
        self.state = "title"

    def reset(self):
        self.player = Player()
        self.obstacles = []
        self.distance = 0.0
        self.points = 0.0              # 点数（進んだ距離 × 速さの倍率）
        self.next_spawn = 400.0
        self.state = "play"
        self.stopped_frames = 0        # 止まっていたコマ数（発車の判定に使う）
        self.top_shown = False
        self.message, self.message_frames = "", 0

    def play(self, name):
        if self.sounds:
            self.sounds.play(name)

    def announce(self, text, frames=45):
        self.message, self.message_frames = text, frames

    def multiplier(self, speed):
        """速いほど点数が増える（×1.0〜×3.0）。"""
        return 1.0 + 2.0 * min(speed / self.max_speed, 1.0)

    def flying_chance(self, speed):
        """速い区間ほど、空を飛ぶ障害物が出やすい（最大 50%）。"""
        return min(max((speed / self.max_speed - 0.45) * 1.3, 0.0), 0.5)

    def min_gap(self, speed):
        # ジャンプ1回で進む距離より障害物の間隔を広くする（連続しても必ず跳べるように）。
        # 障害物が出たあとに電車が加速しても跳べるよう、少し速くなった場合の距離で考える
        air_frames = 2 * abs(JUMP_V) / GRAVITY
        margin_speed = min(self.max_speed, speed * 2 + 8)
        return max(260.0, margin_speed * air_frames * 1.15)

    def step(self, speed):
        if self.state != "play":
            return
        self.player.update()
        if self.message_frames:
            self.message_frames -= 1
        if speed < STOP_SPEED:
            self.stopped_frames += 1
            if self.stopped_frames == 20:
                self.announce("STATION STOP - take a break", 10 ** 9)
            return                       # 停車中：障害物も距離も止まる（ジャンプはできる）
        if self.stopped_frames >= 20:   # しばらく止まっていたあとに動き出した → 発車
            self.announce("DEPARTURE!")
            self.play("departure")
        elif self.message.startswith("STATION"):
            self.message_frames = 0
        self.stopped_frames = 0
        if speed > self.max_speed * 0.9 and not self.top_shown:
            self.top_shown = True
            self.announce("TOP SPEED!  x3")
            self.play("top")
        if speed < self.max_speed * 0.6:
            self.top_shown = False
        self.distance += speed
        self.points += speed / PX_PER_METER * self.multiplier(speed)
        for ob in self.obstacles:
            ob.x -= speed
        self.obstacles = [ob for ob in self.obstacles if ob.x + ob.w > -10]
        if self.distance >= self.next_spawn and speed >= SAFE_SPEED:
            flying = random.random() < self.flying_chance(speed)
            self.obstacles.append(Obstacle(DISPLAY_W + 20, flying))
            self.next_spawn = self.distance + random.uniform(self.min_gap(speed), self.min_gap(speed) * 2.2)
        pr = self.player.rect()
        if speed >= SAFE_SPEED and any(overlaps(pr, ob.rect()) for ob in self.obstacles):
            self.state = "over"
            self.best = max(self.best, self.score())
            self.play("crash")

    def score(self):
        return int(self.points)

    def draw(self, img, flip, speed, flow_info=None):
        # 地面
        overlay = img.copy()
        cv2.rectangle(overlay, (0, GROUND_Y), (DISPLAY_W, DISPLAY_H), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
        cv2.line(img, (0, GROUND_Y), (DISPLAY_W, GROUND_Y), WHITE, 2)
        # 地面の目印（流れる点線）で進んでいる感じを出す
        offset = int(self.distance) % 60
        for gx in range(-offset, DISPLAY_W, 60):
            x = DISPLAY_W - gx - 30 if flip else gx
            cv2.line(img, (x, GROUND_Y + 22), (x + 30, GROUND_Y + 22), GRAY, 3)

        for ob in self.obstacles:
            ob.draw(img, flip)
        self.player.draw(img, flip, int(self.distance), speed >= STOP_SPEED)

        # 点数と速さのメーター
        put(img, f"{self.score()} pt", (DISPLAY_W - 200, 45), 1.1, WHITE, 2)
        put(img, f"best {self.best} pt", (DISPLAY_W - 200, 78), 0.6, WHITE, 1)
        ratio = min(speed / self.max_speed, 1.0)
        bar = int(ratio * 200)
        color = GRAY if speed < STOP_SPEED else (TEAL if ratio < 0.6 else (AMBER if ratio < 0.9 else (60, 60, 230)))
        cv2.rectangle(img, (20, 24), (220, 40), (60, 60, 60), -1)
        cv2.rectangle(img, (20, 24), (20 + bar, 40), color, -1)
        put(img, f"SPEED   x{self.multiplier(speed):.1f}", (20, 64), 0.6, WHITE, 1)
        if self.state == "play" and self.message_frames:
            size = cv2.getTextSize(self.message, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0]
            put(img, self.message, ((DISPLAY_W - size[0]) // 2, 130), 1.1, AMBER, 3)
        if flow_info:
            put(img, flow_info, (20, DISPLAY_H - 12), 0.5, WHITE, 1)

        if self.state == "title":
            put(img, "WINDOW RUN", (DISPLAY_W // 2 - 150, DISPLAY_H // 2 - 30), 1.6, WHITE, 3)
            put(img, "the faster the scenery, the faster the game", (DISPLAY_W // 2 - 260, DISPLAY_H // 2 + 10), 0.7)
            put(img, "SPACE: jump   S: duck", (DISPLAY_W // 2 - 130, DISPLAY_H // 2 + 45), 0.7)
            put(img, "press SPACE to start", (DISPLAY_W // 2 - 130, DISPLAY_H // 2 + 85), 0.8, AMBER)
        elif self.state == "over":
            put(img, "GAME OVER", (DISPLAY_W // 2 - 140, DISPLAY_H // 2 - 20), 1.5, WHITE, 3)
            put(img, f"{self.score()} pt   (best {self.best} pt)", (DISPLAY_W // 2 - 140, DISPLAY_H // 2 + 20), 0.8)
            put(img, "press SPACE to retry", (DISPLAY_W // 2 - 130, DISPLAY_H // 2 + 60), 0.8, AMBER)


def parse_args():
    ap = argparse.ArgumentParser(description="Window Run")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--video", help="車窓の動画ファイル")
    src.add_argument("--camera", type=int, default=None, help="カメラ番号（0, 1, ...）")
    ap.add_argument("--rate", type=float, default=1.0, help="動画の再生速度（0.5 = 半分の速さ）")
    ap.add_argument("--gain", type=float, default=0.6,
                    help="景色の速さ → ゲームの速さの倍率（1.0 = 景色と同じ速さで障害物が流れる）")
    ap.add_argument("--max-speed", type=float, default=26.0, help="ゲームの速さの上限（px/コマ）")
    ap.add_argument("--mute", action="store_true", help="効果音を鳴らさない")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.video:
        if not os.path.exists(args.video):
            raise SystemExit(f"動画が見つかりません: {args.video}")
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    else:
        cap = cv2.VideoCapture(args.camera if args.camera is not None else 0)
        fps = None
    if not cap.isOpened():
        raise SystemExit("映像を開けませんでした。--camera 1 などを試してください。")

    meter = FlowMeter()
    sounds = None if args.mute else Sounds()
    game = Game(args.gain, args.max_speed, sounds)
    debug = False
    paused = False
    frame_period = (1.0 / (fps * args.rate)) if fps else 0.0
    t_next = time.monotonic()
    frame = None

    while True:
        if not paused or frame is None:
            ok, raw = cap.read()
            if not ok:
                if args.video:                 # 動画の終わりまで来たら最初に戻す
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    meter = FlowMeter()
                    continue
                break
            frame = cv2.resize(raw, (DISPLAY_W, DISPLAY_H))
            meter.update(raw)

        # 景色の速さ（画面幅に対する割合/コマ）→ ゲームの速さ（px/コマ）
        speed = min(meter.speed * DISPLAY_W * args.gain, args.max_speed)
        flip = meter.direction > 0              # 景色が右へ流れるなら、ゲームも左右反転

        if not paused:
            game.step(speed)
        img = frame.copy()
        info = f"flow {meter.speed * 100:.2f}%/frame  dir {meter.direction:+d}  gain {args.gain:.2f}" if debug else None
        game.draw(img, flip, speed, info)
        if paused:
            put(img, "PAUSED", (DISPLAY_W // 2 - 70, 60), 1.2, AMBER, 3)
        cv2.imshow("Window Run", img)

        # 動画は元の速さ（× --rate）で流す
        wait = 1
        if frame_period:
            t_next += frame_period
            wait = max(1, int((t_next - time.monotonic()) * 1000))
            if wait == 1 and time.monotonic() - t_next > 0.5:
                t_next = time.monotonic()      # 遅れすぎたら追いつくのをやめる
        key = cv2.waitKey(wait) & 0xFF

        if key in (ord("q"), 27):
            break
        elif key in (ord(" "), ord("w")):
            if game.state in ("title", "over"):
                game.reset()
                game.play("start")
            elif game.player.jump():
                game.play("jump")
        elif key == ord("s"):
            if game.state == "play":
                game.player.crouch()
        elif key == ord("p"):
            paused = not paused
        elif key == ord("["):
            args.gain = max(0.1, args.gain - 0.1)
        elif key == ord("]"):
            args.gain = min(3.0, args.gain + 0.1)
        elif key == ord("d"):
            debug = not debug

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
