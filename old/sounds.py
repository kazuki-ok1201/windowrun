"""効果音。numpy で波形を作り、sounddevice で鳴らす。

sounddevice が入っていない、または音が出せない環境では、何もせずに黙って動く。
"""

import numpy as np

try:
    import sounddevice as sd
except Exception:          # 入っていない・音声デバイスがない
    sd = None

SR = 44100


def _tone(freqs, dur, vol=0.25, shape="square"):
    """周波数を時間とともに変える短い音。freqs は (始め, 終わり)。"""
    n = int(SR * dur)
    f = np.linspace(freqs[0], freqs[1], n)
    phase = 2 * np.pi * np.cumsum(f) / SR
    wave = np.sign(np.sin(phase)) * 0.6 if shape == "square" else np.sin(phase)
    env = np.minimum(1, np.linspace(0, 40, n)) * np.linspace(1, 0, n) ** 1.5   # 立ち上がりと減衰
    return (vol * wave * env).astype(np.float32)


def _notes(seq, dur, vol=0.22):
    """音の並び（周波数のリスト）を順に鳴らす。"""
    return np.concatenate([_tone((f, f), dur, vol, "sine") for f in seq])


def _noise(dur, vol=0.35):
    n = int(SR * dur)
    rng = np.random.default_rng(0)
    env = np.linspace(1, 0, n) ** 2
    low = _tone((180, 60), dur, 0.3, "square")
    return (vol * rng.uniform(-1, 1, n) * env + low).astype(np.float32)


class Sounds:
    def __init__(self):
        self.enabled = sd is not None
        self.bank = {
            "jump": _tone((420, 880), 0.12),
            "crash": _noise(0.45),
            "start": _notes([523, 784], 0.08),
            "top": _notes([523, 659, 784, 1047], 0.07),
            # 発車の合図（オリジナルの短いメロディ）
            "departure": _notes([659, 784, 880, 784, 1047], 0.11),
        }

    def play(self, name):
        if not self.enabled:
            return
        try:
            sd.play(self.bank[name], SR, blocking=False)
        except Exception:
            self.enabled = False   # 音が出せなかったら以後は鳴らさない
