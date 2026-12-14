"""Original background music, synthesised with numpy (no samples, no licences needed).

    python music.py 160 build/music.wav     # seconds, output path

Calm, slightly hopeful 'tech demo' bed: Am - F - C - G at 84 bpm; pad + bass + plucked arpeggio
+ light hats, with an FFT-convolution reverb. Stereo, 44.1 kHz, 16-bit.
"""
import sys
import wave

import numpy as np

SR = 44100
BPM = 84
BEAT = 60 / BPM
rng = np.random.default_rng(3)


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


CHORDS = [  # (root midi, chord tones midi)
    (45, [57, 60, 64, 69]),   # Am
    (41, [57, 60, 65, 69]),   # F
    (48, [55, 60, 64, 67]),   # C
    (43, [55, 59, 62, 67]),   # G
]


def env_adsr(n, a, r):
    e = np.ones(n)
    na, nr = int(a * SR), int(r * SR)
    e[:na] = np.linspace(0, 1, na)
    e[-nr:] *= np.linspace(1, 0, nr)
    return e


def pad_voice(f, n):
    t = np.arange(n) / SR
    s = np.zeros(n)
    for det in (-0.12, 0.0, 0.11):  # detuned partials, soft low-passed saw (few harmonics)
        ff = f * 2 ** (det / 12)
        for h, amp in ((1, 1.0), (2, 0.35), (3, 0.15), (4, 0.06)):
            s += amp * np.sin(2 * np.pi * ff * h * t + rng.uniform(0, 2 * np.pi))
    return s / 3


def pluck(f, dur, decay=3.5):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2 * f * t) + 0.1 * np.sin(2 * np.pi * 3 * f * t)
    e = np.exp(-decay * t) * np.minimum(1, t / 0.004)
    return s * e


def reverb(x, seconds=2.4, mix=0.28):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-3.2 * t / seconds)
    ir[0] = 0
    ir /= np.sqrt(np.sum(ir ** 2))
    L = len(x) + n
    N = 1 << int(np.ceil(np.log2(L)))
    y = np.fft.irfft(np.fft.rfft(x, N) * np.fft.rfft(ir, N), N)[:len(x)]
    return (1 - mix) * x + mix * y


def render(seconds):
    n = int(seconds * SR)
    bar = 4 * BEAT
    pad, bass, arp, hats = (np.zeros(n) for _ in range(4))
    t_bar, i = 0.0, 0
    while t_bar < seconds:
        root, tones = CHORDS[i % 4]
        s0 = int(t_bar * SR)
        nb = min(int((bar + 1.2) * SR), n - s0)
        if nb <= 0:
            break
        v = sum(pad_voice(midi(m), nb) for m in tones) * env_adsr(nb, 0.9, 1.3)
        pad[s0:s0 + nb] += v
        for beat in (0, 2):  # bass on beats 1 and 3
            sb = s0 + int(beat * BEAT * SR)
            seg = pluck(midi(root), 2 * BEAT, decay=1.6)
            m_ = min(len(seg), n - sb)
            if m_ > 0:
                bass[sb:sb + m_] += seg[:m_]
        if t_bar >= 8 * BEAT:  # arpeggio enters after 2 bars
            pattern = [0, 1, 2, 3, 2, 1, 2, 3]
            for k, p in enumerate(pattern):
                sa = s0 + int(k * BEAT / 2 * SR)
                note = tones[p] + (12 if (i // 4) % 2 and k in (3, 7) else 0)
                seg = pluck(midi(note), 1.2, decay=4.5)
                m_ = min(len(seg), n - sa)
                if m_ > 0:
                    arp[sa:sa + m_] += seg[:m_] * (0.9 if k % 2 == 0 else 0.65)
        if t_bar >= 24 * BEAT:  # soft hats after 6 bars
            for k in range(8):
                sh = s0 + int(k * BEAT / 2 * SR)
                m_ = min(int(0.05 * SR), n - sh)
                if m_ > 0:
                    nz = rng.standard_normal(m_) * np.exp(-np.arange(m_) / (0.012 * SR))
                    hats[sh:sh + m_] += np.diff(np.concatenate([[0], nz])) * (0.5 if k % 2 else 0.3)
        t_bar += bar
        i += 1
    norm = lambda x: x / (np.max(np.abs(x)) + 1e-9)  # noqa: E731
    mono = 0.55 * norm(pad) + 0.45 * norm(bass) + 0.32 * norm(arp) + 0.05 * norm(hats)
    # stereo: arp panned by a slow LFO, pad slightly widened by a short delay
    t = np.arange(n) / SR
    pan = 0.5 + 0.25 * np.sin(2 * np.pi * t / 7.0)
    a = 0.32 * norm(arp)
    d = int(0.012 * SR)
    p = 0.55 * norm(pad)
    p_r = np.concatenate([np.zeros(d), p[:-d]])
    left = 0.45 * norm(bass) + p + a * (1 - pan) * 1.4 + 0.05 * norm(hats)
    right = 0.45 * norm(bass) + p_r + a * pan * 1.4 + 0.05 * norm(hats)
    st = np.stack([reverb(left), reverb(right)], 1)
    fade_in, fade_out = int(2.0 * SR), int(4.0 * SR)
    st[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    st[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None]
    st = st / np.max(np.abs(st)) * 0.5  # about -6 dBFS peak; the final mix lowers it further
    _ = mono
    return st


def write_wav(path, x):
    y = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(y.tobytes())


if __name__ == "__main__":
    sec = float(sys.argv[1]) if len(sys.argv) > 1 else 160
    out = sys.argv[2] if len(sys.argv) > 2 else "build/music.wav"
    write_wav(out, render(sec))
    print(f"wrote {out} ({sec:.0f} s)")
