"""Remix de abertura de pista (15 anos): 5 músicas em ordem, cada uma com uma transição diferente.

Uso: python3 make_remix.py <pasta_com_m1..m5.wav> <saida.wav>

Transições:
  1 -> 2  Stutter / roll (repete a última batida cada vez mais rápido, com filtro subindo e riser) + impacto
  2 -> 3  Reverse/rewind (a música volta acelerando, como fita rebobinando) + impacto
  3 -> 4  Tape stop (a música "freia" como uma fita parando) - casa a queda de BPM 136 -> 96
  4 -> 5  Echo-out (a música 4 termina em 1:07 com eco e a 5 entra por cima)
  Final   Batida final com eco/reverb e fade
"""
import sys
import numpy as np
import soundfile as sf
import librosa
import pyloudnorm as pyln
from scipy.signal import butter, sosfilt, sosfilt_zi

SR = 44100
TARGET_LUFS = -14.0


def load(path):
    y, sr = sf.read(path, always_2d=True)
    assert sr == SR
    y = y.astype(np.float64)
    meter = pyln.Meter(SR)
    lufs = meter.integrated_loudness(y)
    return y * 10 ** ((TARGET_LUFS - lufs) / 20)


def beats_of(y):
    mono = librosa.to_mono(y.T.astype(np.float32))
    mono = librosa.resample(mono, orig_sr=SR, target_sr=22050)
    _, bt = librosa.beat.beat_track(y=mono, sr=22050, units="time")
    print(f"  BPM detectado: {60 / np.median(np.diff(bt)):.1f}")
    return bt


def s(t):
    return int(round(t * SR))


def fade(x, fin=0.0, fout=0.0):
    x = x.copy()
    n = len(x)
    if fin > 0:
        k = min(n, s(fin))
        x[:k] *= np.linspace(0, 1, k)[:, None]
    if fout > 0:
        k = min(n, s(fout))
        x[n - k:] *= np.linspace(1, 0, k)[:, None]
    return x


def sweep_filter(x, f_start, f_end, btype, block=512):
    """Filtro com corte variando (exponencial) ao longo do trecho."""
    out = np.zeros_like(x)
    n = len(x)
    zi = None
    for i in range(0, n, block):
        frac = i / max(1, n - 1)
        fc = f_start * (f_end / f_start) ** frac
        fc = min(max(fc, 20), SR / 2 - 100)
        sos = butter(2, fc, btype=btype, fs=SR, output="sos")
        if zi is None:
            zi = np.stack([sosfilt_zi(sos) * 0 for _ in range(x.shape[1])], axis=-1)
        seg = x[i:i + block]
        res, zi = sosfilt(sos, seg, axis=0, zi=zi)
        out[i:i + block] = res
    return out


def lowpass(x, fc):
    return sosfilt(butter(2, fc, "low", fs=SR, output="sos"), x, axis=0)


def highpass(x, fc):
    return sosfilt(butter(2, fc, "high", fs=SR, output="sos"), x, axis=0)


def echo(x, delay, fb, tail, lp=3000):
    """Delay com realimentação e filtro passa-baixa nas repetições."""
    D = s(delay)
    n = len(x) + s(tail)
    out = np.zeros((n, x.shape[1]))
    out[:len(x)] += x
    for i in range(D, n, D):
        prev = out[i - D:i]
        rep = lowpass(prev, lp) * fb
        end = min(n, i + D)
        out[i:end] += rep[:end - i]
    return out


def reverb(x, tail=3.0, decay=2.2):
    rng = np.random.default_rng(7)
    n = s(tail)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-decay * t)[:, None]
    ir = lowpass(ir, 6000)
    ir[0] = 0
    ir /= np.sqrt((ir ** 2).sum(axis=0))
    from scipy.signal import fftconvolve
    wet = np.stack([fftconvolve(x[:, c], ir[:, c]) for c in range(2)], axis=-1)
    return wet


def varispeed(x, rate):
    """Toca x com velocidade variável (rate[k] por amostra de saída). Altera pitch como vinil."""
    pos = np.concatenate([[0.0], np.cumsum(rate[:-1])])
    pos = np.clip(pos, 0, len(x) - 1)
    idx = np.arange(len(x))
    return np.stack([np.interp(pos, idx, x[:, c]) for c in range(x.shape[1])], axis=-1)


def impact(dur=1.2, f0=120, f1=38):
    """Boom grave sintetizado (sub drop) para marcar a entrada da música."""
    t = np.arange(s(dur)) / SR
    f = f1 + (f0 - f1) * np.exp(-t * 18)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) * np.exp(-t * 3.2)
    y += 0.35 * np.random.default_rng(1).standard_normal(len(t)) * np.exp(-t * 40)
    y = np.tanh(1.5 * y) * 0.6
    return np.stack([y, y], axis=-1)


def riser(dur, f_start=300, f_end=9000, level=0.12):
    noise = np.random.default_rng(3).standard_normal((s(dur), 2))
    y = sweep_filter(noise, f_start, f_end, "bandpass" if False else "high")
    y = lowpass(y, 14000)
    env = np.linspace(0, 1, len(y)) ** 2
    return y * env[:, None] * level


class Timeline:
    def __init__(self):
        self.buf = np.zeros((s(400), 2))
        self.end = 0

    def add(self, x, at):
        a = s(at)
        self.buf[a:a + len(x)] += x
        self.end = max(self.end, a + len(x))

    def render(self):
        return self.buf[:self.end]


def best_snippet(y, bt, nbeats=2, region=(0.25, 0.9)):
    """Escolhe o trecho de nbeats tempos mais forte (hook) dentro da região."""
    dur = len(y) / SR
    best, best_e = None, -1
    for i in range(len(bt) - nbeats):
        a, b = bt[i], bt[i + nbeats]
        if not (region[0] * dur <= a <= region[1] * dur):
            continue
        e = np.sqrt(np.mean(y[s(a):s(b)] ** 2))
        if e > best_e:
            best, best_e = (a, b), e
    return best


def main(src, out_path):
    songs = [load(f"{src}/m{i}.wav") for i in range(1, 6)]  # m1..m5 = ordem do remix
    beats = [beats_of(y) for y in songs]
    total_raw = sum(len(y) for y in songs) / SR
    T = Timeline()
    t = 0.0  # posição atual da timeline

    # ---------------- Música 1 ----------------
    print(f"  {int(t//60)}:{t%60:05.2f}  Música 1")
    y1, b1 = songs[0], beats[0]
    ibi1 = np.median(np.diff(b1))
    start1 = max(0.0, b1[0] - 0.01)  # pula o silêncio do início do vídeo
    cut1 = b1[np.argmin(np.abs(b1 - (len(y1) / SR - 2.0)))]  # batida ~2 s antes do fim
    T.add(fade(y1[s(start1):s(cut1)], fin=0.01, fout=0.005), t)
    t += cut1 - start1

    # Transição 1: stutter / roll (1, 1/2, 1/4, 1/8 de tempo)
    print(f"  {int(t//60)}:{t%60:05.2f}  Transição 1")
    slice_beat = y1[s(cut1 - ibi1):s(cut1)]
    # 4 tempos de roll: 1 tempo, 2x 1/2, 4x 1/4, 8x 1/8
    pattern = [(1, 1), (0.5, 2), (0.25, 4), (0.125, 8)] if ibi1 > 0.5 else [(1, 2), (0.5, 4), (0.25, 8), (0.125, 8)]
    roll = []
    for frac, reps in pattern:
        L = s(ibi1 * frac)
        piece = fade(slice_beat[:L], 0.002, 0.004)
        roll += [piece] * reps
    roll = np.concatenate(roll)
    roll = sweep_filter(roll, 60, 2500, "high")
    roll *= np.linspace(0.85, 1.15, len(roll))[:, None]
    roll_dur = len(roll) / SR
    T.add(roll, t)
    T.add(riser(roll_dur + ibi1, level=0.045), t)
    t += roll_dur + ibi1 * 0.5  # meio tempo de respiro antes da entrada

    # ---------------- Música 2 ----------------
    print(f"  {int(t//60)}:{t%60:05.2f}  Música 2")
    y2, b2 = songs[1], beats[1]
    ibi2 = np.median(np.diff(b2))
    T.add(impact(), t + b2[0] * 0)  # boom na entrada
    cut2 = b2[-2]  # penúltima batida
    T.add(fade(y2[:s(cut2)], fin=0.005, fout=0.005), t)
    t += cut2

    # Transição 2: reverse/rewind (a música 2 "volta" acelerando, como fita rebobinando)
    print(f"  {int(t//60)}:{t%60:05.2f}  Transição 2")
    rw_src = y2[s(cut2 - 5.0):s(cut2)][::-1]
    rate = np.linspace(1.2, 6.0, s(1.4))
    rw = varispeed(rw_src, rate)
    rw = highpass(rw, 200)
    rw = fade(rw, 0.01, 0.2) * 0.9
    T.add(rw, t - 0.05)
    t += len(rw) / SR - 0.05
    T.add(riser(0.8, level=0.05), t - 0.5)
    t += 0.3
    T.add(impact(1.4, 130, 36), t)

    # ---------------- Música 3 ----------------
    print(f"  {int(t//60)}:{t%60:05.2f}  Música 3")
    y3, b3 = songs[2], beats[2]
    ibi3 = np.median(np.diff(b3))
    start3 = max(0.0, b3[0] - 0.02)
    cut3 = b3[np.argmin(np.abs(b3 - (len(y3) / SR - 1.0)))]
    T.add(fade(y3[s(start3):s(cut3)], fin=0.01, fout=0.005), t)
    t += cut3 - start3

    # Transição 3: tape stop (2 tempos freando até parar)
    print(f"  {int(t//60)}:{t%60:05.2f}  Transição 3")
    seg = y3[s(cut3):s(cut3 + 2 * ibi3)]
    L = int(len(seg) * 2)  # rampa linear 1 -> 0 dobra a duração
    rate = np.linspace(1, 0, L)
    ts = varispeed(seg, rate)
    ts = sweep_filter(ts, 16000, 400, "low")
    ts = fade(ts, 0, 0.15)
    T.add(ts, t)
    t += len(ts) / SR + 0.25  # pequeno silêncio dramático

    # ---------------- Música 4 ----------------
    print(f"  {int(t//60)}:{t%60:05.2f}  Música 4")
    y4, b4 = songs[3], beats[3]
    ibi4 = np.median(np.diff(b4))
    start4 = 0.45  # pula o início quase mudo
    END4 = 67.0  # a música 4 termina em 1:07
    cut4 = b4[np.argmin(np.abs(b4 - END4))]
    T.add(fade(y4[s(start4):s(cut4)], fin=0.25, fout=0.005), t)
    t += cut4 - start4

    # Transição 4: echo-out (último tempo ecoando, a música 5 entra por cima do eco)
    print(f"  {int(t//60)}:{t%60:05.2f}  Transição 4")
    last = y4[s(cut4):s(cut4 + ibi4)]
    tail = echo(fade(last, 0, 0.03), delay=ibi4 * 0.75, fb=0.6, tail=3.0, lp=3000)
    tail = fade(tail, 0, 1.8) * 1.3
    T.add(tail, t)
    t += ibi4 * 1.0  # a música 5 começa (intro suave) enquanto o eco soa

    # ---------------- Música 5 ----------------
    print(f"  {int(t//60)}:{t%60:05.2f}  Música 5")
    y5, b5 = songs[4], beats[4]
    _, (lead5, _) = librosa.effects.trim(librosa.to_mono(y5.T), top_db=40)
    start5 = lead5 / SR  # pula só o silêncio inicial do vídeo
    cut5 = b5[-1]
    T.add(fade(y5[s(start5):s(cut5)], fin=0.005, fout=0.005), t)
    t += cut5 - start5

    # Final: última batida com eco + reverb
    print(f"  {int(t//60)}:{t%60:05.2f}  Final")
    lastb = y5[s(cut5):]
    end = echo(fade(lastb, 0, 0.05), delay=np.median(np.diff(b5)), fb=0.45, tail=1.6, lp=2200)
    rv = reverb(lowpass(lastb, 5000), tail=2.0, decay=2.8) * 0.22
    n = max(len(end), len(rv))
    fin = np.zeros((n, 2))
    fin[:len(end)] += end
    fin[:len(rv)] += rv
    fin = fade(fin, 0, 1.5)
    T.add(fin, t)
    T.add(impact(1.8, 110, 32) * 0.8, t)

    mix = T.render()
    sf.write(out_path, mix.astype(np.float32), SR, subtype="FLOAT")
    print(f"soma das músicas: {total_raw:.2f}s  remix: {len(mix) / SR:.2f}s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
