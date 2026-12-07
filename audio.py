"""Astral Age Sprint — original procedural audio.

Every sound here is synthesised from scratch with numpy/scipy: no samples,
no loops, no borrowed music. A slow 80s New Age bed: detuned sawtooth pads
through a gentle low-pass, bell arpeggios, a wordless formant "voice" pad,
and a faint filtered-noise shimmer. One chord per scene (8 scenes, 7.5 s).
"""
import numpy as np
from scipy.signal import butter, sosfilt

SR = 44100
DURATION = 60.0

# One chord per scene (frequencies in Hz, A4 = 440).
CHORDS = [
    [110.00, 164.81, 220.00, 261.63, 329.63],   # Am9
    [87.31, 174.61, 220.00, 261.63, 329.63],   # Fmaj7
    [130.81, 196.00, 246.94, 293.66, 329.63],  # Cmaj7
    [98.00, 196.00, 246.94, 293.66, 392.00],   # G6
    [110.00, 164.81, 220.00, 261.63, 329.63],  # Am9
    [87.31, 174.61, 220.00, 261.63, 329.63],   # Fmaj7
    [146.83, 220.00, 261.63, 293.66, 349.23],  # Dm9
    [164.81, 246.94, 329.63, 415.30, 493.88],  # E7sus -> bright close
]
SCENE_LEN = DURATION / len(CHORDS)

# Pentatonic bell line, one note per beat (seeded, deterministic).
BELL_NOTES = [440.00, 523.25, 587.33, 659.25, 523.25, 783.99, 659.25,
              587.33, 523.25, 659.25, 880.00, 783.99, 659.25, 587.33]


def saw(freq, t, detune=1.003):
    """Two detuned sawtooths summed (phase-continuous)."""
    ph = 2 * np.pi * freq * t
    s = 2 * ((freq * t) % 1.0) - 1.0
    s2 = 2 * ((freq * detune * t) % 1.0) - 1.0
    return 0.5 * (s + s2)


def one_pole_lowpass(x, cutoff, sr=SR):
    from scipy.signal import lfilter
    a = np.exp(-2 * np.pi * cutoff / sr)
    return lfilter([1 - a], [1, -a], x)


def pad_track():
    """Slow chord pads with a breathing filter."""
    t = np.arange(int(SR * DURATION)) / SR
    out = np.zeros_like(t)
    for ci, chord in enumerate(CHORDS):
        start = int(ci * SCENE_LEN * SR)
        end = int((ci + 1) * SCENE_LEN * SR)
        seg_t = t[start:end] - ci * SCENE_LEN
        seg = np.zeros(end - start)
        for f in chord:
            seg += saw(f, seg_t) / len(chord)
        # Slow attack / release envelope per chord.
        env = np.minimum(1.0, seg_t / 2.0) * np.minimum(1.0, (SCENE_LEN - seg_t) / 2.0)
        seg *= env
        # Breathing low-pass: cutoff drifts 400 -> 1400 Hz.
        cut = 400 + 1000 * (0.5 + 0.5 * np.sin(2 * np.pi * seg_t / SCENE_LEN))
        # Cheap time-varying filter: blend two fixed filters.
        lo = one_pole_lowpass(seg, 500)
        hi = one_pole_lowpass(seg, 1800)
        w = (cut - 500) / 1300.0
        seg = lo * (1 - w) + hi * w
        out[start:end] += seg
    return out * 0.35


def bell_track():
    """Glass bell arpeggio, one note per 1.5 s, stereo-wandering."""
    t = np.arange(int(SR * DURATION)) / SR
    out = np.zeros((2, len(t)))
    rng = np.random.default_rng(7)
    step = 1.5
    for i, f in enumerate(BELL_NOTES * 3):
        start = int(i * step * SR)
        if start >= len(t):
            break
        end = min(len(t), start + int(2.8 * SR))
        tt = t[start:end] - i * step
        # Bell: fundamental + inharmonic partials, exponential decay.
        note = (np.sin(2 * np.pi * f * tt)
                + 0.6 * np.sin(2 * np.pi * f * 2.76 * tt)
                + 0.3 * np.sin(2 * np.pi * f * 5.40 * tt))
        note *= np.exp(-tt * 2.2)
        pan = 0.5 + 0.5 * np.sin(i * 1.7)
        out[0, start:end] += note * (1 - pan) * 0.30
        out[1, start:end] += note * pan * 0.30
    # A few sparkle notes high up, late in the piece.
    for i, f in enumerate([1318.5, 1568.0, 1760.0, 2093.0]):
        start = int((44 + i * 3.5) * SR)
        end = min(len(t), start + int(2.0 * SR))
        tt = t[start:end] - (44 + i * 3.5)
        note = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 2.5)
        out[:, start:end] += note * 0.12
    return out


def voice_track():
    """Wordless 'voice': vibrato sawtooth through slow formant sweeps.

    Only in scenes 2, 5 and 8 — the traveller's wordless song. Pure synthesis.
    """
    t = np.arange(int(SR * DURATION)) / SR
    out = np.zeros_like(t)
    vib = 1.0 + 0.006 * np.sin(2 * np.pi * 5.2 * t)
    for ci in (1, 4, 7):
        root = CHORDS[ci][0] * 4
        start = int(ci * SCENE_LEN * SR)
        end = int((ci + 1) * SCENE_LEN * SR)
        seg_t = t[start:end] - ci * SCENE_LEN
        ph = 2 * np.pi * root * np.cumsum(vib[start:end]) / SR
        sig = np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph)
        # Formant sweep: band-pass around a drifting centre.
        sos = butter(2, [700, 1600], btype="bandpass", fs=SR, output="sos")
        sig = sosfilt(sos, sig)
        env = np.sin(np.pi * seg_t / SCENE_LEN) ** 2
        out[start:end] += sig * env
    return out * 0.10


def shimmer_track():
    """Faint high filtered noise, like starlight."""
    rng = np.random.default_rng(21)
    noise = rng.standard_normal(int(SR * DURATION))
    sos = butter(2, 6000, btype="highpass", fs=SR, output="sos")
    noise = sosfilt(sos, noise)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * np.arange(len(noise)) / SR / 15.0)
    return noise * env * 0.015


def render_audio(path):
    t = np.arange(int(SR * DURATION)) / SR
    pad = pad_track()
    bells = bell_track()
    voice = voice_track()
    shim = shimmer_track()
    mix = np.zeros((2, len(t)))
    mix[0] = pad + bells[0] + voice + shim
    mix[1] = pad + bells[1] + voice + shim
    # Gentle master fade in/out and peak normalisation.
    fade = np.minimum(1.0, t / 1.5) * np.minimum(1.0, (DURATION - t) / 2.0)
    mix *= fade
    peak = np.max(np.abs(mix))
    mix /= peak * 1.05
    pcm = (mix.T * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


if __name__ == "__main__":
    import sys
    print(render_audio(sys.argv[1] if len(sys.argv) > 1 else "audio.wav"))
