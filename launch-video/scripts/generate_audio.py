"""FERRUM Original Identity Film — 120 BPM Groovy Electronic & Mechanical Audio Pipeline.

Synthesizes deterministic 48 kHz 16-bit stereo WAV masters synchronized to exact frame hits:
  1. public/audio/ferrum-main-launch.wav   (42.0s, 2,520 frames @ 60fps)
  2. public/audio/ferrum-linkedin-cut.wav  (30.0s, 1,800 frames @ 60fps)
  3. public/audio/ferrum-vertical-cut.wav  (26.0s, 1,560 frames @ 60fps)
  4. public/audio/ferrum-wordmark.wav      ( 5.0s,   300 frames @ 60fps)

Musical aesthetic: Energetic, premium funk-electro groove (E Dorian / Em9 -> A13 -> Cmaj9 -> Bm7),
syncopated analog slap bass, tight punchy kick & clap-snare pocket, swung 16th hi-hats,
warm analog synth stabs, and tactile mechanical foley (ceramic pops, detent clicks,
hardware toggle snap, rubber-stamp slaps, hard silence drop at Pause, radial iris riser).
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
import numpy as np
from scipy import signal

SR = 48_000
FPS = 60
BPM = 120.0
BEAT_S = 60.0 / BPM          # 0.500s = 30 frames
STEP16_S = BEAT_S / 4.0      # 0.125s = 7.5 frames

ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = ROOT / "public" / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20261227)


def f2s(frame: float) -> int:
    return int(round((frame / FPS) * SR))


def add_stereo(buf: np.ndarray, start_idx: int, sig: np.ndarray, gain: float = 1.0, pan: float = 0.0) -> None:
    """Mix mono or stereo signal into stereo buffer buf [N, 2] with equal-power panning (-1..+1)."""
    if start_idx >= len(buf) or len(sig) == 0:
        return
    if start_idx < 0:
        sig = sig[-start_idx:]
        start_idx = 0
    end = min(len(buf), start_idx + len(sig))
    n = end - start_idx
    if n <= 0:
        return
    if sig.ndim == 1:
        angle = (pan + 1.0) * 0.25 * math.pi
        buf[start_idx:end, 0] += sig[:n] * gain * math.cos(angle)
        buf[start_idx:end, 1] += sig[:n] * gain * math.sin(angle)
    else:
        buf[start_idx:end, 0] += sig[:n, 0] * gain
        buf[start_idx:end, 1] += sig[:n, 1] * gain


def lowpass(x: np.ndarray, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    wc = min(0.98, max(0.002, cutoff_hz / nyq))
    b, a = signal.butter(order, wc, btype="low")
    return signal.lfilter(b, a, x)


def highpass(x: np.ndarray, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    wc = min(0.98, max(0.002, cutoff_hz / nyq))
    b, a = signal.butter(order, wc, btype="high")
    return signal.lfilter(b, a, x)


def bandpass(x: np.ndarray, lo_hz: float, hi_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    lo = min(0.96, max(0.002, lo_hz / nyq))
    hi = min(0.98, max(lo + 0.005, hi_hz / nyq))
    b, a = signal.butter(order, [lo, hi], btype="band")
    return signal.lfilter(b, a, x)


# ============================================================================
# INSTRUMENT SYNTHESIZERS (Groovy Funk-Electro)
# ============================================================================

def synth_kick(dur: float = 0.26) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    freq = 44.0 + 135.0 * np.exp(-t * 38.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t * 14.5)
    click = np.sin(2.0 * np.pi * 1650.0 * t) * np.exp(-t * 220.0) * 0.28
    out = np.tanh((body + click) * 1.45) * 0.92
    return out


def synth_snare_clap(dur: float = 0.22) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    body = np.sin(2.0 * np.pi * (198.0 + 70.0 * np.exp(-t * 45.0)) * t) * np.exp(-t * 28.0)
    noise = RNG.standard_normal(n)
    # Multi-tap micro-clap burst for crisp funky pocket
    env = np.zeros(n)
    for offset_ms, amp in [(0.0, 0.7), (9.0, 0.85), (19.0, 1.0)]:
        i0 = int(offset_ms * 0.001 * SR)
        if i0 < n:
            tt = np.arange(n - i0) / SR
            env[i0:] += amp * np.exp(-tt * 30.0)
    clap = bandpass(noise * env, 950.0, 6200.0) * 0.55
    crisp = highpass(noise, 3200.0) * np.exp(-t * 36.0) * 0.25
    return np.tanh((body * 0.58 + clap + crisp) * 1.25)


def synth_hihat(open_hat: bool = False) -> np.ndarray:
    dur = 0.20 if open_hat else 0.065
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = RNG.standard_normal(n)
    # Metallic shimmer + crisp filtered air
    metal = (
        np.sin(2 * np.pi * 5120 * t)
        + np.sin(2 * np.pi * 6840 * t)
        + np.sin(2 * np.pi * 8420 * t)
    ) * 0.14
    decay = 16.0 if open_hat else 78.0
    sig = highpass(noise * 0.85 + metal, 6400.0) * np.exp(-t * decay)
    return sig * 0.55


def synth_funk_bass(freq_hz: float, dur: float = 0.22, accent: float = 1.0) -> np.ndarray:
    """Syncopated analog SH-101 / Moog funk slap bass pluck."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    # Band-limited sawtooth + octave sub sine
    saw = np.zeros(n)
    for k in range(1, 9):
        if freq_hz * k < 8000:
            saw += (1.0 / k) * np.sin(2.0 * np.pi * freq_hz * k * t)
    saw *= 0.55
    sub = np.sin(2.0 * np.pi * freq_hz * t) * 0.75
    slap = np.sin(2.0 * np.pi * freq_hz * 3.0 * t) * np.exp(-t * 48.0) * (0.42 * accent)

    # Envelope-driven warm low-pass brightness
    bright = lowpass(saw + slap, 2400.0 if accent > 0.85 else 1350.0)
    warm = lowpass(saw, 420.0)
    filter_env = np.exp(-t * (12.0 if accent > 0.85 else 16.0))
    amp_env = (1.0 - np.exp(-t * 280.0)) * np.exp(-t * 7.8)
    fade_out = np.linspace(1.0, 0.0, min(n, 480))
    amp_env[-len(fade_out):] *= fade_out
    sig = (sub * 0.7 + warm * 0.55 + bright * filter_env * 0.72) * amp_env
    return np.tanh(sig * 1.35) * 0.85


def synth_chord_stab(freqs: list[float], dur: float = 0.42, warm_cut: float = 2600.0) -> np.ndarray:
    """Stereo warm analog polysynth chord stab (Em9 / A13 / Cmaj9 / Bm7)."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    left = np.zeros(n)
    right = np.zeros(n)
    for idx, f in enumerate(freqs):
        det = 1.0035 if idx % 2 == 0 else 0.9965
        v1 = (
            np.sin(2 * np.pi * f * t)
            + 0.42 * np.sin(2 * np.pi * f * 2 * t)
            + 0.22 * np.sin(2 * np.pi * f * 3 * t)
        )
        v2 = (
            np.sin(2 * np.pi * f * det * t)
            + 0.36 * np.sin(2 * np.pi * f * det * 2 * t)
        )
        left += v1 * 0.22 + v2 * 0.14
        right += v2 * 0.22 + v1 * 0.14
    env = (1.0 - np.exp(-t * 140.0)) * np.exp(-t * 5.8)
    left = lowpass(left, warm_cut) * env
    right = lowpass(right, warm_cut) * env
    return np.stack([left, right], axis=1)


# ============================================================================
# PLAYFUL TACTILE MECHANICAL SFX
# ============================================================================

def sfx_ceramic_pop(pitch_lo: float = 290.0, pitch_hi: float = 640.0) -> np.ndarray:
    dur = 0.11
    n = int(dur * SR)
    t = np.arange(n) / SR
    freq = pitch_lo + (pitch_hi - pitch_lo) * (1.0 - np.exp(-t * 62.0))
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    sig = np.sin(phase) * np.exp(-t * 42.0) + 0.25 * np.sin(phase * 2.0) * np.exp(-t * 85.0)
    return sig * 0.72


def sfx_detent_click(freq: float = 2200.0) -> np.ndarray:
    dur = 0.045
    n = int(dur * SR)
    t = np.arange(n) / SR
    ping = np.sin(2 * np.pi * freq * t) * np.exp(-t * 165.0)
    snap = bandpass(RNG.standard_normal(n), 1800.0, 7200.0) * np.exp(-t * 210.0) * 0.7
    return (ping * 0.75 + snap) * 0.85


def sfx_sticker_slap() -> np.ndarray:
    dur = 0.13
    n = int(dur * SR)
    t = np.arange(n) / SR
    thud = np.sin(2 * np.pi * (150.0 * np.exp(-t * 28.0) + 65.0) * t) * np.exp(-t * 34.0)
    slap = bandpass(RNG.standard_normal(n), 600.0, 3800.0) * np.exp(-t * 58.0) * 0.65
    return np.tanh((thud * 0.85 + slap) * 1.4) * 0.78


def sfx_toggle_snap() -> np.ndarray:
    """Satisfying heavy mechanical switch detent + crisp Acid Lime harmonic confirmation ping."""
    dur = 0.34
    n = int(dur * SR)
    t = np.arange(n) / SR
    # Double-click mechanical switch mechanism (0ms + 18ms latch)
    out = np.zeros(n)
    c1 = sfx_detent_click(1750.0)
    c2 = sfx_detent_click(3100.0)
    out[:len(c1)] += c1 * 0.9
    i2 = int(0.018 * SR)
    out[i2:i2 + len(c2)] += c2 * 1.1
    # Crisp bright confirmation harmonic chime (B5 + E6)
    i3 = int(0.022 * SR)
    tt = np.arange(n - i3) / SR
    ping = (
        0.55 * np.sin(2 * np.pi * 987.77 * tt)
        + 0.45 * np.sin(2 * np.pi * 1318.51 * tt)
    ) * np.exp(-tt * 14.0)
    out[i3:] += ping * 0.55
    return np.tanh(out * 1.15)


def sfx_pause_chime() -> np.ndarray:
    """Clean minimalist ceramic/glass harmonic bell on the Carbon Black Pause cut."""
    dur = 1.65
    n = int(dur * SR)
    t = np.arange(n) / SR
    bell = (
        0.52 * np.sin(2 * np.pi * 659.25 * t) * np.exp(-t * 2.4)
        + 0.34 * np.sin(2 * np.pi * 987.77 * t) * np.exp(-t * 3.1)
        + 0.22 * np.sin(2 * np.pi * 1479.98 * t) * np.exp(-t * 4.5)
    )
    click = sfx_detent_click(2600.0)
    bell[:len(click)] += click * 0.35
    return bell * 0.62


def sfx_iris_riser(dur: float = 0.58) -> np.ndarray:
    """Tight upward analog filter sweep + ratchet tick acceleration into the Oxide slam."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    prog = t / dur
    freq = 120.0 * (2.0 ** (prog * 3.6))
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    sweep = np.sin(phase) * (prog ** 1.6) * 0.42
    air = bandpass(RNG.standard_normal(n), 900.0, 5600.0) * (prog ** 2.2) * 0.38
    return sweep + air


def sfx_whoosh(dur: float = 0.32) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    env = np.sin(np.pi * (t / dur)) ** 1.5
    air = bandpass(RNG.standard_normal(n), 450.0, 3200.0) * env * 0.42
    return air


def sfx_finale_resolve(dur: float = 3.2) -> np.ndarray:
    """Warm stereo Em9 resolve chord + soft airy decay."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    freqs = [82.41, 164.81, 196.00, 246.94, 293.66, 369.99, 493.88]
    left = np.zeros(n)
    right = np.zeros(n)
    for idx, f in enumerate(freqs):
        det = 1.003 if idx % 2 == 0 else 0.997
        env = (1.0 - np.exp(-t * 35.0)) * np.exp(-t * (1.05 + idx * 0.14))
        left += np.sin(2 * np.pi * f * t) * env * 0.15
        right += np.sin(2 * np.pi * f * det * t) * env * 0.15
    left = lowpass(left, 2200.0)
    right = lowpass(right, 2200.0)
    return np.stack([left, right], axis=1)


# ============================================================================
# GROOVE TRACK GENERATOR
# ============================================================================

# Syncopated 2-bar (32-step 16th-note) E-Dorian funk bass pattern: (step, freq_hz, accent)
BASS_PATTERN = [
    (0, 82.41, 1.0),    # E2
    (3, 82.41, 0.72),   # E2 syncopation
    (6, 98.00, 0.92),   # G2
    (8, 110.00, 0.96),  # A2
    (11, 123.47, 0.78), # B2
    (14, 146.83, 1.0),  # D3
    (16, 82.41, 1.0),   # E2
    (19, 110.00, 0.76), # A2
    (22, 123.47, 0.95), # B2
    (24, 146.83, 0.88), # D3
    (27, 123.47, 0.74), # B2
    (30, 110.00, 0.95), # A2 turnaround
]

CHORD_PROGRESSION = [
    [164.81, 196.00, 246.94, 293.66, 369.99],  # Em9
    [110.00, 196.00, 246.94, 277.18, 329.63],  # A13
    [130.81, 196.00, 246.94, 293.66, 329.63],  # Cmaj9
    [123.47, 185.00, 220.00, 293.66, 369.99],  # Bm7(9)
]


def render_groove_bed(
    total_frames: int,
    active_ranges: list[tuple[int, int, float]],
    heavy_ranges: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Render tight 120 BPM funk-electro groove across specified active [start_f, end_f, energy] ranges."""
    total_samples = f2s(total_frames)
    buf = np.zeros((total_samples, 2), dtype=np.float64)
    kick = synth_kick()
    snare = synth_snare_clap()
    hat_c = synth_hihat(False)
    hat_o = synth_hihat(True)

    total_steps = int(math.ceil((total_frames / FPS) / STEP16_S))
    for step in range(total_steps):
        frame = step * 7.5
        energy = 0.0
        for s0, s1, e in active_ranges:
            if s0 <= frame < s1:
                energy = e
                break
        if energy <= 0.0:
            continue

        is_heavy = False
        if heavy_ranges:
            for h0, h1 in heavy_ranges:
                if h0 <= frame < h1:
                    is_heavy = True
                    break

        idx = f2s(frame)
        step_in_bar = step % 16
        step_in_2bar = step % 32
        bar_idx = step // 16

        # Punchy kick: 4-on-the-floor + funk syncopation on step 10 when heavy
        if step_in_bar in (0, 4, 8, 12) or (is_heavy and step_in_bar == 10):
            add_stereo(buf, idx, kick, gain=0.72 * energy, pan=0.0)

        # Crisp clap-snare on beats 2 & 4 (steps 4 and 12)
        if step_in_bar in (4, 12):
            add_stereo(buf, idx, snare, gain=0.58 * energy, pan=0.04)

        # Swung 16th hi-hats
        if step_in_bar in (2, 6, 10, 14):
            add_stereo(buf, idx, hat_o if (is_heavy and step_in_bar == 14) else hat_c, gain=0.40 * energy, pan=-0.18)
        elif step_in_bar % 2 == 1 and energy >= 0.75:
            add_stereo(buf, idx + int(0.012 * SR), hat_c, gain=0.20 * energy, pan=0.22)

        # Syncopated analog funk bass
        for b_step, b_freq, b_acc in BASS_PATTERN:
            if step_in_2bar == b_step:
                bass_note = synth_funk_bass(b_freq, dur=0.23, accent=b_acc * energy)
                add_stereo(buf, idx, bass_note, gain=0.66 * energy, pan=0.0)

        # Warm analog synth chord stabs on syncopated funk accents (step 0 & step 10)
        if step_in_bar in (0, 10):
            chord = CHORD_PROGRESSION[bar_idx % len(CHORD_PROGRESSION)]
            stab = synth_chord_stab(
                chord,
                dur=0.46 if step_in_bar == 0 else 0.28,
                warm_cut=2900.0 if is_heavy else 2100.0,
            )
            add_stereo(buf, idx, stab, gain=(0.44 if step_in_bar == 0 else 0.30) * energy)

    return buf


def master_and_save(buf: np.ndarray, out_path: Path, fade_out_frames: int = 26) -> None:
    """Soft-saturate, loudness-normalize cleanly to -14 dBFS RMS / <= -1.2 dBFS peak, and write 16-bit WAV."""
    # Clean fade-out tail so zero end pops occur
    fn = f2s(fade_out_frames)
    if fn > 0 and fn < len(buf):
        ramp = np.linspace(1.0, 0.0, fn)[:, None] ** 1.6
        buf[-fn:] *= ramp

    # Gentle studio warmth limiter
    rms = math.sqrt(float(np.mean(buf ** 2)) + 1e-12)
    target_rms = 10.0 ** (-14.2 / 20.0)
    buf = buf * (target_rms / max(rms, 1e-6))
    buf = np.tanh(buf * 0.92) / 0.92

    peak = float(np.max(np.abs(buf)))
    ceiling = 10.0 ** (-1.2 / 20.0)
    if peak > ceiling:
        buf = buf * (ceiling / peak)

    pcm = np.clip(buf, -1.0, 1.0)
    pcm_i16 = np.round(pcm * 32767.0).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm_i16.tobytes())
    peak_db = 20.0 * math.log10(max(float(np.max(np.abs(buf))), 1e-9))
    rms_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(buf ** 2))), 1e-9))
    print(f"Wrote {out_path.name:28s} | {len(buf)/SR:5.2f}s | peak={peak_db:6.2f} dBFS | rms={rms_db:6.2f} dBFS")


# ============================================================================
# DELIVERABLE MIXES
# ============================================================================

def build_main_launch() -> None:
    """42.0s (2,520 frames) Master Launch Film synced to Scenes 01-08."""
    total = 2520
    # Groove active everywhere EXCEPT Scene 03 Intentional Pause (540..720) and end tail (2380..2520)
    buf = render_groove_bed(
        total,
        active_ranges=[
            (0, 270, 0.78),      # S01 Opening
            (270, 540, 0.96),    # S02 Stall Collage
            # 540..720: INTENTIONAL SILENCE PAUSE!
            (720, 990, 1.00),    # S04 Oxide Brand Slam
            (990, 1350, 0.88),   # S05 Modular 3D Stack
            (1350, 1740, 0.92),  # S06 Product Zoom
            (1740, 2052, 0.98),  # S07 Kinetic Numerals
            (2070, 2370, 0.92),  # S08 Split-Screen Finale groove
        ],
        heavy_ranges=[(270, 540), (720, 990), (1740, 2052), (2070, 2250)],
    )

    # S01 Opening SFX
    add_stereo(buf, f2s(12), sfx_ceramic_pop(260, 540), 0.55, -0.25)
    add_stereo(buf, f2s(36), sfx_ceramic_pop(320, 680), 0.60, 0.15)
    add_stereo(buf, f2s(56), sfx_detent_click(2400), 0.45, 0.3)
    add_stereo(buf, f2s(135), sfx_sticker_slap(), 0.82, 0.25)

    # S02 Collage Shutter & Plaques
    add_stereo(buf, f2s(270), sfx_whoosh(0.24), 0.65)
    add_stereo(buf, f2s(300), sfx_ceramic_pop(220, 480), 0.82, 0.0)
    add_stereo(buf, f2s(390), sfx_sticker_slap(), 0.86, 0.18)

    # S03 Intentional Carbon Pause (540..720) — HARD SILENCE + PURE CHIME + RISER
    add_stereo(buf, f2s(540), sfx_pause_chime(), 0.85, 0.0)
    add_stereo(buf, f2s(586), sfx_detent_click(2800), 0.55, 0.0)
    add_stereo(buf, f2s(685), sfx_iris_riser(0.58), 0.88, 0.0)

    # S04 Oxide Brand Slam (720..990)
    add_stereo(buf, f2s(720), synth_kick(0.32), 0.95, 0.0)
    add_stereo(buf, f2s(720), sfx_ceramic_pop(210, 620), 0.72, 0.0)
    add_stereo(buf, f2s(822), sfx_sticker_slap(), 0.85, 0.0)
    add_stereo(buf, f2s(972), sfx_whoosh(0.32), 0.78, 0.15)

    # S05 Modular Stack 3D Explosion + 5 Beat-Synced Layer Detent Locks
    for i in range(5):
        add_stereo(buf, f2s(990 + 45 + i * 30), sfx_detent_click(1950 + i * 240), 0.68, 0.25)
    add_stereo(buf, f2s(1332), sfx_whoosh(0.30), 0.76, -0.1)

    # S06 Product Demo + Keystrokes + Focus Pop + Mechanical Toggle Snap!
    for k in range(8):
        add_stereo(buf, f2s(1350 + 30 + k * 8), sfx_detent_click(2900 + (k % 3) * 320), 0.26, 0.2)
    add_stereo(buf, f2s(1350 + 135), sfx_ceramic_pop(280, 620), 0.82, 0.12)
    add_stereo(buf, f2s(1350 + 210), sfx_toggle_snap(), 0.98, 0.22)  # Signature toggle click!
    add_stereo(buf, f2s(1722), sfx_whoosh(0.28), 0.76, 0.0)

    # S07 Kinetic Numerals + Staggered Bar Locks + Stamp
    add_stereo(buf, f2s(1740 + 56), sfx_ceramic_pop(340, 740), 0.75, -0.2)
    for b in range(4):
        add_stereo(buf, f2s(1740 + 72 + b * 16), sfx_detent_click(2100 + b * 280), 0.55, -0.15)
    for s_idx in range(3):
        add_stereo(buf, f2s(1740 + 105 + s_idx * 40), sfx_ceramic_pop(380 + s_idx * 60, 760), 0.58, 0.35)
    add_stereo(buf, f2s(1740 + 224), sfx_sticker_slap(), 0.82, 0.3)

    # 3 Crisp 6-frame Flash Transition Hits (2052, 2058, 2064)
    for idx, f_hit in enumerate([2052, 2058, 2064]):
        add_stereo(buf, f2s(f_hit), sfx_detent_click(1800 + idx * 550), 0.82, (idx - 1) * 0.3)

    # S08 Split-Screen Finale + CTA Lock + Warm Analog Chord Resolve
    add_stereo(buf, f2s(2070), synth_kick(0.32), 0.90, 0.0)
    add_stereo(buf, f2s(2070 + 24), sfx_sticker_slap(), 0.65, 0.25)
    add_stereo(buf, f2s(2070 + 120), sfx_ceramic_pop(300, 680), 0.85, 0.2)
    add_stereo(buf, f2s(2340), sfx_finale_resolve(3.0), 0.92, 0.0)

    master_and_save(buf, AUDIO_DIR / "ferrum-main-launch.wav", fade_out_frames=28)


def build_linkedin_cut() -> None:
    """30.0s (1,800 frames) LinkedIn Social Cut."""
    total = 1800
    buf = render_groove_bed(
        total,
        active_ranges=[
            (0, 210, 0.82),
            (210, 420, 0.96),
            # 420..600: Carbon Pause!
            (600, 810, 1.00),
            (810, 1170, 0.92),
            (1170, 1470, 0.98),
            (1470, 1680, 0.92),
        ],
        heavy_ranges=[(210, 420), (600, 810), (1170, 1470)],
    )
    add_stereo(buf, f2s(135), sfx_sticker_slap(), 0.78, 0.2)
    add_stereo(buf, f2s(240), sfx_ceramic_pop(), 0.80)
    add_stereo(buf, f2s(330), sfx_sticker_slap(), 0.82)
    add_stereo(buf, f2s(420), sfx_pause_chime(), 0.86)
    add_stereo(buf, f2s(565), sfx_iris_riser(0.58), 0.88)
    add_stereo(buf, f2s(600), synth_kick(0.32), 0.95)
    add_stereo(buf, f2s(796), sfx_whoosh(0.28), 0.75)
    add_stereo(buf, f2s(810 + 135), sfx_ceramic_pop(), 0.80)
    add_stereo(buf, f2s(810 + 210), sfx_toggle_snap(), 0.96, 0.2)
    add_stereo(buf, f2s(1156), sfx_whoosh(0.28), 0.75)
    add_stereo(buf, f2s(1470 + 120), sfx_ceramic_pop(300, 680), 0.84)
    add_stereo(buf, f2s(1650), sfx_finale_resolve(2.5), 0.92)
    master_and_save(buf, AUDIO_DIR / "ferrum-linkedin-cut.wav", fade_out_frames=24)


def build_vertical_cut() -> None:
    """26.0s (1,560 frames) Re-Architected 9:16 Vertical Cut."""
    total = 1560
    buf = render_groove_bed(
        total,
        active_ranges=[
            (0, 240, 0.82),
            (240, 450, 0.96),
            # 450..600: Vertical Carbon Pause!
            (600, 810, 1.00),
            (810, 1110, 0.92),
            (1110, 1320, 0.98),
            (1320, 1455, 0.92),
        ],
        heavy_ranges=[(240, 450), (600, 810), (1110, 1320)],
    )
    add_stereo(buf, f2s(108), sfx_sticker_slap(), 0.80)
    add_stereo(buf, f2s(264), sfx_ceramic_pop(), 0.82)
    add_stereo(buf, f2s(332), sfx_sticker_slap(), 0.84)
    add_stereo(buf, f2s(450), sfx_pause_chime(), 0.86)
    add_stereo(buf, f2s(566), sfx_iris_riser(0.56), 0.88)
    add_stereo(buf, f2s(600), synth_kick(0.32), 0.95)
    add_stereo(buf, f2s(810 + 84), sfx_ceramic_pop(), 0.80)
    add_stereo(buf, f2s(810 + 148), sfx_toggle_snap(), 0.96)
    add_stereo(buf, f2s(1320 + 42), sfx_ceramic_pop(300, 680), 0.82)
    add_stereo(buf, f2s(1430), sfx_finale_resolve(2.2), 0.92)
    master_and_save(buf, AUDIO_DIR / "ferrum-vertical-cut.wav", fade_out_frames=22)


def build_wordmark_cut() -> None:
    """5.0s (300 frames) Standalone 4K Brand Stinger."""
    total = 300
    buf = render_groove_bed(total, active_ranges=[(120, 240, 0.98)], heavy_ranges=[(120, 240)])
    add_stereo(buf, f2s(0), sfx_pause_chime(), 0.82)
    add_stereo(buf, f2s(86), sfx_iris_riser(0.56), 0.90)
    add_stereo(buf, f2s(120), synth_kick(0.34), 0.96)
    add_stereo(buf, f2s(120), sfx_ceramic_pop(220, 640), 0.78)
    add_stereo(buf, f2s(222), sfx_sticker_slap(), 0.82)
    add_stereo(buf, f2s(225), sfx_finale_resolve(1.25), 0.90)
    master_and_save(buf, AUDIO_DIR / "ferrum-wordmark.wav", fade_out_frames=18)


def main() -> None:
    build_main_launch()
    build_linkedin_cut()
    build_vertical_cut()
    build_wordmark_cut()
    print("All 4 groovy FERRUM audio masters synthesized successfully.")


if __name__ == "__main__":
    main()
