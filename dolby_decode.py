#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Atsushi Ikeda
"""
Dolby B/C Noise Reduction Decoder

Detects and decodes audio files encoded with Dolby B or C noise reduction.
Supported input formats: MP3, MP4, WAV, OGG
Output format: WAV

How it works:
  Dolby B boosts high frequencies during recording based on signal level (encode).
  Decoding is the inverse: attenuate high frequencies more when level is low,
  cancelling out the boost and reducing tape hiss.
  Dolby C uses two stages for ~20 dB noise reduction (vs ~10 dB for B).
"""

import sys
import os
import argparse
import numpy as np
from scipy import signal
import soundfile as sf


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------

def load_audio(filepath: str) -> tuple[np.ndarray, int]:
    """
    Load an audio file. Returns (samples[N, CH], sample_rate).
    Samples are float32 normalized to [-1.0, 1.0].
    """
    ext = os.path.splitext(filepath)[1].lower()

    # Try soundfile first (WAV, OGG, FLAC, etc.)
    try:
        samples, sr = sf.read(filepath, always_2d=True)
        return samples.astype(np.float32), sr
    except Exception:
        pass

    # Fall back to pydub + ffmpeg (MP3, MP4)
    try:
        from pydub import AudioSegment
    except ImportError:
        raise RuntimeError(
            "pydub is required to load MP3/MP4 files:\n"
            "  pip install pydub\n"
            "  ffmpeg must also be installed."
        )

    fmt = ext.lstrip('.')
    try:
        audio = AudioSegment.from_file(filepath, format=fmt)
    except Exception as e:
        raise RuntimeError(f"Failed to load file: {e}")

    sr = audio.frame_rate
    channels = audio.channels
    sample_width = audio.sample_width

    dtype = np.int16 if sample_width == 2 else np.int32
    raw = np.frombuffer(audio.raw_data, dtype=dtype)
    scale = float(2 ** (sample_width * 8 - 1))
    samples = raw.astype(np.float32) / scale

    samples = samples.reshape(-1, channels) if channels > 1 else samples.reshape(-1, 1)
    return samples, sr


# ---------------------------------------------------------------------------
# Envelope follower (peak detection, asymmetric attack/release)
# ---------------------------------------------------------------------------

def _envelope_follower(x: np.ndarray, sr: int,
                        attack_ms: float = 10.0,
                        release_ms: float = 200.0) -> np.ndarray:
    """
    Asymmetric attack/release envelope follower.
    Fast attack tracks rising signals quickly; slow release decays gradually.
    """
    a_att = np.exp(-1.0 / (sr * attack_ms * 0.001))
    a_rel = np.exp(-1.0 / (sr * release_ms * 0.001))

    env = np.zeros(len(x), dtype=np.float32)
    e = 0.0
    x_abs = np.abs(x)
    for i in range(len(x)):
        xi = x_abs[i]
        if xi > e:
            e = a_att * e + (1.0 - a_att) * xi
        else:
            e = a_rel * e + (1.0 - a_rel) * xi
        env[i] = e
    return env


# ---------------------------------------------------------------------------
# Core decode algorithm (single channel)
# ---------------------------------------------------------------------------

def _dolby_decode_channel(x: np.ndarray, sr: int,
                           cutoff_hz: float,
                           max_attenuation_db: float,
                           threshold_db: float = -40.0,
                           attack_ms: float = 10.0,
                           release_ms: float = 200.0) -> np.ndarray:
    """
    Core Dolby decode for a single channel.

    Processing steps:
      1. Split signal into LF and HF bands at cutoff_hz
      2. Detect envelope of the HF band
      3. Attenuate HF proportionally to how far below threshold the level is
         (inverse of the encoder's level-dependent HF boost)
      4. Recombine: output = LF + gain * HF

    Dolby B:       cutoff=1000 Hz, max_attenuation=-10 dB
    Dolby C stage1: cutoff=200 Hz,  max_attenuation=-12 dB
    Dolby C stage2: cutoff=1000 Hz, max_attenuation=-12 dB
    """
    nyq = sr / 2.0
    wn = min(cutoff_hz / nyq, 0.999)

    b_hp, a_hp = signal.butter(2, wn, btype='high')
    b_lp, a_lp = signal.butter(2, wn, btype='low')

    hf = signal.lfilter(b_hp, a_hp, x)
    lf = signal.lfilter(b_lp, a_lp, x)

    # Detect HF envelope
    env = _envelope_follower(hf, sr, attack_ms, release_ms)

    # Compute gain in dB: 0 dB at threshold, max_attenuation_db at min level
    env_db = 20.0 * np.log10(np.maximum(env, 1e-9))
    min_level_db = -80.0

    gain_db = max_attenuation_db * np.clip(
        (threshold_db - env_db) / (threshold_db - min_level_db),
        0.0, 1.0,
    )
    gain = 10.0 ** (gain_db / 20.0)

    return lf + gain * hf


# ---------------------------------------------------------------------------
# Dolby B / C decode
# ---------------------------------------------------------------------------

def _decode_channels(audio: np.ndarray, sr: int, label: str,
                      cutoff_hz: float, max_attenuation_db: float,
                      threshold_db: float = -40.0) -> np.ndarray:
    """Apply decode to all channels with progress output."""
    n_ch = audio.shape[1]
    result = np.empty_like(audio)
    for ch in range(n_ch):
        if n_ch > 1:
            print(f"  {label} ch{ch + 1}/{n_ch}...", flush=True)
        result[:, ch] = _dolby_decode_channel(
            audio[:, ch], sr,
            cutoff_hz=cutoff_hz,
            max_attenuation_db=max_attenuation_db,
            threshold_db=threshold_db,
        )
    return result


def dolby_b_decode(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Apply Dolby B noise reduction decoding.

    Approximates the Dolby B sliding-band compander (decode direction):
      - Cutoff: ~1 kHz (in practice slides from 200 Hz to 9 kHz with level)
      - Maximum attenuation: 10 dB
    """
    print("  [Dolby B] cutoff: 1 kHz, max attenuation: 10 dB")
    return _decode_channels(audio, sr, "Dolby B",
                             cutoff_hz=1000.0, max_attenuation_db=-10.0)


def dolby_c_decode(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Apply Dolby C noise reduction decoding (two stages).

    Stage 1: process band above ~200 Hz, 12 dB (low-frequency spectral skew)
    Stage 2: process band above ~1 kHz, 12 dB (total up to ~20 dB)
    """
    print("  [Dolby C] two-stage processing (12 dB each, up to 20 dB total)")
    stage1 = _decode_channels(audio, sr, "stage1",
                               cutoff_hz=200.0, max_attenuation_db=-12.0)
    return _decode_channels(stage1, sr, "stage2",
                             cutoff_hz=1000.0, max_attenuation_db=-12.0)


# ---------------------------------------------------------------------------
# Dolby type auto-detection
# ---------------------------------------------------------------------------

def detect_dolby_type(audio: np.ndarray, sr: int,
                       verbose: bool = True) -> str | None:
    """
    Heuristic detection of Dolby B or C encoding.

    Principle:
      Dolby-encoded audio has abnormally high HF energy in quiet passages
      because the encoder boosted HF content at low signal levels.
      Comparing the HF/mid energy ratio between quiet and loud frames
      reveals this level-dependent brightness.

      Dolby B: quiet/loud HF ratio >= 1.5
      Dolby C: quiet/loud HF ratio >= 3.0

    Returns: 'B', 'C', or None
    """
    mono = np.mean(audio, axis=1)

    min_frames_required = 20
    frame_size = 4096
    if len(mono) < frame_size * min_frames_required:
        frame_size = max(512, len(mono) // (min_frames_required * 2))

    hop_size = frame_size // 2
    n_frames = (len(mono) - frame_size) // hop_size
    if n_frames < min_frames_required:
        if verbose:
            print("  Warning: audio may be too short for reliable detection.")
        if n_frames < 5:
            return None

    window = np.hanning(frame_size)
    hf_ratios = []
    levels = []

    for i in range(n_frames):
        start = i * hop_size
        frame = mono[start:start + frame_size] * window

        rms = np.sqrt(np.mean(frame ** 2))
        if rms < 1e-6:
            continue

        spectrum = np.abs(np.fft.rfft(frame))
        freqs = np.fft.rfftfreq(frame_size, 1.0 / sr)

        # Mid band: 300 Hz - 3 kHz; HF band: 3 kHz - 16 kHz (or 0.45 * sr)
        hf_max = min(16000.0, sr * 0.45)
        mid_mask = (freqs >= 300) & (freqs <= 3000)
        hf_mask = (freqs >= 3000) & (freqs <= hf_max)

        mid_e = np.sum(spectrum[mid_mask] ** 2)
        hf_e = np.sum(spectrum[hf_mask] ** 2)

        if mid_e > 0 and hf_e > 0:
            hf_ratios.append(hf_e / mid_e)
            levels.append(rms)

    if len(levels) < 10:
        if verbose:
            print("  Not enough valid frames for detection.")
        return None

    hf_ratios = np.array(hf_ratios)
    levels = np.array(levels)

    max_level = np.percentile(levels, 95)
    if max_level < 1e-6:
        return None
    norm = levels / max_level

    quiet_mask = norm < 0.10
    loud_mask = norm > 0.40

    if np.sum(quiet_mask) < 5 or np.sum(loud_mask) < 5:
        if verbose:
            print("  Insufficient dynamic range for detection.")
        return None

    quiet_hf = np.median(hf_ratios[quiet_mask])
    loud_hf = np.median(hf_ratios[loud_mask])

    if loud_hf < 1e-6:
        return None

    # Ratio > 1 means quiet sections have proportionally more HF than loud ones,
    # the signature of Dolby encoding.
    ratio = quiet_hf / loud_hf

    if verbose:
        print(f"  quiet/loud HF ratio: {ratio:.2f}  (thresholds: B>=1.5, C>=3.0)")

    if ratio >= 3.0:
        return 'C'
    elif ratio >= 1.5:
        return 'B'
    else:
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Dolby B/C noise reduction decoder',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s input.mp3                   # auto-detect and decode
  %(prog)s input.wav output.wav        # specify output file
  %(prog)s input.ogg --type B          # force Dolby B decode
  %(prog)s input.mp4 --type C          # force Dolby C decode
  %(prog)s input.mp3 --detect-only     # detect only, no decoding

Supported input formats: MP3, MP4, WAV, OGG
Output format:           WAV (24-bit PCM)

Notes:
  MP3/MP4 loading requires pydub and ffmpeg.
  Auto-detection is heuristic and may not be accurate for all recordings.
  Use --type to specify the encoding explicitly when known.
        """,
    )
    parser.add_argument('input', help='Input audio file')
    parser.add_argument('output', nargs='?', default=None,
                        help='Output WAV file (default: <input>_decoded.wav)')
    parser.add_argument('--type', choices=['auto', 'B', 'C', 'none'],
                        default='auto',
                        help='Dolby encoding type (default: auto-detect)')
    parser.add_argument('--detect-only', action='store_true',
                        help='Detect encoding type only, skip decoding')
    parser.add_argument('--no-normalize', action='store_true',
                        help='Disable peak normalization on output')
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    if args.output is None:
        base = os.path.splitext(args.input)[0]
        args.output = base + '_decoded.wav'

    # Load
    print(f"Loading: {args.input}")
    audio, sr = load_audio(args.input)
    duration = len(audio) / sr
    print(f"  Sample rate: {sr} Hz  Channels: {audio.shape[1]}  "
          f"Duration: {duration:.1f}s")

    # Detect or use specified type
    if args.type == 'auto':
        print("Auto-detecting Dolby encoding...")
        dolby_type = detect_dolby_type(audio, sr, verbose=True)
        if dolby_type:
            print(f"  -> Dolby {dolby_type} detected")
        else:
            print("  -> No Dolby encoding detected")
    elif args.type == 'none':
        dolby_type = None
        print("No decoding (--type none)")
    else:
        dolby_type = args.type
        print(f"Using specified type: Dolby {dolby_type}")

    if args.detect_only:
        print("(--detect-only: skipping decode)")
        return

    # Decode
    if dolby_type == 'B':
        print("Applying Dolby B decode...")
        decoded = dolby_b_decode(audio, sr)
    elif dolby_type == 'C':
        print("Applying Dolby C decode...")
        decoded = dolby_c_decode(audio, sr)
    else:
        print("No decoding applied, passing through.")
        decoded = audio

    # Peak normalization
    if not args.no_normalize:
        peak = np.max(np.abs(decoded))
        if peak > 1.0:
            db_over = 20.0 * np.log10(peak)
            print(f"  Peak normalizing ({db_over:+.1f} dB -> 0 dBFS)")
            decoded = decoded / peak

    # Save
    print(f"Saving: {args.output}")
    sf.write(args.output, decoded, sr, subtype='PCM_24')
    print("Done.")


if __name__ == '__main__':
    main()
