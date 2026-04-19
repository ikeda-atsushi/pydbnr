# pydbnr — Dolby B/C Noise Reduction Decoder

A Python tool for decoding audio files encoded with Dolby B or C noise reduction.

## Features

- **Auto-detection** of Dolby B / C encoding via heuristic HF energy analysis
- **Dolby B decode**: 1 kHz cutoff, up to 10 dB attenuation
- **Dolby C decode**: two-stage processing (200 Hz + 1 kHz), up to ~20 dB attenuation
- **Supported input formats**: MP3, MP4, WAV, OGG
- **Output format**: WAV (24-bit PCM)

## Installation

```bash
pip install -r requirements.txt
```

For MP3 / MP4 support, [ffmpeg](https://ffmpeg.org/) must also be installed.

## Usage

```bash
# Auto-detect and decode
python dolby_decode.py input.mp3

# Specify output file
python dolby_decode.py input.wav output.wav

# Force Dolby B
python dolby_decode.py input.ogg --type B

# Force Dolby C
python dolby_decode.py input.mp4 --type C

# Detect only, skip decoding
python dolby_decode.py input.mp3 --detect-only

# Disable peak normalization
python dolby_decode.py input.mp3 --no-normalize
```

## Options

| Option | Description |
|---|---|
| `--type {auto,B,C,none}` | Encoding type (default: `auto`) |
| `--detect-only` | Run detection only, skip decoding |
| `--no-normalize` | Disable peak normalization on output |

## How It Works

**Dolby B** boosts high frequencies during recording at low signal levels (encode). Decoding is the inverse: attenuate HF more when the level is low, cancelling the boost and reducing tape hiss (~10 dB).

**Dolby C** applies two cascaded stages for ~20 dB of noise reduction.

**Auto-detection principle**: Dolby-encoded audio has abnormally high HF energy in quiet passages because the encoder boosted HF at low levels. The detector compares the HF/mid energy ratio between quiet and loud frames — a high ratio indicates Dolby encoding (≥1.5 → B, ≥3.0 → C).

## Dependencies

- [NumPy](https://numpy.org/)
- [SciPy](https://scipy.org/)
- [soundfile](https://python-soundfile.readthedocs.io/)
- [pydub](https://github.com/jiaaro/pydub)

## License

MIT — see [LICENSE](LICENSE).
