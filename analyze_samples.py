#!/usr/bin/env python3
"""
Sample Analyzer
Detects BPM and musical key of audio samples, then organizes them
into subfolders by key (with Camelot wheel notation for DJ use).

Usage:
    python3 analyze_samples.py <folder>
    python3 analyze_samples.py <folder> --output <dest>
    python3 analyze_samples.py <folder> --move          # move instead of copy
    python3 analyze_samples.py <folder> --bpm-prefix    # prefix filenames with BPM
    python3 analyze_samples.py <folder> --recursive     # include subfolders
"""

import sys
import shutil
import argparse
import csv
import warnings
from pathlib import Path
from collections import Counter

warnings.filterwarnings("ignore")  # suppress librosa/audioread noise

try:
    import numpy as np
    import librosa
    from tqdm import tqdm
except ImportError as e:
    print(f"\n  Missing dependency: {e}")
    print("  Run:  pip3 install librosa tqdm\n")
    sys.exit(1)

# ── Camelot Wheel ─────────────────────────────────────────────────────────────
# Maps (root_index, is_minor) → Camelot code
# root_index: 0=C, 1=C#, 2=D, 3=D#, 4=E, 5=F, 6=F#, 7=G, 8=G#, 9=A, 10=A#, 11=B

CAMELOT = {
    # Major (B side)
    (0,  False): "8B",  (1,  False): "3B",  (2,  False): "10B",
    (3,  False): "5B",  (4,  False): "12B", (5,  False): "7B",
    (6,  False): "2B",  (7,  False): "9B",  (8,  False): "4B",
    (9,  False): "11B", (10, False): "6B",  (11, False): "1B",
    # Minor (A side)
    (0,  True):  "5A",  (1,  True):  "12A", (2,  True):  "7A",
    (3,  True):  "2A",  (4,  True):  "9A",  (5,  True):  "4A",
    (6,  True):  "11A", (7,  True):  "6A",  (8,  True):  "1A",
    (9,  True):  "8A",  (10, True):  "3A",  (11, True):  "10A",
}

NOTE_NAMES  = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
AUDIO_EXTS  = {".wav", ".mp3", ".aiff", ".aif", ".flac", ".ogg", ".m4a"}

# Krumhansl–Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                           2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                           2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


# ── Analysis ──────────────────────────────────────────────────────────────────

def detect_key(y, sr):
    """Return (root_index, is_minor, label) e.g. (0, False, 'C Major')"""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, bins_per_octave=36)
    mean   = np.mean(chroma, axis=1)
    norm   = mean / (mean.sum() + 1e-10)

    maj_p  = MAJOR_PROFILE / MAJOR_PROFILE.sum()
    min_p  = MINOR_PROFILE / MINOR_PROFILE.sum()

    maj_corr = [np.corrcoef(norm, np.roll(maj_p, i))[0, 1] for i in range(12)]
    min_corr = [np.corrcoef(norm, np.roll(min_p, i))[0, 1] for i in range(12)]

    best_maj = int(np.argmax(maj_corr))
    best_min = int(np.argmax(min_corr))

    if maj_corr[best_maj] >= min_corr[best_min]:
        return best_maj, False, f"{NOTE_NAMES[best_maj]} Major"
    else:
        return best_min, True,  f"{NOTE_NAMES[best_min]} Minor"


def detect_bpm(y, sr):
    """Return rounded BPM as int."""
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = round(float(np.atleast_1d(tempo)[0]))
    # Double/halve extreme values into a sensible range
    while bpm < 70:  bpm *= 2
    while bpm > 200: bpm //= 2
    return bpm


def analyze(path: Path):
    y, sr = librosa.load(str(path), sr=None, mono=True, duration=60)
    if len(y) < sr * 1:
        raise ValueError("File too short (< 1 s)")
    root, is_minor, key_label = detect_key(y, sr)
    bpm = detect_bpm(y, sr)
    camelot = CAMELOT[(root, is_minor)]
    return bpm, key_label, camelot


# ── Folder name helpers ───────────────────────────────────────────────────────

def folder_name(camelot: str, key_label: str) -> str:
    """e.g.  '8B - C Major'"""
    return f"{camelot} - {key_label}"


def safe_dest(dst: Path) -> Path:
    if not dst.exists():
        return dst
    stem = dst.stem; suffix = dst.suffix; c = 1
    while dst.exists():
        dst = dst.parent / f"{stem}_{c}{suffix}"; c += 1
    return dst


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Analyze audio samples → detect BPM & key → organize by key"
    )
    parser.add_argument("input",         help="Folder of audio samples to analyze")
    parser.add_argument("--output", "-o",help="Destination folder (default: <input>_by_key)")
    parser.add_argument("--move",        action="store_true",
                        help="Move files instead of copying")
    parser.add_argument("--bpm-prefix",  action="store_true",
                        help="Prefix each filename with its BPM  e.g. 124bpm_kick.wav")
    parser.add_argument("--recursive",  "-r", action="store_true",
                        help="Scan subfolders too")
    args = parser.parse_args()

    input_dir = Path(args.input).expanduser().resolve()
    if not input_dir.is_dir():
        print(f"Error: '{input_dir}' is not a folder.")
        sys.exit(1)

    output_dir = (Path(args.output).expanduser().resolve()
                  if args.output
                  else input_dir.parent / f"{input_dir.name}_by_key")
    output_dir.mkdir(parents=True, exist_ok=True)

    glob = input_dir.rglob if args.recursive else input_dir.glob
    files = sorted(
        f for f in glob("*")
        if f.is_file() and f.suffix.lower() in AUDIO_EXTS
    )

    if not files:
        print(f"No audio files found in '{input_dir}'")
        sys.exit(0)

    action = "Moving" if args.move else "Copying"
    print(f"\n  Found {len(files)} audio files  ({action} → {output_dir})\n")

    results = []
    errors  = []

    for f in tqdm(files, unit="file", ncols=72):
        try:
            bpm, key_label, camelot = analyze(f)

            dest_dir = output_dir / folder_name(camelot, key_label)
            dest_dir.mkdir(exist_ok=True)

            fname = f"{bpm}bpm_{f.name}" if args.bpm_prefix else f.name
            dest  = safe_dest(dest_dir / fname)

            if args.move:
                shutil.move(str(f), str(dest))
            else:
                shutil.copy2(str(f), str(dest))

            results.append({
                "filename": f.name,
                "key":      key_label,
                "camelot":  camelot,
                "bpm":      bpm,
                "dest":     str(dest.relative_to(output_dir)),
            })

        except Exception as e:
            errors.append((f.name, str(e)))
            tqdm.write(f"  ✗  {f.name}  ({e})")

    # ── Write index CSV ───────────────────────────────────────────────────────
    csv_path = output_dir / "_index.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["filename", "key", "camelot", "bpm", "dest"])
        w.writeheader()
        w.writerows(sorted(results, key=lambda r: (r["camelot"], r["bpm"])))

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n  {'─'*48}")
    print(f"  ✓  {len(results)} files analyzed   {len(errors)} errors")
    print(f"  Output → {output_dir}")
    print(f"  Index  → {csv_path}\n")

    if results:
        print("  Key breakdown:")
        counts = Counter(f"{r['camelot']} - {r['key']}" for r in results)
        for label, n in sorted(counts.items()):
            bar = "█" * n
            print(f"    {label:<20}  {bar}  {n}")

    if errors:
        print(f"\n  Errors:")
        for name, err in errors:
            print(f"    {name}: {err}")

    print()


if __name__ == "__main__":
    main()
