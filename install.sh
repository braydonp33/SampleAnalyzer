#!/bin/bash
# Sets up a virtual environment and installs dependencies for Sample Analyzer

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "  Setting up Sample Analyzer..."
echo ""

# Check for ffmpeg (needed for MP3/M4A support)
if ! command -v ffmpeg &>/dev/null; then
    echo "  ⚠  ffmpeg not found — MP3 and M4A files may not load."
    echo "     Install it with:  brew install ffmpeg"
    echo ""
fi

# Create venv if it doesn't exist
if [ ! -d "venv" ]; then
    echo "  Creating virtual environment..."
    python3 -m venv venv
fi

# Install dependencies
echo "  Installing Python dependencies..."
venv/bin/pip install --quiet --upgrade pip
venv/bin/pip install --quiet -r requirements.txt

echo ""
echo "  ✓ Done! Run the tool with:"
echo ""
echo "    ./run.sh <folder-of-samples>"
echo ""
echo "  Options:"
echo "    --output <dest>   where to put organized samples (default: <folder>_by_key)"
echo "    --move            move files instead of copying"
echo "    --bpm-prefix      prefix filenames with BPM  (e.g. 124bpm_kick.wav)"
echo "    --recursive       also scan subfolders"
echo ""
