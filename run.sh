#!/bin/bash
# Wrapper script — activates the venv and runs the analyzer

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ ! -f "$SCRIPT_DIR/venv/bin/python3" ]; then
    echo ""
    echo "  Run ./install.sh first to set up dependencies."
    echo ""
    exit 1
fi

"$SCRIPT_DIR/venv/bin/python3" "$SCRIPT_DIR/analyze_samples.py" "$@"
