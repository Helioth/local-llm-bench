#!/usr/bin/env bash
# Adds Local LLM Benchmark to the application menu of the current user. Nothing is installed system-wide.
set -euo pipefail

APP_DIR="$(dirname "$(readlink -f "$0")")"
PYTHON="/usr/bin/python3"
APPLICATIONS_DIR="$HOME/.local/share/applications"
DESKTOP_FILE="$APPLICATIONS_DIR/local-llm-bench.desktop"
ICON_FILE="$APP_DIR/assets/icons/local-llm-bench-256.png"

if [[ ! -x "$PYTHON" ]]; then
    PYTHON="$(command -v python3 || true)"
fi
if [[ -z "$PYTHON" ]]; then
    echo "Python 3 was not found: install it with the package manager of your distribution." >&2
    exit 1
fi
if ! "$PYTHON" -c 'import sqlite3, gi; gi.require_version("Gtk", "3.0"); from gi.repository import Gtk' 2>/dev/null; then
    cat >&2 <<'TEXT'
The GTK 3 bindings or the SQLite module of Python were not found. Install them, then run this script again:
  Debian, Ubuntu, Linux Mint   sudo apt install python3-gi python3-gi-cairo gir1.2-gtk-3.0
  Fedora                       sudo dnf install python3-gobject gtk3
  openSUSE                     sudo zypper install python3 python3-gobject python3-gobject-Gdk python3-gobject-cairo typelib-1_0-Gtk-3_0
  Arch Linux                   sudo pacman -S python-gobject python-cairo gtk3
TEXT
    exit 1
fi
if ! command -v ollama >/dev/null 2>&1; then
    echo "Note: Ollama was not found on this computer. The application opens without it, but it needs Ollama" >&2
    echo "to install and measure models: https://ollama.com/download/linux" >&2
fi
for size in 16 22 24 32 48 64 96 128 256; do
    icon="$APP_DIR/assets/icons/local-llm-bench-${size}.png"
    if [[ ! -s "$icon" ]]; then
        echo "Missing icon: $icon" >&2
        exit 1
    fi
done

mkdir -p "$APPLICATIONS_DIR"
cat > "$DESKTOP_FILE" <<EOT
[Desktop Entry]
Version=1.0
Type=Application
Name=Local LLM Benchmark
GenericName=Benchmark for local language models
Comment=Measure the speed and the quality of the models installed in Ollama
Exec=$PYTHON "$APP_DIR/llb_app.py"
Icon=$ICON_FILE
Terminal=false
Categories=Development;
StartupNotify=true
StartupWMClass=LocalLLMBench
Keywords=LLM;Ollama;Benchmark;AI;Local;
EOT
chmod 0644 "$DESKTOP_FILE"
if command -v desktop-file-validate >/dev/null 2>&1; then
    desktop-file-validate "$DESKTOP_FILE"
fi
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APPLICATIONS_DIR"
fi
echo "Menu entry installed: $DESKTOP_FILE"
echo "Start: $PYTHON \"$APP_DIR/llb_app.py\""
