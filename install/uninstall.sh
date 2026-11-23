#!/bin/zsh
# Remove the Inkling fork service: stop the LaunchAgent, delete its plist and ~/.local/ollama-inkling.
# Models in ~/.ollama/models (shared with stock Ollama) and the log are kept.
set -euo pipefail
label="com.locallama.ollama-inkling"
launchctl bootout "gui/$UID/$label" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/$label.plist"
rm -rf "$HOME/.local/ollama-inkling"
echo "removed $label. Stock Ollama.app is unchanged. Inkling tags stay in ~/.ollama/models:"
echo "  remove them with the stock CLI if you want: ollama rm inkling2-mini:oq4e inkling2-mini:oq4e-exact inkling2-mini:oq4e-mtp inkling2-mini:oq25e inkling2-mini:oq25e-exact inkling2-mini:oq25e-mtp"
