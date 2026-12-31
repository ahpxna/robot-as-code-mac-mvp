#!/bin/zsh
# Double-click in Finder: opens the control panel.
cd "${0:A:h}" && source .venv/bin/activate && python -m robotcode.panel
