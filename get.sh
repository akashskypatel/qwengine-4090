#!/usr/bin/env bash
# One-line install:
#   curl -fsSL https://raw.githubusercontent.com/kursadrrr/qwengine-ada/main/get.sh | bash
# Clones qwengine-ada to ~/qwengine-ada (or $QWENGINE_DIR) and opens its interactive menu:
# choose 1 to install, then 3 to start the server (or 5 to install ~/.local/bin/qwengine).
# Everything happens inside main, which runs only once this whole file has been downloaded.
set -euo pipefail

main() {
  local repo=https://github.com/kursadrrr/qwengine-ada.git
  local dir="${QWENGINE_DIR:-$HOME/qwengine-ada}"

  if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo "This installer needs Linux x86_64 with an NVIDIA Ada Lovelace (sm_89, >= 16 GB) or Blackwell (sm_120a, >= 32 GB) GPU." >&2
    exit 1
  fi
  if ! command -v git >/dev/null; then
    echo "git is required. Install it (sudo apt install git, sudo dnf install git or sudo pacman -S git), then run this again." >&2
    exit 1
  fi

  if [[ -e "$dir" ]]; then
    if [[ "$(git -C "$dir" remote get-url origin 2>/dev/null)" != *qwengine* ]]; then
      echo "$dir exists and is not qwengine-ada. Choose another folder: curl ... | QWENGINE_DIR=/path/to/folder bash" >&2
      exit 1
    fi
    echo "Using the checkout already in $dir (menu option 4 updates it)."
  else
    echo "Cloning qwengine-ada to $dir ..."
    git clone --quiet "$repo" "$dir"
  fi

  # Piped into bash, standard input is this script, not the keyboard: give the menu the terminal.
  if ! { true </dev/tty; } 2>/dev/null; then
    printf 'No terminal for the menu. Run it yourself:\n  cd %q && bash setup.sh\n' "$dir"
    exit 0
  fi
  cd "$dir"
  exec bash setup.sh </dev/tty
}

main "$@"
