#!/usr/bin/env bash
# One-line install:
#   curl -fsSL https://raw.githubusercontent.com/akashskypatel/qwengine-4090/akashskypatel/qwengine-4090/get.sh | bash
# Clones qwengine-4090 to ~/qwengine-4090 (or $QWENGINE_DIR) and opens its interactive menu:
# choose 1 to install, then 3 to start the server (or 5 to install ~/.local/bin/qwengine).
# Everything happens inside main, which runs only once this whole file has been downloaded.
set -euo pipefail

main() {
  local repo=https://github.com/akashskypatel/qwengine-4090.git
  local dir="${QWENGINE_DIR:-$HOME/qwengine-4090}"
  local branch="${QWENGINE_BRANCH:-akashskypatel/qwengine-4090}"

  if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo "This installer needs Linux x86_64 with an NVIDIA GPU (recommended >= 24 GB VRAM: RTX 3090 / 4090 / 5090)." >&2
    exit 1
  fi
  if ! command -v git >/dev/null; then
    echo "git is required. Install it (sudo apt install git, sudo dnf install git or sudo pacman -S git), then run this again." >&2
    exit 1
  fi

  if [[ -e "$dir" ]]; then
    local origin
    origin="$(git -C "$dir" remote get-url origin 2>/dev/null || true)"
    case "${origin%.git}" in
      https://github.com/akashskypatel/qwengine-4090|git@github.com:akashskypatel/qwengine-4090|ssh://git@github.com/akashskypatel/qwengine-4090) ;;
      *)
      echo "$dir exists and is not qwengine-4090. Choose another folder: curl ... | QWENGINE_DIR=/path/to/folder bash" >&2
      exit 1 ;;
    esac
    if [[ "$(git -C "$dir" symbolic-ref --quiet --short HEAD 2>/dev/null || true)" != "$branch" ]]; then
      echo "Existing checkout is not on $branch. Switch branches explicitly or set QWENGINE_BRANCH." >&2
      exit 1
    fi
    echo "Using the checkout already in $dir (menu option 4 updates it)."
  else
    echo "Cloning qwengine-4090 to $dir ..."
    git clone --quiet --branch "$branch" "$repo" "$dir"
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
