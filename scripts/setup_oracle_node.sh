#!/usr/bin/env bash
# OMEGA FOUNDATION — Idempotent Oracle Cloud Ubuntu Control-Node Setup
# Installs: Rust (rustup), Docker (docker.io + docker-compose-plugin), rclone, uv
# Then verifies the repo environment via scripts/verify_model_specs.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export DEBIAN_FRONTEND=noninteractive
export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:/usr/local/bin:${PATH}"

if [[ "$(id -u)" -eq 0 ]]; then
  SUDO=""
else
  SUDO="sudo"
fi

log() {
  printf '[omega-oracle-setup] %s\n' "$*"
}

APT_UPDATED=0
apt_install() {
  if [[ "${APT_UPDATED}" -eq 0 ]]; then
    log "Updating apt package index..."
    ${SUDO} apt-get update -y
    APT_UPDATED=1
  fi
  ${SUDO} apt-get install -y --no-install-recommends "$@"
}

log "Checking base Ubuntu packages..."
MISSING_BASE=()
for pkg_cmd in "curl:curl" "git:git" "python3:python3" "unzip:unzip" "gcc:build-essential" "pkg-config:pkg-config"; do
  cmd="${pkg_cmd%%:*}"
  pkg="${pkg_cmd##*:}"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    MISSING_BASE+=("${pkg}")
  fi
done
if ! dpkg -s ca-certificates >/dev/null 2>&1; then
  MISSING_BASE+=("ca-certificates")
fi
if ! dpkg -s libssl-dev >/dev/null 2>&1; then
  MISSING_BASE+=("libssl-dev")
fi
if [[ "${#MISSING_BASE[@]}" -gt 0 ]]; then
  apt_install "${MISSING_BASE[@]}"
fi

# 1. Rust (rustup)
if ! command -v rustup >/dev/null 2>&1; then
  log "Installing Rust via rustup..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile default
else
  log "rustup already installed: $(rustup --version | head -n 1)"
fi
if [[ -f "${HOME}/.cargo/env" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/.cargo/env"
fi
rustup component add rustfmt clippy >/dev/null 2>&1 || true

# 2. Docker (docker.io + docker-compose-plugin, preserving existing docker-ce if present)
if ! command -v docker >/dev/null 2>&1; then
  log "Installing Docker (docker.io + docker-compose-plugin)..."
  apt_install docker.io docker-compose-plugin
else
  log "Docker already installed: $(docker --version)"
  if ! docker compose version >/dev/null 2>&1; then
    log "Installing docker-compose-plugin..."
    apt_install docker-compose-plugin
  fi
fi
if command -v systemctl >/dev/null 2>&1; then
  ${SUDO} systemctl enable --now docker >/dev/null 2>&1 || true
fi
if [[ -n "${SUDO}" ]] && ! id -nG "${USER}" | grep -qw docker; then
  log "Adding ${USER} to docker group (re-login required for group change)..."
  ${SUDO} usermod -aG docker "${USER}"
fi

# 3. rclone
if ! command -v rclone >/dev/null 2>&1; then
  log "Installing rclone..."
  curl -fsSL https://rclone.org/install.sh | ${SUDO} bash || apt_install rclone
else
  log "rclone already installed: $(rclone --version | head -n 1)"
fi

# 4. uv (Astral Python package/env manager)
if ! command -v uv >/dev/null 2>&1; then
  log "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"
else
  log "uv already installed: $(uv --version)"
fi

# 5. Summary & Low-RAM Advisory
log "--- Toolchain Summary ---"
rustc --version
cargo --version
docker --version
docker compose version || true
rclone --version | head -n 1
uv --version
python3 --version

TOTAL_MEM_MB="$(awk '/MemTotal:/ {printf "%d", $2/1024}' /proc/meminfo)"
log "Host arch=$(uname -m), CPUs=$(nproc), RAM=${TOTAL_MEM_MB} MiB"
if [[ "${TOTAL_MEM_MB}" -lt 4096 ]]; then
  log "WARNING: Host RAM is under 4 GiB (${TOTAL_MEM_MB} MiB). Keep heavy Rust builds (polars/candle) in GitHub Actions CI or run cargo with -j 1."
fi

# 6. Verify OMEGA model specs
log "Running scripts/verify_model_specs.py from ${REPO_ROOT}..."
cd "${REPO_ROOT}"
python3 scripts/verify_model_specs.py
log "Oracle Cloud control-node setup and verification complete."
