#!/usr/bin/env bash
# ==============================================================================
# Looped Qwen3.8-27B — One-Command Apple Silicon Setup (mlx-serve OR Pure Python)
# ==============================================================================
# Works seamlessly with BOTH:
#   1. Existing `mlx-serve` users (Homebrew `brew install mlx-serve`, `MLX-Serve.app`,
#      and already-pulled `Qwen3.8-27B` models in `~/.mlx-serve/models/` — 0 GB
#      re-download, 0 Python `pip` packages required!)
#   2. Brand-new Mac users (installs `mlx-serve` via Homebrew if `brew` is present
#      or standalone binary if not; OR pass `--python` to run in pure Python `mlx-lm`
#      without installing `mlx-serve` at all!)
#
# Usage:
#   # Recommended (mlx-serve OpenAI/Anthropic server + Web UI + MTP speculative):
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash
#
#   # Pure Python MLX (`mlx-lm`, no mlx-serve binary):
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash -s -- --python
# ==============================================================================
set -euo pipefail

MLX_SERVE_VERSION="${MLX_SERVE_VERSION:-26.11.4}"
LOOPED_VERSION="${LOOPED_VERSION:-v3.1.2}"
GITHUB_REPO="jasontitus/loopedqwen"
HF_ADAPTER_REPO="sliderforthewin/Looped-Qwen3.8-27B"

BACKEND="mlx-serve"   # mlx-serve | python
BITS_CHOICE=""        # "" (auto) | 4 | 6 | 8
BASE_MODEL="auto"
VARIANT="v3.1"
NUM_PASSES="3"
CD_OMEGA=""
PORT="11234"
HOST="127.0.0.1"
START_NOW="1"
OPEN_BROWSER="1"
SKIP_MODELS="0"
MTP_EXPLICIT=""   # "" (auto by RAM) | 1 (force MTP) | 0 (force --no-mtp)
NO_MTP="0"
CTX_SIZE=""
KV_QUANT=""
DRY_RUN="0"
INSTALL_ROOT="${LOOPED_QWEN_HOME:-$HOME/.looped-qwen}"
PACK_OUT="${LOOPED_QWEN_PACK_DIR:-$HOME/.mlx-serve/models/Looped-Qwen3.8-27B}"

usage() {
  cat <<'EOF'
Usage: install_mac.sh [options]

Backend modes:
  (default)              mlx-serve mode: reuses Homebrew/App mlx-serve (or installs via
                         brew / official tarball) + reuses any Qwen3.8-27B already in
                         ~/.mlx-serve/models or ~/.cache/huggingface/hub (zero pip needed!)
  --python               Pure-Python mode: sets up an isolated `mlx-lm` venv in
                         ~/.looped-qwen/mlx-venv without installing `mlx-serve`

Model & runtime options:
  --4bit                 Prefer 4-bit base model (~15 GB, best for 24-35 GB Macs)
  --6bit                 Prefer 6-bit base model (~22 GB, best for 36-47 GB Macs)
  --8bit                 Prefer 8-bit base model (~29 GB, best for 48 GB+ Macs)
  --base-model <id|dir>  Explicit HuggingFace repo ID or local MLX model directory
  --variant <v3.1|v3>    Adapter checkpoint variant (default: v3.1)
  --passes <1|2|3|4>     Default recurrent core passes T (default: 3)
  --omega <float>        LoopCD-Hidden weight (default: 0.15 for T>=3, 0.0 for T<3)
  --mtp                  Force-enable the 810 MB BF16 MTP drafter (default on 32 GB+ Macs)
  --no-mtp               Skip the BF16 MTP drafter (auto-selected on <32 GB Macs to preserve 16k+ context)
  --ctx-size <n>         Context window size for mlx-serve (auto-sets 16384 on <32 GB Macs)
  --kv-quant <4|8>       KV-cache quantization bits for mlx-serve (auto-sets 8 on <32 GB Macs)
  --port <n>             HTTP server port in mlx-serve mode (default: 11234)
  --host <ip>            HTTP server bind address (default: 127.0.0.1)
  --out <dir>            Pack output directory (default: ~/.mlx-serve/models/Looped-Qwen3.8-27B)
  --no-browser           Do not automatically open the Web Chat UI in your browser on startup
  --no-start             Install everything & create launcher without starting server/chat now
  --skip-models          Install runtime + plugin + launcher only (skip model/adapter downloads)
  --dry-run              Detect Mac RAM, existing mlx-serve & local Qwen3.8 packs, and exit
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python|--pure-python|--mlx-lm) BACKEND="python"; shift ;;
    --mlx-serve) BACKEND="mlx-serve"; shift ;;
    --4bit) BITS_CHOICE="4"; shift ;;
    --6bit) BITS_CHOICE="6"; shift ;;
    --8bit) BITS_CHOICE="8"; shift ;;
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --passes) NUM_PASSES="$2"; shift 2 ;;
    --omega) CD_OMEGA="$2"; shift 2 ;;
    --mtp) MTP_EXPLICIT="1"; NO_MTP="0"; shift ;;
    --no-mtp) MTP_EXPLICIT="0"; NO_MTP="1"; shift ;;
    --ctx-size) CTX_SIZE="$2"; shift 2 ;;
    --kv-quant) KV_QUANT="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --out) PACK_OUT="$2"; shift 2 ;;
    --no-browser) OPEN_BROWSER="0"; shift ;;
    --no-start) START_NOW="0"; shift ;;
    --skip-models) SKIP_MODELS="1"; START_NOW="0"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "ERROR: install_mac.sh requires an Apple Silicon (arm64) Mac running macOS." >&2
  echo "For Linux / NVIDIA CUDA GPUs, run install_cuda.sh instead!" >&2
  exit 1
fi

RAM_BYTES="$(sysctl -n hw.memsize)"
RAM_GB=$(( RAM_BYTES / 1073741824 ))

if [[ -n "$BITS_CHOICE" ]]; then
  TARGET_BITS="$BITS_CHOICE"
elif (( RAM_GB < 36 )); then
  TARGET_BITS="4"
elif (( RAM_GB < 48 )); then
  TARGET_BITS="6"
else
  TARGET_BITS="8"
fi

DEFAULT_HF_BASE="ddalcu/Qwen3.8-27B-MLX-Serve-${TARGET_BITS}bit"

if [[ -z "$CD_OMEGA" ]]; then
  if (( NUM_PASSES >= 3 )); then
    CD_OMEGA="0.15"
  else
    CD_OMEGA="0.0"
  fi
fi

if [[ -z "$MTP_EXPLICIT" && "$BACKEND" == "mlx-serve" && "$RAM_GB" -lt 32 ]]; then
  # On 24 GB Macs, MTP sidecar (0.79 GB) + mlx-serve's 3-bit coarse rerank head (0.52 GB) = 1.31 GB,
  # which clamps KV context down to ~890 tokens. Disabling MTP by default + 8-bit KV gives a full 16k+ window!
  NO_MTP="1"
fi
if [[ -z "$CTX_SIZE" && "$BACKEND" == "mlx-serve" && "$RAM_GB" -lt 32 ]]; then
  CTX_SIZE="16384"
fi
if [[ -z "$KV_QUANT" && "$BACKEND" == "mlx-serve" && "$RAM_GB" -lt 32 ]]; then
  KV_QUANT="8"
fi

SCRIPT_SOURCE_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

mkdir -p "$INSTALL_ROOT/bin" "$INSTALL_ROOT/cache" "$HOME/.local/bin"

# Fetch or copy export_mlx_serve_pack.py early so we can probe local models even in --dry-run!
EXPORT_SCRIPT="$INSTALL_ROOT/export_mlx_serve_pack.py"
if [[ -n "$SCRIPT_SOURCE_DIR" && -f "$SCRIPT_SOURCE_DIR/scripts/export_mlx_serve_pack.py" ]]; then
  cp "$SCRIPT_SOURCE_DIR/scripts/export_mlx_serve_pack.py" "$EXPORT_SCRIPT"
elif [[ -n "$SCRIPT_SOURCE_DIR" && -f "$SCRIPT_SOURCE_DIR/export_mlx_serve_pack.py" ]]; then
  cp "$SCRIPT_SOURCE_DIR/export_mlx_serve_pack.py" "$EXPORT_SCRIPT"
else
  curl -fsSL --retry 3 \
    -o "$EXPORT_SCRIPT" \
    "https://raw.githubusercontent.com/${GITHUB_REPO}/main/scripts/export_mlx_serve_pack.py"
fi

# Find a non-stub python3 (avoid triggering macOS Xcode CLT GUI popup on /usr/bin/python3)
SYS_PY=""
for _cand_py in \
  "$INSTALL_ROOT/mlx-venv/bin/python" \
  "/opt/homebrew/bin/python3" \
  "/usr/local/bin/python3" \
  "$(command -v python3 || true)"; do
  if [[ -n "$_cand_py" && -x "$_cand_py" ]]; then
    if [[ "$_cand_py" != "/usr/bin/python3" ]] || xcode-select -p >/dev/null 2>&1; then
      SYS_PY="$_cand_py"
      break
    fi
  fi
done
PROBE_ARGS=(--probe-local)
if [[ -n "$BITS_CHOICE" ]]; then
  PROBE_ARGS+=(--bits "$BITS_CHOICE")
fi
EXISTING_LOCAL_BASE=""
if [[ "$BASE_MODEL" == "auto" && -n "$SYS_PY" ]]; then
  EXISTING_LOCAL_BASE="$("$SYS_PY" "$EXPORT_SCRIPT" "${PROBE_ARGS[@]}" 2>/dev/null || true)"
fi

DISPLAY_BASE="$BASE_MODEL"
if [[ "$BASE_MODEL" == "auto" ]]; then
  if [[ -n "$EXISTING_LOCAL_BASE" ]]; then
    DISPLAY_BASE="$EXISTING_LOCAL_BASE (already installed locally — 0 GB download!)"
  else
    DISPLAY_BASE="$DEFAULT_HF_BASE (will pull ~$([[ "$TARGET_BITS" == "4" ]] && echo "15" || ([[ "$TARGET_BITS" == "6" ]] && echo "22" || echo "29")) GB)"
  fi
fi

echo "=================================================================="
echo " Looped Qwen3.8-27B — Apple Silicon Setup (${BACKEND})"
echo "=================================================================="
echo "  Unified Memory          : ${RAM_GB} GB"
echo "  Base Qwen3.8-27B Pack   : ${DISPLAY_BASE}"
echo "  Looped Adapter          : ${VARIANT} (T=${NUM_PASSES}, LoopCD omega=${CD_OMEGA})"
echo "  BF16 MTP Speculative    : $([[ "$NO_MTP" == "1" ]] && ([[ "$RAM_GB" -lt 32 && -z "$MTP_EXPLICIT" ]] && echo "disabled on ${RAM_GB} GB Mac to preserve 16k context (--mtp to force)" || echo "disabled") || echo "enabled (3.57 accepted drafts/round)")"
if [[ "$BACKEND" == "mlx-serve" && -n "$CTX_SIZE" ]]; then
  echo "  Context Window          : ${CTX_SIZE} tokens${KV_QUANT:+ (${KV_QUANT}-bit KV cache)}"
fi
if [[ "$BACKEND" == "mlx-serve" ]]; then
  echo "  Output Pack             : ${PACK_OUT}"
  echo "  CLI Launcher            : $HOME/.local/bin/looped-qwen"
else
  echo "  Python Venv             : $INSTALL_ROOT/mlx-venv"
  echo "  CLI Launcher            : $HOME/.local/bin/looped-qwen-mlx"
fi
echo "=================================================================="

if (( RAM_GB < 24 )) && [[ "$SKIP_MODELS" == "0" ]]; then
  echo "WARNING: Qwen3.8-27B in 4-bit uses ~15-16 GB of unified memory."
  echo "On a ${RAM_GB} GB Mac, close heavy apps before running or pass --no-mtp to save ~0.8 GB."
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] Detection complete. Exiting without installing or downloading."
  exit 0
fi

# Helper: download adapter & MTP sidecar into ~/.looped-qwen/cache via curl (zero pip required!)
fetch_adapter_files() {
  local ckpt_rel meta_rel
  if [[ "$VARIANT" == "v3" ]]; then
    ckpt_rel="ckpt_final.safetensors"
    meta_rel="ckpt_final.json"
  else
    ckpt_rel="v3.1/ckpt_200.safetensors"
    meta_rel="v3.1/ckpt_200.json"
  fi
  CACHED_CKPT="$INSTALL_ROOT/cache/$ckpt_rel"
  CACHED_META="$INSTALL_ROOT/cache/$meta_rel"
  CACHED_MTP="$INSTALL_ROOT/cache/model-mtp.safetensors"
  mkdir -p "$(dirname "$CACHED_CKPT")"

  if [[ ! -s "$CACHED_CKPT" ]]; then
    echo "==> Downloading Looped Qwen3.8 ${VARIANT} adapter (240 MB)..."
    curl -fL --retry 3 --progress-bar \
      -o "$CACHED_CKPT.part" \
      "https://huggingface.co/${HF_ADAPTER_REPO}/resolve/main/${ckpt_rel}"
    mv "$CACHED_CKPT.part" "$CACHED_CKPT"
  fi
  if [[ ! -s "$CACHED_META" ]]; then
    curl -fsSL --retry 3 \
      -o "$CACHED_META" \
      "https://huggingface.co/${HF_ADAPTER_REPO}/resolve/main/${meta_rel}"
  fi
  if [[ "$NO_MTP" == "0" && ! -s "$CACHED_MTP" ]]; then
    echo "==> Downloading calibrated BF16 MTP speculative drafter (810 MB)..."
    curl -fL --retry 3 --progress-bar \
      -o "$CACHED_MTP.part" \
      "https://huggingface.co/${HF_ADAPTER_REPO}/resolve/main/model-mtp.safetensors"
    mv "$CACHED_MTP.part" "$CACHED_MTP"
  fi
}

# ==============================================================================
# MODE B: Pure-Python (`mlx-lm`) Setup — for users who do NOT want `mlx-serve`
# ==============================================================================
if [[ "$BACKEND" == "python" ]]; then
  SRC_DIR="$INSTALL_ROOT/src"
  mkdir -p "$SRC_DIR/scripts"
  if [[ -n "$SCRIPT_SOURCE_DIR" && -f "$SCRIPT_SOURCE_DIR/looped_qwen38.py" ]]; then
    cp "$SCRIPT_SOURCE_DIR/looped_qwen38.py" "$SRC_DIR/looped_qwen38.py"
    cp "$SCRIPT_SOURCE_DIR/speculative.py" "$SRC_DIR/speculative.py"
    cp "$SCRIPT_SOURCE_DIR/scripts/run_mlx.py" "$SRC_DIR/scripts/run_mlx.py"
    cp "$EXPORT_SCRIPT" "$SRC_DIR/scripts/export_mlx_serve_pack.py"
  else
    echo "==> [1/3] Fetching Looped Qwen3.8 pure-Python MLX runtime..."
    for f in looped_qwen38.py speculative.py scripts/run_mlx.py scripts/export_mlx_serve_pack.py; do
      curl -fsSL --retry 3 -o "$SRC_DIR/$f" "https://raw.githubusercontent.com/${GITHUB_REPO}/main/$f"
    done
  fi

  echo "==> [2/3] Setting up isolated MLX Python environment ($INSTALL_ROOT/mlx-venv)..."
  if [[ ! -x "$INSTALL_ROOT/mlx-venv/bin/python" ]]; then
    if ! command -v uv >/dev/null 2>&1 && [[ -z "$SYS_PY" ]]; then
      echo "    Installing standalone uv (avoids Xcode CLT popup on fresh Macs)..."
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
    fi
    if command -v uv >/dev/null 2>&1; then
      uv venv --python 3.12 "$INSTALL_ROOT/mlx-venv"
    else
      "$SYS_PY" -m venv "$INSTALL_ROOT/mlx-venv"
      "$INSTALL_ROOT/mlx-venv/bin/pip" install --upgrade pip
    fi
  fi
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$INSTALL_ROOT/mlx-venv/bin/python" \
      "mlx>=0.32.0" "mlx-lm>=0.31.0" "huggingface_hub>=0.24.0" hf_transfer safetensors "transformers>=4.55.0,<5.26" numpy
  else
    "$INSTALL_ROOT/mlx-venv/bin/pip" install --upgrade \
      "mlx>=0.32.0" "mlx-lm>=0.31.0" "huggingface_hub>=0.24.0" hf_transfer safetensors "transformers>=4.55.0,<5.26" numpy
  fi

  CHOSEN_MODEL="$BASE_MODEL"
  if [[ "$CHOSEN_MODEL" == "auto" ]]; then
    CHOSEN_MODEL="${EXISTING_LOCAL_BASE:-$DEFAULT_HF_BASE}"
  fi

  CACHED_CKPT=""
  if [[ "$SKIP_MODELS" == "0" ]]; then
    fetch_adapter_files
  fi

  LAUNCHER_PY="$INSTALL_ROOT/bin/looped-qwen-mlx"
  cat > "$LAUNCHER_PY" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER=1
ARGS=(
  --model "$CHOSEN_MODEL"
  --passes "$NUM_PASSES"
  --omega "$CD_OMEGA"
)
if [[ -n "$CACHED_CKPT" && -f "$CACHED_CKPT" ]]; then
  ARGS+=(--checkpoint "$CACHED_CKPT")
fi
if [[ "$NO_MTP" == "1" ]]; then
  ARGS+=(--no-mtp)
fi
exec "$INSTALL_ROOT/mlx-venv/bin/python" "$SRC_DIR/scripts/run_mlx.py" "\${ARGS[@]}" "\$@"
EOF
  chmod +x "$LAUNCHER_PY"
  ln -sf "$LAUNCHER_PY" "$HOME/.local/bin/looped-qwen-mlx"

  echo "==> [3/3] Installed pure-Python MLX launcher: $HOME/.local/bin/looped-qwen-mlx"
  echo "    Run anytime with:"
  echo "      $HOME/.local/bin/looped-qwen-mlx --prompt \"Solve ...\""
  if [[ "$START_NOW" == "1" ]]; then
    exec "$LAUNCHER_PY"
  fi
  exit 0
fi

# ==============================================================================
# MODE A (Default): `mlx-serve` Setup — works with Homebrew, App, or Standalone
# ==============================================================================
mkdir -p "$HOME/.mlx-serve"

has_plugin_cli() {
  local bin="$1"
  local lib_dir="${2:-}"
  [[ -n "$bin" && -x "$bin" ]] || return 1
  local out=""
  if [[ -n "$lib_dir" ]]; then
    out="$(DYLD_LIBRARY_PATH="$lib_dir${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" "$bin" plugin --help 2>&1 || true)"
  else
    out="$("$bin" plugin --help 2>&1 || true)"
  fi
  [[ "$out" == *"plugin install"* ]]
}

find_compatible_mlx_serve() {
  local cand brew_prefix=""
  if command -v brew >/dev/null 2>&1; then
    brew_prefix="$(brew --prefix 2>/dev/null || true)"
  fi
  for cand in \
    "$(command -v mlx-serve || true)" \
    "${brew_prefix:+$brew_prefix/bin/mlx-serve}" \
    "/opt/homebrew/bin/mlx-serve" \
    "/usr/local/bin/mlx-serve" \
    "/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve"; do
    if has_plugin_cli "$cand"; then
      echo "$cand"
      return 0
    fi
  done
  local local_srv="$INSTALL_ROOT/mlx-serve/mlx-serve"
  local local_lib="$INSTALL_ROOT/mlx-serve"
  [[ -d "$INSTALL_ROOT/mlx-serve/lib" ]] && local_lib="$INSTALL_ROOT/mlx-serve/lib"
  if has_plugin_cli "$local_srv" "$local_lib"; then
    echo "$local_srv"
    return 0
  fi
  return 1
}

MLX_SERVE_BIN=""
MLX_SERVE_LIB_DIR=""
if MLX_SERVE_BIN="$(find_compatible_mlx_serve)"; then
  echo "==> [1/4] Using existing mlx-serve (v26.11.4+ plugin-compatible): $MLX_SERVE_BIN"
  if [[ "$MLX_SERVE_BIN" == "$INSTALL_ROOT/mlx-serve/mlx-serve" ]]; then
    if [[ -d "$INSTALL_ROOT/mlx-serve/lib" ]]; then
      MLX_SERVE_LIB_DIR="$INSTALL_ROOT/mlx-serve/lib"
    else
      MLX_SERVE_LIB_DIR="$INSTALL_ROOT/mlx-serve"
    fi
  fi
elif command -v brew >/dev/null 2>&1; then
  echo "==> [1/4] Installing/upgrading mlx-serve via Homebrew (ddalcu/mlx-serve)..."
  brew tap ddalcu/mlx-serve https://github.com/ddalcu/mlx-serve 2>/dev/null || true
  brew trust ddalcu/mlx-serve 2>/dev/null || true
  if brew list --formula mlx-serve >/dev/null 2>&1; then
    brew update --auto-update >/dev/null 2>&1 || true
    brew upgrade --formula ddalcu/mlx-serve/mlx-serve || brew upgrade --formula mlx-serve || true
  else
    brew install --formula ddalcu/mlx-serve/mlx-serve
  fi
  MLX_SERVE_BIN="$(command -v mlx-serve || echo /opt/homebrew/bin/mlx-serve)"
fi

if ! has_plugin_cli "$MLX_SERVE_BIN" "$MLX_SERVE_LIB_DIR"; then
  echo "==> [1/4] Downloading standalone mlx-serve v${MLX_SERVE_VERSION} (macOS arm64)..."
  TMP_SRV="$(mktemp -t mlx_serve_bin.XXXXXX.tar.gz)"
  TMP_SRV_DIR="$(mktemp -d -t mlx_serve_extract.XXXXXX)"
  curl -fL --retry 3 --progress-bar \
    -o "$TMP_SRV" \
    "https://github.com/ddalcu/mlx-serve/releases/download/v${MLX_SERVE_VERSION}/mlx-serve-bin-macos-arm64.tar.gz"
  tar -xzf "$TMP_SRV" -C "$TMP_SRV_DIR"
  rm -rf "$INSTALL_ROOT/mlx-serve"
  mkdir -p "$INSTALL_ROOT/mlx-serve"
  BIN_FOUND="$(find "$TMP_SRV_DIR" -maxdepth 3 -type f -name mlx-serve | head -n 1)"
  BIN_ROOT="$(dirname "$BIN_FOUND")"
  cp -R "$BIN_ROOT"/. "$INSTALL_ROOT/mlx-serve/"
  chmod +x "$INSTALL_ROOT/mlx-serve/mlx-serve"
  rm -rf "$TMP_SRV" "$TMP_SRV_DIR"
  MLX_SERVE_BIN="$INSTALL_ROOT/mlx-serve/mlx-serve"
  if [[ -d "$INSTALL_ROOT/mlx-serve/lib" ]]; then
    MLX_SERVE_LIB_DIR="$INSTALL_ROOT/mlx-serve/lib"
  else
    MLX_SERVE_LIB_DIR="$INSTALL_ROOT/mlx-serve"
  fi
fi

run_mlx_serve() {
  if [[ -n "$MLX_SERVE_LIB_DIR" ]]; then
    DYLD_LIBRARY_PATH="$MLX_SERVE_LIB_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" "$MLX_SERVE_BIN" "$@"
  else
    "$MLX_SERVE_BIN" "$@"
  fi
}

# 2. Install & conformance-check liblooped_qwen38.dylib
DYLIB_SRC=""
if [[ -n "$SCRIPT_SOURCE_DIR" ]]; then
  for local_cand in \
    "$SCRIPT_SOURCE_DIR/liblooped_qwen38.dylib" \
    "$SCRIPT_SOURCE_DIR/plugins/looped_qwen38/zig-out/lib/liblooped_qwen38.dylib"; do
    if [[ -f "$local_cand" ]]; then
      DYLIB_SRC="$local_cand"
      break
    fi
  done
fi

if [[ -z "$DYLIB_SRC" ]]; then
  echo "==> [2/4] Downloading prebuilt liblooped_qwen38.dylib..."
  DYLIB_SRC="$INSTALL_ROOT/liblooped_qwen38.dylib"
  if ! curl -fL --retry 2 -o "$DYLIB_SRC" \
    "https://github.com/${GITHUB_REPO}/releases/download/${LOOPED_VERSION}/liblooped_qwen38.dylib" 2>/dev/null; then
    curl -fL --retry 3 -o "$DYLIB_SRC" \
      "https://huggingface.co/${HF_ADAPTER_REPO}/resolve/main/liblooped_qwen38.dylib"
  fi
else
  echo "==> [2/4] Installing bundled plugin: $DYLIB_SRC"
fi

xattr -d com.apple.quarantine "$DYLIB_SRC" 2>/dev/null || true

# Ensure a working python3 exists for JSON config & pack export (bootstrap standalone uv on fresh Macs without Xcode CLT)
if [[ -z "$SYS_PY" ]]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "==> Installing standalone uv (avoids Xcode CLT popup on fresh Macs)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  if [[ ! -x "$INSTALL_ROOT/mlx-venv/bin/python" ]]; then
    uv venv --python 3.12 "$INSTALL_ROOT/mlx-venv"
  fi
  SYS_PY="$INSTALL_ROOT/mlx-venv/bin/python"
fi

"$SYS_PY" - "$HOME/.mlx-serve/plugins.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
data = {}
if p.is_file():
    try:
        data = json.loads(p.read_text())
    except Exception:
        data = {}
data["enabled"] = True
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(data, indent=2) + "\n")
PY

run_mlx_serve plugin install "$DYLIB_SRC" --yes
run_mlx_serve plugin check "$DYLIB_SRC"

# 3. Reuse existing Qwen3.8-27B OR pull via `mlx-serve pull` (zero pip needed!), then export zero-copy pack
if [[ "$SKIP_MODELS" == "0" ]]; then
  RESOLVED_BASE="$BASE_MODEL"
  if [[ "$RESOLVED_BASE" == "auto" ]]; then
    if [[ -n "$EXISTING_LOCAL_BASE" ]]; then
      echo "==> [3/4] Reusing already-installed Qwen3.8-27B at: $EXISTING_LOCAL_BASE"
      RESOLVED_BASE="$EXISTING_LOCAL_BASE"
    else
      echo "==> [3/4] Pulling ${DEFAULT_HF_BASE} via mlx-serve (resumable)..."
      run_mlx_serve pull "$DEFAULT_HF_BASE"
      RESOLVED_BASE="$HOME/.mlx-serve/models/$DEFAULT_HF_BASE"
    fi
  elif [[ ! -d "$RESOLVED_BASE" && -d "$HOME/.mlx-serve/models/$RESOLVED_BASE" ]]; then
    RESOLVED_BASE="$HOME/.mlx-serve/models/$RESOLVED_BASE"
  elif [[ ! -d "$RESOLVED_BASE" && "$RESOLVED_BASE" == */* ]]; then
    echo "==> [3/4] Pulling ${RESOLVED_BASE} via mlx-serve (resumable)..."
    run_mlx_serve pull "$RESOLVED_BASE"
    RESOLVED_BASE="$HOME/.mlx-serve/models/$RESOLVED_BASE"
  fi

  fetch_adapter_files

  EXPORT_ARGS=(
    --base-model "$RESOLVED_BASE"
    --checkpoint "$CACHED_CKPT"
    --num-passes "$NUM_PASSES"
    --loop-cd-omega "$CD_OMEGA"
    --out "$PACK_OUT"
  )
  if [[ "$NO_MTP" == "1" ]]; then
    EXPORT_ARGS+=(--no-mtp)
  else
    EXPORT_ARGS+=(--mtp "$CACHED_MTP")
  fi
  "$SYS_PY" "$EXPORT_SCRIPT" "${EXPORT_ARGS[@]}"
  run_mlx_serve plugin check "$DYLIB_SRC" --model "$PACK_OUT"
else
  echo "==> [3/4] Skipping model download (--skip-models)."
fi

# 4. Write reusable `looped-qwen` CLI launcher
LAUNCHER="$INSTALL_ROOT/bin/looped-qwen"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
PACK_DIR="\${LOOPED_QWEN_PACK_DIR:-$PACK_OUT}"
PORT="\${LOOPED_QWEN_PORT:-$PORT}"
HOST="\${LOOPED_QWEN_HOST:-$HOST}"
PASSES="\${LOOPED_QWEN38_NUM_PASSES:-}"
OMEGA="\${LOOPED_QWEN38_CD_OMEGA:-}"
CTX_SIZE="\${LOOPED_QWEN_CTX_SIZE:-$CTX_SIZE}"
KV_QUANT="\${LOOPED_QWEN_KV_QUANT:-$KV_QUANT}"
MLX_BIN="$MLX_SERVE_BIN"
MLX_LIB="$MLX_SERVE_LIB_DIR"

MODE="serve"
AUTO_BROWSER="\${LOOPED_QWEN_OPEN_BROWSER:-$OPEN_BROWSER}"
EXTRA=()
while [[ \$# -gt 0 ]]; do
  case "\$1" in
    chat|run) MODE="chat"; shift ;;
    serve) MODE="serve"; shift ;;
    --passes) PASSES="\$2"; shift 2 ;;
    --omega) OMEGA="\$2"; shift 2 ;;
    --ctx-size) CTX_SIZE="\$2"; shift 2 ;;
    --kv-quant) KV_QUANT="\$2"; shift 2 ;;
    --port) PORT="\$2"; shift 2 ;;
    --host) HOST="\$2"; shift 2 ;;
    --model) PACK_DIR="\$2"; shift 2 ;;
    --no-browser) AUTO_BROWSER="0"; shift ;;
    *) EXTRA+=("\$1"); shift ;;
  esac
done

[[ -n "\$PASSES" ]] && export LOOPED_QWEN38_NUM_PASSES="\$PASSES"
[[ -n "\$OMEGA" ]] && export LOOPED_QWEN38_CD_OMEGA="\$OMEGA"
[[ -n "\$CTX_SIZE" ]] && EXTRA=(--ctx-size "\$CTX_SIZE" \${EXTRA[@]+"\${EXTRA[@]}"})
[[ -n "\$KV_QUANT" ]] && EXTRA=(--kv-quant "\$KV_QUANT" \${EXTRA[@]+"\${EXTRA[@]}"})
if [[ -n "\$MLX_LIB" ]]; then
  export DYLD_LIBRARY_PATH="\$MLX_LIB\${DYLD_LIBRARY_PATH:+:\$DYLD_LIBRARY_PATH}"
fi

if [[ "\$MODE" == "chat" ]]; then
  exec "\$MLX_BIN" run "\$PACK_DIR" \${EXTRA[@]+"\${EXTRA[@]}"}
else
  UI_HOST="\$HOST"
  [[ "\$UI_HOST" == "0.0.0.0" ]] && UI_HOST="127.0.0.1"
  echo "=================================================================="
  echo " Looped Qwen3.8-27B is starting!"
  echo "  Browser Chat UI     : http://\$UI_HOST:\$PORT"
  echo "  OpenAI Base URL     : http://\$UI_HOST:\$PORT/v1  (Model: Looped-Qwen3.8-27B)"
  echo "  Claude Code         : mlx-serve launch claude"
  echo "=================================================================="
  if [[ "\$AUTO_BROWSER" == "1" ]] && command -v open >/dev/null 2>&1; then
    (
      SRV_PID="\$\$"
      for _ in \$(seq 1 180); do
        kill -0 "\$SRV_PID" 2>/dev/null || exit 0
        if curl -fsS "http://\$UI_HOST:\$PORT/health" >/dev/null 2>&1; then
          open "http://\$UI_HOST:\$PORT" >/dev/null 2>&1 || true
          exit 0
        fi
        sleep 1
      done
    ) &
  fi
  exec "\$MLX_BIN" --model "\$PACK_DIR" --host "\$HOST" --port "\$PORT" \${EXTRA[@]+"\${EXTRA[@]}"}
fi
EOF
chmod +x "$LAUNCHER"
ln -sf "$LAUNCHER" "$HOME/.local/bin/looped-qwen"

echo "==> [4/4] Ready! Looped Qwen3.8-27B is installed:"
echo "    - Browser Chat + API    : $HOME/.local/bin/looped-qwen   (opens http://127.0.0.1:$PORT)"
echo "    - Terminal Chat         : $HOME/.local/bin/looped-qwen chat"
echo "    - Claude Code / Codex   : mlx-serve launch claude"
echo "    - Cursor / Cline URL    : http://127.0.0.1:$PORT/v1  (Model: Looped-Qwen3.8-27B)"
echo "    - Also available inside : MLX-Serve.app & 'mlx-serve run Looped-Qwen3.8-27B'"

if [[ "$START_NOW" == "1" ]]; then
  echo ""
  BROWSER_FLAG=()
  [[ "$OPEN_BROWSER" == "0" ]] && BROWSER_FLAG=(--no-browser)
  exec "$LAUNCHER" --host "$HOST" --port "$PORT" "${BROWSER_FLAG[@]+"${BROWSER_FLAG[@]}"}"
fi
