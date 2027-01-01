#!/usr/bin/env bash
# Instalador idempotente de TRELLIS original + UniRig para Google Colab Linux/NVIDIA.
#
# TRELLIS.2-4B no se fuerza en una T4: Microsoft indica al menos 24 GB de VRAM y
# lo verifica en A100/H100. La ruta compatible con Colab gratuito es TRELLIS original,
# cuyo mínimo oficial de 16 GB sigue dejando a la T4 (15 GiB) en modo best-effort.
#
# El notebook no lanza Gradio ni un servidor público. Reutiliza estos entornos para
# generar varias imágenes sin reinstalar las dependencias.
#
# Modos: --mode all (default), trellis, unirig o texture. El modo texture instala solo
# Blender para proyección CPU: no consulta GPU ni instala CUDA, TRELLIS o UniRig.
# El modo unirig no instala TRELLIS y permite riggear modelos GLB/FBX existentes.
# Variables opcionales:
#   TRELLIS_COLAB_WORK       carpeta temporal de trabajo (por defecto /content)
#   TRELLIS_COLAB_CUDA_HOME  toolkit CUDA 12.1 (por defecto /opt/cuda-12.1)
#   TRELLIS_CACHE_ROOT       caché persistente (por defecto /content/trellis-cache)
#   TRELLIS_RESULTS_DIR      resultados (por defecto /content/trellis-results)
#   UV_CACHE_DIR             cache de uv en disco local (por defecto /content/uv-cache, no Drive)
#   MAX_JOBS                 compilaciones paralelas (por defecto 2)
#   TRELLIS_COLAB_HEARTBEAT  segundos entre mensajes de progreso (por defecto 30)

set -Eeuo pipefail

TRELLIS_COMMIT="442aa1e1afb9014e80681d3bf604e8d728a86ee7"
UNIRIG_COMMIT="6793c6640ff01c8fb389f3993434124bb43d2933"
MIPSPLAT_COMMIT="dda02ab5ecf45d6edb8c540d9bb65c7e451345a9"
NVDIFFRAST_REF="v0.3.3"
TORCH_SPEC="torch==2.4.0"
TORCHVISION_SPEC="torchvision==0.19.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu121"
XFORMERS_SPEC="xformers==0.0.27.post2"
PYG_WHEEL_URL="https://data.pyg.org/whl/torch-2.4.0+cu121.html"
KAOLIN_VERSION="0.17.0"
KAOLIN_WHEEL_URL="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html"
CUDA_RUNFILE_URL="https://developer.download.nvidia.com/compute/cuda/12.1.1/local_installers/cuda_12.1.1_530.30.02_linux.run"
BLENDER_VERSION="4.5.14"
BLENDER_SHA256="9ba871ff2ecd36526b77432745980b7e6664ecd0c7ca11c48849073dcfe06da3"
BLENDER_URL="https://download.blender.org/release/Blender4.5/blender-${BLENDER_VERSION}-linux-x64.tar.xz"

WORK="${TRELLIS_COLAB_WORK:-/content}"
SRC="$WORK/src"
LOGS="$WORK/setup_logs"
TRELLIS_VENV="$WORK/trellis-venv"
UNIRIG_VENV="$WORK/unirig-venv"
TRELLIS_PYTHON="$TRELLIS_VENV/bin/python"
UNIRIG_PYTHON="$UNIRIG_VENV/bin/python"
CUDA_HOME_DIR="${TRELLIS_COLAB_CUDA_HOME:-/opt/cuda-12.1}"
TRELLIS_DIR="$WORK/TRELLIS"
UNIRIG_DIR="$WORK/UniRig"
BLENDER_DIR="$WORK/blender"
ENV_FILE="$WORK/trellis_colab_env.sh"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SYS_PY="$(command -v python3 || true)"
SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi
HEARTBEAT_SECS="${TRELLIS_COLAB_HEARTBEAT:-30}"
ARCH=""
GPU_NAME=""
GPU_MEM_MIB=""
GPU_CC=""
INSTALL_MODE="all"

if [ -t 2 ]; then
  C_BOLD=$'\033[1m'; C_GREEN=$'\033[32m'; C_RED=$'\033[31m'; C_YELLOW=$'\033[33m'; C_OFF=$'\033[0m'
else
  C_BOLD=""; C_GREEN=""; C_RED=""; C_YELLOW=""; C_OFF=""
fi

die()  { echo "${C_RED}✗ $*${C_OFF}" >&2; exit 1; }
warn() { echo "${C_YELLOW}! $*${C_OFF}" >&2; }
trim() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}
usage() { awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"; }

# step [--show] "Título" comando [args...]
step() {
  local show=0
  if [ "${1:-}" = "--show" ]; then show=1; shift; fi
  local title="$1"; shift
  local slug log t0 pid next_beat
  slug="$(printf '%s' "$title" | tr -c 'A-Za-z0-9' '_')"
  mkdir -p "$LOGS"
  log="$LOGS/${slug}.log"
  t0=$SECONDS
  next_beat=$HEARTBEAT_SECS
  echo "${C_BOLD}▶ ${title}${C_OFF}"
  ( trap - ERR; "$@" ) >"$log" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep 0.2
    if [ $((SECONDS - t0)) -ge "$next_beat" ]; then
      echo "  … $((SECONDS - t0)) s"
      next_beat=$((next_beat + HEARTBEAT_SECS))
    fi
  done
  if wait "$pid"; then
    echo "  ${C_GREEN}✓${C_OFF} ${title} ($((SECONDS - t0)) s)"
    if [ "$show" -eq 1 ]; then sed 's/^/    /' "$log"; fi
  else
    echo "  ${C_RED}✗ Falló: ${title}${C_OFF} (registro completo: $log)" >&2
    echo "  Últimas líneas:" >&2
    tail -n 50 "$log" | sed 's/^/    /' >&2
    exit 1
  fi
}

uv_cmd() { "$SYS_PY" -m uv "$@"; }
uv_trellis() { uv_cmd pip install --python "$TRELLIS_PYTHON" "$@"; }
uv_unirig() { uv_cmd pip install --python "$UNIRIG_PYTHON" "$@"; }
venv_has() { "$TRELLIS_PYTHON" -c "import $1" >/dev/null 2>&1; }

clone_at() {
  local url="$1" dir="$2" ref="$3" recurse="${4:-}"
  if [ ! -d "$dir/.git" ]; then
    rm -rf "$dir"
    mkdir -p "$(dirname "$dir")"
    if [ -n "$recurse" ]; then
      git clone --quiet --recurse-submodules "$url" "$dir"
    else
      git clone --quiet "$url" "$dir"
    fi
  fi
  git -C "$dir" -c advice.detachedHead=false checkout --quiet --force "$ref"
  if [ -n "$recurse" ]; then git -C "$dir" submodule update --quiet --init --recursive; fi
}

parse_gpu() {
  local name mem cc
  IFS=',' read -r name mem cc <<<"$1"
  GPU_NAME="$(trim "$name")"
  GPU_MEM_MIB="$(trim "$mem")"
  GPU_CC="$(trim "$cc")"
}

check_gpu() {
  if [[ "$GPU_CC" =~ ^[0-9]+\.[0-9]+$ ]]; then
    local major="${GPU_CC%%.*}"
    if [ "$major" -ge 10 ]; then
      die "La GPU ${GPU_NAME} (SM ${GPU_CC}, Blackwell) no está cubierta por PyTorch 2.4/CUDA 12.1. Este paquete está preparado para T4, L4, A100 o H100."
    fi
    ARCH="$GPU_CC"
  else
    warn "No se pudo leer compute capability; se compilará para varias arquitecturas CUDA."
    ARCH="7.5;8.0;8.6;8.9;9.0"
  fi
  if [[ "$GPU_MEM_MIB" =~ ^[0-9]+$ ]]; then
    if [ "$GPU_MEM_MIB" -lt 8192 ]; then
      die "La GPU dispone de menos de 8 GiB de VRAM, por debajo del mínimo documentado para la ruta de rigging UniRig."
    elif [ "$GPU_MEM_MIB" -lt 16384 ]; then
      warn "${GPU_NAME} tiene ${GPU_MEM_MIB} MiB (~15 GiB en T4). TRELLIS original documenta 16 GB; se intentará con opciones conservadoras, sin garantizar que no haya CUDA OOM."
    fi
    if [ "$GPU_MEM_MIB" -lt 24576 ]; then
      echo "TRELLIS.2-4B no se instalará: su documentación oficial pide al menos 24 GB de VRAM. Se selecciona TRELLIS original."
    fi
  fi
}

preflight_texture() {
  [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ] \
    || die "La fase de texturizado requiere Linux x86_64 (runtime de Google Colab)."
  [ -n "$SYS_PY" ] || die "No se encontró python3 en el sistema."
  mkdir -p "$WORK"
  local free_kb
  free_kb="$(df -Pk "$WORK" | awk 'NR==2 {print $4}')"
  if [ -n "$free_kb" ] && [ "$free_kb" -lt $((8 * 1024 * 1024)) ]; then
    warn "Quedan menos de 8 GB libres en $WORK; Blender puede necesitar espacio temporal para el bake."
  fi
  echo "Modo texturizado: no requiere GPU, CUDA, TRELLIS ni UniRig."
}

preflight() {
  [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ] \
    || die "Este instalador requiere Linux x86_64 (runtime de Google Colab)."
  [ -n "$SYS_PY" ] || die "No se encontró python3 en el sistema."
  command -v nvidia-smi >/dev/null 2>&1 \
    || die "No hay GPU NVIDIA. En Colab: Entorno de ejecución → Cambiar tipo de entorno → GPU."
  local line
  line="$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  [ -n "$line" ] || die "nvidia-smi no detecta una GPU; selecciona GPU en Colab y repite."
  parse_gpu "$line"
  echo "GPU detectada: ${GPU_NAME} · ${GPU_MEM_MIB} MiB · SM ${GPU_CC:-desconocida}"
  check_gpu

  mkdir -p "$WORK"
  local free_kb
  free_kb="$(df -Pk "$WORK" | awk 'NR==2 {print $4}')"
  if [ -n "$free_kb" ] && [ "$free_kb" -lt $((30 * 1024 * 1024)) ]; then
    warn "Quedan menos de 30 GB libres en $WORK; la instalación, los checkpoints y los resultados pueden ocupar varias decenas de GB."
  fi
}

write_env_file() {
  mkdir -p "$WORK"
  local cache_root="${TRELLIS_CACHE_ROOT:-$WORK/trellis-cache}"
  local results_root="${TRELLIS_RESULTS_DIR:-$WORK/trellis-results}"
  # Google Drive/FUSE no garantiza los file locks que uv requiere. Mantén los
  # entornos en disco local y solo el cache de uv fuera de Drive.
  local uv_cache="${UV_CACHE_DIR:-$WORK/uv-cache}"
  local preferred_venv="$TRELLIS_VENV"
  local env_path="$TRELLIS_VENV/bin:$UNIRIG_VENV/bin"
  if [ "$INSTALL_MODE" = "unirig" ]; then
    preferred_venv="$UNIRIG_VENV"
    env_path="$UNIRIG_VENV/bin:$TRELLIS_VENV/bin"
  fi
  mkdir -p "$cache_root" "$results_root" "$uv_cache"
  cat >"$ENV_FILE" <<EOF
# Generado por colab/setup_colab.sh.
export VIRTUAL_ENV="$preferred_venv"
export TRELLIS_PYTHON="$TRELLIS_PYTHON"
export UNIRIG_PYTHON="$UNIRIG_PYTHON"
export TRELLIS_ROOT="$TRELLIS_DIR"
export UNIRIG_ROOT="$UNIRIG_DIR"
export TRELLIS_RIG_ROOT="$REPO_DIR"
export BLENDER_BIN="$BLENDER_DIR/blender"
export CUDA_HOME="$CUDA_HOME_DIR"
export PATH="$env_path:$CUDA_HOME_DIR/bin:$BLENDER_DIR:\$PATH"
export PYTHONPATH="$TRELLIS_DIR:$REPO_DIR\${PYTHONPATH:+:\$PYTHONPATH}"
export CC=gcc-12
export CXX=g++-12
export CUDAHOSTCXX=g++-12
export TORCH_CUDA_ARCH_LIST="$ARCH"
export MAX_JOBS="${MAX_JOBS:-2}"
export ATTN_BACKEND=xformers
export SPCONV_ALGO=native
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRELLIS_CACHE_ROOT="$cache_root"
export TRELLIS_RESULTS_DIR="$results_root"
export HF_HOME="${HF_HOME:-$cache_root/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$cache_root/torch}"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export UV_LINK_MODE=copy
export UV_CACHE_DIR="$uv_cache"
export TRELLIS_RIG_WORK="${TRELLIS_RIG_WORK:-$WORK/trellis-rig-work}"
EOF
}

phase_apt_texture() {
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get update -qq || echo "aviso: apt-get update devolvió un error; se continúa con el índice existente"
  $SUDO apt-get install -y -qq --no-install-recommends \
    curl wget xz-utils ca-certificates libxi6 libxxf86vm1 libxfixes3 \
    libxrender1 libgl1 libsm6 libxkbcommon0 libegl1
}

phase_apt() {
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get update -qq || echo "aviso: apt-get update devolvió un error; se continúa con el índice existente"
  $SUDO apt-get install -y -qq --no-install-recommends \
    gcc-12 g++-12 git curl wget xz-utils ca-certificates \
    libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libsm6 libxkbcommon0 libegl1
  gcc-12 --version | head -n 1
}

phase_cuda() {
  if [ -x "$CUDA_HOME_DIR/bin/nvcc" ]; then
    echo "Toolkit CUDA ya instalado"; "$CUDA_HOME_DIR/bin/nvcc" --version | tail -n 2; return 0
  fi
  local run="$WORK/cuda_12.1.1_linux.run"
  mkdir -p "$WORK/tmp"
  wget -q --tries=3 -O "$run" "$CUDA_RUNFILE_URL"
  if ! $SUDO sh "$run" --silent --toolkit --toolkitpath="$CUDA_HOME_DIR" --no-man-page --override --tmpdir="$WORK/tmp"; then
    echo "--- /var/log/cuda-installer.log ---"
    tail -n 50 /var/log/cuda-installer.log 2>/dev/null || true
    return 1
  fi
  rm -f "$run"
  "$CUDA_HOME_DIR/bin/nvcc" --version | tail -n 2
}

phase_python() {
  if ! "$SYS_PY" -m uv --version >/dev/null 2>&1; then
    PIP_BREAK_SYSTEM_PACKAGES=1 "$SYS_PY" -m pip install -q --disable-pip-version-check uv
  fi
  if [ "$INSTALL_MODE" != "unirig" ]; then
    if [ ! -x "$TRELLIS_PYTHON" ]; then uv_cmd venv --python 3.10 --seed "$TRELLIS_VENV"; fi
    "$TRELLIS_PYTHON" -c "import sys; print('TRELLIS Python', sys.version.split()[0], sys.executable); assert sys.version_info[:2] == (3, 10)"
  fi
  if [ "$INSTALL_MODE" != "trellis" ]; then
    if [ ! -x "$UNIRIG_PYTHON" ]; then uv_cmd venv --python 3.11 --seed "$UNIRIG_VENV"; fi
    "$UNIRIG_PYTHON" -c "import sys; print('UniRig Python', sys.version.split()[0], sys.executable); assert sys.version_info[:2] == (3, 11)"
  fi
}

phase_trellis_torch() {
  if "$TRELLIS_PYTHON" -c "import torch; raise SystemExit(0 if torch.__version__.startswith('2.4.0') and torch.version.cuda == '12.1' else 1)" 2>/dev/null; then
    echo "PyTorch 2.4.0 + CUDA 12.1 ya está instalado en TRELLIS"; return 0
  fi
  uv_trellis "$TORCH_SPEC" "$TORCHVISION_SPEC" --index-url "$TORCH_INDEX"
}

phase_trellis_deps() {
  if ! venv_has xformers.ops; then uv_trellis --no-deps "$XFORMERS_SPEC"; fi
  # La instalación es idempotente y repara un lock incompleto aunque xformers ya exista.
  uv_trellis -r "$REPO_DIR/colab/requirements-colab.lock"
  uv_cmd pip check --python "$TRELLIS_PYTHON" || echo "aviso: uv pip check informó conflictos; revisa su registro."
}

phase_kaolin() {
  if ! "$TRELLIS_PYTHON" -c "import kaolin; raise SystemExit(0 if kaolin.__version__ == '$KAOLIN_VERSION' else 1)" 2>/dev/null; then
    # Kaolin publica las ruedas torch/CUDA compatibles en su índice HTML de NVIDIA.
    uv_trellis --find-links "$KAOLIN_WHEEL_URL" "kaolin==$KAOLIN_VERSION"
  fi
  "$TRELLIS_PYTHON" - <<'PY'
import sys
import kaolin
assert kaolin.__version__ == "0.17.0", kaolin.__version__
print("Kaolin verificado en TRELLIS:", kaolin.__version__, "| intérprete:", sys.executable)
PY
}

phase_rasterizer() {
  if venv_has diff_gaussian_rasterization; then echo "diff-gaussian-rasterization ya instalado"; return 0; fi
  clone_at "https://github.com/autonomousvision/mip-splatting.git" "$SRC/mip-splatting" "$MIPSPLAT_COMMIT"
  export PATH="$TRELLIS_VENV/bin:$CUDA_HOME_DIR/bin:$PATH"
  nvcc --version | tail -n 2
  # El setup.py importa torch; no se debe ocultar detrás del aislamiento PEP 517.
  uv_trellis --no-build-isolation "$SRC/mip-splatting/submodules/diff-gaussian-rasterization"
}

phase_nvdiffrast() {
  if venv_has nvdiffrast.torch; then echo "nvdiffrast ya instalado"; return 0; fi
  clone_at "https://github.com/NVlabs/nvdiffrast.git" "$SRC/nvdiffrast" "$NVDIFFRAST_REF"
  export PATH="$TRELLIS_VENV/bin:$CUDA_HOME_DIR/bin:$PATH"
  uv_trellis --no-build-isolation "$SRC/nvdiffrast"
}

phase_trellis() {
  clone_at "https://github.com/microsoft/TRELLIS.git" "$TRELLIS_DIR" "$TRELLIS_COMMIT" recurse
  [ -n "$(ls -A "$TRELLIS_DIR/trellis/representations/mesh/flexicubes" 2>/dev/null)" ] \
    || { echo "El submódulo FlexiCubes está vacío"; return 1; }
  git -C "$TRELLIS_DIR" log -1 --format='TRELLIS %h (%cd)' --date=short
}

phase_unirig() {
  if ! "$UNIRIG_PYTHON" -c "import torch; raise SystemExit(0 if torch.__version__.startswith('2.4.0') and torch.version.cuda == '12.1' else 1)" 2>/dev/null; then
    uv_unirig "$TORCH_SPEC" "$TORCHVISION_SPEC" --index-url "$TORCH_INDEX"
  fi
  uv_unirig -r "$REPO_DIR/colab/requirements-unirig.txt"
  # Wheels oficiales de PyG para torch 2.4.0 + cu121 + Python 3.11; no compilar desde fuente.
  uv_unirig --only-binary=:all: --find-links "$PYG_WHEEL_URL" torch-scatter torch-cluster
  uv_cmd pip check --python "$UNIRIG_PYTHON" || echo "aviso: uv pip check informó conflictos en UniRig; revisa los registros."
  clone_at "https://github.com/VAST-AI-Research/UniRig.git" "$UNIRIG_DIR" "$UNIRIG_COMMIT"
  git -C "$UNIRIG_DIR" log -1 --format='UniRig %h (%cd)' --date=short
}

phase_blender() {
  if [ -x "$BLENDER_DIR/blender" ] && [ "$(cat "$BLENDER_DIR/.version" 2>/dev/null || true)" = "$BLENDER_VERSION" ]; then
    echo "Blender $BLENDER_VERSION ya instalado"; return 0
  fi
  local tarball="$WORK/blender-${BLENDER_VERSION}.tar.xz"
  curl -fL --retry 3 --retry-delay 5 -o "$tarball" "$BLENDER_URL"
  echo "$BLENDER_SHA256  $tarball" | sha256sum -c -
  rm -rf "$BLENDER_DIR" "$WORK/blender-${BLENDER_VERSION}-linux-x64"
  tar -xJf "$tarball" -C "$WORK"
  mv "$WORK/blender-${BLENDER_VERSION}-linux-x64" "$BLENDER_DIR"
  echo "$BLENDER_VERSION" >"$BLENDER_DIR/.version"
  rm -f "$tarball"
}

phase_verify_texture() {
  local out
  out="$("$BLENDER_DIR/blender" --background --factory-startup --python-expr \
    "import bpy; assert bpy.app.version >= (4, 0, 0); print('BLENDER-TEXTURE-CPU-OK', bpy.app.version_string)" 2>&1)" \
    || { echo "$out" | tail -n 30; return 1; }
  echo "$out" | grep -q "BLENDER-TEXTURE-CPU-OK" || { echo "$out" | tail -n 30; return 1; }
  echo "  ok     Blender CPU textura $(echo "$out" | sed -n 's/.*BLENDER-TEXTURE-CPU-OK //p' | head -n 1)"
}

phase_verify() {
  if [ "$INSTALL_MODE" != "unirig" ]; then
    PYTHONPATH="$TRELLIS_DIR:$REPO_DIR" "$TRELLIS_PYTHON" - <<'PY'
import importlib
import sys
import torch
import kaolin

assert torch.cuda.is_available(), "CUDA no disponible en el entorno TRELLIS"
assert kaolin.__version__ == "0.17.0", kaolin.__version__
print("TRELLIS Python:", sys.executable)
print("TRELLIS PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "GPU:", torch.cuda.get_device_name(0))
print("Kaolin verificado en el entorno TRELLIS:", kaolin.__version__)
assert float(torch.ones(1, device="cuda").item()) == 1.0
for module in ("xformers.ops", "spconv.pytorch", "diff_gaussian_rasterization", "nvdiffrast.torch"):
    importlib.import_module(module)
    print("import correcto:", module)
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import postprocessing_utils
print("TRELLIS original:", TrellisImageTo3DPipeline.__name__, "| exportador GLB:", callable(postprocessing_utils.to_glb))
PY
  fi
  if [ "$INSTALL_MODE" != "trellis" ]; then
    PYTHONPATH="$REPO_DIR/colab/compat:$UNIRIG_DIR" "$UNIRIG_PYTHON" - <<'PY'
import importlib
import os
import sys
import torch
import huggingface_hub

expected_prefix = os.path.abspath(os.path.dirname(os.path.dirname(os.environ["UNIRIG_PYTHON"])))
assert os.path.abspath(sys.prefix) == expected_prefix, (sys.executable, sys.prefix, expected_prefix)
assert torch.cuda.is_available(), "CUDA no disponible en el entorno UniRig"
assert torch.cuda.get_device_capability(0)[0] < 10, "El entorno SDPA de este paquete no cubre Blackwell"
print("UniRig Python verificado:", sys.executable, "| prefix:", sys.prefix)
print("huggingface_hub:", huggingface_hub.__version__)
for module in ("bpy", "spconv.pytorch", "torch_scatter", "torch_cluster", "transformers", "lightning", "wandb", "src.inference.merge"):
    importlib.import_module(module)
    print("import correcto UniRig:", module)
from flash_attn.modules.mha import MHA
print("fallback de atención:", MHA.__module__)
print("UniRig PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "GPU:", torch.cuda.get_device_name(0))
PY
  fi
  local out
  out="$("$BLENDER_DIR/blender" --background --factory-startup --python-expr \
    "import bpy; bpy.ops.preferences.addon_enable(module='io_scene_fbx'); assert hasattr(bpy.ops.export_scene, 'fbx'); print('BLENDER-FBX-OK', bpy.app.version_string)" 2>&1)" \
    || { echo "$out" | tail -n 30; return 1; }
  echo "$out" | grep -q "BLENDER-FBX-OK" || { echo "$out" | tail -n 30; return 1; }
  echo "  ok     Blender FBX $(echo "$out" | sed -n 's/.*BLENDER-FBX-OK //p' | head -n 1)"
}

summary() {
  echo
  echo "${C_GREEN}${C_BOLD}✓ Instalación y comprobaciones de dependencias completadas.${C_OFF}"
  echo "  Entorno TRELLIS: $TRELLIS_VENV"
  echo "  Entorno UniRig:  $UNIRIG_VENV"
  echo "  Variables:       $ENV_FILE"
  echo "  Ejecuta ahora la celda «Generar modelos» del cuaderno."
  echo "  Nota: esta comprobación no demuestra una generación completa ni valida un resultado en Roblox."
}

main() {
  case "${1:-}" in -h|--help) usage; return 0 ;; esac
  INSTALL_MODE="all"
  if [ "$#" -eq 2 ] && [ "$1" = "--mode" ]; then
    INSTALL_MODE="$2"
  elif [ "$#" -ne 0 ]; then
    die "Uso: setup_colab.sh [--mode all|trellis|unirig|texture]"
  fi
  case "$INSTALL_MODE" in
    all|trellis|unirig|texture) ;;
    *) die "Modo no válido: $INSTALL_MODE (usa all, trellis, unirig o texture)." ;;
  esac
  if [ "$INSTALL_MODE" = "texture" ]; then preflight_texture; else preflight; fi
  write_env_file
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  if [ "$INSTALL_MODE" = "texture" ]; then
    step "Bibliotecas de Blender para texturizado CPU" phase_apt_texture
    step "Descargar Blender ${BLENDER_VERSION} para texturizado CPU" phase_blender
    step --show "Verificar Blender para texturas sin GPU" phase_verify_texture
    echo "Entorno listo: mejora GLB/FBX desde la celda de texturizado sin instalar TRELLIS ni UniRig."
    return 0
  fi
  step "Paquetes del sistema y compilador GCC 12" phase_apt
  step "Toolkit CUDA 12.1 para extensiones nativas" phase_cuda
  step "Entornos Python aislados (modo $INSTALL_MODE)" phase_python
  if [ "$INSTALL_MODE" != "unirig" ]; then
    step "PyTorch 2.4.0 + CUDA 12.1 (TRELLIS)" phase_trellis_torch
    step "Dependencias base TRELLIS y xformers" phase_trellis_deps
    step "Kaolin 0.17.0 en el entorno TRELLIS" phase_kaolin
    step "Compilar diff-gaussian-rasterization sin build isolation" phase_rasterizer
    step "Compilar nvdiffrast sin build isolation" phase_nvdiffrast
    step "Descargar código oficial TRELLIS" phase_trellis
  fi
  if [ "$INSTALL_MODE" != "trellis" ]; then
    step "Dependencias UniRig + ruedas PyG + checkpoint remoto bajo demanda" phase_unirig
  fi
  step "Descargar Blender ${BLENDER_VERSION} para FBX" phase_blender
  step --show "Verificar CUDA, entornos Python, Kaolin, Hugging Face y Blender" phase_verify
  summary
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  trap 'echo "${C_RED}✗ setup_colab.sh terminó con error (código $?) cerca de la línea $LINENO${C_OFF}" >&2' ERR
  main "$@"
fi
