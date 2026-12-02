# Source from any directory: source scripts/activate.sh
_s2_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if ! type conda >/dev/null 2>&1; then
    _s2_conda_base="${CONDA_BASE:-$HOME/miniconda3}"
    if [[ ! -f "$_s2_conda_base/etc/profile.d/conda.sh" ]]; then
        echo 'Conda not found; set CONDA_BASE or initialize conda first.' >&2
        return 1
    fi
    source "$_s2_conda_base/etc/profile.d/conda.sh"
elif [[ "$(type -t conda)" != function ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate smolvla-libero
cd "$_s2_root"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1

if [[ -d "$_s2_root/.cache/huggingface" ]]; then
    export HF_HOME="$_s2_root/.cache/huggingface"
elif [[ -d "/home/zy/vla_study/.cache/huggingface" ]]; then
    export HF_HOME="/home/zy/vla_study/.cache/huggingface"
else
    export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
fi

if [[ -d "$_s2_root/.runtime/libero" ]]; then
    export LIBERO_CONFIG_PATH="$_s2_root/.runtime/libero"
elif [[ -d "/home/zy/vla_study/.runtime/libero" ]]; then
    export LIBERO_CONFIG_PATH="/home/zy/vla_study/.runtime/libero"
fi

unset _s2_root _s2_conda_base
