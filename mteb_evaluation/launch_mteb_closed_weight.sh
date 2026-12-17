#!/bin/bash
# Launch MTEB evaluation of closed-weight (API) models with mteb_evaluate_closed_weight.py,
# one job per model, on the CPU partition (API calls need no GPU). CPU counterpart of launch_mteb.sh.
#
# Tasks: ARCChallenge, SummEvalSummarization.v2, RTE3 and Tatoeba (the "default" group of
# mteb_evaluate.py). WebFAQ is not run: it needs too many API calls.
#
# Run from the repository root, on the CPU login node:
#   ./mteb_evaluation/launch_mteb_closed_weight.sh [model ...]
#     models: any of the models below; if none are given, all of them are submitted
# Example:
#   ./mteb_evaluation/launch_mteb_closed_weight.sh gemini/gemini-embedding-001
#
# Resubmitting is safe: mteb's default overwrite_strategy="only-missing" skips tasks that already have
# results in mteb_out/<model>.
#
# Needs an x86 venv with mteb (.mtebvenv is built for the GPU side, ARM, and does not run here).
# One-time setup on the CPU login node:
#   module load python-pytorch/2.13
#   python -m venv --system-site-packages mteb_evaluation/.cpumtebvenv
#   source mteb_evaluation/.cpumtebvenv/bin/activate
#   pip install mteb==2.28.2 openai google-genai

usage="Usage: $0 [model ...]"

# check that we are on the cpu-login node
if ! [[ $HOSTNAME == *cpu-login* ]]; then
    echo "Launch this from cpu-login node"
    exit 1
fi

if [[ $1 == -h || $1 == --help ]]; then
    echo "$usage"
    exit 0
fi

repo=/scratch/project_2022882/amanda/anonymous-repo/embedding-pair-retention
cd "$repo" || exit 1

venv="${repo}/mteb_evaluation/.cpumtebvenv"
if ! [[ -f ${venv}/bin/activate ]]; then
    echo "venv ${venv} not found; see the setup instructions at the top of this script"
    exit 1
fi

# TODO: fill in the API key files (in /scratch/project_2022882/amanda/keys/)
export OPENAI_API_KEY=$(cat /scratch/project_2022882/amanda/keys/new_openai_apikey.txt)
export GEMINI_API_KEY=$(cat /scratch/project_2022882/amanda/keys/google_apikey.txt)
export HF_TOKEN=$(cat /users/mynttiam/hf_token)

# models: mteb_evaluate_closed_weight.py picks the provider from the "openai/" or "gemini/" prefix
all_models=(openai/text-embedding-3-large openai/text-embedding-3-small gemini/gemini-embedding-001)

# Time limits. Without an entry the default in slurm_mteb_cpu.sh (48:00:00) is used.
# Gemini embeds one text per API call, so it is the slowest.
declare -A model_time=(
    ["gemini/gemini-embedding-001"]="4:00:00"
)

# models to submit: the ones given on the command line, or all
if [[ $# -gt 0 ]]; then
    models=("$@")
else
    models=("${all_models[@]}")
fi

for model in "${models[@]}"; do
    case $model in
        openai/*)
            if [[ -z $OPENAI_API_KEY ]]; then
                echo "OPENAI_API_KEY not set, skipping ${model}"
                continue
            fi
            ;;
        gemini/*)
            if [[ -z $GEMINI_API_KEY ]]; then
                echo "GEMINI_API_KEY not set, skipping ${model}"
                continue
            fi
            ;;
        *)
            echo "${model} is not a closed-weight model (expected openai/* or gemini/*), skipping"
            continue
            ;;
    esac

    model_basename=${model//\//__}
    log_dir="logs/mteb/${model_basename}"
    mkdir -p "$log_dir"

    time=${model_time[$model]}
    time_args=()
    if [[ -n $time ]]; then
        time_args=(--time="$time")
    fi

    echo "Submitting ${model} (time ${time:-slurm default})"
    # mteb_evaluate_closed_weight.py writes to ${repo}/mteb_out/<model> (absolute path)
    sbatch --job-name="mteb-api-${model_basename}" "${time_args[@]}" --output="${log_dir}/%x-%j.out" \
        mteb_evaluation/slurm_mteb_cpu.sh "$venv" python mteb_evaluation/mteb_evaluate_closed_weight.py "$model"
done
