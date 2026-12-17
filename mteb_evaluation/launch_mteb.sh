#!/bin/bash
# Launch the MTEB reruns with mteb.get_model() (mteb_evaluate.py), one job per model.
# Only models whose registry prompts differ from the earlier SentenceTransformer-wrapper runs
# are rerun; see mteb_evaluation/notes.md.
#
# Run from the repository root, on the GPU login node:
#   ./mteb_evaluation/launch_mteb.sh <task group> [model ...]
#     task group: default (ARCChallenge, SummEval v2, RTE3, Tatoeba), webfaq (WebFAQRetrieval), or all
#     models:     any of the rerun models below; if none are given, all of them are submitted
# Examples:
#   ./mteb_evaluation/launch_mteb.sh default intfloat/e5-mistral-7b-instruct Qwen/Qwen3-Embedding-8B
#   ./mteb_evaluation/launch_mteb.sh webfaq Qwen/Qwen3-Embedding-0.6B
#
# Resubmitting is safe: mteb's default overwrite_strategy="only-missing" skips tasks that already have
# results in mteb_out/<model>, and for WebFAQ also the languages already done (results are saved after
# each language). Tatoeba (bitext mining) is evaluated and saved as one block, so it is rerun as a whole
# if it was interrupted.

usage="Usage: $0 <default|webfaq|all> [model ...]"

# check that we are on the gpu-login node (jobs run on GH200 nodes, ARM)
if ! [[ $HOSTNAME == *gpu-login* ]]; then
    echo "Launch this from gpu-login node"
    exit 1
fi

task_group=$1
case $task_group in
    default|webfaq|all) ;;
    *) echo "$usage"; exit 1 ;;
esac
shift

repo=/scratch/project_2022882/amanda/anonymous-repo/embedding-pair-retention
cd "$repo" || exit 1

mteb_venv="${repo}/mteb_evaluation/.mtebvenv"          # mteb 2.28.2, module's transformers
nemotron_venv="${repo}/mteb_evaluation/.tf4mtebvenv"   # mteb 2.28.2, transformers 4.51.0

# model -> venv
declare -A model_venv=(
    #["intfloat/e5-small"]=$mteb_venv
    #["intfloat/multilingual-e5-large"]=$mteb_venv
    #["BAAI/bge-base-en-v1.5"]=$mteb_venv
    ["Qwen/Qwen3-Embedding-0.6B"]=$mteb_venv
    #["Qwen/Qwen3-Embedding-8B"]=$mteb_venv
    #["intfloat/multilingual-e5-large-instruct"]=$mteb_venv
    #["intfloat/e5-mistral-7b-instruct"]=$mteb_venv
    #["nvidia/llama-embed-nemotron-8b"]=$nemotron_venv
)

# Time limits. Without an entry the default in slurm_mteb.sh (09:30:00) is used.
# - 7-8B models get 24h for every task group.
# - WebFAQ (and "all", which includes it) gets 24h for every model: Qwen3-0.6B ran out of time on WebFAQ
#   at ~9.5h, and the 7-8B models needed 13-18h for it.
declare -A model_time=(
    ["Qwen/Qwen3-Embedding-0.6B"]="24:00:00"
    ["Qwen/Qwen3-Embedding-8B"]="24:00:00"
    ["intfloat/e5-mistral-7b-instruct"]="24:00:00"
    ["nvidia/llama-embed-nemotron-8b"]="24:00:00"
)
webfaq_time="24:00:00"

# models to submit: the ones given on the command line, or all
if [[ $# -gt 0 ]]; then
    models=("$@")
else
    models=("${!model_venv[@]}")
fi

for model in "${models[@]}"; do
    venv=${model_venv[$model]}
    if [[ -z $venv ]]; then
        echo "${model} is not a rerun model (see mteb_evaluation/notes.md), skipping"
        continue
    fi
    if ! [[ -f ${venv}/bin/activate ]]; then
        echo "venv ${venv} not found, skipping ${model}"
        continue
    fi
    model_basename=${model//\//__}
    log_dir="logs/mteb/${model_basename}"
    mkdir -p "$log_dir"

    time=${model_time[$model]}
    if [[ $task_group != default ]]; then
        time=$webfaq_time
    fi
    time_args=()
    if [[ -n $time ]]; then
        time_args=(--time="$time")
    fi

    echo "Submitting ${model} (${task_group}, time ${time:-slurm default}) with $(basename "$venv")"
    # mteb_evaluate.py writes to mteb_out/<model>
    sbatch --job-name="mteb-${task_group}-${model_basename}" "${time_args[@]}" --output="${log_dir}/%x-%j.out" \
        mteb_evaluation/slurm_mteb.sh "$venv" python mteb_evaluation/mteb_evaluate.py "$model" "$task_group"
done
