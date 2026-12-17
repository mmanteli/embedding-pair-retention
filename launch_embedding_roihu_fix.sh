#!/bin/bash
# Re-embed the models that were embedded incorrectly with transformers 5.x on Roihu
# (see dev/outlier_explanations/embedding_checks.md):
#   nvidia/llama-embed-nemotron-8b   -> --attention bidirectional
#   intfloat/e5-mistral-7b-instruct  -> --attention causal --eos add
# Same as launch_embedding.sh otherwise. Usage: bash launch_embedding_roihu_fix.sh <config name or path>
#
# Output goes to $emb_root (NOT embeddings/), so the old runs are kept for comparison.
# Once checked, move the files into embeddings/ (or set emb_root=embeddings after moving the old ones away).

# check that we are on gpu-login node
if ! [[  $HOSTNAME == *gpu-login* ]]; then
    echo "Launch this from gpu-login node"
    exit 1
fi

squeue_has_space() {
    local max_jobs="${1:-90}"
    local n
    n=$(squeue --me -h 2>/dev/null | wc -l) || return 3
    (( n < max_jobs ))
}

wait_for_space() {
    while ! squeue_has_space; do
        echo "Queue full, waiting 30s..."
        sleep 30
    done
}


data_config=$1

# check that it leads to file
if ! [[ -f $data_config ]]; then
    data_config="configs/with_prompt/${data_config}.json"
    if ! [[ -f $data_config ]]; then
        echo "Could not find corresponding data config."
        exit 1
    fi
fi

# basename for easy matching
dataset_basename=$(basename $data_config .json)
withprompt=$(basename "$(dirname "$data_config")")

emb_root="embeddings_roihu_fix"
log_root="logs/embedding_roihu_fix"

model_dir="/scratch/project_2022882/amanda/anonymous-repo/models"
# model folder -> extra flags
declare -A model_fixes=(
    ["nvidia__llama-embed-nemotron-8b"]="--attention=bidirectional"
    ["intfloat__e5-mistral-7b-instruct"]="--attention=causal --eos=add"
)

# datasets saved locally; no need to redownload every time, and they have the correct splits
dataset_local_path="/scratch/project_2022882/amanda/anonymous-repo/datasets"


submit() {  # submit <job-name> <data path> <embedding path> <log dir>
    local save_embeddings=$3
    if [[ -f $save_embeddings ]]; then
        echo "Embeddings exist: ${save_embeddings}"
        return
    fi
    mkdir -p "$4"   # slurm does not create the log directory
    wait_for_space
    sbatch --job-name="$1" --output="$4/%x-%j.out" slurm_run_command.sh \
        "${CMD[@]}" --data_name="$2" --embs="$save_embeddings"
}


for model_basename in "${!model_fixes[@]}"; do
    model="${model_dir}/${model_basename}"
    if ! [[ -d $model ]]; then
        echo "model ${model} cannot be found, exiting..."
        exit 1
    fi
    echo "In ${model} (fix: ${model_fixes[$model_basename]})"

    # mtehod and dim are not used by embedding, but are required
    read -r -a fix_flags <<< "${model_fixes[$model_basename]}"
    CMD=(python data_and_encoder.py \
                    --method="ICA"\
                    --dim=32 \
                    --config=$data_config \
                    --model_name=$model \
                    --train_validation_test_split="test" \
                    "${fix_flags[@]}" \
                    --debug)

    # find correct dataset configuration: language dependent datasets differently
    case $dataset_basename in
    "tatoeba"|"web-faq")
        for path_to_data in $dataset_local_path/${dataset_basename}*; do
            lang=${path_to_data##*.}
            submit "${dataset_basename}-${lang}" "$path_to_data" \
                "${emb_root}/${withprompt}/${dataset_basename}.${lang}/${model_basename}.pkl" \
                "${log_root}/${withprompt}/${dataset_basename}.${lang}/${model_basename}"
        done
        ;;
    *)
        path_to_data="${dataset_local_path}/${dataset_basename}"
        if ! [[ -d $path_to_data ]]; then
            echo "dataset (${path_to_data}) NOT found on device, exiting..."
            exit 1
        fi
        submit "${dataset_basename}" "$path_to_data" \
            "${emb_root}/${withprompt}/${dataset_basename}/${model_basename}.pkl" \
            "${log_root}/${withprompt}/${dataset_basename}/${model_basename}"
        ;;
    esac
done
