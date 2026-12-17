#!/bin/bash
# Launch closed-source (API) embedding jobs, analogous to launch_embedding.sh.
# Usage: ./launch_embedding_closed_source.sh <data_config: path to config or config basename without .json>
# OPENAI_API_KEY / GEMINI_API_KEY must be set in the environment; sbatch passes the environment on to the job.

# check that we are on cpu-login node: closed source only uses API on cpu
if ! [[  $HOSTNAME == *cpu-login* ]]; then
    echo "Launch this from cpu-login node"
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
    data_config="configs/no_prompt/${data_config}.json"
    if ! [[ -f $data_config ]]; then
        echo "Could not find corresponding data config."
        exit 1
    fi
fi


export OPENAI_API_KEY=$(cat ../../keys/new_openai_apikey.txt)
export GEMINI_API_KEY=$(cat /scratch/project_2022882/amanda/keys/google_apikey.txt)

# basename for easy matching
dataset_basename=$(basename $data_config .json)
withprompt=$(basename "$(dirname "$data_config")")

# define models here (API model names, not paths)
models=(text-embedding-3-large text-embedding-3-small gemini-embedding-001)


# datasets saved locally; no need to redownload every time, and they have the correct splits
dataset_local_path="/scratch/project_2022882/amanda/anonymous-repo/datasets"


# check that the needed API key is set before submitting anything
check_api_key() {
    local model=$1
    if [[ $model == text-embedding-* && -z $OPENAI_API_KEY ]]; then
        echo "OPENAI_API_KEY not set, cannot embed with ${model}."
        return 1
    fi
    if [[ $model == gemini-embedding* && -z $GEMINI_API_KEY ]]; then
        echo "GEMINI_API_KEY not set, cannot embed with ${model}."
        return 1
    fi
}


# submit one embedding job, unless embeddings already exist
submit() {
    local job_name=$1 dataset_dir=$2 path_to_data=$3
    local save_embeddings="embeddings/${withprompt}/${dataset_dir}/${model}.pkl" # embeddings do not differ based on method
    local log_dir="logs/embedding/${withprompt}/${dataset_dir}/${model}"
    if [[ -f $save_embeddings ]]; then
        echo "Embeddings exist for ${withprompt}/${dataset_dir}/${model}"
        return
    fi
    mkdir -p "$log_dir"
    wait_for_space
    # API calls need no GPU: use the CPU template
    sbatch --job-name="${job_name}" --output="${log_dir}/%x-%j.out" slurm_run_command_cpu.sh \
        "${CMD[@]}" --data_name=$path_to_data --embs=$save_embeddings
}


# loop over models
for model in "${models[@]}"; do
    if ! check_api_key $model; then
        continue
    fi
    echo "In ${model}"

    # base command; method and dim are not used by embedding, but are required
    CMD=(python data_and_encoder_closed_source.py \
                    --method="ICA" \
                    --dim=32 \
                    --config=$data_config \
                    --model_name=$model \
                    --train_validation_test_split="test" \
                    --debug)


    # find correct dataset configuration: language dependent datasets differently
    case $dataset_basename in

    "tatoeba" | "web-faq")
        for path_to_data in $dataset_local_path/${dataset_basename}*; do
            if ! [[ -d $path_to_data ]]; then
                echo "No ${dataset_basename} datasets found in ${dataset_local_path}, exiting..."
                exit 1
            fi
            lang=${path_to_data##*.}
            submit "${dataset_basename}-${lang}" "${dataset_basename}.${lang}" "$path_to_data"
        done
        ;;

    *)
        path_to_data="${dataset_local_path}/${dataset_basename}"
        if ! [[ -d $path_to_data ]]; then
            echo "dataset (${path_to_data}) NOT found on device, exiting..."
            exit 1
        fi
        submit "${dataset_basename}" "${dataset_basename}" "$path_to_data"
        ;;
    esac

done
