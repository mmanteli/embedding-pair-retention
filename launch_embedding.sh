#!/bin/bash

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
    data_config="configs/no_prompt/${data_config}.json"
    if ! [[ -f $data_config ]]; then
        echo "Could not find corresponding data config."
        exit 1
    fi
fi



# basename for easy matching
dataset_basename=$(basename $data_config .json)
withprompt=$(basename "$(dirname "$data_config")")

# define models here
models=(/scratch/project_2022882/amanda/anonymous-repo/models/*)
# these two models require transformers<5
#models=("/scratch/project_2022882/amanda/anonymous-repo/models/Alibaba-NLP__gte-multilingual-base" "/scratch/project_2022882/amanda/anonymous-repo/models/jinaai__jina-embeddings-v2-small-en")



# datasets saved locally; no need to redownload every time, and they have the correct splits
dataset_local_path="/scratch/project_2022882/amanda/anonymous-repo/datasets"




# loop over models
for model in "${models[@]}"; do
    if ! [[ -d $model ]]; then
        echo "model ${model} cannot be found, exiting..."
        exit 1
    fi
    echo "In ${model}"
    model_basename=$(basename $model)

    # base command, stats==True means calculate stats and use default path
    #mtehod and dim are not used by embedding, but are required
    CMD=(python data_and_encoder.py \
                    --method="ICA"\
                    --dim=32 \
                    --config=$data_config \
                    --model_name=$model \
                    --train_validation_test_split="test" \
                    --debug)


    # find correct dataset configuration: language dependent datasets differently
    case $dataset_basename in

    "tatoeba")
        for path_to_data in $dataset_local_path/tatoeba*; do
            lang=${path_to_data##*.}
            # define saving locations
            save_embeddings="embeddings/${withprompt}/${dataset_basename}.${lang}/${model_basename}.pkl" # embeddings do not differ based on method
            CMD_lang=("${CMD[@]}" --data_name=$path_to_data --embs=$save_embeddings) 
            if [[ -f $save_embeddings ]]; then
                echo "Embeddings exist for ${withprompt}/${dataset_basename}/${model_basename}"
                continue 1
            fi
            wait_for_space
            sbatch --job-name="${dataset_basename}-${lang}" --output="logs/embedding/${withprompt}/${dataset_basename}.${lang}/${model_basename}/%x-%j.out" slurm_run_command.sh "${CMD_lang[@]}"
        done
        ;;

    "web-faq")
        for path_to_data in $dataset_local_path/web-faq*; do
            lang=${path_to_data##*.}
            # define saving locations
            save_embeddings="embeddings/${withprompt}/${dataset_basename}.${lang}/${model_basename}.pkl" # embeddings do not differ based on method
            CMD_lang=("${CMD[@]}" --data_name=$path_to_data --embs=$save_embeddings)
            if [[ -f $save_embeddings ]]; then
                echo "Embeddings exist for ${withprompt}/${dataset_basename}/${model_basename}"
                continue 1
            fi
            wait_for_space
            sbatch --job-name="${dataset_basename}-${lang}" --output="logs/embedding/${withprompt}/${dataset_basename}.${lang}/${model_basename}/%x-%j.out" slurm_run_command.sh "${CMD_lang[@]}"
        done
        ;;

    *)

        path_to_data="${dataset_local_path}/${dataset_basename}"
        if ! [[ -d $path_to_data ]]; then
            echo "dataset (${path_to_data}) NOT found on device, exiting..."
            exit 1
        fi
        # define saving locations
        save_embeddings="embeddings/${withprompt}/${dataset_basename}/${model_basename}.pkl"   # embeddings do not differ based on method
        if [[ -f $save_embeddings ]]; then
            echo "Embeddings exist for ${withprompt}/${dataset_basename}/${model_basename}"
            continue 1
        fi
        CMD+=(--data_name=$path_to_data --embs=$save_embeddings)
        wait_for_space
        sbatch --job-name="${dataset_basename}" --output="logs/embedding/${withprompt}/${dataset_basename}/${model_basename}/%x-%j.out" slurm_run_command.sh "${CMD[@]}"
        ;;
    esac


done
