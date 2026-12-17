#!/bin/bash

# check that we are on cpu-login node
if ! [[  $HOSTNAME == *cpu-login* ]]; then
    echo "Launch this from cpu-login node"
    exit 1
fi
# Check the number of arguments
if [ $# -lt 3 ]; then
    echo "Usage: $0 <method> <dimension: int> <data_config: path to config or config basename without .json>"
    exit 1
fi



method=$1
dim=$2
data_config=$3


squeue_has_space() {
    local max_jobs="${1:-80}"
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



# check that it leads to file
if ! [[ -f $data_config ]]; then
    echo "Could not find corresponding data config."
    exit 1
fi

# basename for easy matching
dataset_basename=$(basename $data_config .json)
withprompt=$(basename "$(dirname "$data_config")")

# define models here
models=(/scratch/project_2022882/amanda/anonymous-repo/models/nvidia__llama-embed-nemotron-8b /scratch/project_2022882/amanda/anonymous-repo/models/intfloat__e5-mistral-7b-instruct) 
#models=(/scratch/project_2022882/amanda/anonymous-repo/models/* text-embedding-3-large text-embedding-3-small gemini-embedding-001)
#models=("text-embedding-3-large" "text-embedding-3-small")
# remove unwanted models if needed
#bad_model=""
#models=("${models[@]/$bad_model}")


# datasets saved to flash; no need to redownload every time, and they have the correct splits
dataset_local_path="/scratch/project_2022882/amanda/anonymous-repo/datasets"



# loop over models
for model in "${models[@]}"; do
    #if ! [[ -d $model ]]; then
    #    echo "model ${model} cannot be found, exiting..."
    #    exit 1
    #fi
    echo "In ${model}"
    model_basename=$(basename $model)

    # base command, stats==True means calculate stats and use default path
    CMD=(python fit_paired_data.py \
                    --method=$method \
                    --dim=$dim \
                    --config=$data_config \
                    --model_name=$model \
                    --train_validation_test_split="test" \
                    --stat_path=True \
                    --label="('source','mteb')" \
                    --debug)


    # find correct dataset configuration: language dependent datasets differently
    case $dataset_basename in

    "tatoeba")
        for path_to_data in $dataset_local_path/tatoeba*; do
            lang=${path_to_data##*.}
            # define saving locations
            save_embeddings="embeddings_roihu_fix/${withprompt}/${dataset_basename}.${lang}/${model_basename}.pkl"
            # we want to have these precalculated:
            if ! [[ -f $save_embeddings ]]; then
                echo "No embeddings for ${withprompt}/${dataset_basename}.${lang}/${model_basename}"
                continue 1
            fi
            save_results="results_fix/${method}_${dim}/${withprompt}/${dataset_basename}.${lang}/${model_basename}.hf"
            save_fitted_model="fitted_models_fix/${method}_${dim}/${withprompt}/${dataset_basename}.${lang}/${model_basename}.pkl"
            CMD_lang=("${CMD[@]}" --data_name=$path_to_data --embs=$save_embeddings --result_path=$save_results --save_fitted=$save_fitted_model)
            if [[ -e $save_results ]]; then
                echo "Results for model&dataset combination exists already; not overriding, exiting..."
                continue 1
            fi
            if [[ -f $save_embeddings ]]; then
                wait_for_space
                sbatch --job-name="ICA_${dim}_${dataset_basename}-${lang}_fix" --output="logs/${method}_${dim}_fix/${withprompt}/${dataset_basename}.${lang}/${model_basename}/%x-%j.out" slurm_run_command_cpu.sh "${CMD_lang[@]}"
            fi
        done
        ;;

    "web-faq")
        for path_to_data in $dataset_local_path/web-faq*; do
            lang=${path_to_data##*.}
            # define saving locations
            save_embeddings="embeddings_roihu_fix/${withprompt}/${dataset_basename}.${lang}/${model_basename}.pkl"
            # we want to have these precalculated:
            if ! [[ -f $save_embeddings ]]; then
                echo "No embeddings for ${withprompt}/${dataset_basename}.${lang}/${model_basename}"
                continue 1
            fi
            save_results="results_fix/${method}_${dim}/${withprompt}/${dataset_basename}.${lang}/${model_basename}.hf"
            save_fitted_model="fitted_models_fix/${method}_${dim}/${withprompt}/${dataset_basename}.${lang}/${model_basename}.pkl"
            CMD_lang=("${CMD[@]}" --data_name=$path_to_data --embs=$save_embeddings --result_path=$save_results --save_fitted=$save_fitted_model)
            if [[ -e $save_results ]]; then
                echo "Results for model&dataset combination exists already; not overriding, exiting..."
                continue 1
            fi
            if [[ -f $save_embeddings ]]; then
                wait_for_space
                sbatch --job-name="ICA_${dim}_${dataset_basename}-${lang}_fix" --output="logs/${method}_${dim}_fix/${withprompt}/${dataset_basename}.${lang}/${model_basename}/%x-%j.out" slurm_run_command_cpu.sh "${CMD_lang[@]}"
            fi
        done
        ;;

    *)

       path_to_data="${dataset_local_path}/${dataset_basename}"
        if ! [[ -d $path_to_data ]]; then
            echo "dataset (${path_to_data}) NOT found on device, exiting..."
            continue 1
        fi
        # define saving locations
        save_embeddings="embeddings_roihu_fix/${withprompt}/${dataset_basename}/${model_basename}.pkl"
        # we want to have these precalculated:
        if ! [[ -f $save_embeddings ]]; then
            echo "No embeddings for embeddings/${withprompt}/${dataset_basename}/${model_basename}.pkl"
            continue 1
        fi
        save_results="results_fix/${method}_${dim}/${withprompt}/${dataset_basename}/${model_basename}.hf"
        save_fitted_model="fitted_models_fix/${method}_${dim}/${withprompt}/${dataset_basename}/${model_basename}.pkl"
        CMD+=(--data_name=$path_to_data --embs=$save_embeddings --result_path=$save_results --save_fitted=$save_fitted_model)
        if [[ -e $save_results ]]; then
            echo "Results for model&dataset combination exists already; not overriding, exiting..."
            continue 1
        fi
        if [[ -f $save_embeddings ]]; then
            wait_for_space
            sbatch --job-name="ICA_${dim}_${dataset_basename}_fix" --output="logs/${method}_${dim}_fix/${withprompt}/${dataset_basename}/${model_basename}/%x-%j.out" slurm_run_command_cpu.sh "${CMD[@]}"
        fi
        ;;
    esac


done
