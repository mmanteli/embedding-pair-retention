#!/bin/bash

# check that we are on cpu-login node
if ! [[  $HOSTNAME == *cpu-login* ]]; then
    echo "Launch this from cpu-login node"
    exit 1
fi


squeue_has_space() {
    local max_jobs="${1:-96}"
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


embedding_path="/scratch/project_2022882/amanda/anonymous-repo/embedding-pair-retention/embeddings_roihu_fix"
files_per_job=2
# slurm_run_command_cpu.sh asks for 1:30h; 10 files per job may need more, overrides the template
time_limit="00:40:00"


# collect all embedding files into one array
# (globs must be unquoted to expand: "${embedding_path}/*" in quotes is a literal string)
all_files=( ${embedding_path}/*/*/*.pkl )

# keep only files that do not have knn results yet
# (same path mapping as run_knn.py: embeddings -> knn_results, .pkl -> .json)
todo=()
for f in "${all_files[@]}"; do
    result="${f/embeddings/knn_results_mteb_only}"
    result="${result%.pkl}.json"
    if [[ -f $result ]]; then
        continue
    fi
    todo+=("$f")
done
echo "${#all_files[@]} embedding files, ${#todo[@]} without knn results"

# optional: shuffle, so that large models+datasets are spread randomly over the jobs
# (in sorted order each chunk of 10 already holds different models of the same dataset)
mapfile -t todo < <(printf '%s\n' "${todo[@]}" | shuf)

mkdir -p logs/knn_stats_fix

# submit in chunks of $files_per_job: ${todo[@]:start:length} is a slice of the array
for (( i=0; i<${#todo[@]}; i+=files_per_job )); do
    chunk=( "${todo[@]:i:files_per_job}" )
    echo "Job $(( i/files_per_job + 1 )): ${#chunk[@]} files, first: ${chunk[0]}"
    CMD=(python run_knn.py "${chunk[@]}")
    wait_for_space
    sbatch --job-name="knn_stats_mteb_only" --time="$time_limit" --output="logs/knn_stats_mteb_only_regular_embeddings/%x-%j.out" slurm_run_command_cpu.sh "${CMD[@]}"
done
