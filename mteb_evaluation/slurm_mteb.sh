#!/bin/bash
#SBATCH --job-name=mteb
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --time=09:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 --cpus-per-task=8
#SBATCH --mem=64G             # host memory: 7-8B models are loaded through CPU memory
#SBATCH --gres=gpu:gh200:1

# Usage: sbatch slurm_mteb.sh <venv directory> <command ...>
# The venv is given per job, because different models need different environments.

venv=$1
shift

echo "Running on gpu with venv ${venv}: $@"

module load python-pytorch/2.13
source "${venv}/bin/activate"
# HF cache on scratch: the home directory quota is too small for 7-8B models (~15 GB each)
export HF_HOME=/scratch/project_2022882/amanda/hf_cache
mkdir -p "$HF_HOME"
# record the versions this job actually uses
python -c "import sys; sys.modules.update(dict.fromkeys(['deepspeed', 'apex', 'peft'])); import mteb, transformers, sentence_transformers; print('mteb', mteb.__version__, '| transformers', transformers.__version__, '| sentence-transformers', sentence_transformers.__version__)"

srun "$@"
