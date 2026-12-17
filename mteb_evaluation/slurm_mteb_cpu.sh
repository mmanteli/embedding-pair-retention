#!/bin/bash
#SBATCH --job-name=mteb-api
#SBATCH --account=project_2022882
#SBATCH --partition=small
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G

# CPU counterpart of slurm_mteb.sh, for closed-weight (API) models: the embedding is done by the
# API, so no GPU is needed.
# Usage: sbatch slurm_mteb_cpu.sh <venv directory> <command ...>
# OPENAI_API_KEY / GEMINI_API_KEY are taken from the submitting environment (sbatch passes it on).

venv=$1
shift

echo "Running on cpu with venv ${venv}: $@"

module load python-pytorch/2.13
source "${venv}/bin/activate"
export HF_HOME=/scratch/project_2022882/amanda/hf_cache
mkdir -p "$HF_HOME"
# record the versions this job actually uses
python -c "import mteb, openai, google.genai; print('mteb', mteb.__version__, '| openai', openai.__version__, '| google-genai', google.genai.__version__)"

srun "$@"
