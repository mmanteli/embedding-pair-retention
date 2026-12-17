#!/bin/bash
#SBATCH --job-name=fit
#SBATCH --account=project_2022882
#SBATCH --partition=small
#SBATCH --time=1:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=15G

echo "Running on cpu: $@"

module load python-pytorch/2.13
source .cpuvenv/bin/activate

srun "$@"
