#!/bin/bash
#SBATCH --job-name=embed
#SBATCH --account=project_2022882
#SBATCH --partition=gpumedium
#SBATCH --time=02:40:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 --cpus-per-task=1  # The product should be 72 if requesting 1 GPU per node
#SBATCH --mem-per-cpu=1G
#SBATCH --gres=gpu:gh200:1  # Corresponds to 1 GPU per node

echo "Running on gpu: $@"

module load python-pytorch/2.13
source .gpuvenv/bin/activate
# some models require tranformers 4.48
#source .gpuvenv_tf4/bin/activate


srun "$@"
