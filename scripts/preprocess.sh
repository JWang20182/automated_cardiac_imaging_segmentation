#!/bin/bash
#SBATCH --job-name=nnunet_prep
#SBATCH --partition=markov_gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --exclude=classt21,classt22,classt25
#SBATCH --output=/user_name/results/prep_%j.log
#SBATCH --error=/user_name/results/prep_%j.err

echo "=== Preprocessing started: $(date) ==="
echo "=== Node: $(hostname) ==="

module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
source ~/.bashrc
conda activate 461proj

export nnUNet_raw="/user_name/data/nnUNet_raw"
export nnUNet_preprocessed="/user_name/data/nnUNet_preprocessed"
export nnUNet_results="/user_name/results/checkpoints"

nnUNetv2_plan_and_preprocess -d 27 --verify_dataset_integrity -c 2d -np 1

echo "=== Preprocessing done: $(date) ==="
