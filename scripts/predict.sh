#!/bin/bash
#SBATCH --job-name=nnunet_pred
#SBATCH --partition=markov_gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --exclude=classt21,classt22,classt25
#SBATCH --time=02:00:00
#SBATCH --output=/user_name/results/pred_%j.log
#SBATCH --error=/user_name/results/pred_%j.err

module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
source ~/.bashrc
conda activate 461proj

export nnUNet_raw="/user_name/data/nnUNet_raw"
export nnUNet_preprocessed="/user_name/data/nnUNet_preprocessed"
export nnUNet_results="/user_name/results/checkpoints"

mkdir -p /user_name/results/predictions

nnUNetv2_predict -d 27 -i /user_name/data/nnUNet_raw/Dataset027_ACDC/imagesTs -o /user_name/results/predictions -f 0 1 2 3 4 -c 2d

echo "=== Prediction done: $(date) ==="
