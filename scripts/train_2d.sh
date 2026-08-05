#!/bin/bash
#SBATCH --job-name=nnunet_2d
#SBATCH --partition=markov_gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=6
#SBATCH --time=13-00:00:00
#SBATCH --output=/user_name/results/train_2d_%j.log
#SBATCH --error=/user_name/results/train_2d_%j.err

# ── Environment ──
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
source $(conda info --base)/etc/profile.d/conda.sh
conda activate 461proj

# ── Paths ──
export nnUNet_raw="/user_name/data/nnUNet_raw"
export nnUNet_preprocessed="/user_name/data/nnUNet_preprocessed"
export nnUNet_results="/user_name/results/checkpoints"

echo "=== Job started: $(date) ==="
echo "=== Node: $(hostname) ==="
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0))"

# ── Train all 5 folds ──
# Each fold trains for 1000 epochs by default
for FOLD in 0 1 2 3 4; do
    echo "=== Starting fold ${FOLD} at $(date) ==="
    nnUNetv2_train 27 2d ${FOLD} --npz
    echo "=== Fold ${FOLD} done at $(date) ==="
done

echo "=== All folds complete: $(date) ==="
