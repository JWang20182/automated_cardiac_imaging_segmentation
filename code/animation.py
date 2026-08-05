
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import os


MASKS_DIR   = "/user_name/data/ACDC/Masks"
IMAGES_DIR  = "/user_name/data/ACDC/Images"
PRED_DIR    = "/user_name/results/predictions"
FIGURES_DIR = "/user_name/results/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)
def create_segmentation_movie(img_path, gt_path, pred_path, output_name="patient_movie.mp4"):
    # Load data
    img = nib.load(img_path).get_fdata()
    gt  = nib.load(gt_path).get_fdata().astype(np.uint8)
    pred = nib.load(pred_path).get_fdata().astype(np.uint8)
    
    # Normalize image for display
    img = (img - np.min(img)) / (np.max(img) - np.min(img))
    num_slices = img.shape[2]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    plt.subplots_adjust(wspace=0.1)

    def update(i):
        for ax in axes: ax.clear()
        
        # Helper to create RGB overlays
        def get_rgb_mask(data_slice):
            mask_rgb = np.zeros((*data_slice.shape, 3))
            mask_rgb[data_slice == 1] = [1, 0, 0] # RV = Red
            mask_rgb[data_slice == 2] = [0, 1, 0] # Myocardium = Green
            mask_rgb[data_slice == 3] = [0, 0, 1] # LV = Blue
            return mask_rgb

        # 1. Ground Truth
        axes[0].imshow(img[:,:,i], cmap='gray')
        axes[0].imshow(get_rgb_mask(gt[:,:,i]), alpha=0.4)
        axes[0].set_title(f"Ground Truth - Slice {i}")
        
        # 2. Prediction
        axes[1].imshow(img[:,:,i], cmap='gray')
        axes[1].imshow(get_rgb_mask(pred[:,:,i]), alpha=0.4)
        axes[1].set_title(f"nnU-Net Prediction")
        
        # 3. Error Map (Yellow = Correct, Magenta = Error)
        # Error is defined as any pixel where GT exists but Pred is wrong, 
        # OR Pred exists where it shouldn't.
        error_map = np.zeros((*img.shape[:2], 3))
        
        # Logic: 
        # Correct: GT and Pred both > 0 AND they match labels
        correct = (gt[:,:,i] > 0) & (gt[:,:,i] == pred[:,:,i])
        # Error: Any labeled pixel (GT or Pred) that isn't 'correct'
        error = ((gt[:,:,i] > 0) | (pred[:,:,i] > 0)) & ~correct
        
        error_map[correct] = [1, 1, 0] # Yellow
        error_map[error]   = [1, 0, 1] # Magenta
        
        axes[2].imshow(img[:,:,i], cmap='gray')
        axes[2].imshow(error_map, alpha=0.5)
        axes[2].set_title("Error Map (Yellow=Match, Magenta=Error)")
        
        for ax in axes:
            ax.axis('off')

    anim = FuncAnimation(fig, update, frames=num_slices, interval=250)
    
    # Use absolute path for saving
    writer = FFMpegWriter(fps=4, bitrate=2000)
    anim.save(output_name, writer=writer)
    plt.close()
    print(f"Movie successfully saved to: {output_name}")

# List of patients and their specific frame numbers and stages
tasks = [
    (104, "ED", 1)
    (110, "ED", 1),
    (114, "ES", 11),
    (118, "ES", 10),
    (120, "ES", 8),
    (123, "ES", 11),
    (131, "ES", 9),
    (138, "ES", 10),
    (140, "ES", 9),
    (142, "ES", 12),
]

for pid, stage, frame_num in tasks:
    # 1. Construct paths dynamically
    img_p  = os.path.join(IMAGES_DIR, f"patient{pid:03d}_frame{frame_num:02d}.nii.gz")
    gt_p   = os.path.join(MASKS_DIR,  f"patient{pid:03d}_frame{frame_num:02d}_gt.nii.gz")
    pred_p = os.path.join(PRED_DIR,   f"ACDC_{pid:03d}_{stage}.nii.gz")
    
    # 2. Check if files exist to avoid crashing the whole batch
    if not (os.path.exists(img_p) and os.path.exists(gt_p) and os.path.exists(pred_p)):
        print(f"Skipping Patient {pid} {stage}: Files missing.")
        continue
        
    # 3. Call the function with the correct 5 arguments
    print(f"Processing Patient {pid} ({stage})...")
    create_segmentation_movie(pid, stage, img_p, gt_p, pred_p)
