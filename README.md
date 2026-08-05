# Deep Learning for Cardiac Imaging: Automated Ventricular Segmentation and Ejection Fraction Estimation (ACDC Dataset)

This repository contains an end-to-end deep learning pipeline for automated **2D MRI cadiac ventricularsegmentation** using the **nnU-Net v2** framework.

The target dataset is the **Automated Cardiac Diagnosis Challenge (ACDC)** dataset, with the goal of segmenting two cardiac structures: Left Ventricle (LV) and Right Ventricle (RV). The project also requires to calculate ventricular volume, and compute ejection fraction (EF)

The project covers the complete deep learning workflow, including:

- Data acquisition
- Data preprocessing
- 5-fold cross-validation training
- Ensemble test set inference
- Quantitative clinical evaluation (Dice score, HD95, Ejection Fraction)
- Slice-by-slice 3D visualization and failure mode analysis



# Repository Structure

```text
.
├── code/
│   ├── evaluate_visualize.py   # Computes Dice, HD95, EF metrics and 
│   └── animation.py            # Generates slice-by-slice failure mode 
│
├── scripts/
│   ├── load_dataset.sh            # Downloads ACDC dataset from Hugging Face
│   ├── preprocess.sh            # Dataset preprocessing and fingerprint 
│   ├── train_2d.sh              # 5-fold cross-validation training script
│   └── predict.sh               # Test inference and ensemble prediction
│
├── results/
│   ├── evaluation_results.xlsx       # Quantitative evaluation metrics
│   ├── summary.csv                   # Summary performance statistics
│   ├── ejection_fraction.csv         # Predicted and reference EF measurements
│   ├── dice_distribution.png         # Dice score distribution plot
│   ├── hd95_distribution.png         # HD95 distribution plot
│   ├── ejection_fraction.png         # Ejection fraction agreement visualization
│   ├── volume_correlation.png        # Segmentation volume correlation plot
│   ├── volume_errors.png             # Volume error analysis plot
│   ├── segmentation_comparison_ED.png # Example end-diastolic segmentation comparison
│   └── segmentation_comparison_ES.png # Example end-systolic segmentation comparison
│
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```



# System Requirements & Environment Setup

## 1. HPC Environment

This project is configured to run on the **CWRU Markov Cluster**:


## 2. Environment Variables Setup

nnU-Net requires three environment variables specifying the working directories.

Add the following lines to the `~/.bashrc` file and adjust paths according to the user allocation:

```bash
export USER_DIR="/user_name"

export nnUNet_raw="${USER_DIR}/nnUNet_raw"
export nnUNet_preprocessed="${USER_DIR}/nnUNet_preprocessed"
export nnUNet_results="${USER_DIR}/nnUNet_results"
```

Reload the shell profile:

```bash
source ~/.bashrc
```



## 3. Installation

Activate the virtual environment or Conda environment and install dependencies:

```bash
pip install -r requirements.txt
```



# Execution Pipeline

## Step 1: Data Acquisition

Download the raw ACDC dataset from Hugging Face:

```bash
# Allocate an interactive node session
srun -A course_name -p markov_cpu --pty bash

# Download dataset
chmod +x scripts/load_dataset.sh
./scripts/load_dataset.sh
```



## Step 2: Planning and Preprocessing

Run dataset integrity checks, fingerprint extraction, and standard 2D preprocessing using scripts/preprocess.sh.


## Step 3: Model Training (5-Fold Cross-Validation)

Train the 2D nnU-Net model using 5-fold cross-validation using scripts/train_2d.sh.


## Step 4: Inference and Ensemble Prediction

Generate predictions using ensemble inference across all trained folds using scripts/predict.sh.


# Evaluation & Visualization

## Quantitative Performance Metrics

The evaluation pipeline (code/evaluate_visualize.py) calculates:

- Dice Similarity Coefficient (DSC)
- 95th percentile Hausdorff Distance (HD95)
- Segmentation volume error correlations
- Ejection Fraction (EF) agreement


## Failure Mode Animations

Generate slice-by-slice `.mp4` animations comparing ground truth masks and model predictions for failure case analysis using code/animation.py.


# Key Findings & Performance Summary
 - High Segmentation Accuracy: Reached mean Dice scores of 0.968 (LV ED), 0.929 (LV ES), 0.943 (RV ED), and 0.895 (RV ES) across 50 test patients.  
 - Boundary Precision: Achieved low 95th Percentile Hausdorff Distances (LV ED: 2.19 mm; RV ED: 3.29 mm), though apical/basal slice ambiguities drove mean HD95 above the median.  
 - Ventricular Volume Estimation: Derived volumes correlated strongly with ground truth; mean absolute volume errors remained low across phases (4.62–8.52 mL).  
 - Clinical Ejection Fraction (EF) Accuracy: Predicted EF yielded low mean absolute errors of 2.31% for LV and 5.02% for RV, demonstrating strong clinical applicability.  
 - Failure Modes: Main errors occurred at contracted ES states and extreme basal/apical slices due to lack of 3D inter-slice context in 2D processing

# Notes

This project was completed as part of a biomedical imaging processing and analysis coursework  and is shared here as a portfolio example of:
 - Automated biomedical image segmentation using deep learning (nnU-Net v2)  
 - High-Performance Computing (HPC) workload orchestration via SLURM scripts  
 - Quantitative clinical metric evaluation (Dice, HD95, Ejection Fraction correlation)
 - Qualitative error analysis via slice-by-slice 3D animated visualization

# Citation & Acknowledgments

## nnU-Net v2 Framework

Isensee et al.  
*nnu-net: Self-adapting framework for u-net-based medical image segmentation.*  
**Nature Methods**, 2021.

## ACDC Challenge Dataset

Bernard et al.  
*Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis.*  
**IEEE Transactions on Medical Imaging**, 2018.