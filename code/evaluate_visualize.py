import os
import re
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import csv
from medpy.metric.binary import dc, hd95

#  Paths 
MASKS_DIR   = "/user_name/data/ACDC/Masks"
IMAGES_DIR  = "/user_name/data/ACDC/Images"
PRED_DIR    = "/user_name/results/predictions"
METRICS_DIR = "/user_name/results/metrics"
FIGURES_DIR = "/user_name/results/figures"
os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

RV_LABEL  = 1
LV_LABEL  = 3

def get_patient_frames(images_dir):
    pattern = re.compile(r"patient(\d{3})_frame(\d+)\.nii\.gz")
    patient_frames = {}
    for fname in os.listdir(images_dir):
        m = pattern.match(fname)
        if m:
            pid   = int(m.group(1))
            frame = int(m.group(2))
            patient_frames.setdefault(pid, []).append(frame)
    for pid in patient_frames:
        patient_frames[pid].sort()
    return patient_frames

def compute_volume_ml(mask, voxel_spacing):
    voxel_vol_mm3 = np.prod(voxel_spacing)
    return np.sum(mask) * voxel_vol_mm3 / 1000.0

patient_frames = get_patient_frames(IMAGES_DIR)
results = []

#  Per-frame evaluation 
for pid in range(101, 151):
    frames = patient_frames.get(pid)
    if not frames or len(frames) < 2:
        print(f"Skipping patient {pid:03d}")
        continue

    ed_frame = frames[0]
    es_frame = frames[1]

    for phase, frame_num in [("ED", ed_frame), ("ES", es_frame)]:
        gt_path   = os.path.join(MASKS_DIR, f"patient{pid:03d}_frame{frame_num:02d}_gt.nii.gz")
        pred_path = os.path.join(PRED_DIR,  f"ACDC_{pid:03d}_{phase}.nii.gz")

        if not os.path.exists(gt_path) or not os.path.exists(pred_path):
            print(f"Missing files for patient {pid:03d} {phase}")
            continue

        gt_nib = nib.load(gt_path)
        pred_nib = nib.load(pred_path)
        gt_data = gt_nib.get_fdata().astype(np.uint8)
        pred_data = pred_nib.get_fdata().astype(np.uint8)
        voxel_spacing = gt_nib.header.get_zooms()[:3]

        row = {"patient": pid, "phase": phase}

        for label, name in [(RV_LABEL, "RV"), (LV_LABEL, "LV")]:
            gt_bin   = (gt_data == label)
            pred_bin = (pred_data == label)

            if gt_bin.sum() > 0 and pred_bin.sum() > 0:
                dice = dc(pred_bin, gt_bin)
                hd = hd95(pred_bin, gt_bin, voxelspacing=voxel_spacing)
            elif gt_bin.sum() == 0 and pred_bin.sum() == 0:
                dice, hd = 1.0, 0.0
            else:
                dice, hd = 0.0, float('nan')

            gt_vol = compute_volume_ml(gt_bin, voxel_spacing)
            pred_vol = compute_volume_ml(pred_bin, voxel_spacing)
            abs_err = abs(pred_vol - gt_vol)
            rel_err = (abs_err / gt_vol * 100) if gt_vol > 0 else float('nan')

            row[f"{name}_dice"] = dice
            row[f"{name}_hd95"] = hd
            row[f"{name}_gt_vol"] = gt_vol
            row[f"{name}_pred_vol"] = pred_vol
            row[f"{name}_abs_err"] = abs_err
            row[f"{name}_rel_err"] = rel_err

        results.append(row)
        print(f"patient{pid:03d} {phase} | "
              f"LV Dice={row['LV_dice']:.3f} RV Dice={row['RV_dice']:.3f} | "
              f"LV Vol GT={row['LV_gt_vol']:.1f} Pred={row['LV_pred_vol']:.1f} mL | "
              f"RV Vol GT={row['RV_gt_vol']:.1f} Pred={row['RV_pred_vol']:.1f} mL")

#  Compute EF per patient 
print("\n=== Ejection Fraction ===")
ef_results = []
for pid in range(101, 151):
    ed = next((r for r in results if r["patient"] == pid and r["phase"] == "ED"), None)
    es = next((r for r in results if r["patient"] == pid and r["phase"] == "ES"), None)
    if not ed or not es:
        continue

    ef_row = {"patient": pid}
    for name in ["LV", "RV"]:
        edv = ed[f"{name}_gt_vol"]
        esv = es[f"{name}_gt_vol"]
        ef_gt = (edv - esv) / edv * 100 if edv > 0 else float('nan')

        edv_pred = ed[f"{name}_pred_vol"]
        esv_pred = es[f"{name}_pred_vol"]
        ef_pred = (edv_pred - esv_pred) / edv_pred * 100 if edv_pred > 0 else float('nan')
        ef_err = abs(ef_pred - ef_gt)

        ef_row[f"{name}_EF_gt"] = round(ef_gt,   3)
        ef_row[f"{name}_EF_pred"] = round(ef_pred, 3)
        ef_row[f"{name}_EF_abs_err"] = round(ef_err,  3)

        print(f"patient{pid:03d} {name} | EF GT={ef_gt:.1f}% Pred={ef_pred:.1f}% AbsErr={ef_err:.1f}%")

    ef_results.append(ef_row)

#  Summary 
summary_rows = []
for name, phase in [("LV","ED"), ("LV","ES"), ("RV","ED"), ("RV","ES")]:
    subset = [r for r in results if r["phase"] == phase]
    dice_vals = [r[f"{name}_dice"]    for r in subset]
    hd_vals = [r[f"{name}_hd95"]   for r in subset if not np.isnan(r[f"{name}_hd95"])]
    abs_errs = [r[f"{name}_abs_err"] for r in subset]
    rel_errs = [r[f"{name}_rel_err"] for r in subset if not np.isnan(r[f"{name}_rel_err"])]
    ef_errs = [r[f"{name}_EF_abs_err"] for r in ef_results]

    print(f"\n{name} {phase}:")
    print(f"  Dice : {np.mean(dice_vals):.3f} ± {np.std(dice_vals):.3f}")
    print(f"  HD95 (mm) : {np.mean(hd_vals):.2f} ± {np.std(hd_vals):.2f}")
    print(f"  Vol AbsErr : {np.mean(abs_errs):.2f} ± {np.std(abs_errs):.2f} mL")
    print(f"  Vol RelErr : {np.mean(rel_errs):.2f} ± {np.std(rel_errs):.2f} %")

    summary_rows.append({
        "structure"           : f"{name}_{phase}",
        "Dice_mean"           : round(np.mean(dice_vals), 4),
        "Dice_std"            : round(np.std(dice_vals),  4),
        "HD95_mean_mm"        : round(np.mean(hd_vals),   4),
        "HD95_std_mm"         : round(np.std(hd_vals),    4),
        "Vol_AbsErr_mean_mL"  : round(np.mean(abs_errs),  4),
        "Vol_AbsErr_std_mL"   : round(np.std(abs_errs),   4),
        "Vol_RelErr_mean_pct" : round(np.mean(rel_errs),  4),
        "Vol_RelErr_std_pct"  : round(np.std(rel_errs),   4),
    })

#  Save CSVs 
# Per-frame
csv_path = os.path.join(METRICS_DIR, "evaluation_results.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)
print(f"\nPer-frame results saved to {csv_path}")

# EF — one row per patient
ef_csv_path = os.path.join(METRICS_DIR, "ejection_fraction.csv")
with open(ef_csv_path, "w", newline="") as f:
    fieldnames = ["patient",
                  "LV_EF_gt", "LV_EF_pred", "LV_EF_abs_err",
                  "RV_EF_gt", "RV_EF_pred", "RV_EF_abs_err"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(ef_results)
print(f"EF results saved to {ef_csv_path}")

# Summary
summary_csv_path = os.path.join(METRICS_DIR, "summary.csv")
with open(summary_csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    writer.writeheader()
    writer.writerows(summary_rows)
print(f"Summary saved to {summary_csv_path}")

# PLOTS
lv_dice  = [r["LV_dice"]    for r in results]
rv_dice  = [r["RV_dice"]    for r in results]
lv_hd    = [r["LV_hd95"]   for r in results if not np.isnan(r["LV_hd95"])]
rv_hd    = [r["RV_hd95"]   for r in results if not np.isnan(r["RV_hd95"])]
lv_abs   = [r["LV_abs_err"] for r in results]
rv_abs   = [r["RV_abs_err"] for r in results]
lv_rel   = [r["LV_rel_err"] for r in results if not np.isnan(r["LV_rel_err"])]
rv_rel   = [r["RV_rel_err"] for r in results if not np.isnan(r["RV_rel_err"])]
lv_gt    = [r["LV_gt_vol"]   for r in results]
lv_pred  = [r["LV_pred_vol"] for r in results]
rv_gt    = [r["RV_gt_vol"]   for r in results]
rv_pred  = [r["RV_pred_vol"] for r in results]
lv_ef_gt   = [r["LV_EF_gt"]      for r in ef_results]
lv_ef_pred = [r["LV_EF_pred"]    for r in ef_results]
lv_ef_err  = [r["LV_EF_abs_err"] for r in ef_results]
rv_ef_gt   = [r["RV_EF_gt"]      for r in ef_results]
rv_ef_pred = [r["RV_EF_pred"]    for r in ef_results]
rv_ef_err  = [r["RV_EF_abs_err"] for r in ef_results]
patient_ids = [r["patient"] for r in ef_results]

#  Separate data for plotting 
lv_ed_dice = [r["LV_dice"] for r in results if r["phase"] == "ED"]
lv_es_dice = [r["LV_dice"] for r in results if r["phase"] == "ES"]
rv_ed_dice = [r["RV_dice"] for r in results if r["phase"] == "ED"]
rv_es_dice = [r["RV_dice"] for r in results if r["phase"] == "ES"]

lv_ed_hd = [r["LV_hd95"] for r in results if r["phase"] == "ED" and not np.isnan(r["LV_hd95"])]
lv_es_hd = [r["LV_hd95"] for r in results if r["phase"] == "ES" and not np.isnan(r["LV_hd95"])]
rv_ed_hd = [r["RV_hd95"] for r in results if r["phase"] == "ED" and not np.isnan(r["RV_hd95"])]
rv_es_hd = [r["RV_hd95"] for r in results if r["phase"] == "ES" and not np.isnan(r["RV_hd95"])]

#  Plot 1: Dice + HD95 (2x2 subplots each) 
# Dice: 2 rows (LV top, RV bottom) x 2 cols (ED left, ES right)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

dice_configs = [
    (axes[0,0], lv_ed_dice, "LV ED", "blue"),
    (axes[0,1], lv_es_dice, "LV ES", "blue"),
    (axes[1,0], rv_ed_dice, "RV ED", "orange"),
    (axes[1,1], rv_es_dice, "RV ES", "orange"),
]

for ax, data, title, color in dice_configs:
    bp = ax.boxplot(data, patch_artist=True, tick_labels=[title],
                    boxprops=dict(facecolor=color, alpha=0.5),
                    medianprops=dict(color='black', linewidth=2),
                    whiskerprops=dict(linewidth=1.5),
                    capprops=dict(linewidth=1.5))
    ax.set_ylabel("Dice Score")
    ax.set_title(f"{title} Dice")
    ax.set_ylim(0.5, 1.0)
    ax.axhline(np.mean(data), color=color, linestyle='--',
               linewidth=1.5, label=f"Mean={np.mean(data):.3f}")
    ax.legend(fontsize=9)

plt.suptitle("Dice Score Distribution", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "dice_distribution.png"), dpi=150, bbox_inches="tight")
print("Saved dice_distribution.png")

# HD95: 2 rows (LV top, RV bottom) x 2 cols (ED left, ES right)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

hd_configs = [
    (axes[0,0], lv_ed_hd, "LV ED", "blue"),
    (axes[0,1], lv_es_hd, "LV ES", "blue"),
    (axes[1,0], rv_ed_hd, "RV ED", "orange"),
    (axes[1,1], rv_es_hd, "RV ES", "orange"),
]

for ax, data, title, color in hd_configs:
    bp = ax.boxplot(data, patch_artist=True, tick_labels=[title],
                    boxprops=dict(facecolor=color, alpha=0.5),
                    medianprops=dict(color='black', linewidth=2),
                    whiskerprops=dict(linewidth=1.5),
                    capprops=dict(linewidth=1.5))
    ax.set_ylabel("HD95 (mm)")
    ax.set_title(f"{title} HD95")
    ax.axhline(np.mean(data), color=color, linestyle='--',
               linewidth=1.5, label=f"Mean={np.mean(data):.2f}mm")
    ax.legend(fontsize=9)

plt.suptitle("HD95 Distribution", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "hd95_distribution.png"), dpi=150, bbox_inches="tight")
print("Saved hd95_distribution.png")

#  Plot 2: Volume Correlation (2x2) 
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

configs = [
    (axes[0,0], lv_ed, "LV_gt_vol", "LV_pred_vol", "LV ED", "blue"),
    (axes[0,1], lv_es, "LV_gt_vol", "LV_pred_vol", "LV ES", "blue"),
    (axes[1,0], rv_ed, "RV_gt_vol", "RV_pred_vol", "RV ED", "orange"),
    (axes[1,1], rv_es, "RV_gt_vol", "RV_pred_vol", "RV ES", "orange"),
]

for ax, data, gt_key, pred_key, title, color in configs:
    gt   = [r[gt_key]   for r in data]
    pred = [r[pred_key] for r in data]
    ax.scatter(gt, pred, alpha=0.7, color=color, edgecolors='k', linewidths=0.3)
    lims = [min(gt + pred) - 5, max(gt + pred) + 5]
    ax.plot(lims, lims, 'k--', label="Perfect prediction")
    ax.set_xlabel("Ground Truth Volume (mL)")
    ax.set_ylabel("Predicted Volume (mL)")
    ax.set_title(f"{title} Volume Correlation")
    ax.legend()

plt.suptitle("Ventricular Volume: Ground Truth vs Predicted", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "volume_correlation.png"), dpi=150, bbox_inches="tight")
print("Saved volume_correlation.png")

#  Plot 3: Volume Errors (2x4) AbsErr and RelErr vs GT volume 
fig, axes = plt.subplots(2, 4, figsize=(20, 10))

error_configs = [
    (lv_ed, "LV_gt_vol", "LV_abs_err", "LV_rel_err", "LV ED", "blue"),
    (lv_es, "LV_gt_vol", "LV_abs_err", "LV_rel_err", "LV ES", "blue"),
    (rv_ed, "RV_gt_vol", "RV_abs_err", "RV_rel_err", "RV ED", "orange"),
    (rv_es, "RV_gt_vol", "RV_abs_err", "RV_rel_err", "RV ES", "orange"),
]

for col, (data, gt_key, abs_key, rel_key, title, color) in enumerate(error_configs):
    gt_vols  = np.array([r[gt_key]  for r in data])
    abs_errs = np.array([r[abs_key] for r in data])
    rel_errs = np.array([r[rel_key] for r in data
                         if not np.isnan(r[rel_key])])
    gt_vols_rel = np.array([r[gt_key] for r in data
                            if not np.isnan(r[rel_key])])

    # Row 0: Absolute error vs GT volume
    axes[0, col].scatter(gt_vols, abs_errs, alpha=0.7, color=color,
                         edgecolors='k', linewidths=0.3)
    # Trendline
    z = np.polyfit(gt_vols, abs_errs, 1)
    p = np.poly1d(z)
    x_line = np.linspace(gt_vols.min(), gt_vols.max(), 100)
    axes[0, col].plot(x_line, p(x_line), '--', color='red', linewidth=1.5,
                      label=f"Trend: y={z[0]:.2f}x+{z[1]:.1f}")
    axes[0, col].set_xlabel("GT Volume (mL)")
    axes[0, col].set_ylabel("Absolute Error (mL)")
    axes[0, col].set_title(f"{title} Abs Error vs GT Vol")
    axes[0, col].legend(fontsize=8)

    # Row 1: Relative error vs GT volume
    axes[1, col].scatter(gt_vols_rel, rel_errs, alpha=0.7, color=color,
                         edgecolors='k', linewidths=0.3)
    # Trendline
    z2 = np.polyfit(gt_vols_rel, rel_errs, 1)
    p2 = np.poly1d(z2)
    x_line2 = np.linspace(gt_vols_rel.min(), gt_vols_rel.max(), 100)
    axes[1, col].plot(x_line2, p2(x_line2), '--', color='red', linewidth=1.5,
                      label=f"Trend: y={z2[0]:.2f}x+{z2[1]:.1f}")
    axes[1, col].set_xlabel("GT Volume (mL)")
    axes[1, col].set_ylabel("Relative Error (%)")
    axes[1, col].set_title(f"{title} Rel Error vs GT Vol")
    axes[1, col].legend(fontsize=8)

plt.suptitle("Volume Errors vs Ground Truth Volume", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "volume_errors.png"), dpi=150, bbox_inches="tight")
print("Saved volume_errors.png")

#  Plot 4: EF GT vs Pred scatter + AbsError per patient 
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# LV EF scatter
axes[0,0].scatter(lv_ef_gt, lv_ef_pred, color="blue", alpha=0.7, edgecolors='k', linewidths=0.3)
lims = [min(lv_ef_gt+lv_ef_pred)-5, max(lv_ef_gt+lv_ef_pred)+5]
axes[0,0].plot(lims, lims, 'k--', label="Perfect prediction")
axes[0,0].set_xlabel("GT EF (%)")
axes[0,0].set_ylabel("Predicted EF (%)")
axes[0,0].set_title("LV Ejection Fraction: GT vs Predicted")
axes[0,0].legend()

# RV EF scatter
axes[0,1].scatter(rv_ef_gt, rv_ef_pred, color="orange", alpha=0.7, edgecolors='k', linewidths=0.3)
lims = [min(rv_ef_gt+rv_ef_pred)-5, max(rv_ef_gt+rv_ef_pred)+5]
axes[0,1].plot(lims, lims, 'k--', label="Perfect prediction")
axes[0,1].set_xlabel("GT EF (%)")
axes[0,1].set_ylabel("Predicted EF (%)")
axes[0,1].set_title("RV Ejection Fraction: GT vs Predicted")
axes[0,1].legend()

# LV EF abs error per patient
axes[1,0].bar(x, lv_ef_err, color="steelblue", alpha=0.8)
axes[1,0].axhline(np.mean(lv_ef_err), color='red', linestyle='--', label=f'Mean={np.mean(lv_ef_err):.2f}%')
axes[1,0].set_title("LV EF Absolute Error per Patient")
axes[1,0].set_xlabel("Patient ID")
axes[1,0].set_ylabel("Absolute Error (%)")
axes[1,0].set_xticks(x)
axes[1,0].set_xticklabels(patient_ids, rotation=90, fontsize=7)
axes[1,0].legend()

# RV EF abs error per patient
axes[1,1].bar(x, rv_ef_err, color="darkorange", alpha=0.8)
axes[1,1].axhline(np.mean(rv_ef_err), color='red', linestyle='--', label=f'Mean={np.mean(rv_ef_err):.2f}%')
axes[1,1].set_title("RV EF Absolute Error per Patient")
axes[1,1].set_xlabel("Patient ID")
axes[1,1].set_ylabel("Absolute Error (%)")
axes[1,1].set_xticks(x)
axes[1,1].set_xticklabels(patient_ids, rotation=90, fontsize=7)
axes[1,1].legend()

plt.suptitle("Ejection Fraction Results", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "ejection_fraction.png"), dpi=150, bbox_inches="tight")
print("Saved ejection_fraction.png")

print(f"\nAll figures saved to {FIGURES_DIR}")