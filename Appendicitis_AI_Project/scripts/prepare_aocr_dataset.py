import os
import nibabel as nib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ================= PATHS =================
BASE_DIR = "../dataset/aocr2024"

# IMPORTANT: actual folder with NIfTI files
NIFTI_DIR = os.path.join(BASE_DIR, "TrainValid_Image", "1_Train,Valid_Image")

LABEL_FILE = os.path.join(BASE_DIR, "TrainValid_ground_truth.csv")
SPLIT_FILE = os.path.join(BASE_DIR, "TrainValid_split.csv")

OUTPUT_DIR = "../dataset/processed"
IMG_SIZE = 224
MAX_SLICES = 20   # per scan (for speed)

# ================= CREATE OUTPUT DIRS =================
for split in ["train", "val"]:
    for cls in ["appendicitis", "normal"]:
        os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)

# ================= LOAD CSV FILES =================
labels_df = pd.read_csv(LABEL_FILE)
split_df = pd.read_csv(SPLIT_FILE)

# column normalization
labels_df.columns = labels_df.columns.str.strip().str.lower()
split_df.columns = split_df.columns.str.strip().str.lower()

# ================= MERGE LABEL + SPLIT =================
df = labels_df.merge(split_df, on="id")

print("Total records:", len(df))

# ================= PROCESS EACH SCAN =================
for _, row in df.iterrows():
    scan_id = row["id"]
    label = row["label"]
    split = "train" if row["group"].lower() == "train" else "val"

    class_name = "appendicitis" if label == 1 else "normal"

    nii_path = os.path.join(NIFTI_DIR, f"{scan_id}.nii.gz")

    if not os.path.exists(nii_path):
        print(f"❌ Missing NIfTI file: {scan_id}")
        continue

    # Load NIfTI
    nii = nib.load(nii_path)
    volume = nii.get_fdata()

    # Select central slices
    z_mid = volume.shape[2] // 2
    slices = range(
        max(0, z_mid - MAX_SLICES // 2),
        min(volume.shape[2], z_mid + MAX_SLICES // 2)
    )

    for i, z in enumerate(slices):
        slice_img = volume[:, :, z]

        # Normalize
        slice_img = (slice_img - slice_img.min()) / (slice_img.max() - slice_img.min() + 1e-6)

        save_path = os.path.join(
            OUTPUT_DIR, split, class_name, f"{scan_id}_{i}.png"
        )

        plt.imsave(save_path, slice_img, cmap="gray")

    print(f"✔ {scan_id} → {split}/{class_name}")

print("\n🎉 AOCR TrainValid dataset prepared successfully!")
