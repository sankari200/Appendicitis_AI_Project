import nibabel as nib
import numpy as np
import os


def min_max_normalize(image):
    """
    Min-Max normalization to [0, 1]
    """
    min_val = np.min(image)
    max_val = np.max(image)

    if max_val - min_val == 0:
        return image

    return (image - min_val) / (max_val - min_val)


def z_score_normalize(image):
    """
    Z-score normalization
    """
    mean = np.mean(image)
    std = np.std(image)

    if std == 0:
        return image

    return (image - mean) / std


def normalize_nifti(input_path, output_path, method="minmax"):
    """
    Normalize CT NIfTI volume.
    method: 'minmax' or 'zscore'
    """
    nii = nib.load(input_path)
    image = nii.get_fdata()
    affine = nii.affine

    if method == "minmax":
        norm_image = min_max_normalize(image)
    elif method == "zscore":
        norm_image = z_score_normalize(image)
    else:
        raise ValueError("Method must be 'minmax' or 'zscore'")

    norm_nii = nib.Nifti1Image(norm_image.astype(np.float32), affine)
    nib.save(norm_nii, output_path)

    print(f"[SUCCESS] Normalized CT saved at: {output_path}")
    print(f"Normalization method: {method}")
    print(f"Output range: {norm_image.min():.3f} → {norm_image.max():.3f}")


if __name__ == "__main__":
    input_nifti = "../dataset/processed/patient_001_resampled.nii.gz"
    output_nifti = "../dataset/processed/patient_001_normalized.nii.gz"

    normalize_nifti(input_nifti, output_nifti, method="minmax")
