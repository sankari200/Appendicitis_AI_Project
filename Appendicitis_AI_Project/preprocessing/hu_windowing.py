import nibabel as nib
import numpy as np


def apply_hu_window(image, window_center=40, window_width=400):
    """
    Apply HU windowing to CT image
    """
    lower = window_center - (window_width / 2)
    upper = window_center + (window_width / 2)

    windowed = np.clip(image, lower, upper)
    return windowed


def hu_window_nifti(input_path, output_path, window_center=40, window_width=400):
    """
    Apply HU windowing to a NIfTI CT volume
    """
    nii = nib.load(input_path)
    image = nii.get_fdata()
    affine = nii.affine

    windowed_image = apply_hu_window(image, window_center, window_width)

    windowed_nii = nib.Nifti1Image(windowed_image.astype(np.float32), affine)
    nib.save(windowed_nii, output_path)

    print(f"[SUCCESS] HU windowing applied")
    print(f"Window Center: {window_center}, Window Width: {window_width}")
    print(f"Saved at: {output_path}")


if __name__ == "__main__":
    input_nifti = "../dataset/processed/patient_001_resampled.nii.gz"
    output_nifti = "../dataset/processed/patient_001_windowed.nii.gz"

    hu_window_nifti(input_nifti, output_nifti)
