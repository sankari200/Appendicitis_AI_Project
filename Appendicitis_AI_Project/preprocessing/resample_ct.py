import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
import os


def resample_nifti(input_path, output_path, target_spacing=(1.0, 1.0, 1.0)):
    """
    Resample a NIfTI CT volume to target voxel spacing.
    """
    # Load NIfTI
    nii = nib.load(input_path)
    image = nii.get_fdata()
    affine = nii.affine

    # Get current spacing from affine
    current_spacing = (
        abs(affine[0, 0]),
        abs(affine[1, 1]),
        abs(affine[2, 2])
    )

    # Compute zoom factors
    zoom_factors = [
        current_spacing[i] / target_spacing[i] for i in range(3)
    ]

    # Resample image
    resampled_image = zoom(image, zoom_factors, order=1)

    # Create new affine
    new_affine = np.copy(affine)
    new_affine[0, 0] = target_spacing[0]
    new_affine[1, 1] = target_spacing[1]
    new_affine[2, 2] = target_spacing[2]

    # Save resampled image
    resampled_nii = nib.Nifti1Image(resampled_image, new_affine)
    nib.save(resampled_nii, output_path)

    print(f"[SUCCESS] Resampled CT saved at: {output_path}")
    print(f"Original spacing: {current_spacing}")
    print(f"Target spacing: {target_spacing}")
    print(f"New shape: {resampled_image.shape}")


if __name__ == "__main__":
    input_nifti = "../dataset/processed/patient_001.nii.gz"
    output_nifti = "../dataset/processed/patient_001_resampled.nii.gz"

    resample_nifti(input_nifti, output_nifti)
