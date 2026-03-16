import nibabel as nib
import numpy as np


def extract_roi(image, roi_size=(128, 128, 64)):
    """
    Extract a center-based 3D ROI from CT volume
    """
    z, y, x = image.shape
    rz, ry, rx = roi_size

    cz, cy, cx = z // 2, y // 2, x // 2

    z1 = max(cz - rz // 2, 0)
    y1 = max(cy - ry // 2, 0)
    x1 = max(cx - rx // 2, 0)

    z2 = min(z1 + rz, z)
    y2 = min(y1 + ry, y)
    x2 = min(x1 + rx, x)

    roi = image[z1:z2, y1:y2, x1:x2]
    return roi


def extract_roi_nifti(input_path, output_path, roi_size=(128, 128, 64)):
    """
    Extract ROI from NIfTI CT volume
    """
    nii = nib.load(input_path)
    image = nii.get_fdata()
    affine = nii.affine

    roi_image = extract_roi(image, roi_size)

    roi_nii = nib.Nifti1Image(roi_image.astype(np.float32), affine)
    nib.save(roi_nii, output_path)

    print(f"[SUCCESS] ROI extracted")
    print(f"ROI size: {roi_image.shape}")
    print(f"Saved at: {output_path}")


if __name__ == "__main__":
    input_nifti = "../dataset/processed/patient_001_windowed.nii.gz"
    output_nifti = "../dataset/processed/patient_001_roi.nii.gz"

    extract_roi_nifti(input_nifti, output_nifti)
