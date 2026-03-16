import os
from PIL import Image
import numpy as np
import cv2

def analyze_image(img_path):
    img = Image.open(img_path).convert("L")
    arr = np.array(img)
    
    mean_intensity = arr.mean()
    std_intensity = arr.std()
    edges = cv2.Canny(arr, 50, 150)
    edge_density = edges.mean()
    contrast = np.max(arr) - np.min(arr)
    variance = np.var(arr)
    laplacian = cv2.Laplacian(arr.astype(np.float32), cv2.CV_32F)
    laplacian_mean = np.abs(laplacian).mean()
    
    return {
        'mean': mean_intensity,
        'std': std_intensity,
        'edge': edge_density,
        'contrast': contrast,
        'variance': variance,
        'laplacian': laplacian_mean
    }

# Analyze normal images
normal_dir = r"c:\Appendicitis_AI_Project\dataset\processed\train\normal"
appendicitis_dir = r"c:\Appendicitis_AI_Project\dataset\processed\train\appendicitis"

print("=" * 60)
print("ANALYZING NORMAL IMAGES")
print("=" * 60)

normal_stats = []
for fname in os.listdir(normal_dir)[:5]:
    if fname.endswith(('.png', '.jpg', '.jpeg')):
        fpath = os.path.join(normal_dir, fname)
        stats = analyze_image(fpath)
        normal_stats.append(stats)
        print(f"\n{fname}")
        print(f"  Mean Intensity: {stats['mean']:.2f}")
        print(f"  Std Intensity: {stats['std']:.2f}")
        print(f"  Edge Density: {stats['edge']:.4f}")
        print(f"  Contrast: {stats['contrast']:.2f}")
        print(f"  Variance: {stats['variance']:.2f}")
        print(f"  Laplacian: {stats['laplacian']:.2f}")

print("\n" + "=" * 60)
print("ANALYZING APPENDICITIS IMAGES")
print("=" * 60)

appendicitis_stats = []
for fname in os.listdir(appendicitis_dir)[:5]:
    if fname.endswith(('.png', '.jpg', '.jpeg')):
        fpath = os.path.join(appendicitis_dir, fname)
        stats = analyze_image(fpath)
        appendicitis_stats.append(stats)
        print(f"\n{fname}")
        print(f"  Mean Intensity: {stats['mean']:.2f}")
        print(f"  Std Intensity: {stats['std']:.2f}")
        print(f"  Edge Density: {stats['edge']:.4f}")
        print(f"  Contrast: {stats['contrast']:.2f}")
        print(f"  Variance: {stats['variance']:.2f}")
        print(f"  Laplacian: {stats['laplacian']:.2f}")

# Summary statistics
if normal_stats:
    print("\n" + "=" * 60)
    print("NORMAL IMAGES - AVERAGE STATISTICS")
    print("=" * 60)
    for key in ['mean', 'std', 'edge', 'contrast', 'variance', 'laplacian']:
        avg = np.mean([s[key] for s in normal_stats])
        print(f"  {key.upper()}: {avg:.2f}")

if appendicitis_stats:
    print("\n" + "=" * 60)
    print("APPENDICITIS IMAGES - AVERAGE STATISTICS")
    print("=" * 60)
    for key in ['mean', 'std', 'edge', 'contrast', 'variance', 'laplacian']:
        avg = np.mean([s[key] for s in appendicitis_stats])
        print(f"  {key.upper()}: {avg:.2f}")
