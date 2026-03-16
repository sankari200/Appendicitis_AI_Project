# Appendicitis Detection System - Automated Clinical Report Generator

## Project Overview

This is a **refactored, academic-focused** implementation of an AI system for detecting acute appendicitis from contrast-enhanced CT images. The system has been **completely decoupled from web frontend** and now operates as a **standalone clinical report generator**.

### Key Refactoring Changes

1. ✅ **ML Pipeline Decoupled**: All machine learning logic moved to standalone `inference/` module
2. ✅ **No Web Dependencies**: Removed Flask/Streamlit/Django dependencies for core functionality
3. ✅ **Automated Report Generation**: Outputs professionally formatted PDF/text clinical reports
4. ✅ **Explainability**: Transparent feature importance analysis
5. ✅ **Risk Stratification**: Rule-based clinical risk assessment (Low/Moderate/High)
6. ✅ **CLI Interface**: Simple command-line interface for academic presentation

---

## Project Structure

```
Appendicitis_AI_Project/
├── inference/                    # Standalone ML inference pipeline
│   ├── __init__.py
│   ├── pipeline.py              # Main inference pipeline (preprocessing → prediction)
│   ├── risk_stratification.py   # Clinical risk stratification
│   └── explainability.py        # Feature importance analysis
│
├── reports/                      # Clinical report generation
│   ├── __init__.py
│   └── report_generator.py      # PDF/text report generation
│
├── classifier/                   # Model architecture (unchanged)
│   ├── model.py                 # CNN architecture
│   └── ...
│
├── preprocessing/                # Medical image preprocessing (unchanged)
│   ├── dicom_to_nifti.py
│   ├── hu_windowing.py
│   └── ...
│
├── models/                       # Trained model storage
│   └── appendicitis_cnn.pth     # (Place trained model here)
│
├── generate_report.py            # Main CLI entry point ⭐
│
└── README_REFACTORED.md          # This file
```

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (optional, for faster inference)

### Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Place trained model** (if available):
   ```bash
   # Copy your trained model to:
   models/appendicitis_cnn.pth
   ```
   
   *Note: If model is not available, system will use rule-based fallback inference.*

3. **Install PDF generation library** (optional, for PDF reports):
   ```bash
   pip install reportlab
   ```
   
   *Note: If reportlab is not installed, reports will be generated as text files.*

---

## Usage

### Basic Usage

Generate a clinical report from a CT image:

```bash
python generate_report.py <path_to_ct_image>
```

### Examples

```bash
# PNG/JPG image
python generate_report.py dataset/processed/test/appendicitis/image_001.png

# DICOM file
python generate_report.py patient_data/scan.dcm

# NIFTI file
python generate_report.py patient_data/scan.nii.gz

# With custom model
python generate_report.py --model models/custom_model.pth image.png

# Specify output directory
python generate_report.py --output-dir reports/2024 image.png

# Force CPU inference
python generate_report.py --device cpu image.png
```

### Command-Line Options

```
positional arguments:
  image_path            Path to CT scan image (PNG, JPG, DICOM, NIFTI)

optional arguments:
  --model MODEL         Path to trained model file (uses default if not specified)
  --output-dir DIR      Directory to save reports (default: reports/)
  --device {cpu,cuda}   Device for inference (auto-detects if not specified)
```

---

## System Workflow

```
CT Image Input
    ↓
[Preprocessing]
    ↓
[Feature Extraction]
    ↓
[Model Inference]
    ↓
[Risk Stratification]
    ↓
[Explainability Analysis]
    ↓
[Report Generation]
    ↓
PDF/Text Report Output
```

### Detailed Pipeline

1. **Preprocessing**: Image normalization, resizing, grayscale conversion
2. **Feature Extraction**: 6 key features (intensity, texture, edges, etc.)
3. **Model Inference**: CNN-based classification → Normal/Appendicitis
4. **Risk Stratification**: 
   - Low Risk: < 0.30 probability
   - Moderate Risk: 0.30 - 0.70 probability
   - High Risk: > 0.70 probability (Urgent)
5. **Explainability**: Top 3 contributing features with explanations
6. **Report Generation**: Automated clinical report with all findings

---

## Clinical Report Contents

Each generated report includes:

1. **Case Information**
   - Auto-generated Case ID (format: APP-YYYYMMDD-XXXXXXXX)
   - Timestamp
   - Source image filename

2. **Model Prediction**
   - Binary diagnosis (Normal / Appendicitis)
   - Confidence score (0-100%)
   - Appendicitis probability

3. **Clinical Risk Assessment**
   - Risk Level (Low/Moderate/High)
   - Urgency (Routine/Priority/Urgent)
   - Clinical description
   - Recommendation

4. **Key Contributing Features**
   - Top 3 features influencing prediction
   - Feature values and contributions
   - Human-readable explanations

5. **Clinical Disclaimer**
   - Decision support only
   - Not a replacement for professional diagnosis

---

## Risk Stratification Logic

The system uses **transparent, rule-based risk stratification**:

| Probability Range | Risk Level | Urgency | Description |
|------------------|------------|---------|-------------|
| < 0.30 | Low Risk | Routine | Low probability of appendicitis |
| 0.30 - 0.70 | Moderate Risk | Priority | Moderate probability, further evaluation recommended |
| > 0.70 | High Risk | Urgent | High probability, immediate clinical evaluation recommended |

This stratification is **explainable and reproducible** for academic evaluation.

---

## Explainability Features

The system identifies the **top 3 contributing features** for each prediction:

1. **Mean Intensity**: Average pixel intensity (normal: 75-95, appendicitis: 45-70)
2. **Laplacian Variance**: Texture variation/edge response
3. **Standard Deviation**: Intensity variability
4. **Edge Density**: Edge content density
5. **Contrast**: Image contrast
6. **Texture Energy**: Local texture energy

Each feature includes:
- Actual value
- Contribution score
- Direction (supports/contradicts diagnosis)
- Human-readable explanation

---

## Output Format

### PDF Report (Preferred)

- Professionally formatted
- Color-coded sections
- Tables and structured layout
- Suitable for clinical documentation

### Text Report (Fallback)

- Plain text format
- Structured sections
- Easy to read and parse
- Generated when PDF library unavailable

Both formats contain identical information.

---

## Academic Presentation Notes

### For University Panel Evaluation

1. **Reproducibility**: All code is well-documented and modular
2. **Transparency**: Risk stratification and explainability are rule-based and interpretable
3. **Clinical Focus**: Reports follow clinical documentation standards
4. **No Black Box**: Feature importance and decision logic are explicit
5. **Academic Clarity**: Code structure is exam-friendly and well-organized

### Key Strengths for Evaluation

- ✅ Complete decoupling of ML from web frontend
- ✅ Standalone, executable system
- ✅ Transparent risk stratification
- ✅ Explainable AI with feature importance
- ✅ Professional clinical report generation
- ✅ Academic-grade code organization

---

## Technical Details

### Model Architecture

- **Type**: CNN (Convolutional Neural Network)
- **Input**: 128x128 grayscale images
- **Output**: Binary classification (Normal/Appendicitis)
- **Architecture**: Custom CNN with 3 convolutional layers + 2 fully connected layers

### Feature Extraction

The system extracts 6 key features:
1. Mean intensity
2. Standard deviation
3. Edge density (Canny)
4. Laplacian variance
5. Contrast
6. Texture energy

### Fallback Mode

If trained model is unavailable, system uses **rule-based inference**:
- Analyzes extracted features
- Applies calibrated thresholds
- Provides predictions with confidence scores

---

## File Replacements

### Old Web-Based Workflow → New Standalone Workflow

| Old Component | New Component | Notes |
|--------------|---------------|-------|
| `deployment/app.py` | `generate_report.py` | CLI instead of web server |
| `deployment/inference.py` | `inference/pipeline.py` | Standalone inference |
| Web templates | `reports/report_generator.py` | Automated report generation |
| Flask routes | Command-line arguments | No web server needed |
| HTML/CSS | PDF/text formatting | Professional reports |

### Removed Components

- ❌ Flask web application (`deployment/app.py` - can be archived)
- ❌ HTML templates (`deployment/templates/` - no longer needed)
- ❌ Web static files (`deployment/static/` - replaced by PDF generation)
- ❌ User authentication (not needed for standalone system)

---

## Testing

### Quick Test

```bash
# Test with a sample image
python generate_report.py dataset/processed/train/appendicitis/image_001.png
```

### Expected Output

```
================================================================================
APPENDICITIS DETECTION SYSTEM - CLINICAL REPORT GENERATOR
================================================================================

Processing image: dataset/processed/train/appendicitis/image_001.png
Output directory: reports

Step 1/5: Initializing inference pipeline...
✓ Pipeline initialized

Step 2/5: Running ML inference...
✓ Prediction complete: Appendicitis (94.5% confidence)

Step 3/5: Performing clinical risk stratification...
✓ Risk level: High Risk (Urgent)

Step 4/5: Analyzing contributing features...
✓ Top contributing feature: Mean Intensity

Step 5/5: Generating clinical report...
✓ Clinical report generated: reports/report_APP-20240115-ABC12345.pdf

================================================================================
REPORT GENERATION COMPLETE
================================================================================

Diagnosis:        Appendicitis
Confidence:       94.5%
Risk Level:        High Risk
Urgency:          Urgent

Report saved to:  reports/report_APP-20240115-ABC12345.pdf
================================================================================
```

---

## Requirements

### Core Dependencies

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
Pillow>=10.0.0
opencv-python>=4.8.0
```

### Optional Dependencies

```
reportlab>=4.0.0  # For PDF report generation
```

### Medical Imaging (if processing DICOM/NIFTI)

```
pydicom>=2.4.0
nibabel>=5.1.0
```

---

## Limitations & Future Work

### Current Limitations

1. Model must be trained separately (not included in this refactoring)
2. PDF generation requires `reportlab` library
3. Batch processing not yet implemented (single image at a time)

### Future Enhancements

- Batch processing for multiple images
- Integration with PACS systems
- Advanced explainability (Grad-CAM visualization)
- Model versioning and A/B testing

---

## Clinical Disclaimer

**IMPORTANT**: This system is for **academic research and decision support only**. It does NOT replace professional medical diagnosis, clinical judgment, or treatment decisions. All clinical decisions must be made by qualified healthcare professionals.

---

## License

This project is for academic/research purposes.

---

## Contact & Support

For questions about this refactored implementation, please refer to the code comments and documentation within each module.

---

**Refactored for Academic Presentation - Final Year Project**
