# Migration Guide: Web Frontend → Standalone Report Generator

This document explains the refactoring changes and how to migrate from the old web-based system to the new standalone clinical report generator.

## Overview of Changes

### What Was Removed
- ❌ Flask web application (`deployment/app.py`)
- ❌ HTML templates (`deployment/templates/`)
- ❌ Web static files (`deployment/static/`)
- ❌ User authentication system
- ❌ Web routes and API endpoints

### What Was Added
- ✅ Standalone inference pipeline (`inference/`)
- ✅ Clinical report generator (`reports/`)
- ✅ CLI interface (`generate_report.py`)
- ✅ Risk stratification module
- ✅ Explainability analysis module

### What Was Preserved
- ✅ All ML model code (unchanged)
- ✅ Preprocessing modules (unchanged)
- ✅ Model architecture (unchanged)
- ✅ Training scripts (unchanged)

---

## Code Mapping

### Old → New Component Mapping

| Old Component | New Component | Purpose |
|--------------|---------------|---------|
| `deployment/app.py` | `generate_report.py` | Main entry point |
| `deployment/inference.py` | `inference/pipeline.py` | ML inference |
| Web form submission | CLI arguments | Input method |
| HTML result page | `reports/report_generator.py` | Output format |
| Session management | N/A | Not needed |
| User authentication | N/A | Not needed |

---

## Usage Comparison

### Old Way (Web-Based)

```bash
# Start Flask server
cd deployment
python app.py

# Open browser
# Navigate to http://localhost:5000
# Upload image through web form
# View results in browser
```

### New Way (Standalone)

```bash
# Direct CLI execution
python generate_report.py image.png

# Report automatically generated
# View PDF/text report in reports/ directory
```

---

## Key Refactoring Decisions

### 1. Complete Decoupling

**Decision**: Remove all web dependencies from core ML pipeline.

**Rationale**: 
- Enables use in batch processing, research, and academic contexts
- No server setup required
- Easier to integrate into other systems

**Implementation**: 
- Moved all inference logic to `inference/pipeline.py`
- Removed Flask imports from inference code
- Created standalone CLI interface

### 2. Automated Report Generation

**Decision**: Replace web UI with automated PDF/text reports.

**Rationale**:
- More suitable for clinical documentation
- Professional formatting
- Can be saved, printed, or archived
- Better for academic presentation

**Implementation**:
- Created `reports/report_generator.py`
- Supports PDF (preferred) and text (fallback)
- Includes all clinical information

### 3. Risk Stratification

**Decision**: Add transparent, rule-based risk stratification.

**Rationale**:
- Provides clinical context beyond binary prediction
- Transparent and explainable (important for academic evaluation)
- Helps with clinical decision support

**Implementation**:
- Created `inference/risk_stratification.py`
- Three-tier system: Low/Moderate/High Risk
- Based on prediction probability thresholds

### 4. Explainability Module

**Decision**: Extract and explain top contributing features.

**Rationale**:
- Required for academic evaluation
- Increases trust and transparency
- Helps understand model decisions

**Implementation**:
- Created `inference/explainability.py`
- Identifies top 3 features
- Provides human-readable explanations

### 5. CLI Interface

**Decision**: Use command-line interface instead of web UI.

**Rationale**:
- Simpler for academic demonstration
- No server setup required
- Easy to script and automate
- Better for batch processing

**Implementation**:
- Created `generate_report.py` with argparse
- Supports all necessary options
- Clear error messages and progress output

---

## File Structure Changes

### Before (Web-Based)
```
deployment/
├── app.py              # Flask application
├── inference.py        # Inference logic (coupled with Flask)
├── templates/          # HTML templates
│   ├── dashboard.html
│   ├── result.html
│   └── ...
└── static/            # CSS, JS, uploads
```

### After (Standalone)
```
inference/             # Standalone ML pipeline
├── pipeline.py        # Core inference (no web deps)
├── risk_stratification.py
└── explainability.py

reports/              # Report generation
└── report_generator.py

generate_report.py    # CLI entry point
```

---

## Migration Steps

### For Existing Users

1. **Backup old deployment** (optional):
   ```bash
   mv deployment deployment_old
   ```

2. **Install new dependencies**:
   ```bash
   pip install -r requirements_refactored.txt
   ```

3. **Test new system**:
   ```bash
   python generate_report.py <path_to_test_image>
   ```

4. **Verify report generation**:
   ```bash
   ls reports/
   # Should see generated report file
   ```

### For New Users

1. Follow installation in `README_REFACTORED.md`
2. Use `generate_report.py` as main interface
3. No web server setup needed

---

## Backward Compatibility

### What Still Works
- ✅ All preprocessing modules (unchanged)
- ✅ Model training scripts (unchanged)
- ✅ Model architecture (unchanged)
- ✅ GAN training (unchanged)

### What Doesn't Work
- ❌ Web interface (intentionally removed)
- ❌ Flask routes (replaced by CLI)
- ❌ HTML templates (replaced by PDF/text reports)

---

## Testing the Migration

### Quick Test

```bash
# Test with a sample image
python generate_report.py dataset/processed/train/appendicitis/image_001.png
```

### Expected Behavior

1. System loads model (or uses fallback)
2. Processes image
3. Generates prediction
4. Performs risk stratification
5. Analyzes explainability
6. Generates report
7. Saves to `reports/` directory

### Verification Checklist

- [ ] Report file is created
- [ ] Report contains case information
- [ ] Report contains prediction
- [ ] Report contains risk assessment
- [ ] Report contains explainability
- [ ] Report contains disclaimer

---

## Troubleshooting

### Issue: Model not found

**Solution**: System will use rule-based fallback. Place trained model at:
```
models/appendicitis_cnn.pth
```

### Issue: PDF generation fails

**Solution**: Install reportlab or system will automatically use text format:
```bash
pip install reportlab
```

### Issue: Import errors

**Solution**: Ensure project root is in Python path:
```bash
# Run from project root
python generate_report.py image.png
```

---

## Academic Presentation Notes

### What to Highlight

1. **Complete Decoupling**: ML pipeline is now independent
2. **Clinical Focus**: Automated reports suitable for clinical use
3. **Transparency**: Risk stratification and explainability are rule-based
4. **Reproducibility**: All code is well-documented and modular
5. **Academic Clarity**: Clean structure for evaluation

### Demonstration Flow

1. Show CLI usage: `python generate_report.py image.png`
2. Explain pipeline steps (preprocessing → prediction → risk → explainability → report)
3. Show generated report (PDF or text)
4. Highlight explainability features
5. Discuss risk stratification logic

---

## Questions & Answers

**Q: Can I still use the web interface?**
A: The web interface has been removed. Use the CLI interface instead.

**Q: Can I batch process multiple images?**
A: Currently, process one image at a time. Batch processing can be added as a future enhancement.

**Q: Where are the reports saved?**
A: Reports are saved in the `reports/` directory (configurable with `--output-dir`).

**Q: Can I customize the report format?**
A: Yes, modify `reports/report_generator.py` to customize report content and formatting.

**Q: Is the model retrained?**
A: No, the model architecture and training code are unchanged. Only the inference and output generation have been refactored.

---

## Summary

The refactoring successfully:
- ✅ Decouples ML from web frontend
- ✅ Creates standalone clinical report generator
- ✅ Adds explainability and risk stratification
- ✅ Provides clean CLI interface
- ✅ Maintains all original ML functionality

The system is now ready for academic presentation and clinical decision support use.
