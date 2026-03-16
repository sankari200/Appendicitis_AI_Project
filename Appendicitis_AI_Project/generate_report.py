#!/usr/bin/env python3
"""
Automated Clinical Report Generator - Main Entry Point

This is the primary interface for the appendicitis detection system.
It completely decouples ML inference from web frontend.

Usage:
    python generate_report.py <path_to_ct_image>

Example:
    python generate_report.py dataset/processed/test/appendicitis/image_001.png
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from inference.pipeline import InferencePipeline
from inference.risk_stratification import RiskStratifier
from inference.explainability import ExplainabilityAnalyzer
from reports.report_generator import ClinicalReportGenerator


def main():
    """Main entry point for clinical report generation."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Generate automated clinical report for appendicitis detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_report.py image.png
  python generate_report.py /path/to/ct_scan.dcm
  python generate_report.py --model models/custom_model.pth image.png
        """
    )
    
    parser.add_argument(
        'image_path',
        type=str,
        help='Path to CT scan image (PNG, JPG, DICOM, NIFTI)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Path to trained model file (optional, uses default if not specified)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='reports',
        help='Directory to save generated reports (default: reports/)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda'],
        default=None,
        help='Device to run inference on (auto-detects if not specified)'
    )
    
    args = parser.parse_args()
    
    # Validate image path
    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"Error: Image file not found: {image_path}")
        sys.exit(1)
    
    print("=" * 80)
    print("APPENDICITIS DETECTION SYSTEM - CLINICAL REPORT GENERATOR")
    print("=" * 80)
    print(f"\nProcessing image: {image_path}")
    print(f"Output directory: {args.output_dir}\n")
    
    try:
        # Step 1: Initialize inference pipeline
        print("Step 1/5: Initializing inference pipeline...")
        pipeline = InferencePipeline(model_path=args.model, device=args.device)
        print("✓ Pipeline initialized\n")
        
        # Step 2: Run prediction
        print("Step 2/5: Running ML inference...")
        prediction_result = pipeline.predict(str(image_path))
        print(f"✓ Prediction complete: {prediction_result['diagnosis']} "
              f"({prediction_result['confidence']*100:.1f}% confidence)\n")
        
        # Step 3: Risk stratification
        print("Step 3/5: Performing clinical risk stratification...")
        risk_stratifier = RiskStratifier()
        probability = prediction_result['prob_appendicitis']
        risk_assessment = risk_stratifier.stratify(probability)
        print(f"✓ Risk level: {risk_assessment['level']} ({risk_assessment['urgency']})\n")
        
        # Step 4: Explainability analysis
        print("Step 4/5: Analyzing contributing features...")
        explainability_analyzer = ExplainabilityAnalyzer()
        explainability = explainability_analyzer.analyze(prediction_result)
        print(f"✓ Top contributing feature: {explainability['top_features'][0]['feature']}\n")
        
        # Step 5: Generate clinical report
        print("Step 5/5: Generating clinical report...")
        report_generator = ClinicalReportGenerator(output_dir=args.output_dir)
        report_path = report_generator.generate(
            prediction_result=prediction_result,
            risk_assessment=risk_assessment,
            explainability=explainability,
            image_path=str(image_path)
        )
        
        # Summary
        print("\n" + "=" * 80)
        print("REPORT GENERATION COMPLETE")
        print("=" * 80)
        print(f"\nDiagnosis:        {prediction_result['diagnosis']}")
        print(f"Confidence:       {prediction_result['confidence']*100:.1f}%")
        print(f"Risk Level:        {risk_assessment['level']}")
        print(f"Urgency:          {risk_assessment['urgency']}")
        print(f"\nReport saved to:  {report_path}")
        print("=" * 80)
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
