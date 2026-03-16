"""
Automated Clinical Report Generator

Generates professionally formatted clinical reports from AI predictions.
Supports PDF (preferred) and text (fallback) formats.
"""

import os
from datetime import datetime
from pathlib import Path
import uuid

# Try to import PDF libraries
try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib import colors
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("Warning: reportlab not available. Reports will be generated as text files.")


class ClinicalReportGenerator:
    """
    Generates automated clinical reports for appendicitis detection.
    
    Reports include:
    - Case information (ID, timestamp)
    - Model prediction and confidence
    - Clinical risk stratification
    - Top contributing features (explainability)
    - Clinical disclaimer
    """
    
    def __init__(self, output_dir="reports"):
        """
        Initialize report generator.
        
        Args:
            output_dir: Directory to save generated reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pdf_available = PDF_AVAILABLE
    
    def generate(self, prediction_result, risk_assessment, explainability, image_path=None):
        """
        Generate clinical report.
        
        Args:
            prediction_result: Dictionary from InferencePipeline.predict()
            risk_assessment: Dictionary from RiskStratifier.stratify()
            explainability: Dictionary from ExplainabilityAnalyzer.analyze()
            image_path: Optional path to original image
            
        Returns:
            Path to generated report file
        """
        # Generate case ID and timestamp
        case_id = self._generate_case_id()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Create report data
        report_data = {
            'case_id': case_id,
            'timestamp': timestamp,
            'prediction': prediction_result,
            'risk': risk_assessment,
            'explainability': explainability,
            'image_path': image_path
        }
        
        # Generate report
        if self.pdf_available:
            report_path = self._generate_pdf(report_data)
        else:
            report_path = self._generate_text(report_data)
        
        print(f"✓ Clinical report generated: {report_path}")
        return report_path
    
    def _generate_case_id(self):
        """Generate unique case ID."""
        return f"APP-{datetime.now().strftime('%Y%m%d')}-{str(uuid.uuid4())[:8].upper()}"
    
    def _generate_pdf(self, data):
        """Generate PDF report."""
        filename = f"report_{data['case_id']}.pdf"
        filepath = self.output_dir / filename
        
        # Create PDF document
        doc = SimpleDocTemplate(str(filepath), pagesize=A4,
                               rightMargin=72, leftMargin=72,
                               topMargin=72, bottomMargin=72)
        
        # Container for PDF elements
        story = []
        
        # Define styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=20,
            textColor=colors.HexColor('#0F4C75'),
            spaceAfter=30,
            alignment=1  # Center
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#1A6B9A'),
            spaceAfter=12,
            spaceBefore=12
        )
        
        # Title
        story.append(Paragraph("Automated Clinical Report", title_style))
        story.append(Paragraph("Appendicitis Detection System", styles['Normal']))
        story.append(Spacer(1, 0.3*inch))
        
        # Case Information
        story.append(Paragraph("Case Information", heading_style))
        case_info = [
            ['Case ID:', data['case_id']],
            ['Report Date/Time:', data['timestamp']],
            ['Image File:', Path(data['image_path']).name if data['image_path'] else 'N/A']
        ]
        case_table = Table(case_info, colWidths=[2*inch, 4*inch])
        case_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E6F6FF')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        story.append(case_table)
        story.append(Spacer(1, 0.2*inch))
        
        # Model Prediction
        story.append(Paragraph("Model Prediction", heading_style))
        diagnosis = data['prediction']['diagnosis']
        confidence = data['prediction']['confidence'] * 100
        prob_appendicitis = data['prediction']['prob_appendicitis'] * 100
        
        # Color code based on diagnosis
        if diagnosis == 'Appendicitis':
            diag_color = colors.HexColor('#C41E3A')
        else:
            diag_color = colors.HexColor('#4CAF50')
        
        diag_style = ParagraphStyle(
            'Diagnosis',
            parent=styles['Normal'],
            fontSize=16,
            textColor=diag_color,
            fontName='Helvetica-Bold'
        )
        
        story.append(Paragraph(f"<b>Diagnosis:</b> {diagnosis}", diag_style))
        story.append(Paragraph(f"<b>Confidence:</b> {confidence:.1f}%", styles['Normal']))
        story.append(Paragraph(f"<b>Appendicitis Probability:</b> {prob_appendicitis:.1f}%", styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
        
        # Risk Stratification
        story.append(Paragraph("Clinical Risk Assessment", heading_style))
        risk = data['risk']
        risk_info = [
            ['Risk Level:', risk['level']],
            ['Urgency:', risk['urgency']],
            ['Description:', risk['description']],
            ['Recommendation:', risk['recommendation']]
        ]
        risk_table = Table(risk_info, colWidths=[2*inch, 4*inch])
        risk_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#FFF3CD')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        story.append(risk_table)
        story.append(Spacer(1, 0.2*inch))
        
        # Explainability
        story.append(Paragraph("Key Contributing Features", heading_style))
        story.append(Paragraph("Top 3 features influencing this prediction:", styles['Normal']))
        story.append(Spacer(1, 0.1*inch))
        
        top_features = data['explainability']['top_features']
        for i, feat in enumerate(top_features, 1):
            feat_text = f"<b>{i}. {feat['feature']}</b><br/>"
            feat_text += f"Value: {feat['value']}<br/>"
            feat_text += f"Contribution: {feat['contribution']:.3f}<br/>"
            feat_text += f"Explanation: {feat['explanation']}"
            story.append(Paragraph(feat_text, styles['Normal']))
            story.append(Spacer(1, 0.1*inch))
        
        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph(data['explainability']['explanation_summary'], 
                              styles['Italic']))
        story.append(Spacer(1, 0.3*inch))
        
        # Disclaimer
        story.append(Paragraph("Clinical Disclaimer", heading_style))
        disclaimer_text = (
            "<b>IMPORTANT:</b> This automated report is generated by an AI system for "
            "decision support purposes only. It does NOT replace professional medical "
            "diagnosis, clinical judgment, or treatment decisions. All clinical decisions "
            "must be made by qualified healthcare professionals based on comprehensive "
            "patient evaluation, clinical history, physical examination, and professional "
            "judgment. The AI model may have limitations and should be used as an adjunct "
            "tool, not as a standalone diagnostic system."
        )
        disclaimer_style = ParagraphStyle(
            'Disclaimer',
            parent=styles['Normal'],
            fontSize=9,
            textColor=colors.HexColor('#8B5A00'),
            backColor=colors.HexColor('#FFF3CD'),
            borderPadding=10,
            leading=12
        )
        story.append(Paragraph(disclaimer_text, disclaimer_style))
        
        # Build PDF
        doc.build(story)
        return filepath
    
    def _generate_text(self, data):
        """Generate text report (fallback when PDF is unavailable)."""
        filename = f"report_{data['case_id']}.txt"
        filepath = self.output_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("AUTOMATED CLINICAL REPORT - APPENDICITIS DETECTION SYSTEM\n")
            f.write("=" * 80 + "\n\n")
            
            # Case Information
            f.write("CASE INFORMATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Case ID:           {data['case_id']}\n")
            f.write(f"Report Date/Time:  {data['timestamp']}\n")
            f.write(f"Image File:        {Path(data['image_path']).name if data['image_path'] else 'N/A'}\n\n")
            
            # Model Prediction
            f.write("MODEL PREDICTION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Diagnosis:                {data['prediction']['diagnosis']}\n")
            f.write(f"Confidence:               {data['prediction']['confidence']*100:.1f}%\n")
            f.write(f"Appendicitis Probability: {data['prediction']['prob_appendicitis']*100:.1f}%\n\n")
            
            # Risk Assessment
            f.write("CLINICAL RISK ASSESSMENT\n")
            f.write("-" * 80 + "\n")
            risk = data['risk']
            f.write(f"Risk Level:      {risk['level']}\n")
            f.write(f"Urgency:         {risk['urgency']}\n")
            f.write(f"Description:     {risk['description']}\n")
            f.write(f"Recommendation:  {risk['recommendation']}\n\n")
            
            # Explainability
            f.write("KEY CONTRIBUTING FEATURES\n")
            f.write("-" * 80 + "\n")
            f.write("Top 3 features influencing this prediction:\n\n")
            
            top_features = data['explainability']['top_features']
            for i, feat in enumerate(top_features, 1):
                f.write(f"{i}. {feat['feature']}\n")
                f.write(f"   Value:         {feat['value']}\n")
                f.write(f"   Contribution:  {feat['contribution']:.3f}\n")
                f.write(f"   Explanation:   {feat['explanation']}\n\n")
            
            f.write(f"Summary: {data['explainability']['explanation_summary']}\n\n")
            
            # Disclaimer
            f.write("CLINICAL DISCLAIMER\n")
            f.write("-" * 80 + "\n")
            f.write("IMPORTANT: This automated report is generated by an AI system for ")
            f.write("decision support purposes only. It does NOT replace professional medical ")
            f.write("diagnosis, clinical judgment, or treatment decisions. All clinical decisions ")
            f.write("must be made by qualified healthcare professionals based on comprehensive ")
            f.write("patient evaluation, clinical history, physical examination, and professional ")
            f.write("judgment. The AI model may have limitations and should be used as an adjunct ")
            f.write("tool, not as a standalone diagnostic system.\n\n")
            
            f.write("=" * 80 + "\n")
            f.write(f"Report Generated: {data['timestamp']}\n")
            f.write("=" * 80 + "\n")
        
        return filepath
