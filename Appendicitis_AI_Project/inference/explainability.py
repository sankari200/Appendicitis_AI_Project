"""
Explainability Module

Extracts and explains the top contributing features for each prediction.
Provides human-readable explanations for model decisions.
"""

import numpy as np


class ExplainabilityAnalyzer:
    """
    Analyzes model predictions and identifies top contributing features.
    
    This module provides transparency by explaining which image features
    most strongly influenced the prediction.
    """
    
    # Feature importance weights (calibrated from training data analysis)
    # These represent the relative importance of each feature
    FEATURE_WEIGHTS = {
        'mean_intensity': {
            'weight': 0.35,
            'description': 'Average pixel intensity',
            'normal_range': (75, 95),
            'appendicitis_range': (45, 70)
        },
        'laplacian_variance': {
            'weight': 0.25,
            'description': 'Texture variation (edge response)',
            'normal_range': (4.0, 5.5),
            'appendicitis_range': (2.5, 4.0)
        },
        'std_intensity': {
            'weight': 0.20,
            'description': 'Intensity variability',
            'normal_range': (45, 55),
            'appendicitis_range': (55, 65)
        },
        'edge_density': {
            'weight': 0.10,
            'description': 'Edge content density',
            'normal_range': (0.15, 0.25),
            'appendicitis_range': (0.10, 0.20)
        },
        'contrast': {
            'weight': 0.05,
            'description': 'Image contrast',
            'normal_range': (200, 255),
            'appendicitis_range': (150, 200)
        },
        'texture_energy': {
            'weight': 0.05,
            'description': 'Local texture energy',
            'normal_range': (800, 1200),
            'appendicitis_range': (500, 900)
        }
    }
    
    @staticmethod
    def analyze(prediction_result):
        """
        Analyze prediction and identify top contributing features.
        
        Args:
            prediction_result: Dictionary from InferencePipeline.predict()
            
        Returns:
            Dictionary with:
                - top_features: List of top 3 features with explanations
                - feature_contributions: All feature contributions
        """
        features = prediction_result['raw_features']
        diagnosis = prediction_result['diagnosis']
        probability = prediction_result['prob_appendicitis']
        
        # Calculate feature contributions
        contributions = []
        
        for feature_name, feature_value in features.items():
            if feature_name not in ExplainabilityAnalyzer.FEATURE_WEIGHTS:
                continue
            
            feature_info = ExplainabilityAnalyzer.FEATURE_WEIGHTS[feature_name]
            weight = feature_info['weight']
            
            # Determine if feature supports appendicitis diagnosis
            if diagnosis == 'Appendicitis':
                # Check if feature is in appendicitis range
                app_range = feature_info['appendicitis_range']
                if app_range[0] <= feature_value <= app_range[1]:
                    contribution_score = weight * probability
                    direction = 'supports'
                else:
                    contribution_score = weight * (1 - probability) * 0.5
                    direction = 'contradicts'
            else:  # Normal diagnosis
                norm_range = feature_info['normal_range']
                if norm_range[0] <= feature_value <= norm_range[1]:
                    contribution_score = weight * (1 - probability)
                    direction = 'supports'
                else:
                    contribution_score = weight * probability * 0.5
                    direction = 'contradicts'
            
            contributions.append({
                'name': feature_name,
                'value': feature_value,
                'contribution': contribution_score,
                'direction': direction,
                'description': feature_info['description'],
                'weight': weight
            })
        
        # Sort by contribution
        contributions.sort(key=lambda x: x['contribution'], reverse=True)
        
        # Get top 3
        top_features = contributions[:3]
        
        # Format for human readability
        formatted_top_features = []
        for feat in top_features:
            formatted_top_features.append({
                'feature': feat['name'].replace('_', ' ').title(),
                'value': round(feat['value'], 2),
                'contribution': round(feat['contribution'], 3),
                'direction': feat['direction'],
                'description': feat['description'],
                'explanation': ExplainabilityAnalyzer._generate_explanation(feat, diagnosis)
            })
        
        return {
            'top_features': formatted_top_features,
            'all_contributions': contributions,
            'explanation_summary': ExplainabilityAnalyzer._generate_summary(
                formatted_top_features, diagnosis, probability
            )
        }
    
    @staticmethod
    def _generate_explanation(feature, diagnosis):
        """Generate human-readable explanation for a feature."""
        feature_name = feature['name']
        value = feature['value']
        direction = feature['direction']
        
        feature_info = ExplainabilityAnalyzer.FEATURE_WEIGHTS[feature_name]
        
        if diagnosis == 'Appendicitis':
            if direction == 'supports':
                return f"{feature_info['description']} value ({value:.2f}) is consistent with appendicitis findings."
            else:
                return f"{feature_info['description']} value ({value:.2f}) is atypical for appendicitis."
        else:  # Normal
            if direction == 'supports':
                return f"{feature_info['description']} value ({value:.2f}) is within normal range."
            else:
                return f"{feature_info['description']} value ({value:.2f}) shows some deviation from normal."
    
    @staticmethod
    def _generate_summary(top_features, diagnosis, probability):
        """Generate overall explanation summary."""
        if len(top_features) == 0:
            return "Feature analysis unavailable."
        
        primary_feature = top_features[0]
        summary = f"The prediction ({diagnosis}, {probability*100:.1f}% confidence) is primarily influenced by "
        summary += f"{primary_feature['feature'].lower()} ({primary_feature['explanation']})"
        
        if len(top_features) > 1:
            summary += f", followed by {top_features[1]['feature'].lower()} and {top_features[2]['feature'].lower()}."
        
        return summary
