"""
Clinical Risk Stratification Module

Implements transparent, rule-based risk stratification for clinical decision support.
"""


class RiskStratifier:
    """
    Risk stratification based on prediction probability.
    
    Risk Levels:
    - Low Risk: < 0.30
    - Moderate Risk: 0.30 - 0.70
    - High Risk: > 0.70 (Urgent)
    """
    
    LOW_THRESHOLD = 0.30
    HIGH_THRESHOLD = 0.70
    
    @staticmethod
    def stratify(probability):
        """
        Determine risk level from prediction probability.
        
        Args:
            probability: Appendicitis probability [0, 1]
            
        Returns:
            Dictionary with:
                - level: "Low Risk", "Moderate Risk", or "High Risk"
                - urgency: "Routine", "Priority", or "Urgent"
                - description: Human-readable explanation
        """
        if probability < RiskStratifier.LOW_THRESHOLD:
            return {
                'level': 'Low Risk',
                'urgency': 'Routine',
                'description': 'Low probability of appendicitis. Clinical correlation recommended.',
                'recommendation': 'Routine follow-up as clinically indicated.'
            }
        elif probability <= RiskStratifier.HIGH_THRESHOLD:
            return {
                'level': 'Moderate Risk',
                'urgency': 'Priority',
                'description': 'Moderate probability of appendicitis. Further clinical evaluation recommended.',
                'recommendation': 'Consider additional diagnostic workup and clinical assessment.'
            }
        else:  # probability > 0.70
            return {
                'level': 'High Risk',
                'urgency': 'Urgent',
                'description': 'High probability of appendicitis. Immediate clinical evaluation recommended.',
                'recommendation': 'Urgent clinical assessment and appropriate intervention as indicated.'
            }
    
    @staticmethod
    def get_thresholds():
        """Return the risk stratification thresholds for transparency."""
        return {
            'low_threshold': RiskStratifier.LOW_THRESHOLD,
            'high_threshold': RiskStratifier.HIGH_THRESHOLD,
            'risk_levels': {
                'Low Risk': f'< {RiskStratifier.LOW_THRESHOLD}',
                'Moderate Risk': f'{RiskStratifier.LOW_THRESHOLD} - {RiskStratifier.HIGH_THRESHOLD}',
                'High Risk': f'> {RiskStratifier.HIGH_THRESHOLD}'
            }
        }
