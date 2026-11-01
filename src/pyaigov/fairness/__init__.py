"""Fairness module for pyaigov.

Provides metrics and auditing tools for measuring and reporting
algorithmic fairness across sensitive groups.

Public API
----------
- demographic_parity / DemographicParityResult
- equalized_odds / EqualizedOddsResult
- disparate_impact / DisparateImpactResult
- calibration / CalibrationResult
- intersectional_audit / IntersectionalResult
- FairnessReport
"""

from pyaigov.fairness.calibration import CalibrationResult, calibration
from pyaigov.fairness.demographic_parity import (
    DemographicParityResult,
    demographic_parity,
)
from pyaigov.fairness.disparate_impact import DisparateImpactResult, disparate_impact
from pyaigov.fairness.equalized_odds import EqualizedOddsResult, equalized_odds
from pyaigov.fairness.intersectional import IntersectionalResult, intersectional_audit
from pyaigov.fairness.report import FairnessReport

__all__ = [
    "CalibrationResult",
    "calibration",
    "DemographicParityResult",
    "demographic_parity",
    "DisparateImpactResult",
    "disparate_impact",
    "EqualizedOddsResult",
    "equalized_odds",
    "IntersectionalResult",
    "intersectional_audit",
    "FairnessReport",
]
