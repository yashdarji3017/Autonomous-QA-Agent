"""Safety manager for requiring human confirmation on sensitive actions.

Re-exports SafetyManager and sensitive keyword patterns from qa_automation.core.safety.
"""

from qa_automation.core.safety import SENSITIVE_KEYWORDS, SENSITIVE_PATTERN, SafetyManager

__all__ = ["SafetyManager", "SENSITIVE_KEYWORDS", "SENSITIVE_PATTERN"]
