"""Data models and enums for QA Automation.

Re-exports core models from qa_automation.core.models for backward compatibility.
"""

from qa_automation.core.models import (
    ActionType,
    AgentAction,
    ElementTarget,
    InteractiveElement,
    PageState,
    StepRecord,
    TaskStatus,
    VerificationResult,
)

__all__ = [
    "ActionType",
    "AgentAction",
    "ElementTarget",
    "InteractiveElement",
    "PageState",
    "StepRecord",
    "TaskStatus",
    "VerificationResult",
]
