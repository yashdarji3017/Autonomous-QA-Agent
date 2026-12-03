"""Dynamic page observer for extracting structured DOM state.

Re-exports PageObserver and OBSERVER_JS from qa_automation.execution.observer.
"""

from qa_automation.execution.observer import OBSERVER_JS, PageObserver

__all__ = ["PageObserver", "OBSERVER_JS"]
