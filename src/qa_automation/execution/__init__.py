"""Execution package containing DOM observation, locator resolution, and action dispatch."""

from qa_automation.execution.observer import PageObserver
from qa_automation.execution.locator import DynamicLocatorResolver
from qa_automation.execution.executor import PlaywrightActionExecutor

__all__ = [
    "PageObserver",
    "DynamicLocatorResolver",
    "PlaywrightActionExecutor",
]
