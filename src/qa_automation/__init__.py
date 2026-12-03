"""QA Automation - AI-driven Playwright Browser Agent.

A production-grade autonomous browser automation package implementing the dynamic
OBSERVE -> REASON -> ACT -> VERIFY loop powered by Playwright and Pydantic AI.

Exports primary controllers, reasoners, data models, executor layers, and verification suites.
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
from qa_automation.core.browser import BrowserController
from qa_automation.core.logger import AgentLogger, RedactingFormatter
from qa_automation.core.safety import SafetyManager
from qa_automation.core.verifier import ActionVerifier

from qa_automation.execution.observer import PageObserver
from qa_automation.execution.locator import DynamicLocatorResolver
from qa_automation.execution.executor import PlaywrightActionExecutor

from qa_automation.reasoner.base import BaseReasoner
from qa_automation.reasoner.semantic_reasoner import DynamicSemanticReasoner
from qa_automation.reasoner.llm_reasoner import LLMReasoner
from qa_automation.reasoner.pydantic_ai_reasoner import (
    PydanticAIReasoner,
    create_nvidia_pydantic_agent,
    get_nvidia_agent,
)

from qa_automation.agent import BrowserAgent, AgentExecutionResult
from qa_automation.cli import main

__version__ = "0.1.0"

__all__ = [
    "BrowserAgent",
    "AgentExecutionResult",
    "BrowserController",
    "main",
    "PlaywrightActionExecutor",
    "DynamicLocatorResolver",
    "AgentLogger",
    "RedactingFormatter",
    "ActionType",
    "AgentAction",
    "ElementTarget",
    "InteractiveElement",
    "PageState",
    "StepRecord",
    "TaskStatus",
    "VerificationResult",
    "PageObserver",
    "BaseReasoner",
    "DynamicSemanticReasoner",
    "LLMReasoner",
    "PydanticAIReasoner",
    "create_nvidia_pydantic_agent",
    "get_nvidia_agent",
    "SafetyManager",
    "ActionVerifier",
]
