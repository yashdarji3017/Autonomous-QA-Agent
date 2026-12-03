"""Reasoner package providing pluggable decision engines for QA Automation.

Exports:
    - BaseReasoner: Abstract base class for action decision providers.
    - DynamicSemanticReasoner: Pure rule-free semantic interpretation engine.
    - LLMReasoner: Generic OpenAI-compatible HTTP prompt reasoner.
    - PydanticAIReasoner: NVIDIA NIM / Pydantic AI agentic reasoning engine.
    - create_nvidia_pydantic_agent: Helper creating configured Pydantic AI Agent instances.
    - get_nvidia_agent: Cached singleton provider for NVIDIA Pydantic AI agents.
"""

from qa_automation.reasoner.base import BaseReasoner
from qa_automation.reasoner.llm_reasoner import LLMReasoner
from qa_automation.reasoner.pydantic_ai_reasoner import (
    PydanticAIReasoner,
    create_nvidia_pydantic_agent,
    get_nvidia_agent,
)
from qa_automation.reasoner.semantic_reasoner import DynamicSemanticReasoner

__all__ = [
    "BaseReasoner",
    "LLMReasoner",
    "DynamicSemanticReasoner",
    "PydanticAIReasoner",
    "create_nvidia_pydantic_agent",
    "get_nvidia_agent",
]

