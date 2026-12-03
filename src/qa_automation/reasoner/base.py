"""Base interface for agent reasoners and dynamic response extraction utilities.

Defines the abstract contract implemented by reasoning engines
(such as DynamicSemanticReasoner, LLMReasoner, and PydanticAIReasoner)
to decide next browser actions given the current page state, goal, and execution history.
"""

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from qa_automation.core.models import AgentAction, PageState, StepRecord

logger = logging.getLogger(__name__)


def extract_dynamic_json(text: str) -> Optional[Any]:
    """Dynamically parses and extracts JSON payloads without depending on regular expressions.

    Scans text streams for valid JSON structures using Python standard library JSONDecoder,
    handling markdown fences, conversational commentary, nested objects, and unclosed brackets.

    Args:
        text: Raw text emitted by a language model or validation exception.

    Returns:
        Optional[Any]: Parsed dictionary or list structure, or None if extraction fails.
    """
    try:
        if not text or not isinstance(text, str):
            return None

        clean_text = text.strip()
        if clean_text.startswith("```"):
            lines = clean_text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            clean_text = "\n".join(lines).strip()

        try:
            return json.loads(clean_text)
        except Exception:
            pass

        decoder = json.JSONDecoder()
        found_candidates: List[Any] = []
        pos = 0
        text_len = len(text)

        while pos < text_len:
            brace_idx = text.find("{", pos)
            bracket_idx = text.find("[", pos)
            if brace_idx == -1 and bracket_idx == -1:
                break
            if brace_idx != -1 and bracket_idx != -1:
                idx = min(brace_idx, bracket_idx)
            elif brace_idx != -1:
                idx = brace_idx
            else:
                idx = bracket_idx

            try:
                obj, end = decoder.raw_decode(text, idx)
                if isinstance(obj, dict):
                    if "action" in obj or "parameters" in obj:
                        return obj
                    found_candidates.append(obj)
                elif isinstance(obj, list):
                    return obj
            except Exception:
                pass
            pos = idx + 1

        for start_char, end_char in [("{", "}"), ("[", "]")]:
            first_idx = text.find(start_char)
            if first_idx != -1:
                sub = text[first_idx:].strip()
                diff = sub.count(start_char) - sub.count(end_char)
                if diff > 0:
                    balanced = sub + (end_char * diff)
                    try:
                        obj, _ = decoder.raw_decode(balanced)
                        if isinstance(obj, (dict, list)):
                            return obj
                    except Exception:
                        pass

        if found_candidates:
            return found_candidates[0]
        return None
    except Exception as err:
        logger.debug("Suppressed error during dynamic JSON extraction: %s", err)
        return None


class BaseReasoner(ABC):
    """Abstract base class for all QA automation AI reasoning engines.

    Subclasses must evaluate the user task, current DOM state, and prior action outcomes
    to formulate the next discrete AgentAction to execute in the browser loop.
    """

    @abstractmethod
    async def decide_next_action(
        self,
        task: str,
        current_state: PageState,
        step_history: List[StepRecord],
        context: Optional[Dict[str, Any]] = None,
    ) -> AgentAction:
        """Observe task goals and current page state to determine the next browser action.

        Args:
            task: Natural language goal description provided by the user.
            current_state: Structured representation of current page elements and text.
            step_history: Chronological list of previously executed steps and results.
            context: Optional dictionary containing runtime variables (e.g. credentials, target URLs).

        Returns:
            AgentAction: The next validated action (click, fill, navigate, finish, etc.) to perform.

        Raises:
            Exception: If reasoning fails or model API errors cannot be recovered.
        """
        pass
