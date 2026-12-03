"""Safety manager for requiring human confirmation on sensitive and irreversible actions.

Monitors agent actions for financial transactions, record deletions, bulk communications,
and destructive behaviors, requiring human authorization before dispatching to Playwright.
"""

import logging
import sys
from typing import Callable, Optional, Set, Tuple
from qa_automation.core.models import ActionType, AgentAction, PageState

logger = logging.getLogger(__name__)

SENSITIVE_KEYWORDS: Set[str] = {
    "pay",
    "payment",
    "purchase",
    "buy",
    "transfer",
    "delete",
    "remove",
    "checkout",
    "place order",
    "submit order",
    "send message",
    "send email",
    "confirm booking",
    "destroy",
}


def is_sensitive_text(text: str) -> bool:
    """Dynamically determine if a text string contains sensitive operational keywords.

    Evaluates single-word tokens and multi-word phrases without regular expressions.

    Args:
        text: Candidate text string to evaluate.

    Returns:
        bool: True if sensitive keyword is present; False otherwise.
    """
    try:
        if not text:
            return False
        text_lower = text.lower()
        words = {w.strip(".,;:!?\"'()[]{}") for w in text_lower.split()}
        if any(k in words for k in SENSITIVE_KEYWORDS if " " not in k):
            return True
        if any(k in text_lower for k in SENSITIVE_KEYWORDS if " " in k):
            return True
        return False
    except Exception as err:
        logger.debug("Error checking sensitive text: %s", err)
        return False


class SafetyManager:
    """Evaluates whether an action requires human confirmation before execution.
    
    Acts as a safety barrier preventing unmonitored clicks on financial, deletion,
    or checkout elements unless confirmed through interactive or programmatic callbacks.
    """

    def __init__(self, confirmation_callback: Optional[Callable[[str], bool]] = None) -> None:
        """Initialize the safety manager with an optional confirmation hook.

        Args:
            confirmation_callback: Callable accepting prompt string and returning boolean approval.
        """
        try:
            self.confirmation_callback = confirmation_callback
        except Exception as err:
            logger.error("Failed to initialize SafetyManager: %s", err)
            self.confirmation_callback = None

    def check_sensitivity(
        self, action: AgentAction, page_state: PageState
    ) -> Tuple[bool, Optional[str]]:
        """Determine whether an action is sensitive and requires human confirmation.

        Inspects explicit agent flags, action types, target names/descriptions,
        and current URL keywords against dangerous operation patterns.

        Args:
            action: The proposed AgentAction to be executed.
            page_state: The current PageState where the action would take place.

        Returns:
            Tuple[bool, Optional[str]]: A tuple of (is_sensitive, confirmation_prompt).
        """
        try:
            if action.action in (ActionType.FILL, ActionType.TYPE):
                target_str = " ".join(
                    filter(
                        None,
                        [
                            action.target.description if action.target else "",
                            action.target.name if action.target else "",
                            action.target.label if action.target else "",
                            action.target.text if action.target else "",
                            action.target.placeholder if action.target else "",
                        ],
                    )
                ).lower()
                financial_indicators = ["credit card", "card number", "cvv", "cvc", "bank account", "ssn", "routing number"]
                if not any(f in target_str for f in financial_indicators):
                    return False, None

            if action.is_sensitive:
                prompt = action.confirmation_prompt or f"Sensitive action requested: {action.action.value}"
                return True, prompt

            if action.action == ActionType.REQUEST_CONFIRMATION:
                return True, action.value or action.confirmation_prompt or "Confirmation requested by agent."

            if action.target:
                target_str = " ".join(
                    filter(
                        None,
                        [
                            action.target.description,
                            action.target.name,
                            action.target.label,
                            action.target.text,
                        ],
                    )
                )
                if is_sensitive_text(target_str):
                    prompt = (
                        f"Agent is about to perform sensitive action '{action.action.value}' "
                        f"on '{target_str}'. Do you want to proceed?"
                    )
                    return True, prompt

            if action.action == ActionType.CLICK and action.target:
                url_lower = page_state.url.lower()
                if any(term in url_lower for term in ["checkout", "payment", "transfer", "billing"]):
                    name_lower = (action.target.name or action.target.description or "").lower()
                    if any(term in name_lower for term in ["pay", "submit", "confirm", "order", "send"]):
                        prompt = (
                            f"Agent is about to submit payment/order on '{page_state.url}'. "
                            f"Action: {action.action.value} on '{name_lower}'. Do you want to proceed?"
                        )
                        return True, prompt

            return False, None
        except Exception as err:
            logger.error("Error during sensitivity evaluation: %s", err)
            return True, f"Safety check error: {err}. Confirmation required."

    def request_confirmation(self, prompt: str) -> bool:
        """Prompt user or execute confirmation callback to authorize execution.

        Args:
            prompt: Question or warning message describing the action requiring authorization.

        Returns:
            bool: True if the action is explicitly approved; False otherwise.
        """
        try:
            if self.confirmation_callback is not None:
                return bool(self.confirmation_callback(prompt))
            try:
                if sys.stdin.isatty():
                    ans = input(f"[SAFETY CONFIRMATION] {prompt} (y/N): ").strip().lower()
                    return ans in ("y", "yes")
            except Exception:
                pass
            return False
        except Exception as err:
            logger.error("Confirmation callback failed with error: %s", err)
            return False
