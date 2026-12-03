"""Action Verifier: evaluates browser state after each action execution.

Performs differential comparison between pre-action and post-action PageState snapshots
to identify URL transitions, newly surfaced UI errors, modal dismissals, and authentication challenges.
"""

import logging
from typing import List, Optional
from qa_automation.core.models import ActionType, AgentAction, PageState, VerificationResult

logger = logging.getLogger(__name__)


class ActionVerifier:
    """Verifies the outcome of an action by comparing pre- and post-action page states.
    
    Provides heuristic and differential state analysis to detect whether operations succeeded,
    failed with error banners, or triggered unexpected navigation or auth challenges.
    """

    def verify(
        self,
        action: AgentAction,
        state_before: PageState,
        state_after: PageState,
        execution_error: Optional[str] = None,
    ) -> VerificationResult:
        """Evaluate the execution outcome of an agent action against page state diffs.

        Examines Playwright execution exceptions, URL mutations, newly rendered alerts,
        and contextual security prompts (e.g. CAPTCHAs, MFA challenges, invalid credentials).

        Args:
            action: The AgentAction dispatched to the executor.
            state_before: The snapshot of the page prior to action execution.
            state_after: The snapshot of the page observed after action execution.
            execution_error: Optional raw exception string reported by Playwright.

        Returns:
            VerificationResult: Structured verification outcome including success flag and notes.
        """
        try:
            if execution_error:
                return VerificationResult(
                    action_succeeded=False,
                    detected_errors=[execution_error],
                    notes=f"Playwright execution error: {execution_error}",
                )

            url_changed = state_before.url != state_after.url
            new_errors = [e for e in state_after.error_messages if e not in state_before.error_messages]
            new_success = [s for s in state_after.success_messages if s not in state_before.success_messages]

            text_lower = (state_after.text_content or "").lower()
            if (
                "invalid credentials" in text_lower
                or "incorrect password" in text_lower
                or "wrong password" in text_lower
            ):
                if "Invalid credentials detected on page." not in new_errors:
                    new_errors.append("Invalid credentials detected on page.")

            if "captcha" in text_lower or "recaptcha" in text_lower:
                new_errors.append("CAPTCHA challenge detected on page.")

            if "mfa" in text_lower or "2fa" in text_lower or "two-factor" in text_lower or "otp" in text_lower:
                new_success.append("MFA/OTP verification required.")

            notes_list = []
            if url_changed:
                notes_list.append(f"URL changed from '{state_before.url}' to '{state_after.url}'")
            if new_errors:
                notes_list.append(f"Errors detected: {', '.join(new_errors)}")
            if new_success:
                notes_list.append(f"Status updates: {', '.join(new_success)}")

            if action.action == ActionType.NAVIGATE:
                action_succeeded = not new_errors and state_after.url != "about:blank"
            elif action.action == ActionType.CLICK:
                action_succeeded = len(new_errors) == 0
            elif action.action == ActionType.FILL:
                action_succeeded = True
            else:
                action_succeeded = len(new_errors) == 0

            return VerificationResult(
                action_succeeded=action_succeeded,
                url_changed=url_changed,
                new_url=state_after.url if url_changed else None,
                detected_errors=new_errors,
                detected_success=new_success,
                notes="; ".join(notes_list) if notes_list else "Action completed without unexpected errors.",
            )
        except Exception as err:
            logger.error("Error during action verification: %s", err)
            return VerificationResult(
                action_succeeded=execution_error is None,
                detected_errors=[str(err)] if execution_error is None else [execution_error],
                notes=f"Verification fallback due to evaluation error: {err}",
            )
