"""Playwright Action Executor: pure browser execution layer.

Translates high-level AgentAction instructions into concrete Playwright asynchronous
calls without embedding any hardcoded business rules or workflow sequences.
"""

import logging
from typing import Any, Dict, List, Optional
from playwright.async_api import Page, TimeoutError as PlaywrightTimeoutError
from qa_automation.execution.locator import DynamicLocatorResolver
from qa_automation.core.logger import AgentLogger
from qa_automation.core.models import ActionType, AgentAction, InteractiveElement

logger = logging.getLogger(__name__)


class PlaywrightActionExecutor:
    """Executes actions dynamically determined by the agent using Playwright APIs.
    
    Contains NO business logic, NO hardcoded selectors, and NO predetermined workflow sequences.
    Delegates element resolution to DynamicLocatorResolver and handles overlay interceptions.
    """

    def __init__(self, logger: Optional[AgentLogger] = None) -> None:
        """Initialize the Playwright action executor.

        Args:
            logger: Optional structured AgentLogger for reporting execution progress.
        """
        try:
            self.locator_resolver = DynamicLocatorResolver()
            self.logger = logger
        except Exception as err:
            logging.error("Failed to initialize PlaywrightActionExecutor: %s", err)
            raise

    async def execute(
        self,
        page: Page,
        action: AgentAction,
        observed_elements: Optional[List[InteractiveElement]] = None,
        timeout_ms: int = 10000,
    ) -> Any:
        """Execute a generic agent action against the active Playwright page.

        Dispatches page-level commands (navigate, wait, scroll, go_back) or locates
        and interacts with targeted elements (click, fill, type, check, select).

        Args:
            page: Active Playwright Page instance.
            action: AgentAction specification detailing action type, target, and value.
            observed_elements: Observed DOM elements from the current state for locator hints.
            timeout_ms: Maximum duration in milliseconds to await element readiness.

        Returns:
            Any: Informational status string or extracted DOM text.

        Raises:
            ValueError: If navigation URL or required target element is missing.
            NotImplementedError: If the proposed action type is unknown.
            Exception: Propagates underlying Playwright execution or locator errors.
        """
        try:
            act_type = action.action

            if act_type == ActionType.FINISH:
                if self.logger:
                    self.logger.playwright("Task marked as finished by agent.")
                return "Task completed"

            if act_type == ActionType.REQUEST_CONFIRMATION:
                if self.logger:
                    self.logger.playwright("Human confirmation requested by agent.")
                return "Confirmation requested"

            if act_type == ActionType.NAVIGATE:
                url = action.value
                if not url:
                    raise ValueError("Navigation action requires a URL value.")
                if self.logger:
                    self.logger.playwright(f"Navigating to {url}")
                await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                return f"Navigated to {url}"

            if act_type == ActionType.WAIT:
                duration = int(action.value) if action.value and action.value.isdigit() else 2000
                if self.logger:
                    self.logger.playwright(f"Waiting for {duration}ms")
                await page.wait_for_timeout(duration)
                return f"Waited {duration}ms"

            if act_type == ActionType.GO_BACK:
                if self.logger:
                    self.logger.playwright("Navigating back")
                await page.go_back(timeout=timeout_ms)
                return "Navigated back"

            if act_type == ActionType.GO_FORWARD:
                if self.logger:
                    self.logger.playwright("Navigating forward")
                await page.go_forward(timeout=timeout_ms)
                return "Navigated forward"

            if act_type == ActionType.REFRESH:
                if self.logger:
                    self.logger.playwright("Reloading page")
                await page.reload(timeout=timeout_ms)
                return "Page refreshed"

            if act_type == ActionType.SCROLL:
                direction = (action.value or "down").lower()
                scroll_amount = 400 if "down" in direction else -400
                if self.logger:
                    self.logger.playwright(f"Scrolling {direction}")
                await page.evaluate(f"window.scrollBy(0, {scroll_amount})")
                return f"Scrolled {direction}"

            if not action.target:
                raise ValueError(f"Action '{act_type.value}' requires a target element.")

            locator = await self.locator_resolver.resolve(page, action.target, observed_elements)

            if act_type == ActionType.CLICK:
                try:
                    await locator.scroll_into_view_if_needed(timeout=2000)
                except Exception as scroll_err:
                    logger.debug("Scroll into view skipped/suppressed: %s", scroll_err)

                try:
                    await locator.click(timeout=timeout_ms)
                except Exception as e:
                    err_msg = str(e).lower()
                    if "intercepts pointer events" in err_msg or "timeout" in err_msg:
                        try:
                            if self.logger:
                                self.logger.playwright("Pointer intercepted by overlay. Retrying with force=True...")
                            await locator.click(force=True, timeout=5000)
                        except Exception:
                            raise e
                    else:
                        raise e

                if self.logger:
                    self.logger.playwright("Action executed successfully.")
                return "Clicked element"

            if act_type == ActionType.FILL:
                val = action.value or ""
                try:
                    await locator.scroll_into_view_if_needed(timeout=2000)
                except Exception:
                    pass
                await locator.fill(val, timeout=timeout_ms)
                if self.logger:
                    self.logger.playwright("Action executed successfully.")
                return "Filled input"

            if act_type == ActionType.TYPE:
                val = action.value or ""
                await locator.type(val, timeout=timeout_ms)
                if self.logger:
                    self.logger.playwright("Action executed successfully.")
                return "Typed value"

            if act_type == ActionType.PRESS:
                key = action.value or "Enter"
                await locator.press(key, timeout=timeout_ms)
                if self.logger:
                    self.logger.playwright(f"Pressed key {key}")
                return f"Pressed key {key}"

            if act_type == ActionType.SELECT:
                val = action.value or ""
                await locator.select_option(val, timeout=timeout_ms)
                if self.logger:
                    self.logger.playwright("Action executed successfully.")
                return f"Selected option {val}"

            if act_type == ActionType.CHECK:
                await locator.check(timeout=timeout_ms)
                if self.logger:
                    self.logger.playwright("Checked checkbox")
                return "Checked checkbox"

            if act_type == ActionType.UNCHECK:
                await locator.uncheck(timeout=timeout_ms)
                if self.logger:
                    self.logger.playwright("Unchecked checkbox")
                return "Unchecked checkbox"

            if act_type == ActionType.HOVER:
                await locator.hover(timeout=timeout_ms)
                if self.logger:
                    self.logger.playwright("Hovered element")
                return "Hovered element"

            if act_type == ActionType.EXTRACT:
                text = await locator.inner_text(timeout=timeout_ms)
                if self.logger:
                    self.logger.playwright(f"Extracted text: {text[:50]}...")
                return text

            raise NotImplementedError(f"Action type '{act_type}' is not supported.")
        except Exception as err:
            logger.error("Error executing action %s: %s", getattr(action, "action", "unknown"), err)
            raise
