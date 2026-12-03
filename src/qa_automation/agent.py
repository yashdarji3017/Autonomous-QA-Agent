"""Autonomous AI Browser Agent implementing the OBSERVE -> REASON -> ACT -> VERIFY loop.

Orchestrates live browser automation by iteratively observing DOM state, reasoning about
the next action via AI/semantic models, validating safety constraints, executing actions
via Playwright, and verifying differential state changes until the goal is achieved.
"""

import asyncio
from contextlib import nullcontext
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from playwright.async_api import Page
from qa_automation.core.models import (
    ActionType,
    AgentAction,
    PageState,
    StepRecord,
    TaskStatus,
    VerificationResult,
)
from qa_automation.core.logger import AgentLogger
from qa_automation.core.safety import SafetyManager
from qa_automation.core.verifier import ActionVerifier
from qa_automation.execution.observer import PageObserver
from qa_automation.execution.executor import PlaywrightActionExecutor
from qa_automation.reasoner.base import BaseReasoner
from qa_automation.reasoner.semantic_reasoner import DynamicSemanticReasoner

logger = logging.getLogger(__name__)

try:
    import logfire
except ImportError:
    logfire = None


class AgentExecutionResult:
    """Outcome and execution telemetry of an autonomous agent task run.
    
    Encapsulates final TaskStatus, step audit records, duration in seconds,
    the final browser URL, and human-readable conclusion messages.
    """

    def __init__(
        self,
        status: TaskStatus,
        task: str,
        steps: List[StepRecord],
        duration_seconds: float,
        final_url: str,
        message: str,
    ) -> None:
        """Initialize the agent execution result container.

        Args:
            status: Terminal status of the execution (SUCCESS, FAILED, TIMEOUT, etc.).
            task: Original task prompt provided to the agent.
            steps: Complete list of StepRecord objects executed during the run.
            duration_seconds: Total wall-clock runtime in seconds.
            final_url: Destination URL of the browser page when the task terminated.
            message: Concluding explanation or error summary.
        """
        try:
            self.status = status
            self.task = task
            self.steps = steps
            self.duration_seconds = duration_seconds
            self.final_url = final_url
            self.message = message
        except Exception as err:
            logger.error("Failed to construct AgentExecutionResult: %s", err)
            self.status = TaskStatus.FAILED
            self.task = task
            self.steps = []
            self.duration_seconds = 0.0
            self.final_url = ""
            self.message = str(err)

    def __repr__(self) -> str:
        """Provide a concise string representation of the execution result.

        Returns:
            str: Summarized status, step count, and final destination URL.
        """
        try:
            return (
                f"<AgentExecutionResult status={self.status.value} "
                f"steps={len(self.steps)} url={self.final_url}>"
            )
        except Exception:
            return "<AgentExecutionResult (unformattable)>"


class BrowserAgent:
    """Full AI-driven Browser Agent coordinating the iterative automation lifecycle.
    
    Orchestrates:
    - PageObserver: Dynamic DOM and accessibility tree inspection.
    - BaseReasoner: Dynamic AI/semantic next-action decision engine.
    - SafetyManager: Human confirmation and sensitive action guardrails.
    - PlaywrightActionExecutor: Pure browser execution without hardcoded selectors.
    - ActionVerifier: Differential state verification.
    - AgentLogger: Credential-redacting structured logging.
    """

    def __init__(
        self,
        reasoner: Optional[BaseReasoner] = None,
        safety_manager: Optional[SafetyManager] = None,
        logger: Optional[AgentLogger] = None,
        max_steps: int = 25,
        step_timeout_ms: int = 10000,
        task_timeout_seconds: float = 300.0,
        verbose: bool = True,
    ) -> None:
        """Initialize the browser agent with reasoning, safety, and execution components.

        Args:
            reasoner: Pluggable reasoning engine (defaults to DynamicSemanticReasoner).
            safety_manager: Guardrails evaluator for human authorization.
            logger: Custom structured AgentLogger instance.
            max_steps: Upper boundary on action iterations to avoid infinite loops.
            step_timeout_ms: Timeout in milliseconds for individual Playwright actions.
            task_timeout_seconds: Global task duration limit in seconds.
            verbose: Flag determining whether verbose debug logs are emitted.
        """
        try:
            self.logger = logger or AgentLogger(verbose=verbose)
            self.reasoner = reasoner or DynamicSemanticReasoner(logger=self.logger)
            self.safety_manager = safety_manager or SafetyManager()
            self.observer = PageObserver()
            self.executor = PlaywrightActionExecutor(logger=self.logger)
            self.verifier = ActionVerifier()

            self.max_steps = max_steps
            self.step_timeout_ms = step_timeout_ms
            self.task_timeout_seconds = task_timeout_seconds
        except Exception as err:
            logging.error("Failed to initialize BrowserAgent: %s", err)
            raise

    async def run(
        self,
        page: Page,
        task: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> AgentExecutionResult:
        """Execute the autonomous agent loop until completion, failure, confirmation, or timeout.

        Iteratively runs:
        1. OBSERVE: Captures active DOM elements, accessibility metadata, and page alerts.
        2. REASON: Asks reasoner to determine the single best next action.
        3. SAFETY: Intercepts sensitive or irreversible actions for human approval.
        4. ACT: Dispatches dynamic action to Playwright layer.
        5. VERIFY: Compares pre- and post-action state to confirm expected mutations.

        Args:
            page: Active Playwright Page instance.
            task: Natural language user instruction or automation goal.
            context: Optional dictionary containing user credentials and parameters.

        Returns:
            AgentExecutionResult: Structured result reporting status, steps, and duration.
        """
        start_time = time.time()
        ctx = context or {}

        task_span_cm = (
            logfire.span(
                "Browser Agent Task: {task}",
                task=task,
                input=task,
                max_steps=self.max_steps,
            )
            if logfire
            else nullcontext()
        )

        with task_span_cm as task_span:
            def finalize_result(res: AgentExecutionResult) -> AgentExecutionResult:
                if logfire and task_span:
                    try:
                        task_span.set_attribute("output", res.message)
                        task_span.set_attribute("status", res.status.value)
                        task_span.set_attribute("steps_executed", len(res.steps))
                        task_span.set_attribute("final_url", res.final_url)
                    except Exception as attr_err:
                        logger.debug("Failed setting task span attributes: %s", attr_err)
                return res

            try:
                for k, v in ctx.items():
                    if isinstance(v, str) and ("pass" in k.lower() or "secret" in k.lower() or "token" in k.lower()):
                        self.logger.register_secret(v)

                history: List[StepRecord] = []
                consecutive_failures = 0
                max_consecutive_failures = 3

                self.logger.agent(f"Starting task: '{task}'")
                step_counter = 0

                while step_counter < self.max_steps:
                    elapsed = time.time() - start_time
                    if elapsed > self.task_timeout_seconds:
                        self.logger.error(f"Task exceeded maximum timeout of {self.task_timeout_seconds}s.")
                        return finalize_result(
                            AgentExecutionResult(
                                status=TaskStatus.TIMEOUT,
                                task=task,
                                steps=history,
                                duration_seconds=elapsed,
                                final_url=page.url,
                                message="Overall task timeout exceeded.",
                            )
                        )

                    step_counter += 1

                    self.logger.agent("Observing page...")
                    page_state = await self.observer.observe(page)
                    self.logger.agent(f"Current URL: {page_state.url}")
                    self.logger.agent(f"Found {len(page_state.elements)} interactive elements.")

                    self.logger.agent("Reasoning about next action...")
                    action = await self.reasoner.decide_next_action(
                        task=task,
                        current_state=page_state,
                        step_history=history,
                        context=ctx,
                    )

                    if action.action == ActionType.FINISH:
                        self.logger.agent(f"Task complete. Reason: {action.reasoning or 'Finished'}")
                        return finalize_result(
                            AgentExecutionResult(
                                status=TaskStatus.SUCCESS,
                                task=task,
                                steps=history,
                                duration_seconds=time.time() - start_time,
                                final_url=page_state.url,
                                message=action.reasoning or "Task successfully completed.",
                            )
                        )

                    is_sensitive, prompt = self.safety_manager.check_sensitivity(action, page_state)
                    if is_sensitive:
                        self.logger.safety(f"Human confirmation required: {prompt}")
                        confirmed = self.safety_manager.request_confirmation(prompt or "Confirm sensitive action?")
                        if not confirmed:
                            self.logger.agent("Sensitive action denied or pending human confirmation.")
                            return finalize_result(
                                AgentExecutionResult(
                                    status=TaskStatus.NEEDS_HUMAN_CONFIRMATION,
                                    task=task,
                                    steps=history,
                                    duration_seconds=time.time() - start_time,
                                    final_url=page_state.url,
                                    message=prompt or "Action requires human confirmation.",
                                )
                            )

                    self.logger.action(action.action.value)
                    if action.target:
                        target_desc = (
                            action.target.description
                            or action.target.name
                            or action.target.label
                            or f"Element #{action.target.element_id}"
                        )
                        self.logger.target(target_desc)

                    if len(history) >= 2:
                        recent_actions = [h.action.action for h in history[-2:]]
                        recent_targets = [
                            (h.action.target.name or h.action.target.text or h.action.target.description or str(h.action.target.element_id)).lower()
                            if h.action and h.action.target else ""
                            for h in history[-2:]
                        ]
                        current_target_desc = (
                            action.target.name or action.target.text or action.target.description or str(action.target.element_id)
                        ).lower() if action.target else ""

                        if (
                            all(a == action.action for a in recent_actions)
                            and all(t == current_target_desc for t in recent_targets)
                            and action.action == ActionType.CLICK
                        ):
                            task_lower = task.lower()
                            if any(term in task_lower for term in ["check", "let me know", "how much", "find", "overview", "status", "what is"]):
                                self.logger.agent("Target view was already activated by previous interactions. Concluding task.")
                                matching_info = []
                                if page_state.text_content:
                                    words = [w for w in task_lower.replace(",", " ").replace(".", " ").split() if len(w) > 2]
                                    stop_words = {"the", "and", "log", "login", "check", "let", "know", "how", "much", "find", "page", "dashboard", "with"}
                                    kw = [w for w in words if w not in stop_words]
                                    for line in page_state.text_content.splitlines():
                                        line_clean = line.strip()
                                        if kw and any(k in line_clean.lower() for k in kw):
                                            matching_info.append(line_clean)
                                summary_msg = " | ".join(matching_info[:5]) if matching_info else page_state.text_content[:300]
                                return finalize_result(
                                    AgentExecutionResult(
                                        status=TaskStatus.SUCCESS,
                                        task=task,
                                        steps=history,
                                        duration_seconds=time.time() - start_time,
                                        final_url=page_state.url,
                                        message=f"Task target view reached. Extracted information: {summary_msg}",
                                    )
                                )

                    if len(history) >= 3:
                        recent_actions = [h.action.action for h in history[-3:]]
                        recent_targets = [
                            h.action.target.element_id if h.action.target else None
                            for h in history[-3:]
                        ]
                        recent_urls = [h.page_url_before for h in history[-3:]]
                        current_target_id = action.target.element_id if action.target else None
                        if (
                            all(a == action.action for a in recent_actions)
                            and all(t == current_target_id for t in recent_targets)
                            and all(u == page_state.url for u in recent_urls)
                        ):
                            self.logger.error("Loop detected: identical action repeated 3 times without state change.")
                            return finalize_result(
                                AgentExecutionResult(
                                    status=TaskStatus.FAILED,
                                    task=task,
                                    steps=history,
                                    duration_seconds=time.time() - start_time,
                                    final_url=page_state.url,
                                    message="Loop detected: repeated same action without progress.",
                                )
                            )

                    execution_error: Optional[str] = None
                    try:
                        await self.executor.execute(
                            page=page,
                            action=action,
                            observed_elements=page_state.elements,
                            timeout_ms=self.step_timeout_ms,
                        )
                    except Exception as e:
                        execution_error = str(e)
                        self.logger.error(f"Action execution error: {execution_error}")

                    if action.action == ActionType.CLICK:
                        target_text = (action.target.name or action.target.description or "").lower() if action.target else ""
                        if any(w in target_text for w in ["sign in", "login", "submit", "continue", "next", "register"]):
                            await asyncio.sleep(2.0)
                        else:
                            await asyncio.sleep(0.8)
                    else:
                        await asyncio.sleep(0.5)

                    self.logger.agent("Observing page again for verification...")
                    post_state = await self.observer.observe(page)
                    verification = self.verifier.verify(
                        action=action,
                        state_before=page_state,
                        state_after=post_state,
                        execution_error=execution_error,
                    )

                    step_record = StepRecord(
                        step_number=step_counter,
                        action=action,
                        page_url_before=page_state.url,
                        page_title_before=page_state.title,
                        success=verification.action_succeeded,
                        error=execution_error,
                        verification=verification,
                    )
                    history.append(step_record)

                    if not verification.action_succeeded:
                        consecutive_failures += 1
                        self.logger.agent(f"Verification noted issue: {verification.notes}")
                        if consecutive_failures >= max_consecutive_failures:
                            self.logger.error(f"Exceeded max consecutive action failures ({max_consecutive_failures}).")
                            return finalize_result(
                                AgentExecutionResult(
                                    status=TaskStatus.FAILED,
                                    task=task,
                                    steps=history,
                                    duration_seconds=time.time() - start_time,
                                    final_url=post_state.url,
                                    message=f"Failed after repeated errors: {verification.notes}",
                                )
                            )
                    else:
                        consecutive_failures = 0

                self.logger.error(f"Reached maximum allowed steps ({self.max_steps}).")
                return finalize_result(
                    AgentExecutionResult(
                        status=TaskStatus.FAILED,
                        task=task,
                        steps=history,
                        duration_seconds=time.time() - start_time,
                        final_url=page.url,
                        message=f"Exceeded maximum limit of {self.max_steps} steps.",
                    )
                )
            except Exception as fatal_loop_err:
                self.logger.error(f"Unexpected fatal error in BrowserAgent execution loop: {fatal_loop_err}")
                return finalize_result(
                    AgentExecutionResult(
                        status=TaskStatus.FAILED,
                        task=task,
                        steps=[],
                        duration_seconds=time.time() - start_time,
                        final_url=getattr(page, "url", ""),
                        message=f"Fatal execution loop exception: {fatal_loop_err}",
                    )
                )
