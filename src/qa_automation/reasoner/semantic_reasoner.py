"""Dynamic Semantic Reasoner: interprets page state dynamically without hardcoded selectors.

Analyzes accessibility trees, form labels, dialog states, and context tokens to autonomously
drive form submissions, multi-step authentications, navigation, and terminal completions.
"""

import logging
from typing import Any, Dict, List, Optional
from qa_automation.core.models import (
    ActionType,
    AgentAction,
    ElementTarget,
    InteractiveElement,
    PageState,
    StepRecord,
)
from qa_automation.reasoner.base import BaseReasoner

logger = logging.getLogger(__name__)


class DynamicSemanticReasoner(BaseReasoner):
    """Dynamic reasoner that evaluates page elements semantically according to user task.
    
    Operates without hardcoded selectors or preordained action sequences by interpreting
    ARIA roles, semantic names, form associations, and modal scoping in real time.
    """

    def __init__(self, logger: Optional[Any] = None) -> None:
        """Initialize the dynamic semantic reasoner.

        Args:
            logger: Optional logging instance for diagnostic tracing.
        """
        try:
            self.logger = logger
        except Exception as err:
            logger.error("Failed initializing DynamicSemanticReasoner: %s", err)

    async def decide_next_action(
        self,
        task: str,
        current_state: PageState,
        step_history: List[StepRecord],
        context: Optional[Dict[str, Any]] = None,
    ) -> AgentAction:
        """Observe task goals and current page state to choose the next semantic action.

        Evaluates prior error recovery, terminal alerts, MFA challenges, authenticated
        dashboard transitions, active modal scoping, credential input fields, and task verbs.

        Args:
            task: Natural language user instruction or automation objective.
            current_state: Current observed DOM snapshot and active interactive elements.
            step_history: Sequence of previous actions, outcomes, and verifications.
            context: Optional runtime variables (credentials, endpoints, flags).

        Returns:
            AgentAction: Chosen action specification to dispatch to Playwright.
        """
        try:
            ctx = context or {}
            task_lower = task.lower()

            if step_history and not step_history[-1].success:
                last_err = step_history[-1].error or ""
                if "not visible" in last_err.lower() or "timeout" in last_err.lower():
                    return AgentAction(
                        action=ActionType.SCROLL,
                        value="down",
                        reasoning="Previous action timed out or element was not visible. Scrolling down to reveal element.",
                    )

            if current_state.error_messages:
                err_text = " ".join(current_state.error_messages).lower()
                if "invalid credentials" in err_text or "incorrect password" in err_text:
                    return AgentAction(
                        action=ActionType.FINISH,
                        reasoning=f"Login failed due to invalid credentials detected on page: {current_state.error_messages[0]}",
                    )

            text_lower = (current_state.text_content or "").lower()
            if any(term in text_lower for term in ["enter otp", "mfa code", "verification code", "security code"]):
                otp_input = self._find_element_by_semantic_match(
                    current_state.elements,
                    roles=["textbox"],
                    keywords=["otp", "code", "verification", "pin"],
                )
                if otp_input:
                    return AgentAction(
                        action=ActionType.REQUEST_CONFIRMATION,
                        value="Please provide the MFA/OTP code to continue.",
                        reasoning="Detected multi-factor authentication prompt requiring user code.",
                    )

            if any(term in task_lower for term in ["login", "log in", "sign in"]):
                url_lower = current_state.url.lower()
                title_lower = current_state.title.lower()
                user_id = (ctx.get("email") or ctx.get("username") or "").lower()

                password_present = any(e.input_type == "password" for e in current_state.elements)
                user_profile_visible = bool(user_id and user_id in text_lower and not password_present)
                has_dashboard_indicators = any(
                    term in url_lower or term in title_lower or term in text_lower
                    for term in ["dashboard", "account", "home", "my orders", "welcome", "overview", "apps tracked", "workspace"]
                )

                if (user_profile_visible or has_dashboard_indicators) and not password_present:
                    if not any(term in url_lower for term in ["/login", "/signin", "/auth"]):
                        clicked_names = {
                            (h.action.target.name or h.action.target.text or h.action.target.description or "").lower()
                            for h in step_history if h.action and h.action.target
                        }

                        target_nav_elem = None
                        for elem in current_state.elements:
                            if elem.role in ["button", "link", "tab"]:
                                el_name = (elem.name or elem.text or "").strip().lower()
                                if el_name and len(el_name) > 2 and el_name in task_lower:
                                    if el_name not in clicked_names:
                                        target_nav_elem = elem
                                        break

                        if target_nav_elem:
                            return AgentAction(
                                action=ActionType.CLICK,
                                target=self._to_target(target_nav_elem, target_nav_elem.name or target_nav_elem.text),
                                reasoning=f"Navigating to {target_nav_elem.name or target_nav_elem.text} as requested in task.",
                            )

                        matched_info = []
                        if current_state.text_content:
                            task_words = [w for w in task_lower.replace(",", " ").replace(".", " ").split() if len(w) > 2]
                            stop_words = {"the", "and", "log", "login", "check", "let", "know", "how", "much", "find", "page", "dashboard", "with"}
                            keywords = [w for w in task_words if w not in stop_words]
                            for line in current_state.text_content.splitlines():
                                line_clean = line.strip()
                                line_lower = line_clean.lower()
                                if keywords and any(w in line_lower for w in keywords):
                                    matched_info.append(line_clean)

                        if matched_info:
                            info_summary = " | ".join(matched_info[:5])
                            return AgentAction(
                                action=ActionType.FINISH,
                                reasoning=f"Information retrieved from page: {info_summary}",
                            )

                        return AgentAction(
                            action=ActionType.FINISH,
                            reasoning="Destination reached: verified successful authenticated state on dashboard/account.",
                        )

            active_elements = self._get_active_scope(current_state.elements)

            username_val = ctx.get("username") or ctx.get("email")
            password_val = ctx.get("password")

            password_elem = self._find_password_field(active_elements) or self._find_password_field(current_state.elements)
            identifier_elem = self._find_identifier_field(active_elements) or self._find_identifier_field(current_state.elements)

            if identifier_elem and username_val and (not identifier_elem.value or identifier_elem.value != username_val):
                return AgentAction(
                    action=ActionType.FILL,
                    target=self._to_target(identifier_elem, "Username/Email input"),
                    value=username_val,
                    reasoning=f"Found identifier field with label/placeholder '{identifier_elem.label or identifier_elem.placeholder or identifier_elem.name}'. Filling username/email.",
                )

            if password_elem and password_val and (not password_elem.value or password_elem.value == ""):
                return AgentAction(
                    action=ActionType.FILL,
                    target=self._to_target(password_elem, "Password input"),
                    value=password_val,
                    reasoning=f"Found password field with label/placeholder '{password_elem.label or password_elem.placeholder or password_elem.name}'. Filling password.",
                )

            if identifier_elem and not password_elem:
                continue_btn = self._find_element_by_semantic_match(
                    active_elements,
                    roles=["button"],
                    keywords=["continue", "next", "proceed", "sign in", "login", "submit"],
                ) or self._find_element_by_semantic_match(
                    current_state.elements,
                    roles=["button"],
                    keywords=["continue", "next", "proceed", "sign in", "login", "submit"],
                )
                if continue_btn:
                    return AgentAction(
                        action=ActionType.CLICK,
                        target=self._to_target(continue_btn, "Next/Continue step button"),
                        reasoning=f"Identified multi-step login progression button '{continue_btn.name or continue_btn.text}'. Advancing to next step.",
                    )

            if password_elem and password_elem.value:
                post_password_buttons = [e for e in active_elements if e.id > password_elem.id and e.role == "button"]
                submit_btn = self._find_element_by_semantic_match(
                    post_password_buttons,
                    roles=["button"],
                    keywords=["sign in to", "sign in", "login", "log in", "submit", "continue", "verify"],
                )
                if not submit_btn:
                    submit_btn = self._find_element_by_semantic_match(
                        active_elements,
                        roles=["button"],
                        keywords=["sign in to", "sign in", "login", "log in", "submit", "continue", "verify"],
                    ) or self._find_element_by_semantic_match(
                        current_state.elements,
                        roles=["button"],
                        keywords=["sign in to", "sign in", "login", "log in", "submit", "continue", "verify"],
                    )
                if submit_btn:
                    return AgentAction(
                        action=ActionType.CLICK,
                        target=self._to_target(submit_btn, "Login submission button"),
                        reasoning=f"Credentials populated. Submitting login via '{submit_btn.name or submit_btn.text}' button.",
                    )

            for word in ["dashboard", "account", "profile", "orders", "continue", "submit", "start"]:
                if word in task_lower:
                    elem = self._find_element_by_semantic_match(
                        current_state.elements,
                        roles=["button", "link"],
                        keywords=[word],
                    )
                    if elem:
                        return AgentAction(
                            action=ActionType.CLICK,
                            target=self._to_target(elem, f"{word.capitalize()} element"),
                            reasoning=f"Matched target element for '{word}' from task instruction.",
                        )

            if not step_history and ("http://" in task or "https://" in task):
                for token in task.split():
                    if token.startswith("http://") or token.startswith("https://"):
                        url = token.rstrip(".,;\"'")
                        return AgentAction(
                            action=ActionType.NAVIGATE,
                            value=url,
                            reasoning=f"Navigating to task URL: {url}",
                        )

            for elem in current_state.elements:
                elem_text = f"{elem.name or ''} {elem.text or ''}".lower()
                if any(term in elem_text for term in ["pay", "checkout", "buy now", "place order", "delete"]):
                    return AgentAction(
                        action=ActionType.REQUEST_CONFIRMATION,
                        value=f"Agent observed sensitive action button '{elem.name or elem.text}'. Human confirmation required.",
                        is_sensitive=True,
                        reasoning="Detected potentially irreversible action.",
                    )

            return AgentAction(
                action=ActionType.FINISH,
                reasoning="No further actions required; task considered complete.",
            )
        except Exception as err:
            logger.error("Error in DynamicSemanticReasoner.decide_next_action: %s", err)
            return AgentAction(
                action=ActionType.FINISH,
                reasoning=f"Reasoning terminated due to error: {err}",
            )

    def _find_password_field(self, elements: List[InteractiveElement]) -> Optional[InteractiveElement]:
        """Locate an active password or passcode input field from candidate elements.

        Args:
            elements: List of InteractiveElement candidate objects to inspect.

        Returns:
            Optional[InteractiveElement]: The matched password field, or None if absent.
        """
        try:
            for el in elements:
                if el.input_type == "password":
                    return el
                text_corpus = f"{el.label or ''} {el.placeholder or ''} {el.name or ''}".lower()
                if "password" in text_corpus or "passcode" in text_corpus:
                    return el
            return None
        except Exception as err:
            logger.debug("Suppressed error locating password field: %s", err)
            return None

    def _find_identifier_field(self, elements: List[InteractiveElement]) -> Optional[InteractiveElement]:
        """Locate a username, email, or account identifier input field.

        Args:
            elements: Candidate InteractiveElement collection from the observed page.

        Returns:
            Optional[InteractiveElement]: The identified username/email input element, or None.
        """
        try:
            keywords = ["email", "e-mail", "username", "user id", "userid", "work email", "account id", "identifier", "login"]
            for el in elements:
                if el.role in {"textbox"} and el.input_type != "password":
                    text_corpus = f"{el.label or ''} {el.placeholder or ''} {el.name or ''}".lower()
                    if any(kw in text_corpus for kw in keywords):
                        return el
                    if el.input_type == "email":
                        return el

            textboxes = [e for e in elements if e.role == "textbox" and e.input_type != "password" and e.is_visible]
            if len(textboxes) == 1:
                return textboxes[0]

            return None
        except Exception as err:
            logger.debug("Suppressed error locating identifier field: %s", err)
            return None

    def _find_element_by_semantic_match(
        self,
        elements: List[InteractiveElement],
        roles: List[str],
        keywords: List[str],
    ) -> Optional[InteractiveElement]:
        """Find the first element matching both specified ARIA roles and keyword patterns.

        Args:
            elements: Candidate InteractiveElement instances to search.
            roles: Permitted ARIA roles (e.g. ['button', 'link']).
            keywords: Strings to search for within name, text, label, or placeholder.

        Returns:
            Optional[InteractiveElement]: First matched element or None.
        """
        try:
            for el in elements:
                if el.role in roles:
                    content = f"{el.name or ''} {el.text or ''} {el.label or ''} {el.placeholder or ''}".lower()
                    for kw in keywords:
                        if kw in content:
                            return el
            return None
        except Exception as err:
            logger.debug("Suppressed error in semantic element match: %s", err)
            return None

    def _get_active_scope(self, elements: List[InteractiveElement]) -> List[InteractiveElement]:
        """Filter candidate elements to the active modal layer if a dialog is open.

        Args:
            elements: Complete list of interactive elements found across the DOM.

        Returns:
            List[InteractiveElement]: Modal-scoped elements if present, otherwise all elements.
        """
        try:
            modal_elements = [e for e in elements if e.in_modal]
            return modal_elements if modal_elements else elements
        except Exception as err:
            logger.debug("Suppressed error determining active scope: %s", err)
            return elements

    def _to_target(self, el: InteractiveElement, desc: str) -> ElementTarget:
        """Convert an InteractiveElement instance into an ElementTarget specification.

        Args:
            el: Source InteractiveElement to convert.
            desc: Semantic description explaining target selection purpose.

        Returns:
            ElementTarget: Target model ready to be encapsulated in AgentAction.
        """
        try:
            return ElementTarget(
                element_id=el.id,
                description=desc,
                role=el.role,
                name=el.name or el.text,
                label=el.label,
                placeholder=el.placeholder,
                text=el.text,
            )
        except Exception as err:
            logger.error("Failed building ElementTarget from element %s: %s", el.id, err)
            return ElementTarget(element_id=el.id, description=desc)
