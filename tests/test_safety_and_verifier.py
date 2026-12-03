"""Tests for SafetyManager, ActionVerifier, and Logger secret redaction."""

from qa_automation.core.logger import AgentLogger
from qa_automation.core.models import ActionType, AgentAction, ElementTarget, PageState
from qa_automation.core.safety import SafetyManager
from qa_automation.core.verifier import ActionVerifier


def test_safety_manager_detects_sensitive_actions():
    safety = SafetyManager()
    state = PageState(url="https://shop.example.com/checkout", title="Checkout")

    payment_action = AgentAction(
        action=ActionType.CLICK,
        target=ElementTarget(description="Pay ₹5,000", name="Pay Now"),
    )
    is_sensitive, prompt = safety.check_sensitivity(payment_action, state)
    assert is_sensitive is True
    assert prompt is not None
    assert "pay" in prompt.lower()

    search_action = AgentAction(
        action=ActionType.FILL,
        target=ElementTarget(description="Search field", role="textbox"),
        value="laptop",
    )
    is_sensitive, _ = safety.check_sensitivity(search_action, state)
    assert is_sensitive is False


def test_safety_manager_confirmation_callback():
    approved = False

    def callback(prompt: str) -> bool:
        nonlocal approved
        return approved

    safety = SafetyManager(confirmation_callback=callback)

    approved = False
    assert safety.request_confirmation("Confirm transfer?") is False

    approved = True
    assert safety.request_confirmation("Confirm transfer?") is True


def test_action_verifier_detects_url_change_and_errors():
    verifier = ActionVerifier()
    before = PageState(url="https://site.com/login", title="Sign In")
    after = PageState(
        url="https://site.com/login",
        title="Sign In",
        error_messages=["Invalid credentials entered."],
        text_content="Error: Invalid credentials entered. Please try again.",
    )

    action = AgentAction(
        action=ActionType.CLICK,
        target=ElementTarget(description="Sign In"),
    )
    result = verifier.verify(action, before, after)
    assert result.action_succeeded is False
    assert len(result.detected_errors) > 0
    assert "Invalid credentials" in result.detected_errors[0]


def test_logger_masks_secrets():
    logger = AgentLogger(verbose=True)
    logger.register_secret("SuperSecretPass123!")

    record = logger.logger.makeRecord(
        "qa_agent",
        20,
        "test.py",
        1,
        "Submitting password SuperSecretPass123! to form",
        (),
        None,
    )
    formatted = logger.formatter.format(record)
    assert "SuperSecretPass123!" not in formatted
    assert "******" in formatted
