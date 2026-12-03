"""Tests for LLMReasoner."""

import pytest
from qa_automation.models import ActionType, ElementTarget, PageState
from qa_automation.reasoner.llm_reasoner import LLMReasoner


@pytest.mark.asyncio
async def test_llm_reasoner_custom_caller():
    mock_json_response = """
    ```json
    {
      "action": "click",
      "target": {
        "element_id": 2,
        "description": "Sign In button",
        "role": "button",
        "name": "Sign In"
      },
      "value": null,
      "reasoning": "Observed that email and password are submitted. Clicking Sign In.",
      "is_sensitive": false,
      "confirmation_prompt": null
    }
    ```
    """

    def fake_llm(system_prompt: str, user_prompt: str) -> str:
        assert "TASK" in user_prompt
        assert "PAGE" in user_prompt
        return mock_json_response

    reasoner = LLMReasoner(custom_caller=fake_llm)
    state = PageState(url="https://site.com/login", title="Login")
    action = await reasoner.decide_next_action(
        task="Log in to the website",
        current_state=state,
        step_history=[],
        context={"username": "test@test.com"},
    )

    assert action.action == ActionType.CLICK
    assert action.target is not None
    assert action.target.element_id == 2
    assert action.target.name == "Sign In"
    assert "Sign In" in action.reasoning
