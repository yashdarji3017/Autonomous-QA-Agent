"""Tests for Pydantic AI NVIDIA Reasoner."""

import pytest
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from qa_automation.models import ActionType, AgentAction, ElementTarget, PageState
from qa_automation.reasoner.pydantic_ai_reasoner import (
    PydanticAIReasoner,
    create_nvidia_pydantic_agent,
    extract_action_from_error,
    get_nvidia_agent,
    parse_action_from_text,
)


def test_create_nvidia_pydantic_agent():
    agent = create_nvidia_pydantic_agent(
        api_key="nvapi-test-key-mock",
        base_url="https://integrate.api.nvidia.com/v1",
        model_name="nvidia/llama-3.1-nemotron-70b-instruct",
    )
    assert agent is not None
    assert any("autonomous AI browser agent" in str(sp) for sp in agent._system_prompts)


def test_parse_nemotron_nested_tool_call_output():
    nemotron_output = """[
[
  {
    "name": "final_result",
    "parameters": {
      "action": "navigate",
      "target": null,
      "value": "https://example.com",
      "reasoning": "Navigate to the login page of the analytics dashboard."
    }
  }
]"""
    action = parse_action_from_text(nemotron_output)
    assert action.action == ActionType.NAVIGATE
    assert action.value == "https://example.com"
    assert "login page" in action.reasoning


def test_parse_conversational_preamble_output():
    nemotron_output = """The user wants to log in to analytics.nexfal.com and check the admin overview to see how much MB consumed today. The current page shows a landing page with a "Sign In" button (element 1) and also a dialog...
```json
{
  "action": "click",
  "target": {
    "element_id": 1,
    "role": "button",
    "name": "Sign In"
  },
  "value": null,
  "reasoning": "Click sign in button to proceed"
}
```
Hope that helps!"""
    action = parse_action_from_text(nemotron_output)
    assert action.action == ActionType.CLICK
    assert action.target.element_id == 1
    assert action.target.name == "Sign In"


def test_extract_action_from_validation_error():
    err_str = """pydantic_ai.exceptions.ToolRetryError: 1 validation error
__root__
  Invalid JSON: EOF while parsing a list at line 12 column 1 [type=json_invalid, input_value='[\\n[\\n  {\\n    "name": "final_result",\\n    "parameters": {\\n      "action": "click",\\n      "target": {"element_id": 1, "description": "Sign In"},\\n      "value": null,\\n      "reasoning": "Click sign in"\\n    }\\n  }\\n]']"""
    recovered = extract_action_from_error(err_str)
    assert recovered is not None
    assert recovered.action == ActionType.CLICK
    assert recovered.target.element_id == 1


@pytest.mark.asyncio
async def test_pydantic_ai_reasoner_action_decision():
    expected_action = AgentAction(
        action=ActionType.CLICK,
        target=ElementTarget(
            element_id=3,
            description="Sign In button",
            role="button",
            name="Sign In",
        ),
        reasoning="Form is filled. Clicking submit button.",
    )

    test_model = TestModel(
        custom_output_text=expected_action.model_dump_json(),
    )
    test_agent = Agent(
        test_model,
    )

    reasoner = PydanticAIReasoner(agent=test_agent)

    state = PageState(
        url="https://enterprise.portal.com/login",
        title="Sign In",
    )

    action = await reasoner.decide_next_action(
        task="Log in to the enterprise portal.",
        current_state=state,
        step_history=[],
        context={"username": "test@enterprise.com"},
    )

    assert action.action == ActionType.CLICK
    assert action.target is not None
    assert action.target.element_id == 3
    assert action.target.name == "Sign In"
    assert "submit button" in action.reasoning
