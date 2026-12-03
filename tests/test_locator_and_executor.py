"""Tests for DynamicLocatorResolver and generic PlaywrightActionExecutor."""

import pytest
from playwright.async_api import Page
from qa_automation.executor import PlaywrightActionExecutor
from qa_automation.locator import DynamicLocatorResolver
from qa_automation.models import ActionType, AgentAction, ElementTarget
from qa_automation.observer import PageObserver


@pytest.mark.asyncio
async def test_dynamic_locator_by_role_and_name(page: Page):
    await page.set_content("""
        <div>
            <button class="btn-primary-custom-xyz">Log In Here</button>
            <input type="text" placeholder="Type search term" />
        </div>
    """)
    resolver = DynamicLocatorResolver()
    target = ElementTarget(role="button", name="Log In Here")
    locator = await resolver.resolve(page, target)
    assert await locator.count() == 1
    assert await locator.inner_text() == "Log In Here"

    target_input = ElementTarget(role="textbox", placeholder="Type search term")
    loc_input = await resolver.resolve(page, target_input)
    assert await loc_input.count() == 1


@pytest.mark.asyncio
async def test_executor_generic_actions(page: Page):
    await page.set_content("""
        <form>
            <label for="fld1">Email Address</label>
            <input id="fld1" type="email" />
            <input type="checkbox" id="terms" />
            <label for="terms">I agree</label>
            <button type="button" id="btn-submit">Submit</button>
            <div id="output"></div>
        </form>
        <script>
            document.getElementById('btn-submit').addEventListener('click', () => {
                document.getElementById('output').innerText = 'Submitted successfully!';
            });
        </script>
    """)

    executor = PlaywrightActionExecutor()
    observer = PageObserver()
    state = await observer.observe(page)

    email_el = next(e for e in state.elements if e.label == "Email Address")
    fill_action = AgentAction(
        action=ActionType.FILL,
        target=ElementTarget(element_id=email_el.id, label="Email Address"),
        value="testuser@example.com",
    )
    await executor.execute(page, fill_action, observed_elements=state.elements)
    assert await page.locator("#fld1").input_value() == "testuser@example.com"

    terms_el = next(e for e in state.elements if e.label == "I agree")
    check_action = AgentAction(
        action=ActionType.CHECK,
        target=ElementTarget(element_id=terms_el.id, label="I agree"),
    )
    await executor.execute(page, check_action, observed_elements=state.elements)
    assert await page.locator("#terms").is_checked() is True

    submit_el = next(e for e in state.elements if e.role == "button")
    click_action = AgentAction(
        action=ActionType.CLICK,
        target=ElementTarget(element_id=submit_el.id, name="Submit"),
    )
    await executor.execute(page, click_action, observed_elements=state.elements)
    assert await page.locator("#output").inner_text() == "Submitted successfully!"
