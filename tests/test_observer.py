"""Tests for dynamic PageObserver."""

import pytest
from playwright.async_api import Page
from qa_automation.observer import PageObserver


@pytest.mark.asyncio
async def test_observer_extracts_elements_and_metadata(page: Page):
    html_content = """
    <!DOCTYPE html>
    <html>
    <head><title>Test Observer Page</title></head>
    <body>
        <h1>Welcome to QA Portal</h1>
        <div role="alert" class="error-message">System maintenance scheduled</div>
        <form>
            <label for="usr-field">User Name</label>
            <input id="usr-field" type="text" placeholder="Your username" />
            
            <input type="password" aria-label="Secret Passcode" placeholder="Enter secret" />
            
            <button type="submit">Sign In Now</button>
            <a href="/forgot">Reset Password</a>
        </form>
    </body>
    </html>
    """
    await page.set_content(html_content)

    observer = PageObserver()
    state = await observer.observe(page)

    assert state.title == "Test Observer Page"
    assert "System maintenance scheduled" in state.error_messages
    assert len(state.elements) >= 4

    roles = [e.role for e in state.elements]
    assert "textbox" in roles
    assert "button" in roles
    assert "link" in roles
    username_el = next(e for e in state.elements if e.label == "User Name")
    assert username_el.placeholder == "Your username"
    assert username_el.is_visible is True

    passcode_el = next(e for e in state.elements if e.input_type == "password")
    assert passcode_el.aria_label == "Secret Passcode"
