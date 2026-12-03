"""Pytest fixtures for Playwright browser testing."""

import pytest
import pytest_asyncio
from qa_automation.browser import BrowserController


@pytest_asyncio.fixture
async def page():
    """Async fixture providing an isolated Playwright Page for each test."""
    controller = BrowserController(headless=True)
    page_instance = await controller.start()
    try:
        yield page_instance
    finally:
        await controller.close()
