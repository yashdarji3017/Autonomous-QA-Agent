"""Browser controller for managing Playwright browser lifecycle.

Handles launching Chromium instances with customized viewport geometries,
context isolation, user agent emulation, and graceful resource cleanup.
"""

import logging
from typing import Any, Dict, Optional
from playwright.async_api import Browser, BrowserContext, Page, async_playwright

logger = logging.getLogger(__name__)


class BrowserController:
    """Manages Playwright browser initialization, context isolation, and page teardown.
    
    Provides both explicit lifecycle methods (start/close) and asynchronous context
    manager support for robust automation workflows.
    """

    def __init__(self, headless: bool = False, viewport: Optional[Dict[str, int]] = None) -> None:
        """Initialize browser controller configuration.

        Args:
            headless: Whether to run the browser in headless mode without a GUI.
            viewport: Viewport dimension dictionary containing width and height in pixels.
        """
        try:
            self.headless = headless
            self.viewport = viewport or {"width": 1280, "height": 1200}
            self._playwright = None
            self._browser: Optional[Browser] = None
            self._context: Optional[BrowserContext] = None
            self._page: Optional[Page] = None
        except Exception as err:
            logger.error("Failed to initialize BrowserController configuration: %s", err)
            raise

    async def start(self) -> Page:
        """Launch Playwright browser, create an isolated context, and spawn the default page.

        Starts the Playwright driver, configures Chromium with sandbox exemptions,
        and provisions an active Page ready for observation and interaction.

        Returns:
            Page: The newly created Playwright page instance.

        Raises:
            RuntimeError: If browser launch or context creation encounters a fatal failure.
        """
        try:
            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(
                headless=self.headless,
                args=["--disable-dev-shm-usage", "--no-sandbox"],
            )
            self._context = await self._browser.new_context(
                viewport=self.viewport,
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) QA-Automation-Agent/1.0",
            )
            self._page = await self._context.new_page()
            return self._page
        except Exception as err:
            logger.error("Failed to start browser instance: %s", err)
            await self.close()
            raise RuntimeError(f"Browser launch failed: {err}") from err

    async def close(self) -> None:
        """Close page, context, browser, and stop the Playwright driver.

        Ensures all underlying browser processes and OS pipes are cleanly released
        without leaking orphan browser processes, even if individual closes error.
        """
        try:
            if self._page:
                try:
                    await self._page.close()
                except Exception as err:
                    logger.debug("Suppressed error closing page: %s", err)
                self._page = None

            if self._context:
                try:
                    await self._context.close()
                except Exception as err:
                    logger.debug("Suppressed error closing context: %s", err)
                self._context = None

            if self._browser:
                try:
                    await self._browser.close()
                except Exception as err:
                    logger.debug("Suppressed error closing browser: %s", err)
                self._browser = None

            if self._playwright:
                try:
                    await self._playwright.stop()
                except Exception as err:
                    logger.debug("Suppressed error stopping playwright: %s", err)
                self._playwright = None
        except Exception as err:
            logger.error("Unexpected error during browser cleanup: %s", err)

    async def __aenter__(self) -> Page:
        """Enter asynchronous context manager by starting browser.

        Returns:
            Page: The active Playwright page instance.
        """
        try:
            return await self.start()
        except Exception as err:
            logger.error("Error entering BrowserController context: %s", err)
            raise

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit asynchronous context manager, ensuring browser teardown.

        Args:
            exc_type: Exception type if raised within context.
            exc_val: Exception instance if raised within context.
            exc_tb: Traceback object if raised within context.
        """
        try:
            await self.close()
        except Exception as err:
            logger.error("Error exiting BrowserController context: %s", err)
