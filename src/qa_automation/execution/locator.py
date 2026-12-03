"""Dynamic locator resolver using Playwright's semantic locator APIs.

Translates high-level ElementTarget requests from the AI agent into verified
Playwright Locator objects using accessible roles, labels, placeholders, and element IDs.
"""

import logging
from typing import List, Optional
from playwright.async_api import Locator, Page
from qa_automation.core.models import ElementTarget, InteractiveElement

logger = logging.getLogger(__name__)

_VALID_ARIA_ROLES = {
    "alert", "alertdialog", "application", "article", "banner", "blockquote",
    "button", "caption", "cell", "checkbox", "code", "columnheader", "combobox",
    "complementary", "contentinfo", "definition", "deletion", "dialog", "directory",
    "document", "emphasis", "feed", "figure", "form", "generic", "grid", "gridcell",
    "group", "heading", "img", "insertion", "link", "list", "listbox", "listitem",
    "log", "main", "marquee", "math", "meter", "menu", "menubar", "menuitem",
    "menuitemcheckbox", "menuitemradio", "navigation", "none", "note", "option",
    "paragraph", "presentation", "progressbar", "radio", "radiogroup", "region",
    "row", "rowgroup", "rowheader", "scrollbar", "search", "searchbox", "separator",
    "slider", "spinbutton", "status", "strong", "subscript", "superscript", "switch",
    "tab", "table", "tablist", "tabpanel", "term", "textbox", "time", "timer",
    "toolbar", "tooltip", "tree", "treegrid", "treeitem"
}


class DynamicLocatorResolver:
    """Resolves an ElementTarget chosen by the AI agent into a Playwright Locator.
    
    Prefers semantic, accessible Playwright APIs (get_by_role, get_by_label,
    get_by_placeholder, get_by_text) before falling back to selector hints or descriptions.
    """

    async def resolve(
        self,
        page: Page,
        target: ElementTarget,
        observed_elements: Optional[List[InteractiveElement]] = None,
    ) -> Locator:
        """Resolve an agent's ElementTarget specification to an active Playwright Locator.

        Progressively evaluates resolution strategies:
        1. Explicit element ID tracking attribute (`data-qa-agent-id`).
        2. ARIA role with accessible name (`get_by_role(role, name=name)`).
        3. Form field accessible label (`get_by_label(label)`).
        4. Placeholder text (`get_by_placeholder(placeholder)`).
        5. Visible text content (`get_by_text(text)`).
        6. Unique single-role matches.
        7. Explicit CSS/XPath selector hints.
        8. Semantic description fallback.

        Args:
            page: Active Playwright Page instance.
            target: ElementTarget data structure proposed by the agent.
            observed_elements: Optional list of observed DOM elements for metadata lookup.

        Returns:
            Locator: The matched, interactable Playwright Locator.

        Raises:
            ValueError: If no element on the page matches the target criteria.
        """
        try:
            if target.element_id is not None:
                try:
                    id_loc = page.locator(f'[data-qa-agent-id="{target.element_id}"]')
                    if await id_loc.count() > 0:
                        return id_loc.first
                except Exception as err:
                    logger.debug("Failed resolving by data-qa-agent-id: %s", err)

            matched_elem: Optional[InteractiveElement] = None
            if target.element_id is not None and observed_elements:
                for el in observed_elements:
                    if el.id == target.element_id:
                        matched_elem = el
                        break

            role = target.role or (matched_elem.role if matched_elem else None)
            name = target.name or (matched_elem.name if matched_elem else None)
            label = target.label or (matched_elem.label if matched_elem else None)
            placeholder = target.placeholder or (matched_elem.placeholder if matched_elem else None)
            text = target.text or (matched_elem.text if matched_elem else None)

            if role and name:
                try:
                    normalized_role = role.lower()
                    if normalized_role in _VALID_ARIA_ROLES:
                        loc = page.get_by_role(normalized_role, name=name)
                        if await loc.count() > 0:
                            return loc.first
                except Exception as err:
                    logger.debug("Suppressed error in get_by_role resolution: %s", err)

            if label:
                try:
                    loc = page.get_by_label(label)
                    if await loc.count() > 0:
                        return loc.first
                except Exception as err:
                    logger.debug("Suppressed error in get_by_label resolution: %s", err)

            if placeholder:
                try:
                    loc = page.get_by_placeholder(placeholder)
                    if await loc.count() > 0:
                        return loc.first
                except Exception as err:
                    logger.debug("Suppressed error in get_by_placeholder resolution: %s", err)

            if text:
                try:
                    loc = page.get_by_text(text, exact=False)
                    if await loc.count() > 0:
                        return loc.first
                except Exception as err:
                    logger.debug("Suppressed error in get_by_text resolution: %s", err)

            if role and role.lower() in {"button", "textbox", "checkbox", "radio", "combobox", "link"}:
                try:
                    loc = page.get_by_role(role.lower())
                    if await loc.count() == 1:
                        return loc.first
                except Exception as err:
                    logger.debug("Suppressed error in single-role resolution: %s", err)

            if target.selector:
                try:
                    loc = page.locator(target.selector)
                    if await loc.count() > 0:
                        return loc.first
                except Exception as err:
                    logger.debug("Suppressed error in selector resolution: %s", err)

            if target.description:
                try:
                    loc = page.get_by_text(target.description, exact=False)
                    if await loc.count() > 0:
                        return loc.first
                except Exception as err:
                    logger.debug("Suppressed error in description resolution: %s", err)

            raise ValueError(
                f"Unable to resolve dynamic element target: id={target.element_id}, "
                f"role={role}, name={name}, label={label}, placeholder={placeholder}, "
                f"description={target.description}"
            )
        except Exception as err:
            logger.error("Element resolution encountered error: %s", err)
            raise
