"""Dynamic Page Observer for extracting structured interactive elements and page state.

Injects lightweight, secure client-side JavaScript to introspect the active DOM,
filter visible/interactive nodes, annotate tracking identifiers, detect modal layers,
and harvest notifications and error banners.
"""

import logging
from typing import List, Optional
from playwright.async_api import Page
from qa_automation.core.models import InteractiveElement, PageState

logger = logging.getLogger(__name__)

OBSERVER_JS = """
(() => {
    const isVisible = (el) => {
        if (!el) return false;
        const style = window.getComputedStyle(el);
        if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') return false;
        const rect = el.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0;
    };

    const getElementRole = (el) => {
        const explicitRole = el.getAttribute('role');
        if (explicitRole) return explicitRole.toLowerCase();

        const tag = el.tagName.toLowerCase();
        if (tag === 'button') return 'button';
        if (tag === 'a' && el.hasAttribute('href')) return 'link';
        if (tag === 'select') return 'combobox';
        if (tag === 'textarea') return 'textbox';
        if (tag === 'input') {
            const type = (el.getAttribute('type') || 'text').toLowerCase();
            if (['button', 'submit', 'reset'].includes(type)) return 'button';
            if (['checkbox'].includes(type)) return 'checkbox';
            if (['radio'].includes(type)) return 'radio';
            return 'textbox';
        }
        return tag;
    };

    const getAssociatedLabel = (el) => {
        if (el.id) {
            const labelEl = document.querySelector(`label[for="${el.id}"]`);
            if (labelEl && labelEl.innerText.trim()) return labelEl.innerText.trim();
        }
        const parentLabel = el.closest('label');
        if (parentLabel && parentLabel.innerText.trim()) {
            return parentLabel.innerText.trim();
        }
        const ariaLabel = el.getAttribute('aria-label');
        if (ariaLabel) return ariaLabel.trim();
        const ariaLabelledby = el.getAttribute('aria-labelledby');
        if (ariaLabelledby) {
            const refEl = document.getElementById(ariaLabelledby);
            if (refEl && refEl.innerText.trim()) return refEl.innerText.trim();
        }
        return null;
    };

    const isInteractive = (el) => {
        const tag = el.tagName.toLowerCase();
        if (['button', 'select', 'textarea'].includes(tag)) return true;
        if (tag === 'a' && (el.hasAttribute('href') || el.hasAttribute('role'))) return true;
        if (tag === 'input') {
            const type = (el.getAttribute('type') || 'text').toLowerCase();
            return type !== 'hidden';
        }
        const role = el.getAttribute('role');
        if (role && ['button', 'link', 'textbox', 'checkbox', 'radio', 'combobox', 'tab', 'menuitem'].includes(role.toLowerCase())) {
            return true;
        }
        if (el.hasAttribute('onclick') || el.hasAttribute('tabindex')) {
            return true;
        }
        return false;
    };

    const candidates = Array.from(document.querySelectorAll(
        'button, input, select, textarea, a, [role="button"], [role="link"], [role="textbox"], [role="checkbox"], [role="radio"], [role="combobox"], [role="tab"], [tabindex]'
    )).filter(isInteractive).filter(isVisible);

    const activeModal = document.querySelector('dialog[open], [role="dialog"], [aria-modal="true"], .MuiDialog-root, .modal.show, [role="alertdialog"]');
    const isInModal = (el) => {
        if (!activeModal) return false;
        return activeModal.contains(el);
    };

    const elements = [];
    let counter = 1;

    for (const el of candidates) {
        const tag = el.tagName.toLowerCase();
        const role = getElementRole(el);
        const inputType = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : null;

        const label = getAssociatedLabel(el);
        const placeholder = el.getAttribute('placeholder') || null;
        const ariaLabel = el.getAttribute('aria-label') || null;
        let text = (el.innerText || el.textContent || '').trim();
        if (text.length > 100) text = text.substring(0, 97) + '...';

        let name = ariaLabel || label || null;
        if (!name && (role === 'button' || role === 'link')) {
            name = text || el.getAttribute('value') || null;
        }

        let value = null;
        if (['input', 'textarea', 'select'].includes(tag)) {
            value = el.value || null;
        }
        const isEnabled = !el.disabled && el.getAttribute('aria-disabled') !== 'true';
        let isChecked = null;
        if (inputType === 'checkbox' || inputType === 'radio' || role === 'checkbox' || role === 'radio') {
            isChecked = el.checked || el.getAttribute('aria-checked') === 'true';
        }

        const inModal = isInModal(el);

        el.setAttribute('data-qa-agent-id', counter.toString());

        elements.push({
            id: counter,
            role: role,
            name: name,
            label: label,
            placeholder: placeholder,
            text: text,
            input_type: inputType,
            value: value,
            is_visible: true,
            is_enabled: isEnabled,
            is_checked: isChecked,
            tag_name: tag,
            aria_label: ariaLabel,
            in_modal: inModal
        });
        counter++;
    }

    const errorElements = Array.from(document.querySelectorAll(
        '[role="alert"], .error, .alert-danger, .invalid-feedback, .error-message, [aria-invalid="true"]'
    )).filter(isVisible);
    const errorMessages = errorElements
        .map(e => (e.innerText || e.textContent || '').trim())
        .filter(t => t.length > 0 && t.length < 300);

    const successElements = Array.from(document.querySelectorAll(
        '[role="status"], .success, .alert-success, .success-message'
    )).filter(isVisible);
    const successMessages = successElements
        .map(e => (e.innerText || e.textContent || '').trim())
        .filter(t => t.length > 0 && t.length < 300);

    const getVisibleBodyText = () => {
        try {
            const container = document.querySelector('main, [role="main"], article, #root, #app, body') || document.body;
            if (!container) return '';
            const raw = container.innerText || container.textContent || '';
            const lines = raw.split('\\n')
                .map(l => l.trim())
                .filter(l => l.length > 0 && l.length < 500);
            const seen = new Set();
            const uniqueLines = [];
            for (const line of lines) {
                if (!seen.has(line)) {
                    seen.add(line);
                    uniqueLines.push(line);
                }
                if (uniqueLines.length >= 80) break;
            }
            return uniqueLines.join('\\n');
        } catch (e) {
            return '';
        }
    };
    const textSnippet = getVisibleBodyText();

    return {
        elements: elements,
        error_messages: Array.from(new Set(errorMessages)),
        success_messages: Array.from(new Set(successMessages)),
        text_content: textSnippet
    };
})()
"""


class PageObserver:
    """Observes the browser page and constructs structured PageState models.
    
    Coordinates client-side DOM introspection scripts with Playwright lifecycle
    events to provide complete, up-to-date views of the browser viewport.
    """

    async def observe(self, page: Page) -> PageState:
        """Inspect the current page DOM and return a structured PageState snapshot.

        Waits for DOM content stability, evaluates client-side element extraction,
        handles single-page application (SPA) hydration delays, and deserializes
        element representations into strongly typed InteractiveElement models.

        Args:
            page: Active Playwright Page instance to observe.

        Returns:
            PageState: Strongly-typed snapshot containing URL, title, elements, and alerts.
        """
        try:
            url = page.url
            try:
                title = await page.title()
            except Exception:
                title = ""

            try:
                await page.wait_for_load_state("domcontentloaded", timeout=5000)
            except Exception as err:
                logger.debug("Domcontentloaded wait timeout or suppressed error: %s", err)

            try:
                raw_data = await page.evaluate(OBSERVER_JS)
                if not raw_data.get("elements") and url != "about:blank":
                    try:
                        await page.wait_for_load_state("networkidle", timeout=3000)
                    except Exception:
                        await page.wait_for_timeout(1200)
                    raw_data = await page.evaluate(OBSERVER_JS)
            except Exception as e:
                logger.error("Failed to evaluate DOM observer script: %s", e)
                return PageState(
                    url=url,
                    title=title,
                    elements=[],
                    text_content="",
                    error_messages=[f"Observation error: {str(e)}"],
                )

            interactive_elements: List[InteractiveElement] = []
            for raw in raw_data.get("elements", []):
                try:
                    interactive_elements.append(InteractiveElement(**raw))
                except Exception as parse_err:
                    logger.debug("Failed parsing element representation: %s", parse_err)

            return PageState(
                url=url,
                title=title,
                elements=interactive_elements,
                text_content=raw_data.get("text_content", ""),
                error_messages=raw_data.get("error_messages", []),
                success_messages=raw_data.get("success_messages", []),
            )
        except Exception as fatal_err:
            logger.error("Unexpected failure in PageObserver.observe: %s", fatal_err)
            return PageState(
                url=getattr(page, "url", "unknown"),
                title="Observation Error",
                elements=[],
                text_content="",
                error_messages=[f"Fatal observation failure: {fatal_err}"],
            )
