"""Logger module for QA Automation with credential redaction and configurable verbosity.

Provides specialized formatting to scrub sensitive tokens, passwords, and secrets
from stdout and logs while outputting structured lifecycle events for the browser agent.
"""

import logging
import re
from typing import Any, Dict, Optional, Set

_SENSITIVE_PATTERNS = [
    re.compile(r"(password['\"]?\s*[:=]\s*['\"])([^'\"]+)(['\"])", re.IGNORECASE),
    re.compile(r"(secret['\"]?\s*[:=]\s*['\"])([^'\"]+)(['\"])", re.IGNORECASE),
    re.compile(r"(token['\"]?\s*[:=]\s*['\"])([^'\"]+)(['\"])", re.IGNORECASE),
    re.compile(r"(api[_-]?key['\"]?\s*[:=]\s*['\"])([^'\"]+)(['\"])", re.IGNORECASE),
    re.compile(r"(credentials['\"]?\s*[:=]\s*['\"])([^'\"]+)(['\"])", re.IGNORECASE),
]


class RedactingFormatter(logging.Formatter):
    """Custom logging formatter that redacts sensitive values and credentials from output.
    
    Scans record messages against dynamically registered secret strings and common
    regex patterns representing passwords, API keys, and authentication tokens.
    """

    def __init__(self, fmt: Optional[str] = None, sensitive_values: Optional[Set[str]] = None) -> None:
        """Initialize the redacting log formatter.

        Args:
            fmt: Log formatting template string.
            sensitive_values: Initial collection of secret strings to redact.
        """
        try:
            super().__init__(fmt)
            self.sensitive_values: Set[str] = set(sensitive_values) if sensitive_values else set()
        except Exception:
            super().__init__(fmt)
            self.sensitive_values = set()

    def add_sensitive_value(self, val: str) -> None:
        """Register an explicit sensitive value to redact from all log output.

        Args:
            val: The confidential plain-text string (password, token, etc.).
        """
        try:
            if val and len(val) > 2:
                self.sensitive_values.add(val)
        except Exception:
            pass

    def format(self, record: logging.LogRecord) -> str:
        """Format the specified log record, stripping all detected sensitive values.

        Applies registered exact match replacements followed by regex pattern scrubbing.

        Args:
            record: The logging.LogRecord instance to format and sanitize.

        Returns:
            str: The sanitized log message string with secrets masked as '******'.
        """
        try:
            msg = super().format(record)
            for val in self.sensitive_values:
                if val in msg:
                    msg = msg.replace(val, "******")
            for pattern in _SENSITIVE_PATTERNS:
                msg = pattern.sub(r"\1******\3", msg)
            return msg
        except Exception:
            try:
                return str(record.getMessage())
            except Exception:
                return "<unformattable log record>"


class AgentLogger:
    """Specialized logger producing structured, classified agent activity output.
    
    Manages console stream handlers with redacting formatters and provides
    semantic log channels for actions, targets, Playwright events, and safety alerts.
    """

    def __init__(self, name: str = "qa_agent", verbose: bool = True) -> None:
        """Initialize the AgentLogger instance with standard stream handlers.

        Args:
            name: Root logger name identifier.
            verbose: Flag determining whether debug statements are printed.
        """
        try:
            self.logger = logging.getLogger(name)
            self.logger.setLevel(logging.DEBUG if verbose else logging.INFO)
            self.formatter = RedactingFormatter("%(message)s")
            self.verbose = verbose

            self.logger.handlers.clear()
            handler = logging.StreamHandler()
            handler.setFormatter(self.formatter)
            self.logger.addHandler(handler)
            self.logger.propagate = False
        except Exception as err:
            logging.basicConfig(level=logging.INFO)
            self.logger = logging.getLogger(name)
            self.verbose = verbose

    def register_secret(self, secret: str) -> None:
        """Register a sensitive credential so it never appears in any log stream.

        Args:
            secret: Plaintext secret or password to mask.
        """
        try:
            self.formatter.add_sensitive_value(secret)
        except Exception as err:
            self.error(f"Failed to register secret in redacting formatter: {err}")

    def agent(self, msg: str) -> None:
        """Log a high-level autonomous agent lifecycle or status message.

        Args:
            msg: Descriptive status message from the agent loop.
        """
        try:
            self.logger.info(f"[AGENT] {msg}")
        except Exception:
            print(f"[AGENT] {msg}")

    def action(self, action_name: str) -> None:
        """Log the specific browser action type selected for execution.

        Args:
            action_name: Name of the action being invoked (click, fill, navigate, etc.).
        """
        try:
            self.logger.info(f"[ACTION] {action_name}")
        except Exception:
            print(f"[ACTION] {action_name}")

    def target(self, target_desc: str) -> None:
        """Log the target DOM element or destination for an action.

        Args:
            target_desc: Human-readable target descriptor or locator.
        """
        try:
            self.logger.info(f"[TARGET] {target_desc}")
        except Exception:
            print(f"[TARGET] {target_desc}")

    def playwright(self, msg: str) -> None:
        """Log operational output from the underlying Playwright execution layer.

        Args:
            msg: Playwright interaction status or event summary.
        """
        try:
            self.logger.info(f"[PLAYWRIGHT] {msg}")
        except Exception:
            print(f"[PLAYWRIGHT] {msg}")

    def safety(self, msg: str) -> None:
        """Log a safety guard warning or human confirmation request.

        Args:
            msg: Safety restriction or confirmation alert details.
        """
        try:
            self.logger.warning(f"[SAFETY] {msg}")
        except Exception:
            print(f"[SAFETY] {msg}")

    def debug(self, msg: str) -> None:
        """Log fine-grained diagnostics when verbose debugging is activated.

        Args:
            msg: Detailed debugging trace information.
        """
        try:
            if self.verbose:
                self.logger.debug(f"[DEBUG] {msg}")
        except Exception:
            pass

    def error(self, msg: str) -> None:
        """Log execution errors, locator failures, or task exceptions.

        Args:
            msg: Detailed error description or traceback summary.
        """
        try:
            self.logger.error(f"[ERROR] {msg}")
        except Exception:
            print(f"[ERROR] {msg}")
