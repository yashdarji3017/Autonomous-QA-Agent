"""Command Line Interface for running QA Automation Browser Agent.

Parses CLI parameters, manages browser controllers, instantiates reasoning engines
(DynamicSemanticReasoner, LLMReasoner, or PydanticAIReasoner), and drives autonomous runs.
"""

import argparse
import asyncio
import logging
import os
import sys
from typing import Optional
from qa_automation.agent import BrowserAgent
from qa_automation.core.browser import BrowserController
from qa_automation.core.logger import AgentLogger
from qa_automation.core.models import TaskStatus
from qa_automation.reasoner.llm_reasoner import LLMReasoner
from qa_automation.reasoner.pydantic_ai_reasoner import PydanticAIReasoner
from qa_automation.reasoner.semantic_reasoner import DynamicSemanticReasoner

logger = logging.getLogger(__name__)


async def run_cli_async(args: argparse.Namespace) -> int:
    """Execute autonomous agent workflow asynchronously according to CLI arguments.

    Configures the requested reasoning backend, provisions a Playwright browser instance,
    navigates to initial target URLs, injects context credentials, and audits the result.

    Args:
        args: Parsed command-line arguments namespace.

    Returns:
        int: Process exit code (0 for SUCCESS, 1 for failure or exceptions).
    """
    browser: Optional[BrowserController] = None
    try:
        try:
            from qa_automation.reasoner.pydantic_ai_reasoner import setup_logfire
            setup_logfire()
        except Exception as logfire_setup_err:
            logger.debug("Logfire initialization notice: %s", logfire_setup_err)

        agent_logger = AgentLogger(verbose=args.verbose)

        if args.use_nvidia:
            agent_logger.agent("Initializing Pydantic AI Reasoner with NVIDIA NIM...")
            reasoner = PydanticAIReasoner(
                api_key=args.api_key,
                model_name=args.model or os.environ.get("NVIDIA_MODEL_NAME", "nvidia/llama-3.1-nemotron-70b-instruct"),
                base_url=args.nvidia_base_url or os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            )
        elif args.use_llm and os.environ.get("OPENAI_API_KEY"):
            agent_logger.agent("Initializing LLMReasoner...")
            reasoner = LLMReasoner(model=args.model)
        else:
            agent_logger.agent("Initializing DynamicSemanticReasoner...")
            reasoner = DynamicSemanticReasoner(logger=agent_logger)

        agent = BrowserAgent(
            reasoner=reasoner,
            logger=agent_logger,
            max_steps=args.max_steps,
            verbose=args.verbose,
        )

        context = {}
        if args.username:
            context["username"] = args.username
            context["email"] = args.username
        if args.password:
            context["password"] = args.password

        is_headless = True
        if args.no_headless or args.headless is False:
            is_headless = False

        browser = BrowserController(headless=is_headless)
        page = await browser.start()

        target_url = args.url
        if not target_url and args.task:
            for token in args.task.split():
                if token.startswith("http://") or token.startswith("https://"):
                    target_url = token.rstrip(".,;\"'")
                    break

        if target_url:
            agent_logger.agent(f"Opening target URL: {target_url}")
            try:
                await page.goto(target_url, wait_until="domcontentloaded", timeout=20000)
            except Exception as nav_err:
                logger.warning("Initial navigation wait notice: %s. Continuing with loaded DOM.", nav_err)
            try:
                await page.wait_for_load_state("networkidle", timeout=3000)
            except Exception:
                await page.wait_for_timeout(1000)

        task_instruction = args.task or "Log in and navigate using provided credentials."
        result = await agent.run(page, task_instruction, context=context)

        agent_logger.agent(f"Task Status: {result.status.value}")
        agent_logger.agent(f"Final Message: {result.message}")
        agent_logger.agent(f"Steps Executed: {len(result.steps)}")

        return 0 if result.status == TaskStatus.SUCCESS else 1
    except Exception as err:
        logging.error("Fatal error during CLI agent execution: %s", err)
        return 1
    finally:
        try:
            import logfire
            logfire.force_flush()
        except Exception:
            pass
        if browser:
            try:
                await browser.close()
            except Exception as close_err:
                logger.debug("Suppressed error closing browser on CLI exit: %s", close_err)


def main() -> None:
    """Parse CLI options and trigger the asynchronous execution loop.

    Registers argument flags for task descriptions, headless modes, API keys,
    NVIDIA model specifications, and execution step bounds.
    """
    try:
        parser = argparse.ArgumentParser(description="AI-driven Playwright Browser Agent")
        parser.add_argument("--task", type=str, help="Task instruction for the agent")
        parser.add_argument("--url", type=str, help="Initial URL to open")
        parser.add_argument("--username", type=str, help="Username or email context")
        parser.add_argument("--password", type=str, help="Password context")
        parser.add_argument("--no-headless", action="store_true", help="Run browser in headed mode")
        parser.add_argument(
            "--headless",
            type=lambda v: str(v).lower() not in ["false", "0", "no"],
            nargs="?",
            const=True,
            default=None,
            help="Run browser in headless mode (e.g. --headless false)",
        )
        parser.add_argument("--use-llm", action="store_true", help="Use generic OpenAI LLM reasoner")
        parser.add_argument("--use-nvidia", action="store_true", help="Use Pydantic AI with NVIDIA NIM API")
        parser.add_argument("--nvidia-base-url", type=str, default="https://integrate.api.nvidia.com/v1", help="NVIDIA NIM API base URL")
        parser.add_argument("--api-key", type=str, default=None, help="API key for NVIDIA or OpenAI")
        parser.add_argument("--model", type=str, default=None, help="Model name (e.g. meta/llama-3.2-11b-vision-instruct)")
        parser.add_argument("--max-steps", type=int, default=25, help="Maximum agent steps")
        parser.add_argument("--verbose", action="store_true", default=True, help="Enable verbose logging")

        args = parser.parse_args()
        exit_code = asyncio.run(run_cli_async(args))
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n[AGENT] Execution cancelled by user.")
        sys.exit(130)
    except Exception as err:
        print(f"[ERROR] CLI invocation failed: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
