"""Pydantic AI Reasoner for NVIDIA NIM / OpenAI-compatible API.

Implements agentic reasoning via Pydantic AI and NVIDIA NIM endpoints, providing
structured action validation, resilient JSON parsing, error-string recovery, and
automatic semantic fallback for uninterrupted browser automation workflows.
"""

from dotenv import load_dotenv
load_dotenv()

import asyncio
from contextlib import nullcontext
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider

from qa_automation.reasoner.llm_reasoner import SYSTEM_PROMPT
from qa_automation.core.models import ActionType, AgentAction, ElementTarget, PageState, StepRecord
from qa_automation.reasoner.base import BaseReasoner, extract_dynamic_json
from qa_automation.reasoner.semantic_reasoner import DynamicSemanticReasoner

logger = logging.getLogger(__name__)

os.environ["PYDANTIC_AI_NO_BANNER"] = "1"

try:
    import logfire
except ImportError:
    logfire = None


DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "meta/llama-3.2-11b-vision-instruct"

_cached_nvidia_agent: Optional[Agent] = None


def parse_action_from_text(raw_str: str) -> AgentAction:
    """Robustly extract and validate an AgentAction from model response text or nested formats.

    Dynamically parses JSON payloads without regex dependency, flattens nested list wrappers
    (`[[{...}]]`), and unwraps parameter dictionaries.

    Args:
        raw_str: Raw text output received from the language model.

    Returns:
        AgentAction: Deserialized and validated browser action.

    Raises:
        ValueError: If JSON extraction fails to recover an action payload.
    """
    try:
        parsed = extract_dynamic_json(raw_str)
        if parsed is None:
            raise ValueError(f"Could not parse action from text: {raw_str[:200]}")

        while isinstance(parsed, list) and len(parsed) > 0:
            parsed = parsed[0]

        if isinstance(parsed, dict) and "parameters" in parsed:
            parsed = parsed["parameters"]

        return AgentAction.model_validate(parsed)
    except Exception as err:
        logger.error("parse_action_from_text error: %s", err)
        raise


def extract_action_from_error(error_msg: str) -> Optional[AgentAction]:
    """Recover an AgentAction if Pydantic AI failed during validation of model text output.

    Dynamically extracts JSON fragments from error message tracebacks without regex dependency.

    Args:
        error_msg: Exception message string from Pydantic AI or ValidationError.

    Returns:
        Optional[AgentAction]: Recovered action model if successfully parsed; None otherwise.
    """
    try:
        for marker in ["input_value='", 'input_value="']:
            idx = error_msg.find(marker)
            if idx != -1:
                quote_char = marker[-1]
                start_pos = idx + len(marker)
                end_pos = error_msg.find(quote_char, start_pos)
                if end_pos != -1:
                    sub = error_msg[start_pos:end_pos]
                    try:
                        unescaped = sub.encode("utf-8").decode("unicode_escape", errors="ignore")
                    except Exception:
                        unescaped = sub.replace("\\n", "\n").replace('\\"', '"')
                    parsed = extract_dynamic_json(unescaped)
                    if parsed:
                        while isinstance(parsed, list) and len(parsed) > 0:
                            parsed = parsed[0]
                        if isinstance(parsed, dict) and "parameters" in parsed:
                            parsed = parsed["parameters"]
                        return AgentAction.model_validate(parsed)

        parsed = extract_dynamic_json(error_msg)
        if parsed is not None:
            while isinstance(parsed, list) and len(parsed) > 0:
                parsed = parsed[0]
            if isinstance(parsed, dict) and "parameters" in parsed:
                parsed = parsed["parameters"]
            return AgentAction.model_validate(parsed)
        return None
    except Exception as err:
        logger.debug("Failed extracting action from error string: %s", err)
        return None


def setup_logfire() -> bool:
    """Initialize Logfire configuration and instrument Pydantic AI for tracing.

    Configures the Logfire telemetry pipeline and instruments Pydantic AI agent executions
    with full prompt content and binary payloads included.

    Returns:
        bool: True if Logfire is successfully configured and active; False otherwise.
    """
    try:
        if logfire is None:
            return False
        logfire.configure(send_to_logfire=True)
        logfire.instrument_pydantic_ai(include_content=True, include_binary_content=True)
        try:
            logfire.instrument_openai(version=[1, 2])
        except Exception as oai_err:
            logger.debug("OpenAI instrumentation notice: %s", oai_err)
        return True
    except Exception as err:
        logger.debug("Logfire setup suppressed: %s", err)
        return False


def create_nvidia_pydantic_agent(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> Agent:
    """Create and configure a Pydantic AI agent instance for the NVIDIA NIM API.

    Resolves API keys, initializes OpenAIProvider pointing to NVIDIA NIM endpoints,
    applies model parameters, sets system prompts, and attaches telemetry instrumentation.

    Args:
        api_key: NVIDIA or OpenAI API key.
        base_url: Base URL for NVIDIA NIM endpoint.
        model_name: Name of the hosted model (e.g. meta/llama-3.2-11b-vision-instruct).
        temperature: Sampling temperature for generation.
        max_tokens: Maximum tokens in response.

    Returns:
        Agent: Configured Pydantic AI agent.

    Raises:
        ValueError: If no valid API key is found in arguments or environment.
    """
    try:
        if logfire:
            try:
                setup_logfire()
            except Exception as setup_err:
                logger.debug("Logfire pre-agent setup suppressed: %s", setup_err)

        key = api_key or os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "NVIDIA API Key not found. Please provide api_key or set the NVIDIA_API_KEY environment variable."
            )

        endpoint = base_url or os.environ.get("NVIDIA_BASE_URL", DEFAULT_NVIDIA_BASE_URL)
        model = model_name or os.environ.get("NVIDIA_MODEL_NAME", DEFAULT_NVIDIA_MODEL)

        provider = OpenAIProvider(base_url=endpoint, api_key=key.strip())
        chat_model = OpenAIChatModel(model, provider=provider)
        settings = OpenAIChatModelSettings(
            temperature=temperature,
            max_tokens=max_tokens,
        )

        agent = Agent(
            chat_model,
            system_prompt=SYSTEM_PROMPT,
            model_settings=settings,
        )

        if logfire:
            try:
                logfire.instrument_pydantic_ai(agent, include_content=True, include_binary_content=True)
            except Exception as logfire_err:
                logger.debug("Logfire instrumentation suppressed: %s", logfire_err)

        return agent
    except Exception as err:
        logger.error("Failed to create NVIDIA Pydantic Agent: %s", err)
        raise


def get_nvidia_agent(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Optional[Agent]:
    """Lazily initialize or return the singleton Pydantic AI agent instance for NVIDIA.

    Args:
        api_key: Optional NVIDIA API key override.
        base_url: Optional endpoint URL override.
        model_name: Optional model identifier override.

    Returns:
        Optional[Agent]: Cached or newly constructed Agent instance, or None if initialization fails.
    """
    global _cached_nvidia_agent
    try:
        if _cached_nvidia_agent is None:
            _cached_nvidia_agent = create_nvidia_pydantic_agent(
                api_key=api_key,
                base_url=base_url,
                model_name=model_name,
            )
        return _cached_nvidia_agent
    except Exception as err:
        logger.error("Failed obtaining cached NVIDIA agent: %s", err)
        _cached_nvidia_agent = None
        return None


class PydanticAIReasoner(BaseReasoner):
    """Reasoner powered by Pydantic AI and the NVIDIA API (or compatible LLM providers).
    
    Orchestrates observation prompts, communicates with remote NIM models, manages
    resilient timeouts, and provides transparent fallback to DynamicSemanticReasoner.
    """

    def __init__(
        self,
        agent: Optional[Agent] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        """Initialize the PydanticAIReasoner engine.

        Args:
            agent: Pre-configured Pydantic AI Agent instance.
            api_key: Optional NVIDIA API key.
            base_url: Optional custom NIM endpoint URL.
            model_name: Optional target model name string.
        """
        try:
            self.model_name = model_name or os.environ.get("NVIDIA_MODEL_NAME", DEFAULT_NVIDIA_MODEL)
            if agent is not None:
                self.agent = agent
            else:
                self.agent = create_nvidia_pydantic_agent(
                    api_key=api_key,
                    base_url=base_url,
                    model_name=self.model_name,
                )
        except Exception as err:
            logger.error("Failed initializing PydanticAIReasoner: %s", err)
            raise

    async def decide_next_action(
        self,
        task: str,
        current_state: PageState,
        step_history: List[StepRecord],
        context: Optional[Dict[str, Any]] = None,
    ) -> AgentAction:
        """Query NVIDIA NIM through Pydantic AI to determine the next browser action.

        Implements safety sanitization for prompt previews, enforces a 25-second execution
        timeout, parses unstructured model outputs, and falls back gracefully to semantic reasoning.

        Args:
            task: The natural language objective for the browser agent.
            current_state: Observed PageState including interactive elements and alerts.
            step_history: Audit history of previously executed steps and verification notes.
            context: Optional runtime variables (credentials, endpoints, flags).

        Returns:
            AgentAction: Validated browser action model.

        Raises:
            RuntimeError: If all reasoning methods (including fallback) fail to produce an action.
        """
        try:
            ctx_info = ""
            if context:
                safe_ctx = {}
                for k, v in context.items():
                    if "password" in k.lower() or "secret" in k.lower() or "token" in k.lower():
                        safe_ctx[k] = "<PROVIDED_IN_CREDENTIALS>"
                    else:
                        safe_ctx[k] = str(v)
                ctx_info = f"\nTask Context / Credentials: {safe_ctx}"

            history_summary = []
            for step in step_history[-5:]:
                target_info = ""
                if step.action.target:
                    name_or_desc = step.action.target.name or step.action.target.label or step.action.target.description
                    if name_or_desc:
                        target_info = f" on '{name_or_desc}'"
                    elif step.action.target.element_id is not None:
                        target_info = f" on element #{step.action.target.element_id}"
                val_info = f" with value '{step.action.value}'" if step.action.value else ""
                status_str = "succeeded" if step.success else "failed"
                verification_note = f" [{step.verification.notes}]" if step.verification and step.verification.notes else ""
                history_summary.append(
                    f"Step {step.step_number}: {step.action.action.value}{target_info}{val_info} -> {status_str}{verification_note}"
                )

            prompt_text = (
                f"TASK: {task}{ctx_info}\n\n"
                f"RECENT HISTORY:\n"
                + ("\n".join(history_summary) if history_summary else "No previous steps.")
                + "\n\nCURRENT PAGE STATE:\n"
                + current_state.to_formatted_observation()
            )

            step_idx = len(step_history) + 1
            span_ctx = (
                logfire.span(
                    "Reasoning Step {step}: {model}",
                    step=step_idx,
                    model=self.model_name,
                    task=task,
                    input=prompt_text,
                    url=current_state.url,
                )
                if logfire
                else nullcontext()
            )

            with span_ctx as span:
                action: Optional[AgentAction] = None
                t0 = time.time()
                print(f"[AGENT] Querying NVIDIA NIM model '{self.model_name}'...")
                try:
                    result = await asyncio.wait_for(self.agent.run(prompt_text), timeout=25.0)
                    if isinstance(result.output, AgentAction):
                        action = result.output
                    elif isinstance(result.output, str):
                        action = parse_action_from_text(result.output)
                    elif isinstance(result.output, dict):
                        action = AgentAction.model_validate(result.output)
                    else:
                        action = parse_action_from_text(str(result.output))
                except asyncio.TimeoutError:
                    print(f"[WARNING] NVIDIA NIM model '{self.model_name}' timed out after 25s (model may not exist on NVIDIA NIM or queue is full).")
                    print("[AGENT] Falling back to Dynamic Semantic Reasoner to prevent workflow freeze...")
                    fallback = DynamicSemanticReasoner()
                    action = await fallback.decide_next_action(task, current_state, step_history, context)
                except Exception as e:
                    recovered = extract_action_from_error(str(e))
                    if recovered:
                        action = recovered
                    else:
                        print(f"[WARNING] NVIDIA NIM model '{self.model_name}' encountered an error: {e}")
                        print("[AGENT] Falling back to Dynamic Semantic Reasoner to continue task...")
                        fallback = DynamicSemanticReasoner()
                        action = await fallback.decide_next_action(task, current_state, step_history, context)

                duration = time.time() - t0
                print(f"[AGENT] Reasoning completed by {self.model_name} in {duration:.2f}s.")

                if action is None:
                    raise RuntimeError("Failed to obtain a valid AgentAction from Pydantic AI.")

                if action.value == "<PROVIDED_IN_CREDENTIALS>" and context:
                    desc = (action.target.description if action.target else "").lower()
                    if "password" in desc and "password" in context:
                        action.value = context["password"]
                    elif ("email" in desc or "user" in desc) and ("email" in context or "username" in context):
                        action.value = context.get("email") or context.get("username")

                if logfire and span:
                    try:
                        safe_dump = action.model_dump()
                        if action.value and context and any(
                            action.value == str(v)
                            for k, v in context.items()
                            if "password" in k.lower() or "secret" in k.lower()
                        ):
                            safe_dump["value"] = "<PROVIDED_IN_CREDENTIALS>"
                        span.set_attribute("output", json.dumps(safe_dump))
                        span.set_attribute("action", action.action.value)
                        span.set_attribute("reasoning", action.reasoning or "")
                        logfire.info(
                            "Decided action: {action}",
                            action=action.action.value,
                            target=(action.target.name or action.target.description or "") if action.target else "",
                            reasoning=action.reasoning or "",
                        )
                    except Exception as attr_err:
                        logger.debug("Failed attaching span output attributes: %s", attr_err)

                return action
        except Exception as err:
            logger.error("Error in PydanticAIReasoner.decide_next_action: %s", err)
            raise
