<h1 align="center">AI-Driven QA Automation Agent</h1>

<p align="center">
  A production-ready, autonomous browser testing agent built on top of <strong>Playwright</strong> and <strong>Pydantic AI</strong>.
  All browser actions, form interactions, and multi-step workflows are dynamically decided in real time by AI without hardcoded selectors.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Playwright-1.64+-45ba4b.svg" alt="Playwright">
  <img src="https://img.shields.io/badge/Pydantic_AI-2.63+-E92063.svg" alt="Pydantic AI">
  <img src="https://img.shields.io/badge/NVIDIA_NIM-Supported-76B900.svg" alt="NVIDIA NIM">
  <img src="https://img.shields.io/badge/Tests-18%20Passed-brightgreen.svg" alt="Tests">
  <img src="https://img.shields.io/badge/uv-Package_Manager-purple.svg" alt="uv">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

---

## Overview

AI-Driven QA Automation Agent is a flexible, highly reliable test automation system consisting of:

- **Perception Layer (Observer & Locators)** — Dynamically extracts page accessibility trees and resolves interactive elements using semantic ARIA roles, labels, and placeholders without brittle CSS or XPath selectors.
- **Reasoning Engine (Pydantic AI, NVIDIA NIM, Semantic Heuristics)** — Formulates multi-step action plans, evaluates complex forms, and autonomously navigates through dynamic user interfaces.
- **Actuation & Safety Layer** — Dispatches resilient Playwright actions (`click`, `fill`, `check`, `scroll`, `navigate`), enforces human-in-the-loop safety boundaries on sensitive actions, and verifies DOM state transitions.

---

## Features

### 🔍 Dynamic DOM Observation
- Semantic inspection of interactive elements (`button`, `textbox`, `link`, `checkbox`, `combobox`)
- Extracts accessible names, labels, placeholders, aria attributes, and bounding box states
- Eliminates hardcoded IDs, classes, and brittle selectors
- Detects page status messages, error alerts, and banner notifications automatically

### 🤖 Multi-Model Autonomous Reasoning
- **Pydantic AI Reasoner** — Powered by NVIDIA NIM API models (`meta/llama-3.2-11b-vision-instruct`, `meta/llama-3.3-70b-instruct`)
- **Semantic Heuristics Reasoner** — Fast, offline, deterministic fallback engine for standard enterprise workflows
- **LLM Reasoner** — Direct OpenAI-compatible reasoning interface with structured JSON schemas
- Graceful fallback mechanism if remote model queues experience latency or timeouts

### 🛡️ Safety & Guardrails
- Automatic detection of sensitive operations (payments, checkouts, irreversible deletes, account transfers)
- Human-in-the-loop confirmation pauses (`NEEDS_HUMAN_CONFIRMATION`) before executing destructive actions
- Zero-exposure credential redacting logger masking passwords, bearer tokens, and private parameters

### 🔄 Pre- & Post-Action Verification
- Validates page progress after every interaction
- Dynamic detection of authentication failures (e.g., "Invalid credentials", "Account locked")
- Detects security challenges such as CAPTCHA or Multi-Factor Authentication (MFA) prompts

### ⚡ Resilient Action Execution
- Dispatches generic browser interactions (`navigate`, `fill`, `click`, `press`, `check`, `select`, `hover`, `scroll`)
- Auto-retrying dynamic locator resolver matching by ARIA role, visible text, placeholder, or label
- Full support for both headed (`--headless false`) and headless execution modes

---

## Tech Stack

### Core Frameworks & Libraries
| Technology | Purpose |
|---|---|
| Python 3.12+ | Runtime environment |
| Playwright | Browser execution and automation engine |
| Pydantic AI | Structured AI agent framework with OpenAI-compatible providers |
| NVIDIA NIM | High-performance inference endpoints for Llama and Nemotron models |
| Pydantic v2 | Strict data modeling, validation, and schema definitions |
| HTTPX | Asynchronous HTTP client for API communication |
| Pytest & Pytest-Asyncio | Asynchronous end-to-end testing and scenario verification |
| uv | Ultra-fast Python package and project manager |

---

## Project Structure

```text
QA_Automation/
├── src/
│   └── qa_automation/
│       ├── core/                      # Foundational models, controllers & guardrails
│       │   ├── browser.py             # Playwright browser lifecycle & context manager
│       │   ├── logger.py              # Structured logging with credential redaction
│       │   ├── models.py              # Pydantic schemas (AgentAction, PageState, ElementTarget)
│       │   ├── safety.py              # Safety manager & sensitive action verification
│       │   └── verifier.py            # Pre/post-action DOM verification & error detection
│       ├── execution/                 # DOM observation and Playwright actuation
│       │   ├── executor.py            # Playwright action dispatcher
│       │   ├── locator.py             # Dynamic multi-strategy semantic locator resolver
│       │   └── observer.py            # DOM accessibility tree extraction & script injection
│       ├── reasoner/                  # Autonomous intelligence & decision engines
│       │   ├── base.py                # Abstract base reasoner interface & protocol
│       │   ├── llm_reasoner.py        # Generic OpenAI-compatible JSON reasoner
│       │   ├── pydantic_ai_reasoner.py# Pydantic AI agent with NVIDIA NIM integration
│       │   └── semantic_reasoner.py   # Heuristic semantic decision engine
│       ├── agent.py                   # High-level BrowserAgent orchestrator loop
│       ├── cli.py                     # Command-line entry point
│       └── __init__.py                # Root package exports
│
├── tests/
│   ├── test_agent_dynamic_scenarios.py# E2E dynamic multi-step form tests
│   ├── test_llm_reasoner.py           # LLM reasoner JSON validation tests
│   ├── test_locator_and_executor.py   # Semantic locator and action execution tests
│   ├── test_observer.py               # DOM observation and element extraction tests
│   ├── test_pydantic_ai_reasoner.py   # Pydantic AI & NVIDIA output parsing tests
│   └── test_safety_and_verifier.py    # Safety guardrails and error verification tests
│
├── pyproject.toml                     # Project metadata and dependencies
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.12+
- uv (Recommended Python package manager)
- Playwright Chromium browser binaries

Install **uv**:

```bash
pip install uv
```

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd QA_Automation
```

### 2. Create & Activate Virtual Environment

```bash
uv venv
```

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
uv sync
```

### 4. Install Playwright Browsers

```bash
uv run playwright install chromium
```

### 5. Configure Environment Variables (Optional)

Create a `.env` file in the project root if using NVIDIA NIM or OpenAI models:

```env
# NVIDIA NIM API (Optional - for Pydantic AI reasoner)
NVIDIA_API_KEY=nvapi-your-key-here
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1

# OpenAI API (Optional - for LLM reasoner)
OPENAI_API_KEY=your-openai-api-key
```

---

## CLI Usage & Examples

The CLI entry point `qa-automation` allows running automated tasks directly from the terminal.

```bash
# Display CLI help and available options
uv run qa-automation --help
```

### Example 1: Standard Semantic Reasoning (Headed Mode)

```bash
uv run qa-automation \
  --task "Log in to https://example.com and check account dashboard" \
  --username "email" \
  --password "Demo@1234" \
  --headless false
```

### Example 2: Powered by NVIDIA NIM and Pydantic AI

```bash
uv run qa-automation \
  --use-nvidia \
  --model "meta/llama-3.2-11b-vision-instruct" \
  --task "Log in to https://example.com and check account dashboard" \
  --username "email" \
  --password "Demo@1234" \
  --headless false
```

---

## Python API Usage

The agent can be imported and executed programmatically in your automation test suites:

```python
import asyncio
from qa_automation.core.browser import BrowserController
from qa_automation.agent import BrowserAgent
from qa_automation.reasoner.pydantic_ai_reasoner import PydanticAIReasoner

async def run_automation():
    async with BrowserController(headless=False) as page:
        await page.goto("https://example.com")
        
        reasoner = PydanticAIReasoner(
            model_name="meta/llama-3.2-11b-vision-instruct",
            base_url="https://integrate.api.nvidia.com/v1",
        )
        
        agent = BrowserAgent(
            reasoner=reasoner,
            max_steps=15,
            verbose=True,
        )
        
        result = await agent.run(
            page=page,
            task="Log in to the dashboard and navigate to reports.",
            context={
                "username": "email",
                "password": "Demo@1234",
            },
        )
        
        print(f"Task Status: {result.status}")
        print(f"Summary: {result.message}")

if __name__ == "__main__":
    asyncio.run(run_automation())
```

---

## Architecture

```
┌────────────────────────────────────────────────────────┐
│                      User / CLI                        │
│         (Task instruction, URL, credentials)           │
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│                      BrowserAgent                      │
│                Orchestration & State Loop              │
└─────┬─────────────────────┬──────────────────────┬─────┘
      │ 1. OBSERVE          │ 2. REASON            │ 3. VERIFY
┌─────▼──────────────┐┌─────▼──────────────┐┌──────▼──────────────┐
│    PageObserver    ││   Reasoner Engine  ││    ActionVerifier   │
│ Dynamic DOM & ARIA ││ Pydantic AI/NVIDIA ││ Post-execution check│
│ Element Extraction ││ Semantic Heuristics││  Error / Alert Scan │
└────────────────────┘└─────┬──────────────┘└─────────────────────┘
                            │ Selected Action
┌───────────────────────────▼────────────────────────────┐
│                     SafetyManager                      │
│     Evaluates sensitivity & prompts human approval     │
└───────────────────────────┬────────────────────────────┘
                            │ Approved Action
┌───────────────────────────▼────────────────────────────┐
│                PlaywrightActionExecutor                │
│             DynamicLocatorResolver Actuation           │
│           (Click, Fill, Check, Scroll, etc.)           │
└────────────────────────────────────────────────────────┘
```

- **Perception** — `PageObserver` captures high-level interactive elements without dumping thousands of noisy HTML tags.
- **Deliberation** — `PydanticAIReasoner` or `SemanticReasoner` picks the optimal target and value.
- **Safety Gate** — `SafetyManager` guards irreversible or financial operations.
- **Actuation** — `DynamicLocatorResolver` maps targets to Playwright's semantic locators and executes the action.
- **Verification** — `ActionVerifier` checks DOM diffs, URL changes, and error banners before taking the next turn.

---

## Running Tests

The test suite validates end-to-end browser workflows, dynamic form structures, reasoning outputs, and safety controls.

```bash
# Run all tests
uv run pytest

# Run tests with verbose output
uv run pytest -v

# Run a specific test suite
uv run pytest tests/test_agent_dynamic_scenarios.py -v
```

### Test Coverage

| Test File | Description / Behaviors Covered |
|---|---|
| `test_agent_dynamic_scenarios.py` | Single-step & multi-step dynamic logins without hardcoded selectors, safety confirmation pauses, invalid credential detection |
| `test_pydantic_ai_reasoner.py` | Pydantic AI agent creation, NVIDIA NIM response extraction, nested tool call parsing |
| `test_locator_and_executor.py` | Semantic ARIA role/name resolution, placeholder locators, generic fill/check/click actions |
| `test_observer.py` | Accessibility tree parsing, input type detection, visible status message extraction |
| `test_safety_and_verifier.py` | Sensitive action blocking, credential error alert detection, state progress verification |
| `test_llm_reasoner.py` | Generic OpenAI JSON plan parsing and schema validation |

---

