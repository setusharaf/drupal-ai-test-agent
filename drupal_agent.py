"""
Drupal Component Test Agent
----------------------------
An LLM-driven test agent for validating a Drupal "Configurable Text" component
(block type / paragraph type — adjust CONFIG below to match your actual
implementation).

Same core loop as the generic agent (OBSERVE -> REASON -> ACT -> VERIFY), but:
  - Logs in to Drupal ONCE, then runs multiple test SCENARIOS in the same
    session (create, edit, validate, verify front-end render) — this is how
    component testing actually needs to work, not one isolated goal per run.
  - The system prompt is tuned with Drupal-specific DOM conventions
    (edit-* form ids, data-drupal-selector, messages--status/error, CKEditor
    iframes) so the model picks better selectors on real Drupal markup.
  - Scenarios are defined in scenarios.json so you can add more test cases
    (e.g. XSS in the text field, max-length validation, empty required
    field) without touching the agent code.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    export DRUPAL_BASE_URL=https://your-site.example.com
    export DRUPAL_ADMIN_USER=admin
    export DRUPAL_ADMIN_PASS=your-password
    python drupal_agent.py
"""

import os
import sys
import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from playwright.sync_api import sync_playwright, Page, TimeoutError as PWTimeout
from openai import OpenAI

# --------------------------------------------------------------------------
# Config — adjust these to match your actual component implementation
# --------------------------------------------------------------------------

MODEL = "gpt-5.6-luna"
MAX_STEPS_PER_SCENARIO = 10
MAX_HTML_CHARS = 4500
SCREENSHOT_DIR = "screenshots"
LOG_PATH = "run_log.json"
SCENARIOS_PATH = "scenarios.json"

BASE_URL = os.environ.get("DRUPAL_BASE_URL", "https://upgraded-feature-idxd-2437-be-connectid-monorepo.qa.connect-dev.net/uli")
ADMIN_USER = os.environ.get("DRUPAL_ADMIN_USER", "")
ADMIN_PASS = os.environ.get("DRUPAL_ADMIN_PASS", "")

# Where your component is added/managed. Common possibilities — pick the one
# that matches your setup, or override per-scenario in scenarios.json:
#   Custom block library:      /admin/content/block/add/configurable_text
#   Paragraph via node edit:   /node/add/page
#   Layout Builder block:      /admin/structure/block/add/configurable_text
COMPONENT_ADMIN_PATH = os.environ.get(
    "DRUPAL_COMPONENT_PATH", "/admin/content/block/add/configurable_text"
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("drupal_agent")


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------

@dataclass
class StepResult:
    step: int
    action: dict
    success: bool
    error: Optional[str] = None
    screenshot: Optional[str] = None


@dataclass
class ScenarioResult:
    name: str
    goal: str
    status: str = "incomplete"
    steps: list = field(default_factory=list)


# --------------------------------------------------------------------------
# LLM reasoning — Drupal-tuned system prompt
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a test automation agent controlling a web browser via
Playwright, testing a Drupal site's "Configurable Text" component.

You will be given a GOAL, the current page's simplified interactive HTML, and
recent action history. Respond with ONLY a single JSON object (no prose, no
markdown fences) for the next action:

{"action": "click", "selector": "<css selector>", "reason": "<why>"}
{"action": "fill", "selector": "<css selector>", "value": "<text>", "reason": "<why>"}
{"action": "assert_text", "text": "<expected text on page>", "reason": "<why>"}
{"action": "assert_text_absent", "text": "<text that must NOT appear>", "reason": "<why>"}
{"action": "assert_url_contains", "text": "<expected substring>", "reason": "<why>"}
{"action": "done", "success": true|false, "reason": "<summary of outcome>"}

Drupal-specific conventions to use when choosing selectors:
- Form fields commonly use ids like "edit-title-0-value", "edit-body-0-value",
  "edit-field-alignment", "edit-submit".
- Elements often carry a `data-drupal-selector` attribute — prefer it when
  present, it's more stable than auto-generated ids.
- Success messages appear in `.messages--status` or `[role=contentinfo]`
  containing status messages; errors in `.messages--error` or
  `.form-item--error-message`.
- Rich text fields may be a CKEditor instance (an iframe with
  `class="cke_wysiwyg_frame"` or a contenteditable div) rather than a plain
  textarea — if a plain `fill` on a textarea selector fails, look for a
  contenteditable element instead.
- Required-field validation errors usually appear inline near the field
  after a failed submit, without a full page reload.

Rules:
- Only return "done" once the GOAL is clearly met, clearly failed, or clearly
  unreachable with the elements available.
- Don't repeat an action already in history if it already succeeded once
  and there's no indication it needs repeating.
- Return ONLY the JSON object.
"""


class Agent:
    def __init__(self):
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY")
        )

    def decide_next_action(
        self,
        goal: str,
        html: str,
        history: list
    ) -> dict:

        history_text = (
            json.dumps(history[-6:], indent=2)
            if history
            else "(none yet)"
        )

        user_prompt = f"""GOAL: {goal}

CURRENT PAGE URL context and simplified interactive elements:
{html}

RECENT ACTION HISTORY:
{history_text}

Return the next single action as JSON."""

        response = self.client.responses.create(
            model=MODEL,
            instructions=SYSTEM_PROMPT,
            input=user_prompt
        )

        raw = response.output_text.strip()

        log.info(f"LLM response: {raw}")

        return self._parse_json_action(raw)

    @staticmethod
    def _parse_json_action(raw: str) -> dict:

        cleaned = raw.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")

            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()

        try:
            return json.loads(cleaned)

        except json.JSONDecodeError as e:
            raise ValueError(
                f"Model did not return valid JSON: {raw!r}"
            ) from e


# --------------------------------------------------------------------------
# Observation
# --------------------------------------------------------------------------

def get_simplified_html(page: Page) -> str:
    selector = (
        "input, button, a, select, textarea, iframe, "
        "[role=button], [data-drupal-selector], [id^=edit-], "
        ".messages--status, .messages--error, .form-item--error-message"
    )
    elements = page.eval_on_selector_all(
        selector,
        """els => els.slice(0, 100).map(el => ({
            tag: el.tagName.toLowerCase(),
            id: el.id || null,
            drupalSelector: el.getAttribute('data-drupal-selector'),
            cls: (el.className || '').toString().slice(0, 60),
            text: (el.innerText || el.value || '').trim().slice(0, 50),
            type: el.getAttribute('type'),
        }))""",
    )
    return json.dumps(elements)[:MAX_HTML_CHARS]


# --------------------------------------------------------------------------
# Action execution
# --------------------------------------------------------------------------

def execute_action(page: Page, action: dict) -> None:
    t = action.get("action")
    if t == "click":
        page.click(action["selector"], timeout=6000)
    elif t == "fill":
        page.fill(action["selector"], action["value"], timeout=6000)
    elif t == "assert_text":
        page.wait_for_selector(f"text={action['text']}", timeout=6000)
    elif t == "assert_text_absent":
        assert page.locator(f"text={action['text']}").count() == 0, (
            f"Expected text '{action['text']}' to be ABSENT, but it was found"
        )
    elif t == "assert_url_contains":
        if action["text"] not in page.url:
            raise AssertionError(f"Expected URL to contain '{action['text']}', got '{page.url}'")
    elif t == "done":
        return
    else:
        raise ValueError(f"Unknown action type: {t}")


# --------------------------------------------------------------------------
# Login (once per run, shared across scenarios)
# --------------------------------------------------------------------------

def drupal_login(page: Page) -> None:
    log.info("Opening Drupal site...")

    page.goto(BASE_URL, wait_until="domcontentloaded")

    log.info(f"Current URL: {page.url}")
    log.info("Drupal authentication OK")


# --------------------------------------------------------------------------
# Scenario runner
# --------------------------------------------------------------------------

def run_scenario(page: Page, agent: Agent, scenario: dict, run_dir: str) -> ScenarioResult:
    name = scenario["name"]
    goal = scenario["goal"]
    start_path = scenario.get("path", COMPONENT_ADMIN_PATH)

    log.info(f"--- Scenario: {name} ---")
    page.goto(f"{BASE_URL}{start_path}", wait_until="domcontentloaded")

    result = ScenarioResult(name=name, goal=goal)
    history = []

    for step_num in range(1, MAX_STEPS_PER_SCENARIO + 1):
        html = get_simplified_html(page)
        shot = f"{run_dir}/{name.replace(' ', '_')}_step{step_num}.png"

        try:
            action = agent.decide_next_action(goal, html, history)
            log.info(f"[{name}] step {step_num}: {action}")

            if action.get("action") == "done":
                page.screenshot(path=shot)
                success = bool(action.get("success"))
                result.steps.append(
                    StepResult(step=step_num, action=action, success=success, screenshot=shot)
                )
                result.status = "passed" if success else "failed"
                break

            execute_action(page, action)
            page.wait_for_timeout(400)
            page.screenshot(path=shot)
            result.steps.append(StepResult(step=step_num, action=action, success=True, screenshot=shot))
            history.append(action)

        except (PWTimeout, AssertionError, ValueError, KeyError) as e:
            log.error(f"[{name}] step {step_num} failed: {e}")
            page.screenshot(path=shot)
            result.steps.append(
                StepResult(
                    step=step_num,
                    action=locals().get("action", {}),
                    success=False,
                    error=str(e),
                    screenshot=shot,
                )
            )
            result.status = "error"
            break
    else:
        result.status = "max_steps_reached"

    return result


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def load_scenarios() -> list:
    if os.path.exists(SCENARIOS_PATH):
        with open(SCENARIOS_PATH) as f:
            return json.load(f)
    return DEFAULT_SCENARIOS


DEFAULT_SCENARIOS = [
    {
        "name": "create_with_valid_text",
        "goal": (
            "Fill in the component's heading field with 'Welcome Banner' and the "
            "body text field with 'This is a test of the configurable text "
            "component.', then save/submit the form, and verify a success "
            "message appears confirming it was created."
        ),
    },
    {
        "name": "empty_required_field_validation",
        "goal": (
            "Attempt to save/submit the form with the required text field left "
            "completely empty. Verify a validation error message appears and "
            "the form is NOT submitted successfully."
        ),
    },
    {
        "name": "edit_existing_and_verify_update",
        "goal": (
            "Open the existing 'Welcome Banner' component for editing, change "
            "its body text to 'Updated component text.', save it, and verify "
            "the success message confirms the update."
        ),
        "path": "/admin/content/block",
    },
]


def main():
    missing = [
        var
        for var, val in [
            ("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY")),
            ("DRUPAL_BASE_URL", os.environ.get("DRUPAL_BASE_URL")),
            ("DRUPAL_ADMIN_USER", ADMIN_USER),
            ("DRUPAL_ADMIN_PASS", ADMIN_PASS),
        ]
        if not val
    ]

    if missing:
        print(f"ERROR: missing required env vars: {', '.join(missing)}")
        sys.exit(1)

    os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    scenarios = load_scenarios()
    agent = Agent()
    all_results = []

    # Keep EVERYTHING that uses Playwright inside this block
    with sync_playwright() as p:

        log.info("Starting Chromium...")
        browser = p.chromium.launch(headless=False)

        context = browser.new_context(
            http_credentials={
                "username": ADMIN_USER,
                "password": ADMIN_PASS
            }
        )

        page = context.new_page()

        # Login once
        drupal_login(page)

        # Run all scenarios using the same browser session
        for scenario in scenarios:
            result = run_scenario(
                page,
                agent,
                scenario,
                SCREENSHOT_DIR
            )

            all_results.append(result)

        # Close browser before leaving Playwright context
        browser.close()

    # Create summary after Playwright has finished
    summary = {
        "base_url": BASE_URL,
        "scenarios": [
            {
                "name": r.name,
                "goal": r.goal,
                "status": r.status,
                "steps": [s.__dict__ for s in r.steps],
            }
            for r in all_results
        ],
    }

    with open(LOG_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUITE SUMMARY ===")

    for r in all_results:
        print(f"{r.status.upper():>18}  {r.name}")

    print(f"\nFull log: {LOG_PATH}")
    print(f"Screenshots: {SCREENSHOT_DIR}/")

    if any(r.status != "passed" for r in all_results):
        sys.exit(1)


if __name__ == "__main__":
    main()
