"""Dynamic Agent End-to-End Tests across different page structures.

Demonstrates that the AI agent dynamically reasons about and interacts with
different form layouts (single-step, multi-step, distinct semantic labels)
WITHOUT hardcoded selectors (#email, #password, #login).
"""

import pytest
from playwright.async_api import Page
from qa_automation.agent import BrowserAgent
from qa_automation.models import TaskStatus


HTML_SCENARIO_1 = """
<!DOCTYPE html>
<html>
<head><title>Portal One - Authentication</title></head>
<body>
    <div class="auth-wrapper-rand991">
        <h2>Please Sign In</h2>
        <div id="status-box"></div>
        <form id="form-rnd-1" onsubmit="return false;">
            <div class="field-grp">
                <label for="fld_usr_a1">Email</label>
                <input id="fld_usr_a1" type="email" placeholder="name@company.com" />
            </div>
            <div class="field-grp">
                <label for="fld_pwd_a1">Password</label>
                <input id="fld_pwd_a1" type="password" placeholder="Enter password" />
            </div>
            <button type="button" class="btn-submit-rnd" onclick="handleLogin()">Login</button>
        </form>
    </div>
    <script>
        function handleLogin() {
            const email = document.getElementById('fld_usr_a1').value;
            const pwd = document.getElementById('fld_pwd_a1').value;
            if (email && pwd) {
                document.body.innerHTML = '<h1>User Account Dashboard</h1><p>Welcome back, user!</p>';
                document.title = 'Account Dashboard';
            }
        }
    </script>
</body>
</html>
"""


@pytest.mark.asyncio
async def test_scenario_1_email_password_login(page: Page):
    await page.set_content(HTML_SCENARIO_1)

    agent = BrowserAgent(max_steps=10, verbose=True)
    credentials = {"email": "alex@example.com", "password": "AlexSecurePass123"}

    result = await agent.run(
        page=page,
        task="Log in to the website using provided credentials and open account dashboard.",
        context=credentials,
    )

    assert result.status == TaskStatus.SUCCESS
    assert "Dashboard" in (await page.title())
    assert "Welcome back" in (await page.content())


HTML_SCENARIO_2 = """
<!DOCTYPE html>
<html>
<head><title>Secure Cloud - Step 1</title></head>
<body>
    <div id="step-container">
        <h2>Enter Identifier</h2>
        <div class="input-block">
            <label for="in_user_b2">Username</label>
            <input id="in_user_b2" type="text" placeholder="Enter your username" />
        </div>
        <button type="button" id="btn_step1" onclick="goToStep2()">Continue</button>
    </div>

    <script>
        function goToStep2() {
            const u = document.getElementById('in_user_b2').value;
            if (!u) return;
            document.title = 'Secure Cloud - Step 2';
            document.getElementById('step-container').innerHTML = `
                <h2>Enter Password</h2>
                <div class="input-block">
                    <label for="in_pwd_b2">Password</label>
                    <input id="in_pwd_b2" type="password" placeholder="Password" />
                </div>
                <button type="button" id="btn_step2" onclick="finishLogin()">Sign in</button>
            `;
        }

        function finishLogin() {
            document.title = 'Dashboard Overview';
            document.body.innerHTML = '<h1>Dashboard Overview</h1><p>Welcome to your cloud dashboard.</p>';
        }
    </script>
</body>
</html>
"""


@pytest.mark.asyncio
async def test_scenario_2_username_continue_password_signin(page: Page):
    await page.set_content(HTML_SCENARIO_2)

    agent = BrowserAgent(max_steps=10, verbose=True)
    credentials = {"username": "cloud_admin", "password": "CloudSecretPassword99"}

    result = await agent.run(
        page=page,
        task="Log in to the website and open my account dashboard.",
        context=credentials,
    )

    assert result.status == TaskStatus.SUCCESS
    assert "Dashboard" in (await page.title())
    assert "Welcome to your cloud dashboard" in (await page.content())


HTML_SCENARIO_3 = """
<!DOCTYPE html>
<html>
<head><title>Enterprise Identity Portal</title></head>
<body>
    <div id="auth-card">
        <h3>Sign In to Your Workspace</h3>
        <label for="usr_email_c3">Email address</label>
        <input id="usr_email_c3" type="text" placeholder="user@enterprise.org" />
        <br/><br/>
        <button type="button" id="act_next_c3" onclick="advanceStep()">Next</button>
    </div>

    <script>
        function advanceStep() {
            const em = document.getElementById('usr_email_c3').value;
            if (!em) return;
            document.getElementById('auth-card').innerHTML = `
                <h3>Welcome back</h3>
                <label for="usr_secret_c3">Password</label>
                <input id="usr_secret_c3" type="password" placeholder="Your secret passphrase" />
                <br/><br/>
                <button type="button" id="act_submit_c3" onclick="completeAuth()">Submit</button>
            `;
        }

        function completeAuth() {
            document.title = 'Workspace Home';
            document.body.innerHTML = '<h1>Home - My Account</h1><p>Enterprise workspace loaded successfully.</p>';
        }
    </script>
</body>
</html>
"""


@pytest.mark.asyncio
async def test_scenario_3_email_address_next_password_submit(page: Page):
    await page.set_content(HTML_SCENARIO_3)

    agent = BrowserAgent(max_steps=10, verbose=True)
    credentials = {"email": "sarah@enterprise.org", "password": "PassphraseSecure2026!"}

    result = await agent.run(
        page=page,
        task="Log in to the website and access my account workspace.",
        context=credentials,
    )

    assert result.status == TaskStatus.SUCCESS
    assert "Home" in (await page.title()) or "Account" in (await page.content())
    assert "Enterprise workspace loaded successfully" in (await page.content())


HTML_SENSITIVE = """
<!DOCTYPE html>
<html>
<head><title>Payment Checkout</title></head>
<body>
    <h1>Order Summary</h1>
    <p>Total: ₹5,000</p>
    <button type="button" id="btn-pay">Pay ₹5,000</button>
</body>
</html>
"""


@pytest.mark.asyncio
async def test_sensitive_action_requires_confirmation(page: Page):
    await page.set_content(HTML_SENSITIVE)

    agent = BrowserAgent(max_steps=5, verbose=True)

    result = await agent.run(
        page=page,
        task="Complete the order checkout.",
        context={},
    )

    assert result.status == TaskStatus.NEEDS_HUMAN_CONFIRMATION
    assert "confirmation" in result.message.lower()


HTML_INVALID_CREDS = """
<!DOCTYPE html>
<html>
<head><title>Login Page</title></head>
<body>
    <div id="err-box" role="alert" style="display:none; color:red;">Invalid credentials. Please verify your username and password.</div>
    <label for="uid">Email</label>
    <input id="uid" type="email" />
    <label for="pwd">Password</label>
    <input id="pwd" type="password" />
    <button type="button" onclick="showError()">Sign In</button>

    <script>
        function showError() {
            document.getElementById('err-box').style.display = 'block';
        }
    </script>
</body>
</html>
"""


@pytest.mark.asyncio
async def test_error_detection_invalid_credentials(page: Page):
    await page.set_content(HTML_INVALID_CREDS)

    agent = BrowserAgent(max_steps=5, verbose=True)
    credentials = {"email": "baduser@site.com", "password": "wrongpassword"}

    result = await agent.run(
        page=page,
        task="Log in to the website using provided credentials.",
        context=credentials,
    )

    assert "invalid credentials" in result.message.lower()
