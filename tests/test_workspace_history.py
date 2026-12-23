"""Optional browser regressions. Install playwright and Chromium or Google Chrome."""

from pathlib import Path
from urllib.parse import urlsplit

import pytest

from cadgen.server import app

pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as playwright:
        chromium = playwright.chromium
        channel = None if Path(chromium.executable_path).exists() else "chrome"
        browser = chromium.launch(channel=channel, args=["--enable-unsafe-swiftshader"])
        yield browser
        browser.close()


@pytest.fixture
def editor(browser):
    """Use the real viewer, but keep HTTP requests inside the test process."""
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    client = app.test_client()

    def serve(route):
        url = urlsplit(route.request.url)
        if (url.hostname or "").endswith(".clerk.accounts.dev") and url.path.endswith("/clerk.browser.js"):
            return route.fulfill(content_type="application/javascript", body="""
                window.Clerk = {
                    user: sessionStorage.signedOut ? null : {id: 'test-user'},
                    async load() {},
                    addListener(callback) { this.update = callback; },
                    mountSignIn(node, options) { node.textContent = options.forceRedirectUrl; },
                    async signOut() {
                        sessionStorage.signedOut = 'yes';
                        this.user = null;
                        this.update();
                    }
                };
            """)
        if url.hostname != "cadgen.test":
            return route.abort()
        if url.path == "/api/health":
            return route.fulfill(json={"ok": True})
        if url.path == "/api/build/status":
            return route.fulfill(json={"available": True})
        if url.path.startswith("/api/"):
            return route.fulfill(json={"parts": [], "queued": []})
        response = client.get(url.path)
        route.fulfill(status=response.status_code, content_type=response.content_type, body=response.data)
        response.close()

    page.route("**/*", serve)
    page.goto("http://cadgen.test/app?sample=ring")
    page.wait_for_selector("#workspaceLoad", state="hidden")
    page.wait_for_selector(".ov-row")
    yield page
    page.close()
    assert not errors


def submit(page, text):
    page.fill("#chatInput", text)
    page.click("#chatSend")


def test_inspector_and_macro_follow_history(editor):
    original = editor.evaluate("S.vba")
    editor.locator(".ov-row").first.click()
    diameter = editor.locator('#insp [data-segk="diameter"]')
    editor.focus("#chatInput")
    editor.keyboard.press("Delete")
    assert editor.locator(".chat-msg").count() == 0

    submit(editor, "Set the inner diameter to 22 mm")
    edited = editor.evaluate("S.vba")
    assert edited != original
    assert diameter.input_value() == "22.00"
    editor.click("#undoBtn")
    assert diameter.input_value() == "18.00"
    assert editor.evaluate("S.vba") == original

    submit(editor, "Set the inner diameter to 100 mm")
    editor.wait_for_selector(".chat-msg.error")
    assert editor.is_enabled("#redoBtn")
    editor.click("#redoBtn")
    assert diameter.input_value() == "22.00"
    editor.click("#resetMeshBtn")
    assert diameter.input_value() == "18.00"
    assert editor.evaluate("S.vba") == original
    editor.click("#undoBtn")
    assert editor.evaluate("S.vba") == edited
    editor.click("#redoBtn")
    assert editor.evaluate("S.vba") == original


def test_failed_multi_step_edit_leaves_vertices_unchanged(editor):
    operations = [
        {"op": "scale", "factor": 1.5},
        {"op": "resize_cylinder", "measure": "diameter", "value": 0},
    ]
    editor.route("**/api/chat", lambda route: route.fulfill(json={"ok": True, "operations": operations}))
    before = editor.evaluate("Array.from(S.topo.vertCoords)")
    submit(editor, "Run the test operation")
    editor.wait_for_selector(".chat-msg.error")
    assert editor.evaluate("Array.from(S.topo.vertCoords)") == before
    assert editor.is_disabled("#undoBtn")


@pytest.mark.parametrize("action", ["chat", "validate", "refine", "build"])
def test_late_results_cannot_change_another_part(editor, action):
    pending = []
    endpoint = "build/ring-sample" if action == "build" else action
    editor.route(f"**/api/{endpoint}", lambda route: pending.append(route))
    editor.evaluate("""() => {
        adopt({part_id:'ring-sample', tree:{groups:[]}, vba:'Original macro'});
    }""")
    if action == "chat":
        submit(editor, "Run the test operation")
    elif action == "build":
        editor.click("#exportTrigger")
        editor.click("#btnBuild")
    else:
        editor.click("#quality-tab")
        editor.click("#btnCheck" if action == "validate" else "#btnRefine")
    editor.click(".brand-home")
    editor.click("#mainMenu")
    editor.click("#sampleFlange")
    editor.wait_for_function("S.partId === 'cylinder-example'")
    macro = editor.evaluate("S.vba")
    assert len(pending) == 1
    with editor.expect_response(pending[0].request.url) as late:
        pending[0].fulfill(json={
            "ok": True, "operations": [{"op": "scale", "factor": 1.2}],
            "tree": {"groups": []}, "vba": "Stale macro", "ipt_url": "/stale.ipt",
        })
    late.value.finished()
    editor.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    assert editor.evaluate("S.editCount") == 0
    assert editor.evaluate("S.vba") == macro
    assert not editor.evaluate("S.iptUrl")
    assert not editor.is_visible("#buildModal")


def test_logout_protects_sample_link(editor):
    editor.click(".brand-home")
    editor.click("#logout")
    editor.click("#confirmLogout")
    editor.wait_for_url("http://cadgen.test/")
    editor.goto("http://cadgen.test/app?sample=ring")
    editor.wait_for_selector("#signIn")
    assert editor.text_content("#signIn") == "/app?sample=ring"
    assert editor.is_hidden("#workspaceUI")
    assert editor.locator("#view canvas").count() == 0
