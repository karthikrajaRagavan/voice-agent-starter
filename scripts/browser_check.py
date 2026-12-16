"""Drive the page in the installed Google Chrome with a fake microphone.

Starts the app with the fake providers on a free local port, checks hold-to-talk
(mouse and keyboard), the confirmation buttons, the text box and the error
states, then stops the server and closes the browser.

    python scripts/browser_check.py

Needs Google Chrome and `pip install -r requirements-dev.txt`. It does not
download a browser.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from playwright.sync_api import Browser, Page, Playwright, expect, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
FAKE_DEVICE = "--use-fake-device-for-media-stream"  # Chrome supplies a test tone instead of a real microphone
FAKE_UI = "--use-fake-ui-for-media-stream"  # the permission prompt is accepted automatically
HOLD_MS = 1200
script_errors: list[str] = []  # uncaught exceptions and console errors in the pages


@contextmanager
def server(**env: str) -> Iterator[str]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "uvicorn", "server.app:create_app", "--factory", "--host", "127.0.0.1", "--port", str(port)]
    settings = {**os.environ, "STT_PROVIDER": "fake", "AGENT_PROVIDER": "rule", **env}
    process = subprocess.Popen(command, cwd=ROOT, env=settings, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(url, timeout=1).close()
                break
            except OSError:
                time.sleep(0.2)
        else:
            raise RuntimeError("the server did not start")
        yield url
    finally:
        process.terminate()
        process.wait(timeout=10)


@contextmanager
def chrome(playwright: Playwright, *flags: str) -> Iterator[Browser]:
    browser = playwright.chromium.launch(channel="chrome", headless=True, args=list(flags))
    try:
        yield browser
    finally:
        browser.close()


def open_page(browser: Browser, url: str) -> Page:
    page = browser.new_page()
    page.on("pageerror", lambda error: script_errors.append(str(error)))
    page.on("console", lambda message: script_errors.append(message.text) if message.type == "error" else None)
    page.goto(url)
    return page


def hold_with_mouse(page: Page, milliseconds: int = HOLD_MS) -> None:
    page.locator("#talk").hover()
    page.mouse.down()
    page.wait_for_timeout(milliseconds)
    page.mouse.up()


def passed(what: str) -> None:
    print(f"PASS {what}")


def check_conversation(page: Page) -> None:
    """The working paths. Nothing here should log an error in the page."""
    talk, log, status = page.locator("#talk"), page.locator("#log"), page.locator("#status")

    # Mouse: hold, see the recording state, release, see transcript and reply.
    talk.hover()
    page.mouse.down()
    expect(talk).to_have_attribute("aria-pressed", "true")
    expect(status).to_have_text("Listening. Release to send.")
    page.wait_for_timeout(HOLD_MS)
    with page.expect_request("**/api/turn") as upload:
        page.mouse.up()
    # Playwright does not expose a body that contains a Blob, so check the headers and the
    # status: the server only answers 200 when the file is typed audio/webm and starts as WebM.
    headers = upload.value.all_headers()
    size = int(headers["content-length"])
    assert headers["content-type"].startswith("multipart/form-data"), headers["content-type"]
    assert size > 1000, f"a {HOLD_MS} ms recording should be more than {size} bytes"
    response = upload.value.response()
    assert response is not None and response.status == 200
    expect(log).to_contain_text("What are your opening hours on Saturday?")
    expect(log).to_contain_text("Opening hours: Saturday 10:00 to 16:00.")
    expect(talk).to_have_attribute("aria-pressed", "false")
    expect(status).to_have_text("Ready.")
    passed(f"hold-to-talk with the mouse recorded audio, uploaded it ({size} bytes), and the reply rendered")

    # Keyboard: hold Space on the focused button.
    talk.focus()
    page.keyboard.down("Space")
    expect(talk).to_have_attribute("aria-pressed", "true")
    page.wait_for_timeout(HOLD_MS)
    page.keyboard.up("Space")
    expect(log).to_contain_text("Which books do I have on loan?")
    expect(log).to_contain_text("You have 2 loans")
    expect(status).to_have_text("Ready.")
    expect(talk).to_be_focused()
    passed("hold-to-talk with the Space key works and focus stays on the button")

    # Keyboard: hold Enter. The scripted utterance asks to reserve a book, so Confirm and Cancel appear.
    page.keyboard.down("Enter")
    page.wait_for_timeout(HOLD_MS)
    page.keyboard.up("Enter")
    expect(log).to_contain_text("Please confirm: Reserve 'Maps of Small Islands'")
    expect(page.locator("#confirm")).to_be_visible()
    page.locator("#confirm-yes").click()
    expect(log).to_contain_text("Reserved 'Maps of Small Islands'.")
    expect(page.locator("#confirm")).to_be_hidden()
    passed("a change asks for confirmation and the Confirm button completes it")

    # Text box fallback, submitted with Enter.
    page.locator("#text-input").fill("What are your opening hours on Sunday?")
    page.keyboard.press("Enter")
    expect(log).to_contain_text("Opening hours: Sunday closed.")
    expect(page.locator("#text-input")).to_have_value("")
    passed("the text box sends a typed turn and the reply rendered")

    # A press that is too short is not uploaded.
    hold_with_mouse(page, milliseconds=50)
    expect(status).to_have_text("That was too short. Hold the button while you speak.")
    expect(page.locator("#error")).to_be_hidden()
    passed("a very short press is discarded with a hint")


def main() -> None:
    with sync_playwright() as playwright:
        with server() as url, chrome(playwright, FAKE_DEVICE, FAKE_UI) as browser:
            check_conversation(open_page(browser, url))
            assert not script_errors, f"script errors: {script_errors}"
            passed("no script or console errors on the working paths")

        with server() as url, chrome(playwright, FAKE_DEVICE) as browser:  # no permission is granted here
            page = open_page(browser, url)
            hold_with_mouse(page)
            expect(page.locator("#error")).to_contain_text("Microphone access was denied")
            page.locator("#text-input").fill("Which books do I have on loan?")
            page.keyboard.press("Enter")
            expect(page.locator("#log")).to_contain_text("You have 2 loans")
            passed("a denied microphone shows an error and the text box still works")

        with chrome(playwright, FAKE_DEVICE, FAKE_UI) as browser:
            with server(MAX_UPLOAD_BYTES="200") as url:
                page = open_page(browser, url)
                hold_with_mouse(page)
                expect(page.locator("#error")).to_contain_text("larger than the limit of 200 bytes")
                passed("an upload over the size limit shows the server's message")
            # The server is stopped now.
            page.locator("#text-input").fill("Are you there?")
            page.keyboard.press("Enter")
            expect(page.locator("#error")).to_contain_text("Could not reach the server")
            passed("a stopped server shows a connection error")


if __name__ == "__main__":
    main()
