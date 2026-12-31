"""Discover how the Thinkbridge endpoint expects to be called. Read-only and safe to run.

Usage (from the project root, with your values in .env):

    python scripts/probe_thinkbridge.py            # step 1: no key is sent
    python scripts/probe_thinkbridge.py --with-key # step 2: also tries your key
    python scripts/probe_thinkbridge.py --post-test # step 3: one harmless test request

What it does
------------
Step 1 sends one plain GET request to the exact endpoint in HIRELENS_THINKBRIDGE_ENDPOINT,
without any key, and prints the status code, a few response headers and the start of the
response body. Servers often say how to authenticate (for example a ``WWW-Authenticate``
header or an error message naming a missing header).

Step 2 (``--with-key``) repeats the GET with your key in three common header styles and
prints only which style the server accepts. The key is read from the environment, is only
ever sent to the endpoint you configured, and is never printed.

Step 3 (``--post-test``) sends one POST with a harmless made-up sentence ("The meeting is on
Tuesday") and one multiple-choice question, in the request format described in Microsoft's
Decision-1 announcement (``model``, ``state``, ``questions``). It needs HIRELENS_THINKBRIDGE_MODEL
in .env (the deployment name; Microsoft's catalogue name is ``Microsoft-Decision-1.1``, but your
deployment may be named differently). It tries the ``api-key`` header, then ``Authorization:
Bearer``, and stops at the first success. This shows which authentication works and what a real
response looks like.

It does NOT send resumes, job descriptions or any personal data. It does not choose a
request format for you. The output is for you to read and to share with Thinkbridge.
"""

import argparse
import os
import sys

import requests
from dotenv import load_dotenv

SHOWN_HEADERS = (
    "www-authenticate",
    "content-type",
    "allow",
    "access-control-allow-headers",
    "x-ms-error-code",
    "retry-after",
)
TIMEOUT_SECONDS = 20
BODY_CHARS = 800


def scrub(text: str, secret: str | None) -> str:
    return text.replace(secret, "[key hidden]") if secret else text


def describe(response: requests.Response, secret: str | None) -> None:
    print(f"  status: {response.status_code} {response.reason}")
    for name in SHOWN_HEADERS:
        if name in response.headers:
            print(f"  header {name}: {scrub(response.headers[name], secret)}")
    body = scrub(response.text.strip(), secret)
    print(f"  body (first {BODY_CHARS} characters): {body[:BODY_CHARS] or '(empty)'}")


def attempt(label: str, method: str, url: str, headers: dict[str, str], secret: str | None) -> None:
    print(f"\n[{label}]")
    try:
        response = requests.request(method, url, headers=headers, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        print(f"  request failed: {type(exc).__name__}")
        return
    describe(response, secret)


TEST_PAYLOAD = {
    "state": "The meeting is on Tuesday.",
    "questions": {
        "topic": {
            "type": "choice",
            "instructions": "Which option best describes the text?",
            "criteria": {
                "scheduling": "The text is about a meeting or a time.",
                "other": "The text is about something else.",
            },
        }
    },
}


def post_test(url: str, key: str | None, model: str) -> None:
    if not key:
        print("\nSet HIRELENS_THINKBRIDGE_API_KEY in your .env file to use --post-test.")
        return
    if not model:
        print("\nSet HIRELENS_THINKBRIDGE_MODEL in your .env file (the deployment name).")
        return
    payload = {"model": model, **TEST_PAYLOAD}
    styles = {
        "POST with 'api-key' header": {"api-key": key},
        "POST with 'Authorization: Bearer'": {"Authorization": f"Bearer {key}"},
    }
    for label, auth in styles.items():
        print(f"\n[{label}]")
        headers = {"Content-Type": "application/json", "Accept": "application/json", **auth}
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            print(f"  request failed: {type(exc).__name__}")
            continue
        describe(response, key)
        if response.ok:
            print("\nThis style works. Share the output above (no key in it) so the response format can be confirmed.")
            return
    print("\nNeither style worked. Share this output; the status codes and messages show what to try next.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--with-key", action="store_true", help="also try the configured key")
    parser.add_argument("--post-test", action="store_true", help="send one harmless test request")
    args = parser.parse_args()

    load_dotenv()
    url = os.environ.get("HIRELENS_THINKBRIDGE_ENDPOINT", "").strip()
    key = os.environ.get("HIRELENS_THINKBRIDGE_API_KEY", "").strip() or None
    if not url:
        print("Set HIRELENS_THINKBRIDGE_ENDPOINT in your .env file first.")
        return 1
    if not url.lower().startswith(("https://", "http://")):
        print(
            "HIRELENS_THINKBRIDGE_ENDPOINT must start with https:// . It is currently: "
            f"{url[:40]!r}\nCheck the line in .env: no quotes, no spaces around '=', not commented "
            "out, and the file must be named exactly .env"
        )
        return 1
    print(f"Endpoint: {url}")

    attempt("GET without any key", "GET", url, {}, key)
    attempt("OPTIONS without any key", "OPTIONS", url, {}, key)

    if args.with_key:
        if not key:
            print("\nSet HIRELENS_THINKBRIDGE_API_KEY in your .env file to use --with-key.")
            return 1
        styles = {
            "key in 'api-key' header": {"api-key": key},
            "key as 'Authorization: Bearer'": {"Authorization": f"Bearer {key}"},
            "key in 'Ocp-Apim-Subscription-Key' header": {"Ocp-Apim-Subscription-Key": key},
        }
        for label, headers in styles.items():
            attempt(label, "GET", url, headers, key)
        print(
            "\nA status such as 401/403 means that style was rejected. A 405 or 400 can mean the "
            "key was accepted but GET is not how the endpoint is used."
        )
    if args.post_test:
        post_test(url, key, os.environ.get("HIRELENS_THINKBRIDGE_MODEL", "").strip())
    print("\nShare this output (it contains no key) with Thinkbridge to settle the request format.")
    return 0


if __name__ == "__main__":
    sys.exit(main())