#!/usr/bin/env python3
"""Self-test for check_currency.py. Standard library only, no network.

Run it directly:

    python3 .github/scripts/test_check_currency.py

It stubs the GitHub API so the cases that matter can be reproduced on demand:
a repository GitHub says is gone, one it simply fails to answer for, and one
that fails once and then answers. The distinction is the point of the script —
an unanswered question must never be reported as a deleted project.
"""

import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))

spec = importlib.util.spec_from_file_location("check_currency", os.path.join(HERE, "check_currency.py"))
check_currency = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_currency)

README = (
    "* [Healthy](https://github.com/octo/healthy)\n"
    "* [Flaky](https://github.com/octo/flaky)\n"
    "* [Deleted](https://github.com/octo/deleted)\n"
)

ALIAS = re.compile(r'(r\d+): repository\(owner: "([^"]+)", name: "([^"]+)"\)')


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


REST = re.compile(r"/repos/([^/]+/[^/]+)$")

# GraphQL error type for each non-"ok" verdict. Anything else is transient.
ERROR_TYPES = {
    "not_found": "NOT_FOUND",
    "forbidden": "FORBIDDEN",
    "hidden": "NOT_FOUND",
    "hidden_rest_down": "NOT_FOUND",
}


def rest_answer(request, verdict):
    """Answer a REST GET /repos/{owner}/{name} the way `verdict` says.

    "forbidden" models an organisation that refuses the Actions token over
    GraphQL but serves its public repository to anyone: REST answers, and the
    repository turns out to be archived.

    "hidden" models a public, live repository that GraphQL answers NOT_FOUND
    for under the Actions token, as it did for microsoft/onnxruntime in
    December 2026. REST answers normally. "hidden_rest_down" is the same, but
    REST fails too, so nothing is known.
    """
    repo = REST.search(request.full_url).group(1)
    answer = verdict(repo)
    if answer == "hidden":
        return FakeResponse(
            {"full_name": repo, "archived": False, "pushed_at": "2026-09-01T00:00:00Z"}
        )
    if answer in ("ok", "forbidden"):
        return FakeResponse(
            {
                "full_name": repo,
                "archived": answer == "forbidden",
                "pushed_at": "2026-09-01T00:00:00Z",
            }
        )
    code = 404 if answer == "not_found" else 503
    raise check_currency.urllib.error.HTTPError(request.full_url, code, answer, {}, None)


def fake_api(verdict):
    """Build a urlopen stub answering each alias according to `verdict(repo)`."""

    def urlopen(request, timeout=None):
        if request.data is None:
            return rest_answer(request, verdict)
        query = json.loads(request.data.decode())["query"]
        data, errors = {}, []
        for alias, owner, name in ALIAS.findall(query):
            repo = f"{owner}/{name}"
            answer = verdict(repo)
            if answer == "ok":
                data[alias] = {
                    "nameWithOwner": repo,
                    "isArchived": False,
                    "pushedAt": "2026-09-01T00:00:00Z",
                }
                continue
            data[alias] = None
            errors.append(
                {
                    "type": ERROR_TYPES.get(answer, "SERVICE_UNAVAILABLE"),
                    "path": [alias],
                    "message": answer,
                }
            )
        payload = {"data": data}
        if errors:
            payload["errors"] = errors
        return FakeResponse(payload)

    return urlopen


def _skip_backoff():
    """Make retry sleeps instant, tolerating a version that does not retry."""
    if hasattr(check_currency, "time"):
        check_currency.time.sleep = lambda _seconds: None


def run(verdict):
    """Run the script against a stub API. Returns (findings, report text)."""
    check_currency.urllib.request.urlopen = fake_api(verdict)
    _skip_backoff()

    workdir = tempfile.mkdtemp()
    readme = os.path.join(workdir, "README.md")
    report = os.path.join(workdir, "report.md")
    with open(readme, "w", encoding="utf-8") as handle:
        handle.write(README)

    os.environ["GITHUB_TOKEN"] = "stub"
    os.environ.pop("GITHUB_OUTPUT", None)
    os.environ.pop("GITHUB_ACTIONS", None)

    argv, stdout, stderr = sys.argv, sys.stdout, sys.stderr
    sys.argv = ["check_currency", "--readme", readme, "--out", report]
    sys.stdout, sys.stderr = io.StringIO(), io.StringIO()
    try:
        check_currency.main()
        findings = int(sys.stdout.getvalue().strip())
    finally:
        sys.argv, sys.stdout, sys.stderr = argv, stdout, stderr

    with open(report, encoding="utf-8") as handle:
        return findings, handle.read()


def section(report, title):
    """Return the body of one '### title' section."""
    body = report.split(f"### {title}", 1)[1]
    return body.split("###", 1)[0]


class CurrencyCheckTest(unittest.TestCase):
    def test_unanswered_repository_is_not_called_deleted(self):
        """The bug this guards: a transient error is not evidence of deletion."""
        findings, report = run(
            lambda repo: {"octo/flaky": "transient", "octo/deleted": "not_found"}.get(repo, "ok")
        )
        self.assertNotIn("octo/flaky", section(report, "Unreachable"))
        self.assertIn("octo/flaky", section(report, "Could not be checked"))
        self.assertEqual(findings, 1, "only the confirmed-missing repository is a finding")

    def test_a_repository_graphql_always_refuses_is_still_classified(self):
        """The bug this guards: mosaicml/composer was archived, but GraphQL
        refused it on every attempt, so two monthly runs listed it as
        "could not be checked" and the archive went unreported."""
        findings, report = run(lambda repo: "forbidden" if repo == "octo/flaky" else "ok")
        self.assertIn("octo/flaky", section(report, "Archived upstream"))
        self.assertNotIn("Could not be checked", report)
        self.assertEqual(findings, 1)

    def test_an_unchecked_repository_shows_why(self):
        """A report that only says "could not be checked" cannot be acted on."""
        _findings, report = run(lambda repo: "transient" if repo == "octo/flaky" else "ok")
        line = next(
            l for l in section(report, "Could not be checked").splitlines() if "octo/flaky" in l
        )
        self.assertIn("SERVICE_UNAVAILABLE: transient", line)
        self.assertIn("REST lookup answered HTTP 503", line)

    def test_repository_github_says_is_gone_is_reported(self):
        _findings, report = run(
            lambda repo: {"octo/flaky": "transient", "octo/deleted": "not_found"}.get(repo, "ok")
        )
        self.assertIn("octo/deleted", section(report, "Unreachable"))

    def test_one_failure_then_an_answer_resolves(self):
        seen = {"octo/flaky": 0}

        def verdict(repo):
            if repo == "octo/flaky":
                seen[repo] += 1
                return "transient" if seen[repo] == 1 else "ok"
            if repo == "octo/deleted":
                return "not_found"
            return "ok"

        _findings, report = run(verdict)
        self.assertNotIn("Could not be checked", report)
        self.assertNotIn("octo/flaky", section(report, "Unreachable"))

    def test_not_found_that_resolves_on_confirmation_is_dropped(self):
        seen = {"octo/deleted": 0}

        def verdict(repo):
            if repo == "octo/deleted":
                seen[repo] += 1
                return "not_found" if seen[repo] == 1 else "ok"
            return "ok"

        findings, report = run(verdict)
        self.assertIn("_None._", section(report, "Unreachable"))
        self.assertEqual(findings, 0)

    def test_not_found_from_graphql_alone_is_not_called_deleted(self):
        """The bug this guards: the December 2026 report listed
        microsoft/onnxruntime as unreachable because GraphQL answered NOT_FOUND
        twice, though the repository was public and pushed that day."""
        findings, report = run(lambda repo: "hidden" if repo == "octo/deleted" else "ok")
        self.assertIn("_None._", section(report, "Unreachable"))
        self.assertNotIn("Could not be checked", report)
        self.assertEqual(findings, 0)

    def test_not_found_with_rest_down_is_unchecked_not_deleted(self):
        """If REST cannot confirm either, nothing is known about the project."""
        findings, report = run(
            lambda repo: "hidden_rest_down" if repo == "octo/deleted" else "ok"
        )
        self.assertIn("_None._", section(report, "Unreachable"))
        line = next(
            l for l in section(report, "Could not be checked").splitlines() if "octo/deleted" in l
        )
        self.assertIn("GraphQL answered NOT_FOUND twice", line)
        self.assertIn("REST lookup answered HTTP 503", line)
        self.assertEqual(findings, 0)

    def test_a_query_wide_error_does_not_delete_the_whole_list(self):
        """An error with no path applies to every alias, so nothing is known."""

        def urlopen(request, timeout=None):
            if request.data is None:
                return rest_answer(request, lambda _repo: "transient")
            query = json.loads(request.data.decode())["query"]
            data = {alias: None for alias, _owner, _name in ALIAS.findall(query)}
            return FakeResponse({"data": data, "errors": [{"message": "server error"}]})

        check_currency.urllib.request.urlopen = lambda *a, **k: urlopen(*a, **k)
        _skip_backoff()

        workdir = tempfile.mkdtemp()
        readme = os.path.join(workdir, "README.md")
        report_path = os.path.join(workdir, "report.md")
        with open(readme, "w", encoding="utf-8") as handle:
            handle.write(README)
        os.environ["GITHUB_TOKEN"] = "stub"
        os.environ.pop("GITHUB_OUTPUT", None)

        argv, stdout, stderr = sys.argv, sys.stdout, sys.stderr
        sys.argv = ["check_currency", "--readme", readme, "--out", report_path]
        sys.stdout, sys.stderr = io.StringIO(), io.StringIO()
        try:
            check_currency.main()
            findings = int(sys.stdout.getvalue().strip())
        finally:
            sys.argv, sys.stdout, sys.stderr = argv, stdout, stderr

        with open(report_path, encoding="utf-8") as handle:
            report = handle.read()
        self.assertEqual(findings, 0, "a failed run reports nothing rather than everything")
        self.assertIn("_None._", section(report, "Unreachable"))
        self.assertIn("octo/healthy", section(report, "Could not be checked"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
