"""The person-email tool, tested without a database: Apollo is patched at
the client seam, and the run's deps are a plain CellDeps.

Run: DJANGO_ENV=test uv run python manage.py test agents
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase, override_settings

from agents.constants import ToolStatus
from agents.runtime.deps import CellDeps
from agents.tools.base import FailureMode
from agents.tools.contacts import find_person_email as tool
from agents.tools.contacts.apollo_client import ApolloError, ApolloPerson

_KEYED = {"apollo": {"api_key": "k"}}


def _ctx() -> SimpleNamespace:
    return SimpleNamespace(deps=CellDeps())


class SpecTests(SimpleTestCase):
    def test_the_tool_is_registered_under_its_name(self):
        from agents.tools import registry

        self.assertIs(registry._REGISTRY["find_person_email"], tool.SPEC)

    def test_failure_modes_are_derived_and_cover_the_status_codes(self):
        modes = tool.SPEC.failure_modes
        self.assertEqual(modes[ToolStatus.NOT_CONFIGURED], FailureMode.FATAL)
        self.assertEqual(modes["rejected"], FailureMode.FATAL)
        self.assertEqual(modes[ToolStatus.RATE_LIMITED], FailureMode.TRANSIENT)
        self.assertEqual(modes[ToolStatus.UNREACHABLE], FailureMode.HAZARD)

    def test_availability_is_open_only_with_a_key(self):
        with override_settings(TOOL_VENDOR_KEYS=_KEYED):
            self.assertEqual(tool.SPEC.availability(), ToolStatus.OPEN)
        with override_settings(TOOL_VENDOR_KEYS={}):
            self.assertEqual(tool.SPEC.availability(), ToolStatus.NOT_CONFIGURED)


class FindPersonEmailTests(SimpleTestCase):
    def _person(self, **overrides) -> ApolloPerson:
        fields = {
            "name": "Ada Lovelace",
            "title": "Engineer",
            "company": "Example",
            "email": "ada@example.io",
            "linkedin_url": "https://www.linkedin.com/in/ada",
            **overrides,
        }
        return ApolloPerson(**fields)

    def test_a_match_is_pooled_as_evidence_with_its_profile_link(self):
        ctx = _ctx()
        with (
            override_settings(TOOL_VENDOR_KEYS=_KEYED),
            patch.object(tool, "match_person", return_value=self._person()),
        ):
            payload = json.loads(tool.find_person_email(ctx, "Ada", "Lovelace", "example.io"))
        record = payload["records"][0]
        self.assertEqual(record["tool"], "person")
        self.assertEqual(record["url"], "https://www.linkedin.com/in/ada")
        self.assertIn("ada@example.io", record["snippet"])
        self.assertEqual(len(ctx.deps.records), 1)

    def test_no_match_is_an_honest_empty_result(self):
        ctx = _ctx()
        with override_settings(TOOL_VENDOR_KEYS=_KEYED), patch.object(tool, "match_person", return_value=None):
            payload = json.loads(tool.find_person_email(ctx, "Ada", "Lovelace", "example.io"))
        self.assertEqual(payload["records"], [])
        self.assertIn("no person", payload["note"].lower())
        self.assertEqual(ctx.deps.records, [])

    def test_a_match_without_a_profile_link_is_not_pooled(self):
        ctx = _ctx()
        with (
            override_settings(TOOL_VENDOR_KEYS=_KEYED),
            patch.object(tool, "match_person", return_value=self._person(linkedin_url="")),
        ):
            payload = json.loads(tool.find_person_email(ctx, "Ada", "Lovelace", "example.io"))
        self.assertEqual(payload["records"], [])
        self.assertEqual(ctx.deps.records, [])

    def test_a_match_without_an_email_says_so(self):
        ctx = _ctx()
        with (
            override_settings(TOOL_VENDOR_KEYS=_KEYED),
            patch.object(tool, "match_person", return_value=self._person(email="")),
        ):
            payload = json.loads(tool.find_person_email(ctx, "Ada", "Lovelace", "example.io"))
        self.assertIn("No email on file", payload["records"][0]["snippet"])

    def test_an_apollo_failure_is_raised_as_its_declared_error(self):
        from agents.tools.base import ToolError

        with (
            override_settings(TOOL_VENDOR_KEYS=_KEYED),
            patch.object(tool, "match_person", side_effect=ApolloError("rate_limited", "slow down")),
            self.assertRaises(ToolError) as caught,
        ):
            tool.find_person_email(_ctx(), "Ada", "Lovelace", "example.io")
        self.assertEqual(caught.exception.code, ToolStatus.RATE_LIMITED)

    def test_an_unknown_apollo_code_falls_back_to_error(self):
        from agents.tools.base import ToolError

        with (
            override_settings(TOOL_VENDOR_KEYS=_KEYED),
            patch.object(tool, "match_person", side_effect=ApolloError("something_new")),
            self.assertRaises(ToolError) as caught,
        ):
            tool.find_person_email(_ctx(), "Ada", "Lovelace", "example.io")
        self.assertEqual(caught.exception.code, ToolStatus.ERROR)

    def test_the_key_is_read_from_the_config_table(self):
        seen = {}

        def fake(api_key, **kwargs):
            seen["key"] = api_key
            return None

        with override_settings(TOOL_VENDOR_KEYS=_KEYED), patch.object(tool, "match_person", side_effect=fake):
            tool.find_person_email(_ctx(), "Ada", "Lovelace", "example.io")
        self.assertEqual(seen["key"], "k")
