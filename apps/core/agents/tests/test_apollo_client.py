"""The Apollo people-match client, mocked at the HTTP seam with
httpx.MockTransport so no request leaves the test process and no
credits are spent.

Run: DJANGO_ENV=test uv run python manage.py test agents
"""

from __future__ import annotations

import json

import httpx
from django.test import SimpleTestCase

from agents.tools.contacts.apollo_client import APOLLO_MATCH_URL, ApolloError, match_person


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _json(status: int, payload) -> httpx.Response:
    return httpx.Response(status, json=payload)


class MatchPersonTests(SimpleTestCase):
    def _call(self, handler, *, key: str = "k", first: str = "Ada", last: str = "Lovelace", domain: str = "example.io"):
        return match_person(key, first_name=first, last_name=last, domain=domain, client=_client(handler))

    def test_match_returns_the_person_and_their_email(self):
        seen: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["key"] = request.headers.get("x-api-key")
            seen["body"] = json.loads(request.content)
            return _json(
                200,
                {
                    "person": {
                        "name": "Ada Lovelace",
                        "title": "Engineer",
                        "email": "ada@example.io",
                        "linkedin_url": "https://www.linkedin.com/in/ada",
                        "organization": {"name": "Example"},
                    }
                },
            )

        person = self._call(handler)
        self.assertEqual(seen["url"], APOLLO_MATCH_URL)
        self.assertEqual(seen["key"], "k")
        self.assertEqual(seen["body"]["domain"], "example.io")
        self.assertIs(seen["body"]["reveal_personal_emails"], False)
        self.assertIs(seen["body"]["reveal_phone_number"], False)
        self.assertEqual(person.email, "ada@example.io")
        self.assertEqual(person.company, "Example")
        self.assertEqual(person.title, "Engineer")

    def test_no_person_field_is_an_honest_no_match(self):
        self.assertIsNone(self._call(lambda request: _json(200, {"person": None})))
        self.assertIsNone(self._call(lambda request: _json(200, {})))

    def test_person_without_email_still_returns_the_person(self):
        person = self._call(lambda request: _json(200, {"person": {"name": "Ada Lovelace"}}))
        self.assertEqual(person.email, "")
        self.assertEqual(person.name, "Ada Lovelace")

    def test_name_is_built_from_parts_when_name_is_missing(self):
        person = self._call(lambda request: _json(200, {"person": {"first_name": "Ada", "last_name": "Lovelace"}}))
        self.assertEqual(person.name, "Ada Lovelace")

    def test_missing_key_refuses_before_any_call(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError("no request should be sent without a key")

        with self.assertRaises(ApolloError) as caught:
            self._call(handler, key="")
        self.assertEqual(caught.exception.code, "not_configured")

    def test_blank_first_name_or_domain_refuses_before_any_call(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError("no request should be sent for an unusable input")

        with self.assertRaises(ApolloError) as caught:
            self._call(handler, first="  ")
        self.assertEqual(caught.exception.code, "invalid_input")
        with self.assertRaises(ApolloError) as caught:
            self._call(handler, domain="")
        self.assertEqual(caught.exception.code, "invalid_input")

    def test_refused_key_maps_to_rejected(self):
        for status in (401, 403):
            with self.subTest(status=status):
                with self.assertRaises(ApolloError) as caught:
                    self._call(lambda request, status=status: _json(status, {"error": "no"}))
                self.assertEqual(caught.exception.code, "rejected")

    def test_rate_limit_maps_to_rate_limited(self):
        with self.assertRaises(ApolloError) as caught:
            self._call(lambda request: _json(429, {}))
        self.assertEqual(caught.exception.code, "rate_limited")

    def test_server_error_maps_to_unreachable(self):
        with self.assertRaises(ApolloError) as caught:
            self._call(lambda request: _json(503, {}))
        self.assertEqual(caught.exception.code, "unreachable")

    def test_other_status_maps_to_error(self):
        with self.assertRaises(ApolloError) as caught:
            self._call(lambda request: _json(422, {}))
        self.assertEqual(caught.exception.code, "error")

    def test_non_json_body_maps_to_error(self):
        with self.assertRaises(ApolloError) as caught:
            self._call(lambda request: httpx.Response(200, text="<html>proxy page</html>"))
        self.assertEqual(caught.exception.code, "error")

    def test_timeout_maps_to_unreachable(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        with self.assertRaises(ApolloError) as caught:
            self._call(handler)
        self.assertEqual(caught.exception.code, "unreachable")

    def test_error_detail_never_echoes_the_key(self):
        try:
            self._call(lambda request: _json(401, {}), key="secret-key-123")
        except ApolloError as e:
            self.assertNotIn("secret-key-123", e.detail)
            self.assertNotIn("secret-key-123", str(e))
        else:
            self.fail("a 401 must raise")
