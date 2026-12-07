"""The Apollo people-match client: one person in, the best match out.

This module speaks only Apollo's wire. It does not register a tool and
does not read config, so the tool that serves it is a separate step.
The caller supplies the operator's key.

Apollo's People Enrichment endpoint charges credits per matched person,
and an email is only returned when the account's plan has one for that
person. So the client asks for an email and nothing else: personal
emails and phone numbers are off, and waterfall enrichment (which
returns results through a webhook) is not used.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

APOLLO_MATCH_URL = "https://api.apollo.io/api/v1/people/match"
APOLLO_TIMEOUT_SECONDS = 15

# The tools-config section that holds the key, and the keys it must hold.
APOLLO_VENDOR = "apollo"
CREDENTIAL_VENDORS: dict[str, tuple[str, ...]] = {APOLLO_VENDOR: ("api_key",)}


@dataclass(frozen=True)
class ApolloPerson:
    """One matched person, as far as the tool needs them. Missing
    fields are empty strings, never None, so the caller formats them
    the same way every time."""

    name: str
    title: str
    company: str
    email: str
    linkedin_url: str


class ApolloError(Exception):
    """A call that could not be answered. `code` is one of the
    stable strings the tool maps to its failure modes, so the caller
    never parses a message."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


def _person(raw: dict) -> ApolloPerson:
    organization = raw.get("organization") or {}
    name = str(raw.get("name") or "").strip()
    if not name:
        name = f"{raw.get('first_name') or ''} {raw.get('last_name') or ''}".strip()
    return ApolloPerson(
        name=name,
        title=str(raw.get("title") or "").strip(),
        company=str(organization.get("name") or "").strip(),
        email=str(raw.get("email") or "").strip(),
        linkedin_url=str(raw.get("linkedin_url") or "").strip(),
    )


def match_person(
    api_key: str,
    *,
    first_name: str,
    last_name: str,
    domain: str,
    client: httpx.Client | None = None,
) -> ApolloPerson | None:
    """Look up one person by name and company domain.

    Returns the matched person, or None when Apollo found no match
    (a normal answer, not an error). Raises ApolloError when the call
    failed, so a caller can tell "no match" from "could not ask".

    Apollo answers an unknown person with HTTP 200 and no `person`
    field. A match with no `email` is returned as a person with an
    empty email, so the caller decides what to do with a name alone.
    """
    if not api_key:
        raise ApolloError("not_configured", "no Apollo api_key in the tools config")
    body = {
        "first_name": first_name.strip(),
        "last_name": last_name.strip(),
        "domain": domain.strip(),
        "reveal_personal_emails": False,
        "reveal_phone_number": False,
    }
    if not body["first_name"] or not body["domain"]:
        raise ApolloError("invalid_input", "a first name and a company domain are required")
    headers = {"x-api-key": api_key, "Content-Type": "application/json", "Cache-Control": "no-cache"}

    def _send(http: httpx.Client) -> httpx.Response:
        return http.post(APOLLO_MATCH_URL, headers=headers, json=body, timeout=APOLLO_TIMEOUT_SECONDS)

    try:
        if client is None:
            with httpx.Client() as http:
                response = _send(http)
        else:
            response = _send(client)
    except httpx.TimeoutException as e:
        raise ApolloError("unreachable", "Apollo did not answer in time") from e
    except httpx.TransportError as e:
        raise ApolloError("unreachable", type(e).__name__) from e

    status = response.status_code
    if status in (401, 403):
        raise ApolloError("rejected", f"Apollo refused the key ({status})")
    if status == 429:
        raise ApolloError("rate_limited", "Apollo is rate-limiting this key")
    if status >= 500:
        raise ApolloError("unreachable", f"Apollo returned {status}")
    if status != 200:
        raise ApolloError("error", f"Apollo returned {status}")
    try:
        payload = response.json()
    except ValueError as e:
        raise ApolloError("error", "Apollo answered with a non-JSON body") from e
    if not isinstance(payload, dict):
        raise ApolloError("error", "Apollo answered with an unexpected envelope")
    raw = payload.get("person")
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ApolloError("error", "Apollo's person record is not an object")
    return _person(raw)
