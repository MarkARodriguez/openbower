"""The person-email tool: one named person at one company domain, looked up
in Apollo. Its answer is the matched person's profile link and email, so the
model can cite the profile the email came from.

The tool talks to Apollo's own wire through apollo_client, not through the
search providers, so it builds on the tool contract alone and needs none of
the search machinery.
"""

from __future__ import annotations

from pydantic_ai import RunContext

from ...constants import ToolStatus
from ...runtime.deps import CellDeps
from ..base import FailureCopy, FailureMode, ToolError, ToolSpec, family_errors, result_json
from ..registry import register
from ..search.machinery import pool_hits
from ..search.providers.base import SearchHit
from .apollo_client import APOLLO_VENDOR, ApolloError, match_person

NOTE_NO_MATCH = "Apollo found no person with that name at that company domain."
NOTE_NO_PROFILE = (
    "Apollo matched a person, but there is no profile link to cite for them, so nothing was recorded. "
    "Do not invent a profile link."
)


class ApolloToolError(ToolError):
    """The family base: every Apollo failure inherits it."""


class ApolloNotConfigured(ApolloToolError):
    """No Apollo key in the tools config: fatal until it is set up."""

    code = ToolStatus.NOT_CONFIGURED
    mode = FailureMode.FATAL


class ApolloRejected(ApolloToolError):
    """Apollo refused the key (401 or 403): fatal until the key is fixed."""

    code = "rejected"
    mode = FailureMode.FATAL


class ApolloRateLimited(ApolloToolError):
    """Apollo said slow down: stop for this run, the key is fine."""

    code = ToolStatus.RATE_LIMITED
    mode = FailureMode.TRANSIENT


class ApolloUnreachable(ApolloToolError):
    """Apollo did not answer for this call: a hazard, the next call may get through."""

    code = ToolStatus.UNREACHABLE
    mode = FailureMode.HAZARD


class ApolloFailed(ApolloToolError):
    """Apollo answered with something this tool cannot use: a hazard for this call."""

    code = ToolStatus.ERROR
    mode = FailureMode.HAZARD


_CODE_TO_ERROR: dict[str, type[ApolloToolError]] = {
    "not_configured": ApolloNotConfigured,
    "rejected": ApolloRejected,
    "rate_limited": ApolloRateLimited,
    "unreachable": ApolloUnreachable,
    "error": ApolloFailed,
    "invalid_input": ApolloFailed,
}

_ERRORS = family_errors(ApolloToolError)

_COPY: dict[str, FailureCopy] = {
    "not_configured": FailureCopy(
        problem="Person email lookup isn't set up: the Apollo key is missing from the tools config.",
        remedy="Add an [apollo] api_key to config/tools.toml and reload the services.",
    ),
    "rejected": FailureCopy(
        problem="Apollo refused the key for person email lookup.",
        remedy="Check that the key is valid and allows the people match endpoint.",
    ),
    "rate_limited": FailureCopy(
        problem="Apollo is rate-limiting person email lookup right now.",
        remedy="Wait a while before running this again.",
    ),
    "unreachable": FailureCopy(
        problem="Apollo could not be reached for person email lookup.",
        remedy="",
    ),
    "error": FailureCopy(
        problem="Apollo returned an answer person email lookup could not use.",
        remedy="",
    ),
}


def _api_key() -> str:
    from django.conf import settings

    return str(settings.TOOL_VENDOR_KEYS.get(APOLLO_VENDOR, {}).get("api_key", "") or "")


def _availability() -> ToolStatus:
    return ToolStatus.OPEN if _api_key() else ToolStatus.NOT_CONFIGURED


def _failure_copy(code: str) -> FailureCopy:
    return _COPY.get(code, _COPY["error"])


def find_person_email(ctx: RunContext[CellDeps], first_name: str, last_name: str, company_domain: str) -> str:
    """Look up one person's email and profile link in Apollo, given their
    first name, last name, and their company's web domain (for example
    example.io). Use it when the task needs a named person's email. Returns
    JSON: {"records": [{"record": N, "tool": "find_person_email", "title",
    "url", "snippet"}]}, where url is the person's profile link."""
    try:
        person = match_person(_api_key(), first_name=first_name, last_name=last_name, domain=company_domain)
    except ApolloError as e:
        error_class = _CODE_TO_ERROR.get(e.code, ApolloFailed)
        raise error_class(e.detail) from e
    if person is None:
        return result_json([], NOTE_NO_MATCH)
    if not person.linkedin_url:
        return result_json([], NOTE_NO_PROFILE)
    title = person.name
    if person.title or person.company:
        title = f"{person.name}, {person.title} at {person.company}".strip(", ")
    snippet = f"Email: {person.email}" if person.email else "No email on file for this person."
    hits = [SearchHit(title=title, url=person.linkedin_url, snippet=snippet)]
    return result_json(pool_hits(ctx.deps, hits, label=SPEC.record_label))


SPEC = ToolSpec(
    function=find_person_email,
    availability=_availability,
    errors=_ERRORS,
    failure_copy=_failure_copy,
    # After the web search (1) and the profile search (2): an unserved blank
    # is named by the search tools first, and this tool is the last resort.
    blame_order=3,
    record_label="person",
    display_name="Person email lookup",
)

register(SPEC)
