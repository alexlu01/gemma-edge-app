"""On-Behalf-Of (OBO) authentication for Databricks Apps.

Databricks Apps inject X-Forwarded-Access-Token (the user's OAuth token) and
X-Forwarded-Email on every request. This module extracts them via FastAPI
dependencies so downstream code can call governed services (Model Serving via
AI Gateway) as the authenticated user rather than the app service principal.

Locally there is no gateway header, so both dependencies return None — callers
should fall back to WorkspaceClient() default auth (profile/PAT).
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Header


@dataclass(frozen=True)
class UserAuth:
    token: str | None
    email: str | None

    @property
    def has_obo(self) -> bool:
        return self.token is not None


async def get_user_auth(
    x_forwarded_access_token: str | None = Header(default=None),
    x_forwarded_email: str | None = Header(default=None),
) -> UserAuth:
    """Extract OBO token and email from Databricks Apps gateway headers."""
    return UserAuth(token=x_forwarded_access_token, email=x_forwarded_email)
