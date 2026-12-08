"""Authentication (who is calling) and the principal set used for authorization.

* API: identity comes only from the ``X-API-Key`` header. Request bodies never carry
  a user id, so a client cannot claim to be someone else.
* MCP (stdio): the key is read from ``SCIRAG_API_KEY`` in the server's environment,
  i.e. chosen by whoever launched the server for that agent.
* CLI: a local operator. ``--user <id>`` runs a query *as* that user; without it the
  CLI acts as the operator (unrestricted, admin), like a database shell.

Only the SHA-256 of each API key is stored. Keys are 192-bit random tokens, so a fast
hash is enough (no password-style KDF needed).

Authorization is by principals: ``public``, ``user:<id>`` and ``group:<id>``. A document
is readable iff its ACL shares a principal with the caller. Anonymous callers get
``{"public"}`` only. If the identity lookup itself fails, the request is refused
(``AuthUnavailable``): it never falls back to a broader principal set.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass

from . import runtime
from .storage.sqlite import PUBLIC

PUBLIC_ONLY: frozenset[str] = frozenset({PUBLIC})


@dataclass(frozen=True)
class Identity:
    user_id: str | None
    principals: frozenset[str] | None  # None = unrestricted (local operator only)
    is_admin: bool = False

    @property
    def anonymous(self) -> bool:
        return self.user_id is None


ANONYMOUS = Identity(None, PUBLIC_ONLY, False)
OPERATOR = Identity("operator", None, True)


class AuthError(PermissionError):
    """Missing or invalid credentials (HTTP 401)."""


class Forbidden(PermissionError):
    """Authenticated but not allowed to do this (HTTP 403)."""


class AuthUnavailable(RuntimeError):
    """The identity store could not be read; fail closed (HTTP 503)."""


def hash_key(api_key: str) -> str:
    return "sha256:" + hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def new_api_key() -> str:
    return "sk-scirag-" + secrets.token_urlsafe(24)


def principals_for(user: dict) -> frozenset[str]:
    return frozenset({PUBLIC, f"user:{user['user_id']}", *(f"group:{g}" for g in user["groups"])})


def identity_for_key(api_key: str | None, *, required: bool) -> Identity:
    if not api_key:
        if required:
            raise AuthError("an API key is required")
        return ANONYMOUS
    try:
        user = runtime.sqlite_store().user_by_key_hash(hash_key(api_key))
    except Exception as exc:
        raise AuthUnavailable("identity store unavailable") from exc
    if user is None:
        raise AuthError("invalid or disabled API key")
    return Identity(user["user_id"], principals_for(user), bool(user["is_admin"]))


def identity_for_user(user_id: str) -> Identity:
    """Trusted local lookup (CLI ``--user``, evaluation scripts)."""
    user = runtime.sqlite_store().get_user(user_id)
    if user is None or user["disabled"]:
        raise AuthError(f"unknown or disabled user: {user_id}")
    return Identity(user_id, principals_for(user), bool(user["is_admin"]))


def create_user(user_id: str, *, groups: list[str] = (), admin: bool = False) -> str:
    """Create a user (or rotate an existing user's key) and return the new API key once."""
    key = new_api_key()
    store = runtime.sqlite_store()
    store.upsert_user(user_id, hash_key(key), admin)
    for g in groups:
        store.add_member(g, user_id)
    return key
