"""
server/auth.py
==============
Checks the Supabase access token a signed-in visitor's browser sends.

  SUPABASE_JWT_SECRET  set: tokens are checked with it (HS256, the older Supabase setup)
  SUPABASE_URL         set: tokens are checked with the project's public signing keys (JWKS)
  ALLOW_ANONYMOUS=1    local development: no token needed

Returns the user's id and email, or None for a missing, expired or forged token.
"""

import os
from functools import lru_cache
from typing import Optional

import jwt


@lru_cache(maxsize=1)
def _jwks_client(url: str):
    return jwt.PyJWKClient(f"{url.rstrip('/')}/auth/v1/.well-known/jwks.json")


def verify_token(token: Optional[str]) -> Optional[dict]:
    if os.environ.get("ALLOW_ANONYMOUS") == "1":
        return {"id": "anonymous", "email": None}
    if not token:
        return None
    try:
        secret = os.environ.get("SUPABASE_JWT_SECRET")
        if secret:
            claims = jwt.decode(token, secret, algorithms=["HS256"], audience="authenticated")
        elif os.environ.get("SUPABASE_URL"):
            key = _jwks_client(os.environ["SUPABASE_URL"]).get_signing_key_from_jwt(token)
            claims = jwt.decode(token, key.key, algorithms=["ES256", "RS256"], audience="authenticated")
        else:
            return None                       # no way to check: refuse
    except jwt.PyJWTError:
        return None
    return {"id": claims.get("sub"), "email": claims.get("email")}
