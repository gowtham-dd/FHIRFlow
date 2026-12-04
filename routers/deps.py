"""Shared router dependencies: module switches and error mapping."""

from contextlib import contextmanager
from typing import Any, Dict, Optional

from fastapi import Depends, HTTPException

from auth import get_optional_user
from services import modules


def require_module(module: str):
    """Reject calls to a module the user's hospital has switched off (public calls pass through)."""

    async def _guard(user: Optional[Dict[str, Any]] = Depends(get_optional_user)) -> None:
        if user and not modules.is_enabled(user.get("tenant_id") or "hosp_a", module):
            raise HTTPException(status_code=403, detail=f"The {modules.MODULES[module]} module is switched off for this hospital.")

    return _guard


@contextmanager
def http_errors():
    """Map service exceptions to HTTP status codes."""
    try:
        yield
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (KeyError, IndexError):
        raise  # programming errors must surface as 500s, not 404s
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
