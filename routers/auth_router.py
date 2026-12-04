"""Authentication & Demo Identity Endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from auth import DEMO_USERS, authenticate_user, create_access_token, get_current_user

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginRequest(BaseModel):
    user_id: str
    password: str = "demo"


@router.post("/login")
async def login(payload: LoginRequest):
    user = authenticate_user(payload.user_id, payload.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid user_id or password",
        )
    token = create_access_token(
        user_id=user["user_id"],
        role=user["role"],
        tenant_id=user["tenant_id"],
        name=user["name"],
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "user_id": user["user_id"],
            "name": user["name"],
            "role": user["role"],
            "tenant_id": user["tenant_id"],
        },
    }


@router.get("/me")
async def me(user: dict = Depends(get_current_user)):
    return {"user": user}


@router.get("/demo-users")
async def demo_users():
    """List demo accounts (without passwords) for login UI convenience. Disabled outside demo mode."""
    from config import DEMO_SEED

    if not DEMO_SEED:
        return {"users": []}
    return {
        "users": [
            {
                "user_id": u["user_id"],
                "name": u["name"],
                "role": u["role"],
                "tenant_id": u["tenant_id"],
            }
            for u in DEMO_USERS.values()
        ]
    }

