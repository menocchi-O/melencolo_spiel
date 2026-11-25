# auth.py

from math import e
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr
from supabase import create_client
from supabase_auth.errors import AuthApiError

from ..config import SUPABASE_URL, SUPABASE_KEY


# --------------------------------------------------
# Supabase client
# --------------------------------------------------

supabase_auth = create_client(
    SUPABASE_URL,
    SUPABASE_KEY
)


# --------------------------------------------------
# Router
# --------------------------------------------------

router = APIRouter(prefix="/auth", tags=["Authentication"])

security = HTTPBearer()


# --------------------------------------------------
# Request models
# --------------------------------------------------

class RegisterRequest(BaseModel):
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


# --------------------------------------------------
# Registration
# --------------------------------------------------

@router.post("/register")
def register(data: RegisterRequest):

    try:
        response = supabase_auth.auth.sign_up({
            "email": str(data.email),
            "password": data.password
        })

        user = response.user

        if not user:
            raise HTTPException(
                status_code=400,
                detail="Registration failed."
            )

        return {
            "message": "Registration successful. Please check your email to confirm your account.",
            "user": {
                "id": user.id,
                "email": user.email
            }
        }

    except AuthApiError as e:
        print("SUPABASE SIGNUP ERROR:", str(e), flush=True)

        raise HTTPException(
        status_code=400,
        detail=str(e)

        )

    # except AuthApiError as string e:
    #             raise HTTPException(
    #         status_code=400,
    #         detail="Registration failed. Please check your information."
    #             )


# --------------------------------------------------
# Login
# --------------------------------------------------

@router.post("/login")
def login(data: LoginRequest):

    try:
        response = supabase_auth.auth.sign_in_with_password({
            "email": str(data.email),
            "password": data.password
        })

        if not response.session:
            raise HTTPException(
                status_code=401,
                detail="Login failed. Please verify your email if required."
            )

        return {
            "message": "Login successful.",
            "access_token": response.session.access_token,
            "refresh_token": response.session.refresh_token,
            "token_type": "bearer",
            "user": {
                "id": response.user.id,
                "email": response.user.email
            }
        }

    except AuthApiError as e:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password."
        )


# --------------------------------------------------
# Current authenticated user
# --------------------------------------------------

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):

    token = credentials.credentials

    try:
        response = supabase_auth.auth.get_user(token)

        if not response.user:
            raise HTTPException(
                status_code=401,
                detail="Invalid authentication token."
            )

        return response.user

    except AuthApiError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired authentication token."
        )


# --------------------------------------------------
# Protected endpoint: /auth/me
# --------------------------------------------------

@router.get("/me")
def get_me(user=Depends(get_current_user)):

    return {
        "id": user.id,
        "email": user.email
    }