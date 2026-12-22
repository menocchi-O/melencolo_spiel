
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from supabase import create_client
from typing import Any
from ..config import SUPABASE_URL, SUPABASE_KEY
from backende.routers.auth import get_current_user
from datetime import datetime, timezone


router = APIRouter(prefix="/api/games", tags=["Games"])

security = HTTPBearer()

class CreateTreeItemRequest(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    parent_id: int | None = None
    sort_order: int = 0

class SaveSessionRequest(BaseModel):
    de: str
    en: str
    note: str | None = None
    aligned_pairs: list[dict[str, Any]]
    game_pairs: list[dict[str, Any]]

class UpdateSessionRequest(BaseModel):
    en: str
    aligned_pairs: list[dict[str, Any]]
    game_pairs: list[dict[str, Any]]



@router.post("/tree-item")
def create_tree_item(
    data: CreateTreeItemRequest,
    user=Depends(get_current_user),
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    title = data.title.strip()

    if not title:
        raise HTTPException(
            status_code=400,
            detail="Title cannot be empty."
        )

    try:
        db = create_client(SUPABASE_URL, SUPABASE_KEY)

        # Use the authenticated user's JWT for RLS.
        db.postgrest.auth(credentials.credentials)

        payload = {
            "user_id": user.id,
            "parent_id": data.parent_id,
            "title": title,
            "sort_order": data.sort_order
        }

        response = db.table("games").insert(payload).execute()

        if not response.data:
            raise HTTPException(
                status_code=500,
                detail="Tree item was not created."
            )

        return response.data[0]

    except HTTPException:
        raise

    except Exception as e:
        print("CREATE TREE ITEM ERROR:", str(e), flush=True)

        raise HTTPException(
            status_code=500,
            detail="Unable to create tree item."
        )

@router.post("/{game_id}/save-session")
def save_game_session(
    game_id: int,
    data: SaveSessionRequest,
    user=Depends(get_current_user),
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    # Basic validation
    if not data.de.strip():
        raise HTTPException(
            status_code=400,
            detail="German text cannot be empty."
        )

    if not data.en.strip():
        raise HTTPException(
            status_code=400,
            detail="English translation cannot be empty."
        )

    if not data.game_pairs:
        raise HTTPException(
            status_code=400,
            detail="Select at least one vocabulary pair."
        )

    try:
        db = create_client(SUPABASE_URL, SUPABASE_KEY)
        db.postgrest.auth(credentials.credentials)

        payload = {
            "de": data.de,
            "en": data.en,
            "note": data.note,
            "aligned_pairs": data.aligned_pairs,
            "game_pairs": data.game_pairs,
            "updated_at": datetime.now(timezone.utc).isoformat()
        }

        # Update only if this record belongs to the user
        # and all session fields are still NULL.
        response = (
            db.table("games")
            .update(payload)
            .eq("id", game_id)
            .eq("user_id", user.id)
            .is_("de", "null")
            .is_("en", "null")
            .is_("note", "null")
            .is_("aligned_pairs", "null")
            .is_("game_pairs", "null")
            .select()
            .execute()
        )

        if response.data:
            return {
                "status": "ok",
                "message": "Game session saved successfully.",
                "game": response.data[0]
            }

        # Determine whether the record is missing or already populated.
        existing = (
            db.table("games")
            .select("id")
            .eq("id", game_id)
            .eq("user_id", user.id)
            .execute()
        )

        if not existing.data:
            raise HTTPException(
                status_code=404,
                detail="Tree item not found."
            )

        raise HTTPException(
            status_code=409,
            detail="This tree item already contains a saved session."
        )

    except HTTPException:
        raise

    except Exception as e:
        print("SAVE GAME SESSION ERROR:", str(e), flush=True)

        raise HTTPException(
            status_code=500,
            detail="Unable to save the game session."
        )

@router.get("/tree")
def get_games_tree(
    user=Depends(get_current_user),
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        db = create_client(SUPABASE_URL, SUPABASE_KEY)
        db.postgrest.auth(credentials.credentials)

        response = (
            db.table("games")
            .select("*")
            .eq("user_id", user.id)
            .order("sort_order")
            .order("id")
            .execute()
        )

        return {
            "status": "ok",
            "games": response.data or []
        }

    except Exception as e:
        print("GET GAMES TREE ERROR:", str(e), flush=True)

        raise HTTPException(
            status_code=500,
            detail="Unable to load your games."
        )

@router.delete("/{game_id}")
def delete_game(
    game_id: int,
    user=Depends(get_current_user),
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    db = create_client(SUPABASE_URL, SUPABASE_KEY)
    db.postgrest.auth(credentials.credentials)

    response = (
        db.table("games")
        .delete()
        .eq("id", game_id)
        .eq("user_id", user.id)
        .select("id")
        .execute()
    )

    if not response.data:
        raise HTTPException(
            status_code=404,
            detail="Game not found."
        )

    return {
        "status": "ok",
        "deleted_id": game_id
    }

@router.patch("/{game_id}/session")
def update_game_session(
    game_id: int,
    data: UpdateSessionRequest,
    user=Depends(get_current_user),
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    db = create_client(SUPABASE_URL, SUPABASE_KEY)
    db.postgrest.auth(credentials.credentials)

    # 1. Verify that the game exists and belongs to this user.
    existing = (
        db.table("games")
        .select("id, de, en, aligned_pairs, game_pairs")
        .eq("id", game_id)
        .eq("user_id", user.id)
        .execute()
    )

    if not existing.data:
        raise HTTPException(
            status_code=404,
            detail="Game not found."
        )

    game = existing.data[0]

    # 2. This endpoint is only for already populated sessions.
    if (
        game["de"] is None
        or game["en"] is None
        or game["aligned_pairs"] is None
        or game["game_pairs"] is None
    ):
        raise HTTPException(
            status_code=409,
            detail="This game does not contain a saved session."
        )

    # 3. Update only the three editable fields.
    payload = {
        "en": data.en,
        "aligned_pairs": data.aligned_pairs,
        "game_pairs": data.game_pairs
    }

    response = (
        db.table("games")
        .update(payload)
        .eq("id", game_id)
        .eq("user_id", user.id)
        .execute()
    )

    if not response.data:
        raise HTTPException(
            status_code=500,
            detail="Unable to update the game session."
        )

    return {
        "status": "ok",
        "game": response.data[0]
    }

