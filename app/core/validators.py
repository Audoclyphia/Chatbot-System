"""
Request-level ownership validator for chatbot endpoints.
Validates that:
  1. The JWT sub (user_id) matches the user_id field in the request body.
  2. The project_id is owned by that user (projects.owner_id == user_id).
  3. The repo_id exists in the repositories table and belongs to that project_id.
This mirrors the authorization checks the Node.js platform backend performs
before allowing operations on projects / repositories.
"""
import logging
from fastapi import Depends
from app.models.request import ChatRequest
from app.core.auth import get_current_user
from app.core.exceptions import ForbiddenException, UnauthorizedException
from app.db.relational_db.postgresql import PostgreSQLDB
logger = logging.getLogger("chatbot.validators")
# ---------------------------------------------------------------------------
# Internal DB helpers
# ---------------------------------------------------------------------------
def _get_db() -> PostgreSQLDB:
    return PostgreSQLDB()
def _validate_project_ownership(db: PostgreSQLDB, project_id: str, user_id: str) -> None:
    """Raise ForbiddenException if the project doesn't exist or isn't owned by user_id."""
    response = (
        db.table("projects")
        .select("id, owner_id")
        .eq("id", project_id)
        .maybe_single()
        .execute()
    )
    member_in_project = (
        db.table("project_members")
        .select("user_id")
        .eq("project_id", project_id)
        .eq("user_id", user_id)
        .maybe_single()
        .execute()
    )
    member = member_in_project.data if member_in_project else None
    project = response.data if response else None
    if not project:
        raise ForbiddenException(
            f"Project '{project_id}' not found or access denied"
        )
    if project["owner_id"] != user_id and not member:
        raise ForbiddenException(
            f"Project '{project_id}' does not belong to the authenticated user"
        )
def _validate_repo_belongs_to_project(
    db: PostgreSQLDB, repo_id: str, project_id: str
) -> None:
    """Raise ForbiddenException if the repo doesn't exist or isn't linked to project_id."""
    response = (
        db.table("repositories")
        .select("id, project_id")
        .eq("id", repo_id)
        .maybe_single()
        .execute()
    )
    repo = response.data if response else None
    if not repo:
        raise ForbiddenException(
            f"Repository '{repo_id}' not found or access denied"
        )
    if repo["project_id"] != project_id:
        raise ForbiddenException(
            f"Repository '{repo_id}' does not belong to project '{project_id}'"
        )
# ---------------------------------------------------------------------------
# Public FastAPI dependency
# ---------------------------------------------------------------------------
async def validate_chat_request(
    request: ChatRequest,
    token_payload: dict = Depends(get_current_user),
    db: PostgreSQLDB = Depends(_get_db),
) -> dict:
    """Composite FastAPI dependency — auth + ownership checks.
    Reads the JSON body of the request (without consuming it for downstream
    dependencies) and performs three checks:
      1. token sub == request.user_id
      2. projects.owner_id == user_id  (project ownership)
      3. repositories.project_id == project_id  (repo membership)
    Returns the decoded token payload on success so callers can use it.
    Usage::
        @router.post("/chat/stream")
        async def chat_stream(
            request: ChatRequest,
            _auth: dict = Depends(validate_chat_request),
            ...
        ):
            ...
    """
    # ── 1. Get request data ─────────────────────────────────────────────────────
    user_id    = request.user_id
    project_id = request.project_id
    repo_id    = request.repo_id
    if not user_id or not project_id:
        raise ForbiddenException("user_id and project_id are required fields")
    # ── 2. JWT sub must match the claimed user_id ──────────────────────────
    token_sub = token_payload.get("sub")
    if token_sub != user_id:
        logger.warning(
            "user_id mismatch: token.sub=%s body.user_id=%s", token_sub, user_id
        )
        raise UnauthorizedException(
            "user_id in request does not match the authenticated user"
        )
    # ── 3. Project ownership ───────────────────────────────────────────────
    _validate_project_ownership(db, project_id, user_id)
    # ── 4. Repo → project membership ──────────────────────────────────────
    if repo_id and repo_id != "all":
        _validate_repo_belongs_to_project(db, repo_id, project_id)
    logger.info(
        "Request validated: user_id=%s project_id=%s repo_id=%s",
        user_id, project_id, repo_id,
    )
    return token_payload
