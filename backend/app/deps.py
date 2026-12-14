from fastapi import Depends, Request

from . import auth_service, config
from .database import get_db
from .errors import ApiError


def current_user(request: Request, conn=Depends(get_db)) -> dict:
    """Returns the logged-in user or answers 401, which script.js turns into a redirect."""
    user = auth_service.get_user_by_token(conn, request.cookies.get(config.SESSION_COOKIE))
    if user is None:
        raise ApiError(401, "Please log in first.")
    return user
