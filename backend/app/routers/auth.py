from fastapi import APIRouter, Depends, Request, Response

from .. import auth_service, config
from ..database import get_db
from ..deps import current_user
from ..schemas import LoginIn, SignupIn

router = APIRouter(prefix="/auth", tags=["auth"])


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=config.SESSION_COOKIE,
        value=token,
        max_age=config.SESSION_DAYS * 86400,
        httponly=True,          # JavaScript cannot read it
        samesite="lax",
        secure=config.COOKIE_SECURE,
        path="/",
    )


@router.post("/signup", status_code=201)
def signup(body: SignupIn, response: Response, conn=Depends(get_db)):
    user = auth_service.create_user(conn, body.fullName, body.email, body.password)
    _set_session_cookie(response, auth_service.create_session(conn, user["id"]))
    return {"user": user}


@router.post("/login")
def login(body: LoginIn, response: Response, conn=Depends(get_db)):
    user = auth_service.authenticate(conn, body.email, body.password)
    _set_session_cookie(response, auth_service.create_session(conn, user["id"]))
    return {"user": user}


@router.get("/me")
def me(user=Depends(current_user)):
    return {"user": user}


@router.post("/logout")
def logout(request: Request, conn=Depends(get_db)):
    auth_service.delete_session(conn, request.cookies.get(config.SESSION_COOKIE))
    response = Response(status_code=204)
    response.delete_cookie(config.SESSION_COOKIE, path="/")
    return response
