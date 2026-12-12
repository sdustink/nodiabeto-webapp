from fastapi import APIRouter, Depends

from .. import prediction_service
from ..database import get_db
from ..deps import current_user

router = APIRouter(tags=["dashboard"])


@router.get("/dashboard")
def dashboard(user=Depends(current_user), conn=Depends(get_db)):
    return prediction_service.dashboard(conn, user["id"])
