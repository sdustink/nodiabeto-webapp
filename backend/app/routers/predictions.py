from fastapi import APIRouter, Depends, Query

from .. import prediction_service
from ..database import get_db
from ..deps import current_user
from ..ml_service import get_model
from ..schemas import PredictionIn

router = APIRouter(prefix="/predictions", tags=["predictions"])


@router.post("", status_code=201)
def create_prediction(body: PredictionIn, user=Depends(current_user), conn=Depends(get_db)):
    inputs = body.model_dump()
    result = get_model().predict(inputs)
    return prediction_service.save(conn, user["id"], inputs, result)


@router.get("")
def list_predictions(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user=Depends(current_user),
    conn=Depends(get_db),
):
    return prediction_service.list_history(conn, user["id"], limit, offset)


@router.get("/{prediction_id}")
def get_prediction(prediction_id: int, user=Depends(current_user), conn=Depends(get_db)):
    return prediction_service.get(conn, user["id"], prediction_id)
