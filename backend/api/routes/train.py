from fastapi import APIRouter, HTTPException, Body
from pydantic import BaseModel
from backend.services.training_service import training_service

router = APIRouter()

class TrainRequest(BaseModel):
    epochs: int = 10
    learning_rate: float = 0.05
    description: str = "Training update via API"


@router.post("/train")
async def train_models(data: TrainRequest = Body(default=None)):
    try:
        if data is None:
            data = TrainRequest()
        result = training_service.run_training()
        return {"status": "success", "metadata": data, "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
