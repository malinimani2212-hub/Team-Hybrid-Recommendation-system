from fastapi import APIRouter, HTTPException
from backend.services.recommender_service import recommender_service

router = APIRouter()

@router.get("/recommend/{user_id}")
async def get_hybrid_recommendations(user_id: int):
    try:
        recommendations = recommender_service.get_hybrid_recommendations(user_id, top_n=5)
        return {"user_id": user_id, "status": "success", "data": recommendations}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/movies")
async def get_all_movies():
    try:
        movies = recommender_service.get_all_movies()
        return {"status": "success", "data": movies}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/users")
async def get_all_users():
    try:
        users = recommender_service.get_all_user_ids()
        return {"status": "success", "data": users}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
