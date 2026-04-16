from fastapi import APIRouter, HTTPException
from backend.services.recommender_service import recommender_service

router = APIRouter()

def _normalize_movie_id(movie_id: str) -> str:
    if movie_id.isdigit():
        return f"M{int(movie_id):03d}"
    return movie_id


@router.get("/movie/{movie_id}/education")
async def get_educational_content(movie_id: str):
    try:
        normalized_id = _normalize_movie_id(movie_id)
        products = recommender_service.get_educational_mapping(normalized_id, top_n=3)
        return {
            "movie_id": normalized_id,
            "status": "success",
            "data": products or []
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/movie/{movie_id}/similar")
async def get_similar_movies(movie_id: str, top_n: int = 5):
    try:
        normalized_id = _normalize_movie_id(movie_id)
        similar = recommender_service.get_similar_movies(normalized_id, top_n=top_n)
        return {"movie_id": normalized_id, "status": "success", "data": similar or []}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

