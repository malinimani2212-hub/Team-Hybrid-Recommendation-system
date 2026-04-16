from fastapi import APIRouter, HTTPException
from backend.services.recommender_service import recommender_service

router = APIRouter()

@router.get("/movie/{movie_id}/education")
async def get_educational_content(movie_id: int):
    """
    Returns top 3 educational products related to a movie.
    """
    try:
        products = recommender_service.get_educational_mapping(movie_id, top_n=3)
        if not products:
            raise HTTPException(status_code=404, detail="Movie not found or no educational mapping found")
        return {
            "movie_id": movie_id,
            "status": "success",
            "data": products
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
