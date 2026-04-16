from fastapi import APIRouter, HTTPException
from backend.services.recommender_service import recommender_service

router = APIRouter()

@router.get("/recommend/{user_id}")
async def get_hybrid_recommendations(user_id: int):
    """
    Returns top 5 hybrid recommendations for a given user.
    """
    try:
        recommendations = recommender_service.get_hybrid_recommendations(user_id, top_n=5)
        return {
            "user_id": user_id,
            "status": "success",
            "data": recommendations
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/movie/{movie_id}/similar")
async def get_similar_movies(movie_id: int):
    """
    Returns similar movies for a given movie_id.
    """
    try:
        similar_movies = recommender_service.get_similar_movies(movie_id, top_n=5)
        if not similar_movies:
            raise HTTPException(status_code=404, detail="Movie not found or no similarities found")
        return {
            "movie_id": movie_id,
            "status": "success",
            "data": similar_movies
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/movies")
async def get_all_movies():
    """
    Returns a list of all movies (ID and Title).
    """
    try:
        movies = recommender_service.get_all_movies()
        return {
            "status": "success",
            "data": movies
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/users")
async def get_all_user_ids():
    """
    Returns a list of all user IDs.
    """
    try:
        users = recommender_service.get_all_user_ids()
        return {
            "status": "success",
            "data": users
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
