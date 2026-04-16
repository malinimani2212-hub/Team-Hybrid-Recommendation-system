from fastapi import APIRouter, HTTPException
from backend.services.recommender_service import recommender_service

router = APIRouter()

@router.get("/search/movies")
async def search_movies(query: str, top_n: int = 5):
    try:
        results = recommender_service.search_movies(query, top_n=top_n)
        return {"status": "success", "query": query, "data": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/search/education")
async def search_education(query: str, top_n: int = 5):
    try:
        results = recommender_service.search_education(query, top_n=top_n)
        return {"status": "success", "query": query, "data": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
