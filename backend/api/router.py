from fastapi import APIRouter
from backend.api.routes import recommend, movie, search, train

router = APIRouter()
router.include_router(recommend.router, prefix="/api/v1", tags=["Recommendations"])
router.include_router(movie.router, prefix="/api/v1", tags=["Movies"])
router.include_router(search.router, prefix="/api/v1", tags=["Search"])
router.include_router(train.router, prefix="/api/v1", tags=["Training"])
