import os
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure the project root is on sys.path so imports like `backend.api.router`
# work when uvicorn is started from the backend directory.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.api.router import router

app = FastAPI(
    title="Hybrid Movie & Education Recommender",
    description="Backend API for hybrid recommendations and cross-domain mapping."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

@app.get("/")
async def root():
    return {"message": "Welcome to Hybrid Recommender API", "docs": "/docs"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}