import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

MOVIES_CSV = os.path.join(DATA_DIR, "movies.csv")
PRODUCTS_CSV = os.path.join(DATA_DIR, "education_products.csv")
INTERACTIONS_CSV = os.path.join(DATA_DIR, "interactions.csv")

CF_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "lightfm.pkl")
CONTENT_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "embeddings.pkl")
HYBRID_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "hybrid.pkl")
DATABASE_URL = f"sqlite:///{os.path.join(BASE_DIR, 'db', 'app.db')}"
