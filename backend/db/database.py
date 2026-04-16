from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "app.db"


def get_database_url():
    return f"sqlite:///{DB_PATH}"
