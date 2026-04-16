import os
from backend.config import (
    SAVED_MODELS_DIR,
    CF_MODEL_PATH,
    CONTENT_MODEL_PATH,
)
from backend.data.loader import load_and_preprocess
from backend.models.cf_lightfm import CFModel
from backend.models.content_embeddings import ContentModel
from backend.models.hybrid_model import HybridRecommender
from backend.models.cross_domain import CrossDomainMapper


class RecommenderService:
    def __init__(self):
        self.model_dir = SAVED_MODELS_DIR
        self.cf_model_path = CF_MODEL_PATH
        self.content_model_path = CONTENT_MODEL_PATH

        self.movies_df = None
        self.products_df = None
        self.interactions_df = None
        self.cf_model = None
        self.content_model = None
        self.hybrid_rec = None
        self.domain_mapper = None

        self.initialize()

    def initialize(self):
        """Load local CSV data and initialize models."""
        self.movies_df, self.products_df, self.interactions_df = load_and_preprocess()

        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)

        if os.path.exists(self.cf_model_path) and os.path.exists(self.content_model_path):
            self.cf_model = CFModel.load(self.cf_model_path)
            self.content_model = ContentModel.load(self.content_model_path)
        else:
            self.train_models()

        self.hybrid_rec = HybridRecommender(self.cf_model, self.content_model, self.movies_df)
        self.domain_mapper = CrossDomainMapper(self.content_model, self.movies_df, self.products_df)

    def train_models(self):
        """Train the collaborative and content models and save them locally."""
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)

        self.cf_model = CFModel()
        self.cf_model.fit(self.interactions_df)
        self.cf_model.save(self.cf_model_path)

        self.content_model = ContentModel()
        self.content_model.fit(self.movies_df, self.products_df)
        self.content_model.save(self.content_model_path)

        self.hybrid_rec = HybridRecommender(self.cf_model, self.content_model, self.movies_df)
        self.domain_mapper = CrossDomainMapper(self.content_model, self.movies_df, self.products_df)

    def get_hybrid_recommendations(self, user_id: int, top_n: int = 5):
        return self.hybrid_rec.get_recommendations(user_id, top_n=top_n)

    def get_similar_movies(self, movie_id: int, top_n: int = 5):
        return self.hybrid_rec.recommend_for_movie(movie_id, top_n=top_n)

    def get_educational_mapping(self, movie_id: int, top_n: int = 3):
        return self.domain_mapper.get_educational_content(movie_id, top_n=top_n)

    def search_movies(self, query: str, top_n: int = 5):
        similar = self.content_model.get_query_similarities(query, item_type="movie")[:top_n]
        results = []
        for item in similar:
            movie_rows = self.movies_df[self.movies_df["movie_id"] == item["id"]]
            if movie_rows.empty:
                continue
            movie = movie_rows.iloc[0]
            results.append({
                "movie_id": movie["movie_id"],
                "title": movie["title"],
                "score": item["score"],
            })
        return results

    def search_education(self, query: str, top_n: int = 5):
        similar = self.content_model.get_query_similarities(query, item_type="product")[:top_n]
        results = []
        for item in similar:
            product_rows = self.products_df[self.products_df["product_id"] == item["id"]]
            if product_rows.empty:
                continue
            product = product_rows.iloc[0]
            results.append({
                "product_id": product["product_id"],
                "title": product["title"],
                "score": item["score"],
            })
        return results

    def get_all_movies(self) -> list:
        return self.movies_df[["movie_id", "title"]].to_dict(orient="records")

    def get_all_user_ids(self) -> list:
        return sorted(self.interactions_df["user_id"].unique().tolist())


recommender_service = RecommenderService()
