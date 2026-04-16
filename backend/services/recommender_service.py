import os
import pandas as pd
import pickle
from backend.models.cf_model import CFModel
from backend.models.content_model import ContentModel
from backend.models.hybrid_model import HybridRecommender
from backend.models.cross_domain import CrossDomainMapper

class RecommenderService:
    def __init__(self):
        self.movies_path = "c:/Users/malin/OneDrive/Desktop/movie_recommendation/data/movies.csv"
        self.products_path = "c:/Users/malin/OneDrive/Desktop/movie_recommendation/data/education_products.csv"
        self.interactions_path = "c:/Users/malin/OneDrive/Desktop/movie_recommendation/data/interactions.csv"
        self.model_dir = "c:/Users/malin/OneDrive/Desktop/movie_recommendation/backend/saved_models"
        
        self.cf_model_path = os.path.join(self.model_dir, "cf_model.pkl")
        self.content_model_path = os.path.join(self.model_dir, "content_model.pkl")
        
        self.movies_df = None
        self.products_df = None
        self.interactions_df = None
        self.cf_model = None
        self.content_model = None
        self.hybrid_rec = None
        self.domain_mapper = None
        
        # Load everything on initialization
        self.initialize()

    def initialize(self):
        """Loads data and models. If models don't exist, it trains them."""
        # Load CSVs
        self.movies_df = pd.read_csv(self.movies_path)
        self.products_df = pd.read_csv(self.products_path)
        self.interactions_df = pd.read_csv(self.interactions_path)
        
        # Load or Train models
        if os.path.exists(self.cf_model_path) and os.path.exists(self.content_model_path):
            print("Loading existing models...")
            self.cf_model = CFModel.load(self.cf_model_path)
            self.content_model = ContentModel.load(self.content_model_path)
        else:
            print("Models not found. Training new models...")
            self.train_models()
            
        # Initialize helpers
        self.hybrid_rec = HybridRecommender(self.cf_model, self.content_model, self.movies_df)
        self.domain_mapper = CrossDomainMapper(self.content_model, self.movies_df, self.products_df)

    def train_models(self):
        """Trains models from scratch and saves them."""
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
            
        # CF Model
        self.cf_model = CFModel()
        self.cf_model.fit(self.interactions_df)
        self.cf_model.save(self.cf_model_path)
        
        # Content Model
        self.content_model = ContentModel()
        self.content_model.fit(self.movies_df, self.products_df)
        self.content_model.save(self.content_model_path)
        
        # Refresh helpers
        self.hybrid_rec = HybridRecommender(self.cf_model, self.content_model, self.movies_df)
        self.domain_mapper = CrossDomainMapper(self.content_model, self.movies_df, self.products_df)

    def get_hybrid_recommendations(self, user_id: int, top_n: int = 5):
        return self.hybrid_rec.get_recommendations(user_id, top_n=top_n)

    def get_similar_movies(self, movie_id: int, top_n: int = 5):
        return self.hybrid_rec.recommend_for_movie(movie_id, top_n=top_n)

    def get_educational_mapping(self, movie_id: int, top_n: int = 3):
        return self.domain_mapper.get_educational_content(movie_id, top_n=top_n)

    def get_all_movies(self) -> list:
        return self.movies_df[['movie_id', 'title']].to_dict(orient='records')

    def get_all_user_ids(self) -> list:
        return sorted(self.interactions_df['user_id'].unique().tolist())

# Global Instance
recommender_service = RecommenderService()
