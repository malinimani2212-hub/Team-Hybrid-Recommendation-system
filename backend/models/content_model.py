import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from backend.models.similarity_utils import calculate_cosine_similarity

class ContentModel:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.transformer = SentenceTransformer(model_name)
        self.movie_embeddings = None
        self.product_embeddings = None
        self.movie_ids = None
        self.product_ids = None

    def fit(self, movies_df, products_df):
        """
        Computes embeddings for movies and educational products.
        """
        # Combine title and description for richer context
        movie_texts = (movies_df['title'] + " " + movies_df['description']).tolist()
        product_texts = (products_df['title'] + " " + products_df['description']).tolist()
        
        self.movie_embeddings = self.transformer.encode(movie_texts)
        self.product_embeddings = self.transformer.encode(product_texts)
        
        self.movie_ids = movies_df['movie_id'].tolist()
        self.product_ids = products_df['product_id'].tolist()
        
        return self

    def get_movie_similarities(self, movie_id, top_n=5):
        """
        Finds similar movies based on description embeddings.
        """
        if movie_id not in self.movie_ids:
            return None
            
        m_idx = self.movie_ids.index(movie_id)
        target_embedding = self.movie_embeddings[m_idx].reshape(1, -1)
        
        similarities = calculate_cosine_similarity(target_embedding, self.movie_embeddings)[0]
        
        # Get indices of top_n most similar (excluding self)
        indices = np.argsort(similarities)[::-1][1:top_n+1]
        
        results = []
        for idx in indices:
            results.append({
                "movie_id": self.movie_ids[idx],
                "score": float(similarities[idx])
            })
            
        return results

    def get_query_similarities(self, query, item_type='movie'):
        """
        Finds items similar to a search query string.
        """
        query_embedding = self.transformer.encode([query])
        
        if item_type == 'movie':
            embeddings = self.movie_embeddings
            ids = self.movie_ids
        else:
            embeddings = self.product_embeddings
            ids = self.product_ids
            
        similarities = calculate_cosine_similarity(query_embedding, embeddings)[0]
        
        indices = np.argsort(similarities)[::-1]
        
        results = []
        for idx in indices:
            results.append({
                "id": ids[idx],
                "score": float(similarities[idx])
            })
            
        return results

    def save(self, file_path):
        import pickle
        with open(file_path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, file_path):
        import pickle
        with open(file_path, 'rb') as f:
            return pickle.load(f)
