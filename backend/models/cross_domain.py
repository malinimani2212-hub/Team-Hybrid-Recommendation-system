import numpy as np
from backend.models.similarity_utils import calculate_cosine_similarity

class CrossDomainMapper:
    def __init__(self, content_model, movies_df, products_df):
        self.content_model = content_model
        self.movies_df = movies_df
        self.products_df = products_df

    def get_educational_content(self, movie_id, top_n=3):
        """
        Maps a movie to relevant educational products using embeddings.
        """
        if movie_id not in self.content_model.movie_ids:
            return []
            
        m_idx = self.content_model.movie_ids.index(movie_id)
        movie_embedding = self.content_model.movie_embeddings[m_idx].reshape(1, -1)
        
        # Calculate similarity between movie and ALL education products
        similarities = calculate_cosine_similarity(movie_embedding, self.content_model.product_embeddings)[0]
        
        # Get top N product indices
        top_indices = np.argsort(similarities)[::-1][:top_n]
        
        results = []
        for idx in top_indices:
            product_row = self.products_df.iloc[idx]
            results.append({
                "product_id": int(product_row['product_id']),
                "title": product_row['title'],
                "description": product_row['description'],
                "similarity_score": float(similarities[idx]),
                "tags": product_row['tags']
            })
            
        return results
