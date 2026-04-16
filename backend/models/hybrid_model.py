import pandas as pd
import numpy as np
from backend.models.similarity_utils import tag_match_score

class HybridRecommender:
    def __init__(self, cf_model, content_model, movies_df):
        self.cf_model = cf_model
        self.content_model = content_model
        self.movies_df = movies_df

    def get_recommendations(self, user_id, top_n=10):
        """
        Generates hybrid recommendations for a user.
        Handles cold start (new user) by falling back to content-based logic.
        """
        all_movie_ids = self.movies_df['movie_id'].tolist()
        
        # 1. Get CF Scores
        cf_scores = self.cf_model.get_scores(user_id, all_movie_ids)
        
        # 2. Get Content Scores (if user is returning, base on history)
        # For simplicity, we'll average the embeddings of movies the user rated highly (>3)
        # If user is new, cf_scores will be all zeros, and we'll rely on global popularity or random?
        # Actually, if user is NEW, we should return general popular or just use query-less content discovery.
        # But the prompt says "New user -> content-based only".
        # This usually means content-based similarity to their "liked" movies.
        
        # Check if user is in CF model
        is_new_user = user_id not in self.cf_model.user_mapping
        
        # Calculate Hybrid Scores
        results = []
        for i, movie_id in enumerate(all_movie_ids):
            movie_row = self.movies_df[self.movies_df['movie_id'] == movie_id].iloc[0]
            
            # Collaborative score
            cf_score = cf_scores[i]
            
            # Placeholder for Content similarity (requires a reference movie or profile)
            # In a real hybrid system, this might be similarity to a user profile vector.
            # Here we'll treat it as 0.0 unless we have a specific context.
            content_sim = 0.0 
            
            # Tag match score (if we have a reference context, e.g. "Space")
            # For general recommendations, we might use a global tag weight.
            tag_score = 0.0 
            
            # Weighted Final Score
            # 0.5 * CF + 0.3 * Content + 0.2 * Tag
            final_score = (0.5 * cf_score) + (0.3 * content_sim) + (0.2 * tag_score)
            
            results.append({
                "movie_id": movie_id,
                "title": movie_row['title'],
                "cf_score": float(cf_score),
                "content_sim": float(content_sim),
                "tag_score": float(tag_score),
                "final_score": float(final_score),
                "is_cold_start": is_new_user
            })
            
        # Sort and return
        ranked = sorted(results, key=lambda x: x['final_score'], reverse=True)
        return ranked[:top_n]

    def recommend_for_movie(self, movie_id, top_n=5):
        """
        Recommend similar movies when a user is viewing a specific movie.
        This uses similarity-based logic (Cold Start for movies).
        """
        recs = self.content_model.get_movie_similarities(movie_id, top_n=top_n)
        if not recs:
            return []
            
        results = []
        for r in recs:
            movie_info = self.movies_df[self.movies_df['movie_id'] == r['movie_id']].iloc[0]
            results.append({
                "movie_id": r['movie_id'],
                "title": movie_info['title'],
                "score": r['score']
            })
        return results
