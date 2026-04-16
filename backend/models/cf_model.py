import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
import pickle

class CFModel:
    def __init__(self, n_components=20):
        # We use SVD instead of LightFM - no C++ compiler needed!
        self.model = TruncatedSVD(n_components=n_components)
        self.user_factors = None
        self.item_factors = None
        self.user_mapping = None
        self.item_mapping = None

    def fit(self, interactions_df):
        # Create a user-item matrix
        pivot = interactions_df.pivot(index='user_id', columns='movie_id', values='rating').fillna(0)
        self.user_mapping = list(pivot.index)
        self.item_mapping = list(pivot.columns)
        
        # Train the model
        self.user_factors = self.model.fit_transform(pivot)
        self.item_factors = self.model.components_
        
    def get_scores(self, user_id, item_ids):
        # Cold start check
        if user_id not in self.user_mapping:
            return np.zeros(len(item_ids))
        
        user_idx = self.user_mapping.index(user_id)
        user_vector = self.user_factors[user_idx]
        all_scores = np.dot(user_vector, self.item_factors)
        
        # Map scores to the specific item_ids requested
        score_dict = dict(zip(self.item_mapping, all_scores))
        return np.array([score_dict.get(iid, 0) for iid in item_ids])

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)