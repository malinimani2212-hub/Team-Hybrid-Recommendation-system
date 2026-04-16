import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
import pickle
import os

class CFModel:
    def __init__(self, n_components=50):
        self.n_components = n_components
        self.svd = TruncatedSVD(n_components=self.n_components)
        self.user_features = None
        self.movie_features = None
        self.pivot_matrix = None
        self.user_mapping = []
        self.item_mapping = []

    def fit(self, interactions_df):
        # Step 1: Handle Duplicates
        interactions_df = interactions_df.drop_duplicates(subset=['user_id', 'movie_id'], keep='last')

        # Step 2: Pivot
        self.pivot_matrix = interactions_df.pivot(index='user_id', columns='movie_id', values='rating').fillna(0)
        self.user_mapping = list(self.pivot_matrix.index)
        self.item_mapping = list(self.pivot_matrix.columns)

        # Step 3: SVD
        if self.pivot_matrix.shape[1] <= self.n_components:
            self.svd.n_components = max(1, self.pivot_matrix.shape[1] - 1)
            
        matrix_values = self.pivot_matrix.values
        self.user_features = self.svd.fit_transform(matrix_values)
        self.movie_features = self.svd.components_
        print(f"CF Model trained successfully. Components: {self.svd.n_components}")

    def get_scores(self, user_id, item_ids):
        """Return CF scores for a user over the requested item IDs."""
        if self.pivot_matrix is None or user_id not in self.pivot_matrix.index:
            return [0.0] * len(item_ids)

        user_idx = self.pivot_matrix.index.get_loc(user_id)
        user_vector = self.user_features[user_idx]
        all_scores = np.dot(user_vector, self.movie_features)
        score_dict = dict(zip(self.pivot_matrix.columns, all_scores))
        return [float(score_dict.get(item_id, 0.0)) for item_id in item_ids]

    def save(self, file_path):
        """Saves the model instance to a file."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as f:
            pickle.dump(self, f)
        print(f"Model saved to {file_path}")

    @classmethod
    def load(cls, file_path):
        """Loads the model instance from a file."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Model file does not exist: {file_path}")
        with open(file_path, 'rb') as f:
            loaded = pickle.load(f)

        if isinstance(loaded, cls):
            print(f"Model loaded from {file_path}")
            return loaded

        if isinstance(loaded, dict):
            model = cls(n_components=loaded.get('n_components', cls().n_components))
            model.user_features = loaded.get('user_features')
            model.movie_features = loaded.get('movie_features')
            model.pivot_matrix = loaded.get('pivot_matrix')
            if model.pivot_matrix is not None:
                model.user_mapping = list(model.pivot_matrix.index)
                model.item_mapping = list(model.pivot_matrix.columns)
            print(f"Legacy model dict loaded from {file_path}")
            return model

        raise TypeError("Loaded object is not a CFModel instance or supported dict format")

    def predict(self, user_id, top_n=10):
        if self.pivot_matrix is None or user_id not in self.pivot_matrix.index:
            return []
        user_idx = self.pivot_matrix.index.get_loc(user_id)
        user_ratings = np.dot(self.user_features[user_idx, :], self.movie_features)
        preds_series = pd.Series(user_ratings, index=self.pivot_matrix.columns)
        return preds_series.sort_values(ascending=False).head(top_n).index.tolist()