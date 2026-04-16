import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def calculate_cosine_similarity(vec1, vec2):
    """
    Calculates cosine similarity between two vectors or matrices.
    """
    return cosine_similarity(vec1, vec2)

def tag_match_score(tags1, tags2):
    """
    Calculates a simple matching score between two space-separated tag strings.
    Score = (number of common tags) / (total unique tags)
    """
    set1 = set(tags1.lower().split())
    set2 = set(tags2.lower().split())
    
    if not set1 or not set2:
        return 0.0
    
    common = set1.intersection(set2)
    union = set1.union(set2)
    
    return len(common) / len(union)

def normalize_scores(scores):
    """
    Min-max normalization of a list of scores.
    """
    min_val = np.min(scores)
    max_val = np.max(scores)
    
    if max_val == min_val:
        return np.zeros_like(scores)
    
    return (scores - min_val) / (max_val - min_val)
