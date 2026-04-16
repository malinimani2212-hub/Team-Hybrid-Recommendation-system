def rmse(actual, predicted):
    import numpy as np
    actual = np.array(actual)
    predicted = np.array(predicted)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))
