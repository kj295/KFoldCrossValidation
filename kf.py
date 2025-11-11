import numpy as np

def k_fold_cross_validation(X: np.ndarray, y: np.ndarray, k=5, shuffle=True):
    n_samples = len(X)
    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)

    fold_size = n_samples // k
    folds = []

    for i in range(k):
        start = i * fold_size
        end = start + fold_size if i != k - 1 else n_samples
        test_idx = indices[start:end]
        train_idx = np.concatenate((indices[:start], indices[end:]))
        folds.append((train_idx.tolist(), test_idx.tolist()))

    return folds
