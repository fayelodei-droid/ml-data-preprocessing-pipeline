import numpy as np

FEATURE_NAMES = ('area', 'rooms', 'age')


def clean_dataset(data):
    if data.ndim != 2 or data.shape[1] != 5:
        raise ValueError('Expected a matrix with five columns')
    finite_mask = np.all(np.isfinite(data), axis=1)
    area, rooms, floor, age, price = data.T
    area_mask = (area > 0) & (area <= 500)
    rooms_mask = (rooms >= 1) & (rooms <= 20) & (rooms == np.floor(rooms))
    floor_mask = (floor >= 0) & (floor <= 200) & (floor == np.floor(floor))
    age_mask = (age >= 0) & (age <= 300) & (age == np.floor(age))
    price_mask = (price > 0) & (price <= 10_000_000)
    valid_mask = finite_mask & area_mask & rooms_mask & floor_mask & age_mask & price_mask
    return data[valid_mask], data[~valid_mask]


def prepare_dataset(data, test_size=0.25, seed=42):
    if data.ndim != 2 or data.shape[1] != 5:
        raise ValueError('Expected a matrix with five columns')
    if not 0 < test_size < 1:
        raise ValueError('test_size must be between 0 and 1')
    split_index = int(len(data) * (1 - test_size))
    if not 0 < split_index < len(data):
        raise ValueError('Not enough valid samples for train/test split')
    X, y = data[:, [0, 1, 3]], data[:, -1]
    indices = np.random.default_rng(seed).permutation(len(data))
    X_shuffled, y_shuffled = X[indices], y[indices]
    return (X_shuffled[:split_index], X_shuffled[split_index:],
            y_shuffled[:split_index], y_shuffled[split_index:])


def preprocess_dataset(data, test_size=0.25, seed=42):
    cleaned, rejected = clean_dataset(data)
    X_train, X_test, y_train, y_test = prepare_dataset(cleaned, test_size, seed)
    return {'X_train': X_train, 'X_test': X_test, 'y_train': y_train,
            'y_test': y_test, 'rejected': rejected,
            'report': {'total_records': len(data), 'valid_records': len(cleaned),
                       'rejected_records': len(rejected),
                       'validation_rate': round(len(cleaned) / len(data) * 100, 2),
                       'train_samples': len(X_train), 'test_samples': len(X_test),
                       'n_features': X_train.shape[1], 'test_size': test_size,
                       'actual_test_fraction': len(X_test) / len(cleaned), 'seed': seed}}
