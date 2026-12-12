import numpy as np


def min_max(data, minimum=None, maximum=None):
    """Return min-max scaled data and the minimum and maximum of each column.

    Compute any missing statistics from the input data. Columns with a zero
    range are scaled to zero.
    """
    data = np.asarray(data, dtype=float)
    minimum = data.min(axis=0) if minimum is None else np.asarray(minimum, dtype=float)
    maximum = data.max(axis=0) if maximum is None else np.asarray(maximum, dtype=float)
    value_range = maximum - minimum

    normalized = np.divide(
        data - minimum, value_range, out=np.zeros_like(data), where=value_range != 0
    )
    return normalized, minimum, maximum


def z_score(data, mean=None, std_dev=None):
    """Return z-scores and the mean and standard deviation of each column.

    Compute any missing statistics from the input data. Columns with a zero
    standard deviation are scaled to zero.
    """
    data = np.asarray(data, dtype=float)
    mean = data.mean(axis=0) if mean is None else np.asarray(mean, dtype=float)
    if std_dev is None:
        # Rounding can give constant columns a small nonzero standard deviation.
        std_dev = np.where(np.ptp(data, axis=0) == 0, 0.0, data.std(axis=0))
    else:
        std_dev = np.asarray(std_dev, dtype=float)

    normalized = np.divide(
        data - mean, std_dev, out=np.zeros_like(data), where=std_dev != 0
    )
    return normalized, mean, std_dev
