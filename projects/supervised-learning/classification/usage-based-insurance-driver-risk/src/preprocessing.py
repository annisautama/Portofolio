"""Model-ready matrices and leakage-safe cross-validation splitters."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut

from src import config
from src.features import add_engineered_features


def labeled_xy(df, features=None):
    features = features or config.FEATURES
    data = add_engineered_features(df)
    data = data[data.labeled].reset_index(drop=True)
    return data, data[features], data[config.TARGET].astype(int), data[config.GROUP]


def leave_one_trip_out(groups):
    """Each fold holds out one complete trip: the model never sees seconds from the trip it scores."""
    return list(LeaveOneGroupOut().split(np.zeros(len(groups)), groups=groups))
