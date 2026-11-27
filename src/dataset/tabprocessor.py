#Inspired by pytorch_widedeep https://github.com/jrzaurin/pytorch-widedeep
import numpy as np
from typing import Any, List, Union, Optional

import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
#from missforest import MissForest


def get_impute_method(method, k=5, max_iter=10):
    if method=="knnImpute":
        imputer = KNNImputer(n_neighbors=k)
    elif method=="mice":
        imputer = IterativeImputer(max_iter=max_iter,
                                random_state=0)
    elif method=="mean":
        imputer= MeanMedianImputer(strategy="mean")
    elif method=="missForest":
        imputer= MissForest()
    elif method=="median":
        imputer = MeanMedianImputer(strategy="median")
    return imputer



class BasePreprocessor:
    """Base Class of All Preprocessors."""

    def __init__(self, *args):
        pass

    def fit(self, df: pd.DataFrame):
        raise NotImplementedError("Preprocessor must implement this method")

    def transform(self, df: pd.DataFrame):
        raise NotImplementedError("Preprocessor must implement this method")

    def fit_transform(self, df: pd.DataFrame):
        raise NotImplementedError("Preprocessor must implement this method")

class MeanMedianImputer():
    def __init__(self, strategy='mean'):
    # strategy should be either 'mean' or 'median'
        assert strategy in ['mean', 'median'], "Strategy must be 'mean' or 'median'"
        self.strategy = strategy
        self.impute_values_ = None

    def fit(self, X, y=None):
        # Calculate the mean or median for each column
        X = pd.DataFrame(X) 
        if self.strategy == 'mean':
            self.impute_values_ = X.mean()
        elif self.strategy == 'median':
            self.impute_values_ = X.median()
        return self

    def transform(self, X, y=None):
        # Replace missing values with the mean or median
        return X.fillna(self.impute_values_)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

class TabPreprocessor(BasePreprocessor):
    def __init__(
                self,
                continuous_cols: Optional[List[str]] = None,
                shared_embed: bool = False,
                verbose: int = 1,
                scale: bool = False,
                impute: bool = False,
                impute_method: str = "mean",
                already_standard: Optional[List[str]] = None,
                **kwargs,
                                                                                                                                                ):
        super(TabPreprocessor, self).__init__()
        self.scale_args = { k: v for k, v in kwargs.items() if k in StandardScaler().get_params() }
        self.continuous_cols = continuous_cols
        self.scale = scale
        self.impute = impute
        imputer = get_impute_method(impute_method)
        pipe = []
        if impute:
            pipe.append(("impute", imputer))
        if scale:
            # Create a pipeline
            pipe.append(("scale", StandardScaler()))
        self.pipe = pipe
        if len(pipe)>0:
            self.pipeline = Pipeline(steps=pipe)
        self.is_fitted = False

    def fit(self, df: pd.DataFrame) -> BasePreprocessor:
        if len(self.pipe)>0:
            self.pipeline.fit(df[self.continuous_cols])

        elif self.verbose:
            warnings.warn("Continuous columns will not be normalised")
        self.is_fitted = True

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if len(self.pipe)>0:
            df[self.continuous_cols] = self.pipeline.transform(df[self.continuous_cols])
        return df

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)
