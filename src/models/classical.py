"""Scikit-learn model factories for leaf-level spectral regression."""

from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def make_pls_regressor(n_components: int = 2) -> PLSRegression:
    return PLSRegression(n_components=n_components, scale=True)


def make_scaled_svr() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("svr", SVR(kernel="rbf")),
        ]
    )


def make_pca_svr(n_components: int | float = 0.95) -> Pipeline:
    return Pipeline(
        [
            ("pca", PCA(n_components=n_components)),
            ("svr", SVR(kernel="rbf")),
        ]
    )


def make_scaled_pca_svr(n_components: int | float = 0.95) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=n_components)),
            ("svr", SVR(kernel="rbf")),
        ]
    )
