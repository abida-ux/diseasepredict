import numpy as np


class MergedBernoulliNB:
    def __init__(self, classes, feature_log_prob, class_log_prior, feature_count):
        self.classes_ = np.asarray(classes, dtype=str)
        self.feature_log_prob_ = np.asarray(feature_log_prob, dtype=float)
        self.class_log_prior_ = np.asarray(class_log_prior, dtype=float)
        self.n_features_in_ = int(feature_count)

        if self.feature_log_prob_.shape != (
            len(self.classes_),
            self.n_features_in_,
        ):
            raise ValueError("Class, feature, and probability dimensions do not match.")
        if self.class_log_prior_.shape != (len(self.classes_),):
            raise ValueError("Class prior dimensions do not match the class list.")

    def _joint_log_likelihood(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected a 2D input with {self.n_features_in_} features."
            )
        if not np.isfinite(X).all() or not np.isin(X, (0, 1)).all():
            raise ValueError("Merged symptom input must contain only binary values.")

        negative_log_prob = np.log1p(-np.exp(self.feature_log_prob_))
        return (
            X @ (self.feature_log_prob_ - negative_log_prob).T
            + self.class_log_prior_
            + negative_log_prob.sum(axis=1)
        )

    def predict_proba(self, X):
        joint_log_likelihood = self._joint_log_likelihood(X)
        joint_log_likelihood -= joint_log_likelihood.max(axis=1, keepdims=True)
        probabilities = np.exp(joint_log_likelihood)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]
