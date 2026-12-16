import unittest

import numpy as np
from sklearn.naive_bayes import BernoulliNB

from merged_classifier import MergedBernoulliNB


class MergedBernoulliNBTests(unittest.TestCase):
    def setUp(self):
        training_features = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 1],
            ]
        )
        training_labels = np.array(["cold", "cold", "flu", "flu"])
        self.reference = BernoulliNB().fit(training_features, training_labels)
        self.merged = MergedBernoulliNB(
            self.reference.classes_,
            self.reference.feature_log_prob_,
            self.reference.class_log_prior_,
            self.reference.n_features_in_,
        )

    def test_matches_sklearn_for_same_model_statistics(self):
        features = np.array([[0, 0, 0], [1, 1, 0], [0, 1, 1]])

        np.testing.assert_allclose(
            self.merged.predict_proba(features),
            self.reference.predict_proba(features),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_array_equal(
            self.merged.predict(features),
            self.reference.predict(features),
        )

    def test_rejects_non_binary_symptom_input(self):
        with self.assertRaises(ValueError):
            self.merged.predict_proba([[0, 0.5, 1]])


if __name__ == "__main__":
    unittest.main()
