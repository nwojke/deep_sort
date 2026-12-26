import unittest

import numpy as np

from deep_sort.detection import Detection
from deep_sort.nn_matching import NearestNeighborDistanceMetric
from deep_sort.tracker import Tracker


class CosineGalleryTest(unittest.TestCase):

    def test_zero_descriptor_does_not_evict_last_valid_sample(self):
        metric = NearestNeighborDistanceMetric("cosine", 0.2, budget=1)
        metric.partial_fit([[1., 0.], [0., 0.], [0., 0.]], [1, 1, 2], [1, 2])
        costs = metric.distance([[2., 0.], [0., 0.]], [1, 2])
        np.testing.assert_allclose(costs, [[0., np.inf], [np.inf, np.inf]])
        metric.partial_fit([[0., 1.]], [2], [2])
        self.assertEqual(set(metric.samples), {2})
        np.testing.assert_allclose(metric.distance([[0., 1.]], [2]), [[0.]])

    def test_float32_scale_and_invalid_directions(self):
        metric = NearestNeighborDistanceMetric("cosine", 0.2)
        features = np.array([[1e25, 0], [0, 1e-30]], dtype=np.float32)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            metric.partial_fit(features, [1, 2], [1, 2])
            costs = metric.distance([[1., 0.], [0., 1.], [np.nan, 1.]], [1, 2])
        np.testing.assert_allclose(costs, [[0., 1., np.inf], [1., 0., np.inf]])

    def test_tracker_uses_iou_when_appearance_is_missing(self):
        metric = NearestNeighborDistanceMetric("cosine", 0.2, budget=1)
        tracker = Tracker(metric, n_init=2)
        for feature in ([1., 0.], [1., 0.], [0., 0.], [1., 0.]):
            tracker.predict()
            tracker.update([Detection([0, 0, 10, 20], 1., feature)])
            self.assertEqual([track.track_id for track in tracker.tracks], [1])
        self.assertEqual(tracker.tracks[0].hits, 4)
        self.assertTrue(tracker.tracks[0].is_confirmed())

    def test_missing_direction_cannot_match_an_older_track(self):
        # After a missed frame the track is ineligible for IoU matching.
        # A placeholder cosine cost of 1 would still pass this threshold.
        metric = NearestNeighborDistanceMetric("cosine", 1.1)
        tracker = Tracker(metric, n_init=2)
        for feature in ([1., 0.], [1., 0.], None, [0., 0.]):
            tracker.predict()
            tracker.update([] if feature is None else [
                Detection([0, 0, 10, 20], 1., feature)])
        self.assertEqual([track.track_id for track in tracker.tracks], [1, 2])
        self.assertEqual(tracker.tracks[0].time_since_update, 2)

    def test_zero_is_valid_for_euclidean_distance(self):
        metric = NearestNeighborDistanceMetric("euclidean", 0.2, budget=1)
        metric.partial_fit([[0., 0.]], [1], [1])
        np.testing.assert_allclose(metric.distance([[0., 0.]], [1]), [[0.]])


if __name__ == "__main__":
    unittest.main()
