from types import SimpleNamespace

from scripts.evaluate_labeled import mot_frame


def test_pedestrian_match_excludes_distractors_and_unmarked_gt():
    rows = [(3, 1, 1, 10, 10, 1, 1), (4, 21, 21, 10, 10, 1, 8), (5, 41, 41, 10, 10, 0, 1)]
    tracks = [
        SimpleNamespace(track_id=i, bbox=(x, x, x + 10, x + 10)) for i, x in enumerate((0, 20, 60))
    ]
    gt, pred, overlap = mot_frame(rows, tracks)
    assert gt == [3]
    assert pred == [0, 2]
    assert overlap.tolist() == [[1, 0]]


def test_no_predictions_preserves_missed_labels():
    gt, pred, overlap = mot_frame([(3, 1, 1, 10, 10, 1, 1)], [])
    assert gt == [3]
    assert pred == []
    assert overlap.shape == (1, 0)
