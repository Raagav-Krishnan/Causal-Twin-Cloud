from data_generator.cloud_simulator import generate_dataset
from prediction import failure_model as fm


def test_failure_model_heldout():
    d = [x for _, x in generate_dataset(24, 7)]
    clf = fm.train(d[:16]); m = fm.evaluate(clf, d[16:])
    assert m["roc_auc"] > 0.9 and m["recall"] > 0.8
