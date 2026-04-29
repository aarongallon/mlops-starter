from src.train import train_model


def test_train_model_metrics_reasonable():
    _, metrics = train_model()
    assert metrics["accuracy"] > 0.85
    assert metrics["f1"] > 0.85
