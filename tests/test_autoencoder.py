import pytest

torch = pytest.importorskip("torch")

from autoencoder import Autoencoder


def test_normalized_score_in_unit_interval_and_half_at_threshold():
    torch.manual_seed(0)
    model = Autoencoder(input_dim=6, latent_dim=2)
    x = torch.randn(20, 6)

    raw = model.anomaly_score(x)
    threshold = float(raw.median())
    normalized = model.normalized_score(x, threshold)

    assert float(normalized.min()) >= 0.0 and float(normalized.max()) < 1.0
    # the sample sitting at the threshold maps to 0.5
    order = raw.argsort()
    assert float(normalized[order[len(order) // 2]]) == pytest.approx(0.5, abs=0.05)
    # same ordering as the raw score
    assert torch.equal(raw.argsort(), normalized.argsort())
