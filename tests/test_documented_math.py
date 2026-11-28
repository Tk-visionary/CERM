"""Small mathematical witnesses for documented identities, not global proofs."""
import numpy as np
import pytest
from sklearn.metrics import mean_tweedie_deviance

from cerm._internal.cerm_fused_regression import FusedResidualCERMRegressor, integrate_survival


@pytest.mark.parametrize("power", [1., 1.3, 1.5, 1.9, 2.])
def test_log_link_deviance_scale_identity(power):
    y = np.array([.25, 1., 3., 8.])
    mu = np.array([.5, 1.3, 2., 5.])
    scale = np.array([.2, 2., 4., 1.1])
    weights = np.array([1., 3., .4, 2.])
    for response, pred, s in zip(y, mu, scale):
        actual = mean_tweedie_deviance([s * response], [s * pred], power=power)
        expected = s ** (2 - power) * mean_tweedie_deviance([response], [pred], power=power)
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    # Compare unnormalized weighted data losses, not sklearn's differently
    # normalized objectives or adaptive regularized fits.
    direct = mean_tweedie_deviance(y, mu, power=power, sample_weight=weights) * weights.sum()
    adjusted = weights * scale ** (2 - power)
    rate = mean_tweedie_deviance(y / scale, mu / scale, power=power,
                                 sample_weight=adjusted) * adjusted.sum()
    assert direct == pytest.approx(rate, rel=1e-12, abs=1e-12)


def test_residual_integral_and_clipped_calibration():
    thresholds = np.array([-1., 0., 1.])
    prob = np.array([[.75, .5, .25], [.8, .6, .2]])
    predicted = integrate_survival(-2., 2., thresholds, prob)
    np.testing.assert_allclose(predicted, [0., .1], atol=1e-14)
    y = np.array([2., 0., 1.])
    h = np.array([1., 2., -1.])
    weights = np.array([1., 3., 2.])
    gamma = FusedResidualCERMRegressor._gamma(y, h, weights)
    candidates = np.linspace(0., 1., 1001)
    loss = np.sum(weights * (y - candidates[:, None] * h) ** 2, axis=1)
    assert np.sum(weights * (y - gamma * h) ** 2) <= loss.min() + 1e-12
