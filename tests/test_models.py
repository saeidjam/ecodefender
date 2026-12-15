import numpy as np

from ecodefender.autoencoder import AEConfig, DenseAE, quantize_int8
from ecodefender.isolation import ExtendedIsolationForest, IsolationForestVW, c_factor
from ecodefender.preprocessing import CompositeTransform


def test_ae_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((32, 8)).astype(np.float32)
    ae = DenseAE(cfg=AEConfig(lambda_lat=0.1, k_neighbours=4, weight_decay=1e-3)).init()
    ae.W = [w.astype(np.float64) for w in ae.W]; ae.b = [b.astype(np.float64) for b in ae.b]
    X = X.astype(np.float64)
    _, _, gW, _ = ae.loss_and_grads(X)
    for li in (0, 2, 3, 5):
        for (i, j) in [(0, 0), (1, 2)]:
            h = 1e-6; orig = ae.W[li][i, j]
            ae.W[li][i, j] = orig + h; lp = ae.loss_and_grads(X)[0]
            ae.W[li][i, j] = orig - h; lm = ae.loss_and_grads(X)[0]
            ae.W[li][i, j] = orig
            num = (lp - lm) / (2 * h)
            assert abs(num - gW[li][i, j]) <= 1e-4 * max(1.0, abs(num)), (li, i, j, num, gW[li][i, j])


def test_ae_trains_and_separates(splits):
    phi = CompositeTransform().fit(splits.train_benign.X)
    ae = DenseAE(cfg=AEConfig(epochs=15)).init().fit(phi.transform(splits.train_benign.X))
    e = ae.reconstruction_error(phi.transform(splits.test.X))
    y = splits.test.y.astype(bool)
    assert np.median(e[y]) > np.median(e[~y])
    q = quantize_int8(ae, phi.transform(splits.train_benign.X))
    eq = q.reconstruction_error(phi.transform(splits.test.X))
    assert np.corrcoef(e, eq)[0, 1] > 0.95


def test_isolation_forest_scores_outliers_higher():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((3000, 8)); Z[:, 6:] *= 1e-3          # two near-collapsed dims
    out = rng.standard_normal((200, 8)) * 6
    for f in (IsolationForestVW(weighting="variance"), IsolationForestVW(weighting="uniform"), ExtendedIsolationForest()):
        f.fit(Z)
        assert f.score(out).mean() > f.score(Z[:500]).mean() + 0.1
    vw = IsolationForestVW(weighting="variance").fit(Z)
    assert vw.p_[6:].sum() < 0.01                                  # collapsed dims rarely chosen
    assert np.isclose(c_factor(256), 2 * (np.log(255) + 0.5772156649) - 2 * 255 / 256)


def test_forest_roundtrip():
    rng = np.random.default_rng(1); Z = rng.standard_normal((1000, 8))
    f = IsolationForestVW().fit(Z); g = IsolationForestVW.from_state(f.state())
    assert np.array_equal(f.score(Z[:100]), g.score(Z[:100]))


def test_lipschitz_bound_holds():
    rng = np.random.default_rng(2); X = rng.lognormal(3, 1, (2000, 8))
    phi = CompositeTransform().fit(X); L = phi.lipschitz_bound()
    a, b = X[:500], X[:500] + rng.normal(0, 0.5, (500, 8))
    ratio = np.linalg.norm(phi.transform(a) - phi.transform(b), axis=1) / np.linalg.norm(a - b, axis=1)
    assert ratio.max() <= L * (1 + 1e-4)
