import numpy as np
import pytest
from optimizers import SGD, AdamW, clip_by_global_norm, warmup_cosine


def test_momentum_small_case():
    p = np.array([0.0])
    opt = SGD([p], momentum=0.5)
    for _ in range(3):
        opt.step([np.array([1.0])], lr=1.0)
    assert p[0] == -(1 + 1.5 + 1.75)


def test_adam_first_step_ignores_gradient_size():
    p = np.zeros(3)
    AdamW([p]).step([np.array([1e-4, -3.0, 1e6])], lr=0.1)
    np.testing.assert_allclose(p, [-0.1, 0.1, -0.1], rtol=1e-3)


def test_adam_matches_the_paper_formula():
    rng = np.random.default_rng(0)
    grads = rng.normal(size=(5, 4))
    p = np.ones(4)
    opt = AdamW([p], weight_decay=0.1)
    q, m, v = np.ones(4), 0.0, 0.0
    for t, g in enumerate(grads, start=1):
        opt.step([g], lr=0.01)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g**2
        q = q - 0.01 * 0.1 * q - 0.01 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    np.testing.assert_allclose(p, q)


def test_schedule():
    lr = [warmup_cosine(s, peak=1.0, warmup=4, total=104, floor=0.1) for s in range(105)]
    assert lr[:4] == [0.25, 0.5, 0.75, 1.0] and lr[4] == 1.0
    assert lr[54] == pytest.approx(0.55) and lr[104] == pytest.approx(0.1)


def test_clip_keeps_the_direction():
    g = [np.array([3.0]), np.array([[4.0]])]
    assert clip_by_global_norm(g, 1.0) == 5.0
    np.testing.assert_allclose([g[0][0], g[1][0, 0]], [0.6, 0.8])
    assert clip_by_global_norm(g, 2.0) == pytest.approx(1.0)
    assert g[0][0] == pytest.approx(0.6)
