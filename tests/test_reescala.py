import numpy as np
from experiments.b2_reescala import (
    dados, perda, grad, hess, newton, newton_amortecido, gd,
)


def test_gradiente_e_hessiana_por_diferencas_finitas():
    X, y = dados(0, 10)
    theta = np.random.default_rng(1).standard_normal(X.shape[1]) * 0.1
    h = 1e-6
    g_num = np.array([(perda(theta + h * e, X, y) - perda(theta - h * e, X, y)) / (2 * h)
                      for e in np.eye(len(theta))])
    assert np.allclose(grad(theta, X, y), g_num, atol=1e-6)
    H_num = np.array([(grad(theta + h * e, X, y) - grad(theta - h * e, X, y)) / (2 * h)
                      for e in np.eye(len(theta))])
    assert np.allclose(hess(theta, X, y), H_num, atol=1e-5)


def test_newton_invariante_e_gd_nao():
    its_newton, its_gd = [], []
    for fator in (1, 10):
        X, y = dados(0, fator)
        _, th = newton(X, y, max_it=60)
        L_star = perda(th, X, y)
        its_newton.append(newton(X, y, L_star=L_star)[0])
        its_gd.append(gd(X, y, L_star)[0])
    assert its_newton[0] == its_newton[1]       # Newton: mesmo nº de iterações
    assert its_gd[1] > 10 * its_gd[0]           # GD: piora muito com a reescala


def test_gradiente_natural_amortecido_converge_nos_tres_fatores():
    for fator in (1, 10, 100):
        X, y = dados(0, fator)
        _, theta_star, ok_star = newton(X, y, return_status=True)
        assert ok_star
        iters, _, converged = newton_amortecido(
            X, y, L_star=perda(theta_star, X, y), return_status=True
        )
        assert converged
        assert iters > 0
