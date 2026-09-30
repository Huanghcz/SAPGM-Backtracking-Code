"""Reference learning instances generated with local MT19937 streams.

Data use seed 42, initial points use seed 101, and outlier indices are
sampled with replacement. The generators do not mutate global random state.
"""

import numpy as np


def smooth_max(z, mu):
    mu_safe = max(mu, 1e-12)
    abs_z = np.abs(z)
    return np.where(abs_z > mu_safe, np.maximum(z, 0), ((z + mu_safe) ** 2) / (4 * mu_safe))


def grad_smooth_max(z, mu):
    mu_safe = max(mu, 1e-12)
    return np.where(z > mu_safe, 1.0, np.where(z < -mu_safe, 0.0, (z + mu_safe) / (2 * mu_safe)))


def smooth_abs(z, mu):
    mu_safe = max(mu, 1e-12)
    abs_z = np.abs(z)
    return np.where(abs_z > mu_safe, abs_z, (z**2) / (2 * mu_safe) + mu_safe / 2)


def grad_smooth_abs(z, mu):
    mu_safe = max(mu, 1e-12)
    abs_z = np.abs(z)
    return np.where(abs_z > mu_safe, np.sign(z), z / mu_safe)


def create_historical_learning_problems():
    problems = []
    number = 18

    def get_formatted_name(base):
        nonlocal number
        number += 1
        return f"Prob{number:02d}_{base}"

    n_dim_tot = 10
    m_samples_tot = 20
    data_rng = np.random.RandomState(42)

    def generate_independent_dataset(cond_num=1e4):
        U, _ = np.linalg.qr(data_rng.randn(m_samples_tot, m_samples_tot))
        V, _ = np.linalg.qr(data_rng.randn(n_dim_tot, n_dim_tot))
        S = np.zeros((m_samples_tot, n_dim_tot))
        s = np.logspace(0, -np.log10(cond_num), min(m_samples_tot, n_dim_tot))
        np.fill_diagonal(S, s)
        A = U @ S @ V.T
        x_true = data_rng.randn(n_dim_tot) * data_rng.binomial(1, 0.3, n_dim_tot)
        b = A @ x_true + data_rng.randn(m_samples_tot) * 0.1
        b[data_rng.choice(m_samples_tot, 3)] += data_rng.randn(3) * 10
        y = np.sign(A @ x_true + data_rng.randn(m_samples_tot) * 0.1)
        y[y == 0] = 1
        return A, b, y

    datasets = [generate_independent_dataset() for _ in range(15)]
    g_coeffs_total = np.array([0.1, 0.1])

    def g1_tot(x):
        return g_coeffs_total[0] * np.linalg.norm(x, ord=1)

    def g2_tot(x):
        return g_coeffs_total[1] * np.linalg.norm(x, ord=1)

    def g_vec_tot(x):
        return np.array([g1_tot(x), g2_tot(x)])

    def prox_wsum_g_tot(x, weight):
        return np.maximum(np.abs(x) - weight, 0) * np.sign(x)

    starts_rng = np.random.RandomState(101)
    initial_points_tot = starts_rng.uniform(-1, 1, (200, n_dim_tot))

    def pack_problem_total(name, f1_smooth, f2_smooth, f1_exact, f2_exact, grad_f1_smooth, grad_f2_smooth):
        def f_vec(x, mu):
            return np.array([f1_smooth(x, mu), f2_smooth(x, mu)])

        def jac_f(x, mu):
            return np.array([grad_f1_smooth(x, mu), grad_f2_smooth(x, mu)])

        def f11(x):
            return f1_exact(x) + g1_tot(x)

        def f22(x):
            return f2_exact(x) + g2_tot(x)

        return {
            "name": name,
            "f_vec": f_vec,
            "g_vec": g_vec_tot,
            "jac_f": jac_f,
            "prox_wsum_g": prox_wsum_g_tot,
            "f11": f11,
            "f22": f22,
            "grad_f1": grad_f1_smooth,
            "grad_f2": grad_f2_smooth,
            "initial_points": initial_points_tot,
            "g_coeffs": g_coeffs_total,
        }

    # 问题1：BSR_L1_vs_Hinge
    A1, b1, y1 = datasets[0]
    A2, b2, y2 = datasets[1]

    def f1_p1_s(x, mu):
        return np.sum(smooth_abs(A1 @ x - b1, mu)) / m_samples_tot

    def f2_p1_s(x, mu):
        return np.sum(smooth_max(1 - y2 * (A2 @ x), mu)) / m_samples_tot

    def f1_p1_e(x):
        return np.sum(np.abs(A1 @ x - b1)) / m_samples_tot

    def f2_p1_e(x):
        return np.sum(np.maximum(0, 1 - y2 * (A2 @ x))) / m_samples_tot

    def grad_f1_p1(x, mu):
        return (A1.T @ grad_smooth_abs(A1 @ x - b1, mu)) / m_samples_tot

    def grad_f2_p1(x, mu):
        return (A2.T @ (grad_smooth_max(1 - y2 * (A2 @ x), mu) * (-y2))) / m_samples_tot

    problems.append(
        pack_problem_total(
            get_formatted_name("BSR_L1_vs_Hinge"), f1_p1_s, f2_p1_s, f1_p1_e, f2_p1_e, grad_f1_p1, grad_f2_p1
        )
    )

    # BSR_Pinball_vs_ReLU
    A3, b3, y3 = datasets[2]
    A4, b4, y4 = datasets[3]
    q_p2 = 0.1

    def f1_p2_s(x, mu):
        return np.sum(q_p2 * (A3 @ x - b3) + smooth_max(-(A3 @ x - b3), mu)) / m_samples_tot

    def f2_p2_s(x, mu):
        return np.sum(smooth_abs(smooth_max(A4 @ x, mu) - b4, mu)) / m_samples_tot

    def f1_p2_e(x):
        r = A3 @ x - b3
        return np.sum(np.maximum(q_p2 * r, (q_p2 - 1) * r)) / m_samples_tot

    def f2_p2_e(x):
        return np.sum(np.abs(np.maximum(A4 @ x, 0) - b4)) / m_samples_tot

    def grad_f1_p2(x, mu):
        return (A3.T @ (q_p2 - grad_smooth_max(-(A3 @ x - b3), mu))) / m_samples_tot

    def grad_f2_p2(x, mu):
        inner_val = smooth_max(A4 @ x, mu)
        outer_grad = grad_smooth_abs(inner_val - b4, mu)
        inner_grad = grad_smooth_max(A4 @ x, mu)
        return (A4.T @ (outer_grad * inner_grad)) / m_samples_tot

    problems.append(
        pack_problem_total(
            get_formatted_name("BSR_Pinball_vs_ReLU"),
            f1_p2_s,
            f2_p2_s,
            f1_p2_e,
            f2_p2_e,
            grad_f1_p2,
            grad_f2_p2,
        )
    )

    # BSR_Eps_vs_Perceptron
    A5, b5, y5 = datasets[4]
    A6, b6, y6 = datasets[5]
    eps_p3 = 0.5

    def f1_p3_s(x, mu):
        return np.sum(smooth_max(smooth_abs(A5 @ x - b5, mu) - eps_p3, mu)) / m_samples_tot

    def f2_p3_s(x, mu):
        return np.sum(smooth_max(-y6 * (A6 @ x), mu)) / m_samples_tot

    def f1_p3_e(x):
        return np.sum(np.maximum(np.abs(A5 @ x - b5) - eps_p3, 0)) / m_samples_tot

    def f2_p3_e(x):
        return np.sum(np.maximum(0, -y6 * (A6 @ x))) / m_samples_tot

    def grad_f1_p3(x, mu):
        inner_val = smooth_abs(A5 @ x - b5, mu)
        outer_grad = grad_smooth_max(inner_val - eps_p3, mu)
        inner_grad = grad_smooth_abs(A5 @ x - b5, mu)
        return (A5.T @ (outer_grad * inner_grad)) / m_samples_tot

    def grad_f2_p3(x, mu):
        return (A6.T @ (grad_smooth_max(-y6 * (A6 @ x), mu) * (-y6))) / m_samples_tot

    problems.append(
        pack_problem_total(
            get_formatted_name("BSR_Eps_vs_Perceptron"),
            f1_p3_s,
            f2_p3_s,
            f1_p3_e,
            f2_p3_e,
            grad_f1_p3,
            grad_f2_p3,
        )
    )

    # BSR_PosErr_vs_NegErr
    A7, b7, y7 = datasets[6]
    A8, b8, y8 = datasets[7]

    def f1_p4_s(x, mu):
        return np.sum(smooth_max(A7 @ x - b7, mu)) / m_samples_tot

    def f2_p4_s(x, mu):
        return np.sum(smooth_max(-(A8 @ x - b8), mu)) / m_samples_tot

    def f1_p4_e(x):
        return np.sum(np.maximum(A7 @ x - b7, 0)) / m_samples_tot

    def f2_p4_e(x):
        return np.sum(np.maximum(-(A8 @ x - b8), 0)) / m_samples_tot

    def grad_f1_p4(x, mu):
        return (A7.T @ grad_smooth_max(A7 @ x - b7, mu)) / m_samples_tot

    def grad_f2_p4(x, mu):
        return (A8.T @ (-grad_smooth_max(-(A8 @ x - b8), mu))) / m_samples_tot

    problems.append(
        pack_problem_total(
            get_formatted_name("BSR_PosErr_vs_NegErr"),
            f1_p4_s,
            f2_p4_s,
            f1_p4_e,
            f2_p4_e,
            grad_f1_p4,
            grad_f2_p4,
        )
    )

    # BSR_LeakyReLU_vs_LargeHinge
    A9, b9, y9 = datasets[8]
    A10, b10, y10 = datasets[9]
    alpha_p5 = 0.1

    def f1_p5_s(x, mu):
        return (
            np.sum(smooth_abs(alpha_p5 * (A9 @ x) + (1 - alpha_p5) * smooth_max(A9 @ x, mu) - b9, mu))
            / m_samples_tot
        )

    def f2_p5_s(x, mu):
        return np.sum(smooth_max(2 - y10 * (A10 @ x), mu)) / m_samples_tot

    def f1_p5_e(x):
        return np.sum(np.abs(np.maximum(A9 @ x, alpha_p5 * (A9 @ x)) - b9)) / m_samples_tot

    def f2_p5_e(x):
        return np.sum(np.maximum(0, 2 - y10 * (A10 @ x))) / m_samples_tot

    def grad_f1_p5(x, mu):
        inner_val = alpha_p5 * (A9 @ x) + (1 - alpha_p5) * smooth_max(A9 @ x, mu) - b9
        outer_grad = grad_smooth_abs(inner_val, mu)
        inner_grad = alpha_p5 + (1 - alpha_p5) * grad_smooth_max(A9 @ x, mu)
        return (A9.T @ (outer_grad * inner_grad)) / m_samples_tot

    def grad_f2_p5(x, mu):
        return (A10.T @ (grad_smooth_max(2 - y10 * (A10 @ x), mu) * (-y10))) / m_samples_tot

    problems.append(
        pack_problem_total(
            get_formatted_name("BSR_LeakyReLU_vs_LargeHinge"),
            f1_p5_s,
            f2_p5_s,
            f1_p5_e,
            f2_p5_e,
            grad_f1_p5,
            grad_f2_p5,
        )
    )

    # BSR_LAD
    A11, b11, _ = datasets[10]
    A12, b12, _ = datasets[11]

    def f1_lad_s(x, mu):
        return np.sum(smooth_abs(A11 @ x - b11, mu)) / m_samples_tot

    def f2_lad_s(x, mu):
        return np.sum(smooth_abs(A12 @ x - b12, mu)) / m_samples_tot

    def f1_lad_e(x):
        return np.sum(np.abs(A11 @ x - b11)) / m_samples_tot

    def f2_lad_e(x):
        return np.sum(np.abs(A12 @ x - b12)) / m_samples_tot

    def grad_f1_lad(x, mu):
        return (A11.T @ grad_smooth_abs(A11 @ x - b11, mu)) / m_samples_tot

    def grad_f2_lad(x, mu):
        return (A12.T @ grad_smooth_abs(A12 @ x - b12, mu)) / m_samples_tot

    problems.append(
        pack_problem_total(
            get_formatted_name("BSR_LAD"), f1_lad_s, f2_lad_s, f1_lad_e, f2_lad_e, grad_f1_lad, grad_f2_lad
        )
    )

    # BSR_Pinball
    A13, b13, _ = datasets[12]
    q1_p7, q2_p7 = 0.1, 0.9

    def f1_pin_s(x, mu):
        return np.sum(q1_p7 * (A13 @ x - b13) + smooth_max(-(A13 @ x - b13), mu)) / m_samples_tot

    def f2_pin_s(x, mu):
        return np.sum(q2_p7 * (A13 @ x - b13) + smooth_max(-(A13 @ x - b13), mu)) / m_samples_tot

    def f1_pin_e(x):
        r = A13 @ x - b13
        return np.sum(np.maximum(q1_p7 * r, -0.9 * r)) / m_samples_tot

    def f2_pin_e(x):
        r = A13 @ x - b13
        return np.sum(np.maximum(q2_p7 * r, -0.1 * r)) / m_samples_tot

    def grad_f1_pin(x, mu):
        return (A13.T @ (q1_p7 - grad_smooth_max(-(A13 @ x - b13), mu))) / m_samples_tot

    def grad_f2_pin(x, mu):
        return (A13.T @ (q2_p7 - grad_smooth_max(-(A13 @ x - b13), mu))) / m_samples_tot

    problems.append(
        pack_problem_total(
            get_formatted_name("BSR_Pinball"),
            f1_pin_s,
            f2_pin_s,
            f1_pin_e,
            f2_pin_e,
            grad_f1_pin,
            grad_f2_pin,
        )
    )

    # BSR_Hinge
    A14, _, y14 = datasets[13]
    A15, _, y15 = datasets[14]

    def f1_hinge_s(x, mu):
        return np.sum(smooth_max(1 - y14 * (A14 @ x), mu)) / m_samples_tot

    def f2_hinge_s(x, mu):
        return np.sum(smooth_max(1 - y15 * (A15 @ x), mu)) / m_samples_tot

    def f1_hinge_e(x):
        return np.sum(np.maximum(0, 1 - y14 * (A14 @ x))) / m_samples_tot

    def f2_hinge_e(x):
        return np.sum(np.maximum(0, 1 - y15 * (A15 @ x))) / m_samples_tot

    def grad_f1_hinge(x, mu):
        return (A14.T @ (grad_smooth_max(1 - y14 * (A14 @ x), mu) * (-y14))) / m_samples_tot

    def grad_f2_hinge(x, mu):
        return (A15.T @ (grad_smooth_max(1 - y15 * (A15 @ x), mu) * (-y15))) / m_samples_tot

    problems.append(
        pack_problem_total(
            get_formatted_name("BSR_Hinge"),
            f1_hinge_s,
            f2_hinge_s,
            f1_hinge_e,
            f2_hinge_e,
            grad_f1_hinge,
            grad_f2_hinge,
        )
    )

    return problems
