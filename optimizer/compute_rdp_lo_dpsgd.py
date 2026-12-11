from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import numpy as np
from scipy import special

from optimizer.compute_rdp_dpsgd import compute_rdp_dpsgd


class compute_rdp_lo_dpsgd():
    """Corrected RDP accountant for DP-signLoSGD (Poisson subsampling, add/remove adjacency).

    Mechanism (one step): y = sign(sum_{i in B} clip(g_i) + C * l),  l_k ~ Logistic(0, s) i.i.d.

    Theorem 3.5 of corrected_manuscript/Paper.pdf (proof in Appendix A): for every model dimension, every location of the
    other samples' gradient sum, every ||g_z||_2 <= C and every integer order alpha >= 2, BOTH
    directions D_alpha(Q || P0) and D_alpha(P0 || Q), with Q = (1-q) P0 + q P1, are bounded by the
    RDP of the sampled Gaussian mechanism with noise multiplier z_eff = 2 s, i.e.
        (alpha - 1) * RDP(alpha) <= log sum_k C(alpha,k) (1-q)^{alpha-k} q^k exp(k(k-1) / (8 s^2)).
    The bound is attained as the dimension grows, so it cannot be improved at the RDP level.
    Proved for integer orders only; non-integer orders return +inf (they are skipped by the accountant).
    """

    def __init__(self, numel):
        self.numel = numel  # kept for interface compatibility; the bound does not depend on N
        self._sgm = compute_rdp_dpsgd()

    def _compute_rdp(self, q, sigma, alpha):
        s = sigma
        if q == 0:
            return 0.
        if np.isinf(alpha):
            return np.inf
        a = int(round(alpha))
        if abs(alpha - a) > 1e-9 or a < 2:
            return np.inf
        return self._sgm._compute_rdp(q, 2 * s, float(a))

    def __call__(self, q, sigma, steps, orders):
        if np.isscalar(orders):
            rdp = self._compute_rdp(q, sigma, float(orders))
        else:
            rdp = np.array([self._compute_rdp(q, sigma, order) for order in orders])
        return rdp * steps


class compute_rdp_lo_dpsgd_original():
    """ORIGINAL accountant of the ICML 2024 paper (Eq. (19)). Kept only to reproduce the paper's numbers.

    WARNING: this is NOT a valid privacy bound. It models Poisson subsampling by shrinking the
    per-coordinate shift by q (G = q / (2 s sqrt(N))) instead of using the mixture (1-q) P0 + q P1,
    and it underestimates epsilon, severely so for small noise (e.g. nominal eps=6.4 -> actual ~190
    in the MNIST reference setting). See corrected_manuscript/Paper.pdf.
    """

    def __init__(self, numel):
        self.numel = numel

    def _log_add(self, logx, logy):
        """
        Add two numbers in the log space.
        input: logx, logy
        output: log(x+y)
        """
        a, b = min(logx, logy), max(logx, logy)
        if a == -np.inf:
            return b
        # Use exp(a) + exp(b) = (exp(a - b) + 1) * exp(b)
        return math.log1p(math.exp(a - b)) + b # log1p(x) = log(x + 1)


    def _compute_rdp(self, q, sigma, alpha):
        """Original (incorrect) Eq. (19) of the paper.
        Args:
            q: The sampling rate.
            sigma: The scale s of the Logistic noise.
            alpha: The order at which RDP is computed.
        Returns:
            RDP at alpha, can be np.inf.
        """
        if q == 0:
            return 0

        if q == 1.:
            return alpha / (2 * sigma**2)

        if np.isinf(alpha):
            return np.inf
        # Exp(q / sigma / 2)
        G  = q / sigma / 2 / math.sqrt(self.numel)
        #  exp_G_Sigma = math.exp(G)
        first_term = -math.log1p( math.exp(-G))
        second_term = (alpha - 1) * G
        third_term = self._log_add(0, -(1 + 2 * (alpha - 1) ) * G)
        return (first_term + second_term + third_term) * self.numel / (alpha - 1)

    def __call__(self, q, sigma, steps, orders):
        if np.isscalar(orders):
            rdp = self._compute_rdp(q, sigma, float(orders))
        else:
            rdp = np.array([self._compute_rdp(q, sigma, order) for order in orders])
        return rdp * steps
