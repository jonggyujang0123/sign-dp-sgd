from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math
import sys

import numpy as np
from scipy import special
import six


class compute_rdp_dpsgd():
    def __init__(self):
        pass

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

    def _log_sub(self, logx, logy):
        """
        Subtract two numbers in the log space. Answer must be non-negative.
        input: logx, logy
        output: log(x-y)
        """
        if logx < logy:
            raise ValueError("The result of subtraction must be non-negative.")
        if logy == -np.inf:  # subtracting 0
            return logx
        if logx == logy:
            return -np.inf
        try:
            # Use exp(x) - exp(y) = (exp(x - y) - 1) * exp(y).
            return math.log(math.expm1(logx - logy)) + logy  # expm1(x) = exp(x) - 1
        except OverflowError:
            return logx
    
    def _compute_log_a_int(self, q, sigma, alpha):
        """
        Compute log(A_alpha) for integer alpha. 0 < q < 1.
        Consider (A+B)^alpha, where A and B are independent random variables
        """

        assert isinstance(alpha, six.integer_types)

        # Initialize with 0 in the log space.
        log_a = -np.inf

        for i in range(alpha + 1):
            log_coef_i = (
                math.log(special.binom(alpha, i)) + i * math.log(q) +
                (alpha - i) * math.log(1 - q))

            s = log_coef_i + (i * i - i) / (2 * (sigma**2))
            log_a = self._log_add(log_a, s)

        return float(log_a)
    
    def _log_erfc(self, x):
        """
        Compute log(erfc(x)) with high accuracy for large x.
        """
        try:
            return math.log(2) + special.log_ndtr(-x * 2**.5)
        except NameError:
            r = special.erfc(x)
            if r == 0.0:
                return (-math.log(math.pi) / 2 - math.log(x) - x**2 - .5 * x**-2 +
                        .625 * x**-4 - 37. / 24. * x**-6 + 353. / 64. * x**-8)
            else:
                return math.log(r)

    def _compute_log_a_frac(self, q, sigma, alpha):
        """
        Compute log(A_alpha) for fractional alpha. 0 < q < 1.
        """
        log_a0, log_a1 = -np.inf, -np.inf
        i = 0
        z0 = sigma**2 * math.log(1 / q - 1) + .5
        while 1:
            coef = special.binom(alpha, i)
            log_coef = math.log(abs(coef))
            j = alpha - i
            
            log_t0 = log_coef + i * math.log(q) + j * math.log(1 - q)
            log_t1 = log_coef + j * math.log(q) + i * math.log(1 - q)

            log_e0 = math.log(.5) + self._log_erfc((i - z0) / (math.sqrt(2) * sigma))
            log_e1 = math.log(.5) + self._log_erfc((z0 - j) / (math.sqrt(2) * sigma))

            log_s0 = log_t0 + (i * i - i) / (2 * (sigma**2)) + log_e0
            log_s1 = log_t1 + (j * j - j) / (2 * (sigma**2)) + log_e1
            if coef > 0:
                log_a0 = self._log_add(log_a0, log_s0)
                log_a1 = self._log_add(log_a1, log_s1)
            else:
                log_a0 = self._log_sub(log_a0, log_s0)
                log_a1 = self._log_sub(log_a1, log_s1)
            i += 1
            if max(log_s0, log_s1) < -30:
                break
        return self._log_add(log_a0, log_a1)
    
    def _compute_log_a(self, q, sigma, alpha):
        """Compute log(A_alpha) for any positive finite alpha."""
        if float(alpha).is_integer():
            return self._compute_log_a_int(q, sigma, int(alpha))
        else:
            return self._compute_log_a_frac(q, sigma, alpha)

    def _compute_rdp(self, q, sigma, alpha):
        """Compute RDP of the Sampled Gaussian mechanism at order alpha.
        Args:
            q: The sampling rate.
            sigma: The std of the additive Gaussian noise.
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

        return self._compute_log_a(q, sigma, alpha) / (alpha - 1)

    def __call__(self, q, sigma, steps, orders):
        if np.isscalar(orders):
            rdp = self._compute_rdp(q, sigma, float(orders))
        else:
            rdp = np.array([self._compute_rdp(q, sigma, order) for order in orders])
        return rdp * steps
