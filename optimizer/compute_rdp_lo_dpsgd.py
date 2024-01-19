from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math
import sys

import numpy as np
from scipy import special
import six


class compute_rdp_lo_dpsgd():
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
        # Exp(q / sigma / 2)
        G  = q / sigma / 2 / math.sqrt(self.numel)
        #  exp_G_Sigma = math.exp(G)
        first_term = -math.log1p( math.exp(-G))
        second_term = (alpha - 1) * G
        third_term = self._log_add(0, -(1 + 2 * (alpha - 1) ) * G)
        #  forth_term = math.log1p( math.exp(-G*(alpha-1)) )
        #  print("start")
        #  for i in range(1, self.numel, self.numel//3):
        #      _G = q / sigma / 2 / math.sqrt(i)
        #      print(_G)
        #      _first_term = -math.log1p( math.exp(-_G))
        #      _second_term = (alpha - 1) * _G
        #      _third_term = self._log_add(0, -(1 + 2 * (alpha - 1) ) * _G)
        #      print(i, (_first_term + _second_term + _third_term) * i)
        #  print("end")
        #  return (first_term + second_term + third_term) * self.numel / (alpha - 1)
        #  return (forth_term) * self.numel / (alpha - 1)
        return (first_term + second_term + third_term) * self.numel / (alpha - 1)

    def __call__(self, q, sigma, steps, orders):
        if np.isscalar(orders):
            rdp = self._compute_rdp(q, sigma, float(orders))
        else:
            rdp = np.array([self._compute_rdp(q, sigma, order) for order in orders])
        return rdp * steps
