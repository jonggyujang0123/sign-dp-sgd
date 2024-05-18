import numpy as np

import math
import sys

import numpy as np
from scipy import special
import six

## interval: init search inerval
## rgp: use residual gradient perturbation or not

class dpsgd_accountant():
    def __init__(self,
                 compute_rdp,
                 q,
                 T,
                 eps,
                 delta,
                 init_sigma=30,
                 interval=1.,
                 rdp_orders=128.,
                 iterations=3,
                 ):
        self.compute_rdp = compute_rdp
        self.q = q
        self.T = T
        self.rdp = 0
        self.eps = eps
        self.delta = delta
        self.init_sigma = init_sigma
        self.interval = interval
        self.iter = 0
        self.sigma = 0.0
        self.orders = np.arange(1.1, rdp_orders, 0.1)
        self.iterations = iterations
        self.get_sigma()

    def get_sigma(self):
        curr_sigma = self.init_sigma
        for _ in range(self.iterations-1):
            curr_sigma, _ = self.loop_for_sigma(curr_sigma)
            self.interval *= 0.1
        curr_sigma, previous_eps = self.loop_for_sigma(curr_sigma)
        self.sigma = curr_sigma
        return curr_sigma, previous_eps
    
    def loop_for_sigma(self, curr_sigma):
        while 1:
            steps = self.T
            self.rdp = self.compute_rdp(self.q, curr_sigma, steps, self.orders)
            cur_eps, _, _ = self.get_privacy_spent(self.rdp, target_delta=self.delta)
            #  print(cur_eps, curr_sigma)
            if cur_eps < self.eps and curr_sigma > self.interval:
                curr_sigma -= self.interval
                previous_eps = cur_eps
            else:
                curr_sigma += self.interval
                self.rdp = self.compute_rdp(self.q, curr_sigma, steps, self.orders)
                break
        #  print('end')
        return curr_sigma, previous_eps

    def compute_delta(self, orders, rdp, eps):
        """
        Compute delta given a list of RDP values and target epsilon.
        Args:
            orders: An array (or a scalar) of orders.
            rdp: A list (or a scalar) of RDP guarantees.
            eps: The target epsilon.
        Returns:
            Pair of (delta, optimal_order).
        Raises:
            ValueError: If input is malformed.
        """
        orders_vec = np.atleast_1d(orders)
        rdp_vec = np.atleast_1d(rdp)

        if len(orders_vec) != len(rdp_vec):
            raise ValueError("Input lists must have the same length.")

        deltas = np.exp((rdp_vec - eps) * (orders_vec - 1))
        idx_opt = np.argmin(deltas)
        return min(deltas[idx_opt], 1.), orders_vec[idx_opt]

    def compute_eps(self, orders, rdp, delta):
        """
        Compute epsilon given a list of RDP values and target delta.
        Args:
            orders: An array (or a scalar) of orders.
            rdp: A list (or a scalar) of RDP guarantees.
            delta: The target delta.
        Returns:
            Pair of (eps, optimal_order).
        Raises:
            ValueError: If input is malformed.
        """
        orders_vec = np.atleast_1d(orders)
        rdp_vec = np.atleast_1d(rdp)

        if len(orders_vec) != len(rdp_vec):
            raise ValueError("Input lists must have the same length.")

        eps = rdp_vec - math.log(delta) / (orders_vec - 1)
        idx_opt = np.nanargmin(eps)  # Ignore NaNs
        return eps[idx_opt], orders_vec[idx_opt]

    def get_privacy_spent(self, rdp, target_eps=None, target_delta=None):
        """
        Compute delta (or eps) for given eps (or delta) from RDP values.
        Args:
            orders: An array (or a scalar) of RDP orders.
            rdp: An array of RDP values. Must be of the same length as the orders list.
            target_eps: If not None, the epsilon for which we compute the corresponding
            target_delta: If not None, the delta for which we compute the corresponding
        Returns:
            eps, delta, opt_order.
        Raises:
            ValueError: If target_eps and target_delta are messed up.
        """
        if target_eps is None and target_delta is None:
            raise ValueError(
                "Exactly one out of eps and delta must be None. (Both are).")
        if target_eps is not None and target_delta is not None:
            raise ValueError(
                "Exactly one out of eps and delta must be None. (None is).")

        if target_eps is not None:
            delta, opt_order = self.compute_delta(self.orders, rdp, target_eps)
            return target_eps, delta, opt_order
        else:
            eps, opt_order = self.compute_eps(self.orders, rdp, target_delta)
            #  print(opt_order)
            return eps, target_delta, opt_order

    def compute_accumulated(self, step, target_eps=None, target_delta=None):
        rdp = self.rdp / self.T * step
        eps, delta, _ = self.get_privacy_spent(rdp, target_eps, target_delta)
        return eps, delta
        
