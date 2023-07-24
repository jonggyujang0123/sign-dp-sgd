from torch.optim import SGD
import collections
import torch
import math
import numpy as np
from torch.optim.sgd import sgd

EpsDelta = collections.namedtuple("EpsDelta", ["spent_eps", "spent_delta"])

class DPSGD(SGD):
    def __init__(
            self,
            l2_norm_clip,
            noise_multiplier,
            batch_size,
            N_data,
            *args,
            **kwargs
            ):
        super(DPSGD, self).__init__(*args, **kwargs)
        
        self.l2_norm_clip = l2_norm_clip
        self.noise_multiplier = noise_multiplier
        self.batch_size = batch_size
        self.accountant = GaussianMomentsAccountant(N_data)
        #  self.sanitizer = Sanitizer(self.accountant, [self.l2_norm_clip / self.batch_size, True])

        self.EPS_DELTA = collections.namedtuple('EPS_DELTA', ['eps', 'delta'])


    def sanitizer(self):
        for group in self.param_groups:
            for param in zip(group['params']):
                if param.requires_grad:
                    param.grad.data.add_(self.l2_norm_clip / self.batch_Size  * self.noise_multiplier * torch.randn_like(param.grad.data))
        self.EPS_DELTA = self.accountant.get_privacy_spent(target_eps = self.target_eps)[0]
    def step(self, *args, **kwargs):
        self.sanitizer()
        super(DPSGD, self).step(*args, **kwargs)

    def step(self, closure=None):
        """Performs a single optimization step.

        Args:
            closure (Callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params_with_grad = []
            d_p_list = []
            momentum_buffer_list = []

            has_sparse_grad = self._init_group(group, params_with_grad, d_p_list, momentum_buffer_list)

            sgd(params_with_grad,
                d_p_list,
                momentum_buffer_list,
                weight_decay=group['weight_decay'],
                momentum=group['momentum'],
                lr=group['lr'],
                dampening=group['dampening'],
                nesterov=group['nesterov'],
                maximize=group['maximize'],
                has_sparse_grad=has_sparse_grad,
                foreach=group['foreach'])

            # update momentum_buffers in state
            for p, momentum_buffer in zip(params_with_grad, momentum_buffer_list):
                state = self.state[p]
                state['momentum_buffer'] = momentum_buffer

        return loss


class GaussianMomentsAccountant(object):
    def __init__(self, total_examples, moment_orders=32):
        """Initialize a MomentsAccountant.
        Args:
          total_examples: total number of examples.
          moment_orders: the order of moments to keep.
        """

        assert total_examples > 0
        self._total_examples = total_examples
        self._moment_orders = (moment_orders
                               if isinstance(moment_orders, (list, tuple))
                               else range(1, moment_orders + 1))
        self._max_moment_order = max(self._moment_orders)
        assert self._max_moment_order < 100, "The moment order is too large."
        self._log_moments = [torch.tensor(0.0) for _ in self._moment_orders]
        self._binomial_table = GenerateBinomialTable(self._max_moment_order)
    
    def _compute_log_moment(self, sigma, q, moment_order):
        """Compute high moment of privacy loss.
        Args:
          sigma: the noise sigma, in the multiples of the sensitivity.
          q: the sampling ratio.
          moment_order: the order of moment.
        Returns:
          log E[exp(moment_order * X)]
        """
        assert moment_order <= self._max_moment_order, ("The order of %d is out "
                                                    "of the upper bound %d."
                                                    % (moment_order,
                                                       self._max_moment_order))
        binomial_table = self._binomial_table[moment_order,:]
        qs = torch.exp([i * 1.0 for i in range(moment_order + 1)]) * torch.log(q)
        moments0 = self._differential_moments(sigma, 0.0, moment_order)
        term0 = torch.sum(binomial_table * qs * moments0)
        moments1 = self._differential_moments(sigma, 1.0, moment_order)
        term1 = torch.sum(binomial_table * qs * moments1)
        return torch.squeeze(torch.log(q * term0 + (1.0 - q) * term1))

    def accumulate_privacy_spending(self, unused_eps_delta,
                                  sigma, num_examples):
        q = num_examples * 1.0 / self._total_examples
        moments_accum_ops = []
        for i in range(len(self._log_moments)):
            moment = self._compute_log_moment(sigma, q, self._moment_orders[i])
            moments_accum_ops.append(self._log_moments[i]._add(moment))


    def _compute_delta(self, log_moments, eps):
        """Compute delta for given log_moments and eps.
        Args:
        log_moments: the log moments of privacy loss, in the form of pairs
        of (moment_order, log_moment)
        eps: the target epsilon.
        Returns:
        delta
        """
        min_delta = 1.0
        for moment_order, log_moment in log_moments:
            if math.isinf(log_moment) or math.isnan(log_moment):
                sys.stderr.write("The %d-th order is inf or Nan\n" % moment_order)
                continue
            if log_moment < moment_order * eps:
                min_delta = min(min_delta,
                     math.exp(log_moment - moment_order * eps))
        return min_delta

    def _compute_eps(self, log_moments, delta):
        min_eps = float("inf")
        for moment_order, log_moment in log_moments:
            if math.isinf(log_moment) or math.isnan(log_moment):
                sys.stderr.write("The %d-th order is inf or Nan\n" % moment_order)
                continue
            min_eps = min(min_eps, (log_moment - math.log(delta)) / moment_order)
        return min_eps


    def get_privacy_spent(self, target_eps=None, target_deltas=None):
        assert (target_eps is None) ^ (target_deltas is None)
        eps_deltas = []
        log_moments = self._log_moments
        log_moments_with_order = zip(self._moment_orders, log_moments)
        if target_eps is not None:
            for eps in target_eps:
                eps_deltas.append(
                    EpsDelta(eps, self._compute_delta(log_moments_with_order, eps)))
        else:
            assert target_deltas
            for delta in target_deltas:
                eps_deltas.append(
                    EpsDelta(self._compute_eps(log_moments_with_order, delta), delta))
        return eps_deltas

    
    def _differential_moments(self, sigma, s, t):
        """Compute 0 to t-th differential moments for Gaussian variable.
            E[(P(x+s)/P(x+s-1)-1)^t]
        = sum_{i=0}^t (t choose i) (-1)^{t-i} E[(P(x+s)/P(x+s-1))^i]
        = sum_{i=0}^t (t choose i) (-1)^{t-i} E[exp(-i*(2*x+2*s-1)/(2*sigma^2))]
         = sum_{i=0}^t (t choose i) (-1)^{t-i} exp(i(i+1-2*s)/(2 sigma^2))
        Args:
        sigma: the noise sigma, in the multiples of the sensitivity.
        s: the shift.
        t: 0 to t-th moment.
        Returns:
            0 to t-th moment as a tensor of shape [t+1].
        """
        assert t <= self._max_moment_order, ("The order of %d is out "
                                         "of the upper bound %d."
                                         % (t, self._max_moment_order))
        binomial = self._binomial_table[:t+1,:t+1]
        ii, jj = np.mgrid[:t+1,:t+1]
        signs = 1.0 - 2 * ((ii - jj) % 2)
        exponents = torch.tensor([j * (j + 1.0 - 2.0 * s) / (2.0 * sigma * sigma)
                                for j in range(t + 1)], dtype=torch.float64)
        x = torch.mul(binomial, signs)
        y = torch.mul(x, torch.exp(exponents))
        z = torch.sum(y, 1)
        return z

def GenerateBinomialTable(m):
    """Generate binomial table.
    Args:
        m: the size of the table.
    Returns:
        A two dimensional array T where T[i][j] = (i choose j),
        for 0<= i, j <=m.
    """
    table = np.zeros((m + 1, m + 1), dtype=np.float64)
    for i in range(m + 1):
        table[i, 0] = 1
    for i in range(1, m + 1):
        for j in range(1, m + 1):
            v = table[i - 1, j] + table[i - 1, j -1]
            assert not math.isnan(v) and not math.isinf(v)
            table[i, j] = v
    return torch.from_numpy(table)






