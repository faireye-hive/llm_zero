"""Independent Gaussian posterior, shared adaptive Gaussian-mixture prior.

Monte Carlo KL in nats, with explicit reparameterized derivatives.
No assumption that the KL is a literal compressed-file length.
"""
import math
import numpy as np

LOG_2PI = math.log(2 * math.pi)


def kl_sample(mu, log_std, eps, logits, means, log_scales):
    """One posterior sample per scalar, and gradients of sum(log q - log p).

    log_std is a scalar shared within a tensor. All computations use float64;
    the gradient of log_std includes both the entropy and sample displacement.
    """
    mu = np.asarray(mu, dtype=np.float64)
    eps = np.asarray(eps, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    log_scales = np.asarray(log_scales, dtype=np.float64)
    if mu.shape != eps.shape or logits.shape != means.shape or means.shape != log_scales.shape:
        raise ValueError("Formas da mistura gaussiana incompatíveis")
    displacement = math.exp(float(log_std)) * eps.reshape(-1)
    x = mu.reshape(-1) + displacement
    scales = np.exp(log_scales)
    z = (x[:, None] - means) / scales
    log_pi = logits - np.logaddexp.reduce(logits)
    log_components = log_pi - log_scales - .5 * (z*z + LOG_2PI)
    log_p = np.logaddexp.reduce(log_components, axis=1)
    responsibilities = np.exp(log_components - log_p[:, None])
    log_q = -.5 * (eps.reshape(-1)**2 + LOG_2PI) - float(log_std)
    nll_dx = np.sum(responsibilities * z / scales, axis=1)
    grads = {
        "mu": nll_dx.reshape(mu.shape),
        "log_std": float(np.dot(nll_dx, displacement) - len(x)),
        "logits": len(x)*np.exp(log_pi) - responsibilities.sum(axis=0),
        "means": -np.sum(responsibilities*z/scales, axis=0),
        "log_scales": np.sum(responsibilities*(1-z*z), axis=0),
    }
    return float(np.sum(log_q-log_p, dtype=np.float64)), grads
