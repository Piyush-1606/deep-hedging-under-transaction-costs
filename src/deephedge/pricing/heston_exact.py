"""Semi-analytic zero-rate Heston call price via Fourier inversion.

The log-price characteristic function uses the numerically stable
"little trap" coefficients of Albrecher, Mayer, Schoutens, and Tistaert
(2007), *The Little Heston Trap*. With ``z`` complex, set

    beta = alpha - i*rho*sigma*z
    d = sqrt(beta**2 + sigma**2*(z**2 + i*z))
    g = (beta-d)/(beta+d)
    C = alpha*b/sigma**2 * ((beta-d)*tau
        - 2*log((1-g*exp(-d*tau))/(1-g)))
    D = (beta-d)/sigma**2 * (1-exp(-d*tau))/(1-g*exp(-d*tau))
    phi(z) = exp(i*z*log(s) + C + D*v).

The ratio ``g`` and decaying exponential are the little-trap form. The
zero-rate call is ``s*P1 - K*P2``, where

    P1 = 1/2 + (1/pi) integral_0^inf Re[e^(-iu log K)*phi(u-i)/(iu*s)] du
    P2 = 1/2 + (1/pi) integral_0^inf Re[e^(-iu log K)*phi(u)/(iu)] du.

Both probabilities and their sensitivities use composite Gauss-Legendre
panels. Automatic integration starts from a parameter-aware persistent CF
envelope crossing and expands the frequency range, reusing completed panels,
until successive price, stock-delta and variance-derivative estimates all
meet explicit absolute-plus-relative tolerances. This is a numerical
convergence criterion, not a rigorous infinite-tail bound. A documented
maximum cutoff and expansion count produce an explicit error when convergence
is not established. If vol-of-vol vanishes, variance follows its deterministic
CIR limit, which gives an exact
Black–Scholes price with integrated variance
``b*tau + (v-b)*(1-exp(-alpha*tau))/alpha``.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from deephedge.pricing.heston_fourier import fourier_call_greeks


def _black_scholes_call(s: float, K: float, integrated_variance: float) -> float:
    if integrated_variance <= 0:
        return max(s - K, 0.0)
    std = np.sqrt(integrated_variance)
    d1 = (np.log(s / K) + 0.5 * integrated_variance) / std
    d2 = d1 - std
    return float(s * norm.cdf(d1) - K * norm.cdf(d2))


def heston_call_price(
    s: float,
    K: float,
    tau: float,
    v: float,
    alpha: float,
    b: float,
    rho: float,
    sigma: float,
) -> float:
    """Return a zero-interest-rate European call price in the Heston model.

    Parameters use the project/paper notation: ``alpha`` is variance
    mean-reversion speed, ``b`` long-run variance, and ``sigma`` vol-of-vol.
    """
    if s <= 0 or K <= 0:
        raise ValueError("s and K must be positive")
    if tau < 0 or v < 0 or alpha <= 0 or b < 0 or sigma < 0:
        raise ValueError("tau, v, b, and sigma must be nonnegative; alpha positive")
    if not -1 <= rho <= 1:
        raise ValueError("rho must be between -1 and 1")
    if tau == 0:
        return max(s - K, 0.0)

    integrated_variance = b * tau + (v - b) * (-np.expm1(-alpha * tau)) / alpha
    # Fourier inversion becomes ill-conditioned as tau approaches machine
    # precision; over this tiny horizon the deterministic-variance limit is
    # accurate to far below the requested price tolerances.
    if sigma < 1e-7 or tau < 1e-7:
        return _black_scholes_call(s, K, integrated_variance)

    x = np.log(s / K)
    price, _, _, _ = fourier_call_greeks(
        tau, np.array([x]), v, K, alpha, b, rho, sigma
    )
    return float(price[0])
