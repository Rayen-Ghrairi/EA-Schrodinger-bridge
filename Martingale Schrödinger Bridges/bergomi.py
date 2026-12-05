"""Bergomi simulators for martingale bridge calibration."""
from dataclasses import dataclass

import numpy as np


def _simulation_dates(maturities, n_paths, steps_per_period):
    dates = np.asarray(maturities, dtype=float)
    if dates.ndim != 1 or dates.size == 0 or not np.all(np.isfinite(dates)):
        raise ValueError("maturities must be a nonempty sequence of finite dates.")
    if dates[0] <= 0 or np.any(np.diff(dates) <= 0):
        raise ValueError("maturities must be positive and strictly increasing.")
    for count in (n_paths, steps_per_period):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("n_paths and steps_per_period must be positive integers.")

    return dates


@dataclass(frozen=True)
class Bergomi:
    """xi is initial variance, eta is vol of variance, kappa is mean reversion."""

    xi: float
    eta: float
    kappa: float
    rho: float
    s0: float = 100.0

    def __post_init__(self):
        if not np.all(np.isfinite([self.xi, self.eta, self.kappa, self.rho, self.s0])):
            raise ValueError("Model parameters must be finite.")
        if self.xi <= 0 or self.s0 <= 0 or self.eta < 0 or self.kappa < 0:
            raise ValueError("xi and s0 must be positive; eta and kappa must be nonnegative.")
        if abs(self.rho) > 1:
            raise ValueError("rho must be between -1 and 1.")

    def _factor_variance(self, t):
        if self.kappa == 0:
            return t
        return -np.expm1(-2 * self.kappa * t) / (2 * self.kappa)

    def simulate(self, maturities, n_paths, seed=None, steps_per_period=48):
        """Return (spot, volatility) arrays, one row per date including time zero.

        Supply strictly increasing positive maturities in years. Each interval
        uses steps_per_period substeps, following the notebook's OU and spot scheme.
        """
        dates = _simulation_dates(maturities, n_paths, steps_per_period)
        rng = np.random.default_rng(seed)
        spots = np.empty((dates.size + 1, n_paths))
        vols = np.empty_like(spots)
        spots[0], vols[0] = self.s0, np.sqrt(self.xi)
        factor = np.zeros(n_paths)
        log_spot = np.full(n_paths, np.log(self.s0))
        variance = np.full(n_paths, self.xi, dtype=float)
        independent_scale = np.sqrt(1 - self.rho**2)
        start = 0.0

        for row, end in enumerate(dates, start=1):
            dt = (end - start) / steps_per_period
            decay = np.exp(-self.kappa * dt)
            noise_scale = np.sqrt(self._factor_variance(dt))
            for step in range(steps_per_period):
                z, independent = rng.standard_normal((2, n_paths))
                shock = self.rho * z + independent_scale * independent
                log_spot += -0.5 * variance * dt + np.sqrt(variance * dt) * shock
                factor = decay * factor + noise_scale * z
                t = start + (step + 1) * dt
                variance = self.xi * np.exp(
                    self.eta * factor - 0.5 * self.eta**2 * self._factor_variance(t)
                )
            spots[row] = np.exp(log_spot)
            vols[row] = np.sqrt(variance)
            start = end
        return spots, vols


def _integral(rate, time):
    """Integral of exp(-rate * s) from zero to time."""
    return time if rate == 0 else -np.expm1(-rate * time) / rate


@dataclass(frozen=True)
class TwoFactorBergomi:
    """Flat initial forward variance xi and direct log-variance loadings eta1, eta2.

    Each OU factor has unit diffusion and mean reversion kappa1 or kappa2.
    rho1 and rho2 correlate spot with each Brownian driver; rho12 couples them.
    """

    xi: float
    eta1: float
    eta2: float
    kappa1: float
    kappa2: float
    rho1: float
    rho2: float
    rho12: float
    s0: float = 100.0

    def __post_init__(self):
        if not np.all(np.isfinite(list(vars(self).values()))):
            raise ValueError("All parameters must be finite.")
        if min(self.s0, self.xi) <= 0 or min(self.eta1, self.eta2, self.kappa1, self.kappa2) < 0:
            raise ValueError("Spot and variance must be positive; loadings and rates must be nonnegative.")
        corr = [[1, self.rho1, self.rho2], [self.rho1, 1, self.rho12], [self.rho2, self.rho12, 1]]
        if np.linalg.eigvalsh(corr)[0] < -1e-12:
            raise ValueError("The three correlations must form a positive semidefinite matrix.")

    def _innovation_root(self, dt):
        # Joint innovations of the spot Brownian increment and both exact OU steps.
        s1 = self.rho1 * _integral(self.kappa1, dt)
        s2 = self.rho2 * _integral(self.kappa2, dt)
        c12 = self.rho12 * _integral(self.kappa1 + self.kappa2, dt)
        cov = [[dt, s1, s2],
               [s1, _integral(2 * self.kappa1, dt), c12],
               [s2, c12, _integral(2 * self.kappa2, dt)]]
        values, vectors = np.linalg.eigh(cov)
        return vectors * np.sqrt(np.maximum(values, 0))

    def simulate(self, maturities, n_paths, seed=None, steps_per_period=48):
        """Return spot and volatility arrays indexed by date (including zero), then path."""
        dates = _simulation_dates(maturities, n_paths, steps_per_period)
        rng = np.random.default_rng(seed)
        spots = np.empty((len(dates) + 1, n_paths))
        vols = np.empty_like(spots)
        spots[0], vols[0] = self.s0, np.sqrt(self.xi)
        x1, x2 = np.zeros((2, n_paths))
        log_spot = np.full(n_paths, np.log(self.s0))
        variance = np.full(n_paths, self.xi, dtype=float)
        start = 0.0
        for row, end in enumerate(dates, start=1):
            dt = (end - start) / steps_per_period
            root = self._innovation_root(dt)
            decay1, decay2 = np.exp(-dt * np.array([self.kappa1, self.kappa2]))
            for step in range(steps_per_period):
                dw, dx1, dx2 = root @ rng.standard_normal((3, n_paths))
                log_spot += np.sqrt(variance) * dw - 0.5 * variance * dt
                x1 = decay1 * x1 + dx1
                x2 = decay2 * x2 + dx2
                t = start + (step + 1) * dt
                log_var_variance = (
                    self.eta1**2 * _integral(2 * self.kappa1, t)
                    + self.eta2**2 * _integral(2 * self.kappa2, t)
                    + 2 * self.eta1 * self.eta2 * self.rho12 * _integral(self.kappa1 + self.kappa2, t)
                )
                variance = self.xi * np.exp(self.eta1 * x1 + self.eta2 * x2 - 0.5 * log_var_variance)
            spots[row], vols[row] = np.exp(log_spot), np.sqrt(variance)
            start = end
        return spots, vols
