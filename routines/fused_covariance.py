"""
Fast, general replacement for ``spleaf.cov.Cov.set_param``.

Building the S+LEAF covariance through spleaf's term objects costs mostly
Python/numpy overhead (per term, per series, per call). :class:`FusedCov`
reads the structure of an existing ``Cov`` once, then fills its S+LEAF
arrays (A, U, V, phi) in ONE compiled (``numba``) pass per call and runs
spleaf's compiled Cholesky on them. The result is the same covariance
spleaf builds (identical to rounding, ~1e-12 in the log-likelihood).

It adapts automatically to the covariance as built: any number of time
series, of instruments (jitter terms) per series, of GP terms and of
amplitudes. No code needs changing when the covariance changes, as long as
it is made of these spleaf terms:

* noise: ``Error``, ``Jitter``, ``InstrumentJitter``;
* GP terms: ``MultiSeriesKernel`` (any number of series, with or without
  the derivative), or a kernel used directly as a term (one series, all
  points);
* kernels inside those: ``SHOKernel``, ``USHOKernel``,
  ``QuasiperiodicKernel``, and ``SimpleSumKernel`` of them (nested to any
  depth).

Anything else (e.g. Matern kernels, calibration terms) is detected at
construction: a message is printed and spleaf's own ``set_param`` is used
for every call (same result, no speed-up). An SHO term that is
over-damped (Q <= 0.5) in a given call is also handled by spleaf, for that
call only.

Usage
-----
    C = cov.Cov(t_full, err=..., ..., gp=...)      # any supported structure
    C_fused = FusedCov(C)
    ...
    C_fused.set_param(params)      # same as C.set_param(params, C.param)
    C.loglike(residuals)
"""

import multiprocessing
import sys

import numba
import numpy as np
import spleaf
from spleaf import term

_SHO, _QP = 0, 1          # kinds of kernel component


class _Unsupported(Exception):
    """The covariance contains a term the fused fill does not handle."""


@numba.njit(cache=True)
def _fill(p, t, dt, A0, jit_pidx, jit_mask,
          kind, pidx, eps, col, c_start, c_stop,
          sid, alpha_pidx, beta_pidx, A, U, V, phi):
    """Fill the S+LEAF arrays of the covariance in place (one pass).

    Parameters
    ----------
    p : ndarray
        Covariance parameters, in the order of ``Cov.param``.
    t, dt : ndarray
        Time stamps and their differences.
    A0 : ndarray
        Constant part of the diagonal (squared measurement errors).
    jit_pidx : ndarray of int, shape (J,)
        Position in ``p`` of the sigma of each jitter term.
    jit_mask : ndarray of bool, shape (n, J)
        Points affected by each jitter term.
    kind : ndarray of int, shape (M,)
        Type of each kernel component: _SHO (sig, P0, Q) or _QP (a, b, la, nu).
    pidx : ndarray of int, shape (M, 4)
        Positions in ``p`` of the parameters of each component.
    eps : ndarray, shape (M,)
        Regularisation of each SHO component (as in spleaf).
    col : ndarray of int, shape (M,)
        First of the two S+LEAF columns of each component.
    c_start, c_stop : ndarray of int, shape (G,)
        Components of each GP term: c_start[g] <= m < c_stop[g].
    sid : ndarray of int, shape (G, n)
        Series of each point within each GP term.
    alpha_pidx, beta_pidx : ndarray of int, shape (G, S)
        Positions in ``p`` of alpha and beta of each series of each GP term
        (-1: alpha = 1 / beta = 0, i.e. kernel without series or derivative).
    A, U, V, phi : ndarray
        S+LEAF arrays of the covariance; overwritten.

    Returns
    -------
    bool
        False if an SHO component is over-damped (Q <= 0.5): the arrays are
        then incomplete and the caller must use spleaf instead.
    """
    # Quasiperiodic coefficients of each component:
    # k(tau) = exp(-la tau) (a cos(nu tau) + b sin(nu tau))
    M = kind.size
    a = np.empty(M)
    b = np.empty(M)
    la = np.empty(M)
    nu = np.empty(M)
    for m in range(M):
        if kind[m] == _SHO:      # (sig, P0, Q), as spleaf's USHOKernel
            sig = p[pidx[m, 0]]
            P0 = p[pidx[m, 1]]
            Q = p[pidx[m, 2]]
            if not Q > 0.5:
                return False
            sq = np.sqrt(max(4.0 * Q * Q - 1.0, eps[m]))
            a[m] = sig * sig
            la[m] = np.pi / (P0 * Q)
            b[m] = a[m] / sq
            nu[m] = la[m] * sq
        else:                    # (a, b, la, nu) directly
            a[m] = p[pidx[m, 0]]
            b[m] = p[pidx[m, 1]]
            la[m] = p[pidx[m, 2]]
            nu[m] = p[pidx[m, 3]]

    G = c_start.size
    asum = np.zeros(G)           # variance of the GP of each term
    for g in range(G):
        for m in range(c_start[g], c_stop[g]):
            asum[g] += a[m]

    n = t.size
    J = jit_pidx.size
    for i in range(n):
        Ai = A0[i]
        for j in range(J):                       # jitters
            if jit_mask[i, j]:
                s_ = p[jit_pidx[j]]
                Ai += s_ * s_
        for g in range(G):                       # GP terms
            k = sid[g, i]
            al = p[alpha_pidx[g, k]] if alpha_pidx[g, k] >= 0 else 1.0
            be = p[beta_pidx[g, k]] if beta_pidx[g, k] >= 0 else 0.0
            Bi = 0.0                             # variance of G' at t_i
            for m in range(c_start[g], c_stop[g]):
                c = np.cos(nu[m] * t[i])
                s = np.sin(nu[m] * t[i])
                # semiseparable representation of G' (spleaf's _deriv)
                da = -la[m] * a[m] + nu[m] * b[m]
                db = -la[m] * b[m] - nu[m] * a[m]
                du0 = da * c + db * s
                du1 = da * s - db * c
                dv0 = la[m] * c - nu[m] * s
                dv1 = la[m] * s + nu[m] * c
                # alpha * (G part) + beta * (G' part)
                U[i, col[m]] = al * (a[m] * c + b[m] * s) + be * du0
                U[i, col[m] + 1] = al * (a[m] * s - b[m] * c) + be * du1
                V[i, col[m]] = al * c + be * dv0
                V[i, col[m] + 1] = al * s + be * dv1
                Bi += du0 * dv0
                Bi += du1 * dv1
            Ai = Ai + al * al * asum[g]
            Ai = Ai + be * be * Bi
        A[i] = Ai
    for i in range(n - 1):
        for m in range(M):
            e = np.exp(-la[m] * dt[i])
            phi[i, col[m]] = e
            phi[i, col[m] + 1] = e
    return True


class FusedCov:
    """Fused, compiled ``set_param`` for a spleaf ``Cov``.

    Parameters
    ----------
    C : spleaf.cov.Cov
        The covariance, built as usual. ``FusedCov`` reads its structure
        (terms, series, column layout, parameter order) and writes into its
        arrays; ``C.loglike`` etc. are then used as usual.

    Attributes
    ----------
    fused : bool
        True if the structure is supported (fast path), False if every call
        goes through ``C.set_param``.
    reason : str
        Why the structure is not supported (empty if ``fused``).
    """

    def __init__(self, C):
        self.C = C
        self.npar = len(C.param)
        self.reason = ""
        try:
            self._build(C)
            self.fused = True
        except _Unsupported as e:
            self.fused = False
            self.reason = str(e)
            # printed (not warnings.warn, which scripts often silence), and
            # only by the main process, not by every pool worker
            if multiprocessing.parent_process() is None:
                print(f"FusedCov: {e}. Using spleaf's own set_param "
                      "(same result, slower).", file=sys.stderr)

    # ------------------------------------------------------------------
    # Read the structure of C (once)
    # ------------------------------------------------------------------
    def _build(self, C):
        n = C.n
        self._pos = {name: i for i, name in enumerate(C.param)}
        A0 = np.zeros(n)
        jit_pidx, jit_masks = [], []
        self._comps = []          # (kind, pidx[4], eps, col, group)
        groups = []               # (sid, alpha_pidx, beta_pidx)

        for key, tm in C.term.items():
            kind = type(tm)
            if kind is term.Error:
                A0 = A0 + np.broadcast_to(np.asarray(tm._sig, float) ** 2, (n,))
            elif kind is term.Jitter:
                jit_pidx.append(self._pos[f"{key}.sig"])
                jit_masks.append(np.ones(n, bool))
            elif kind is term.InstrumentJitter:
                mask = np.zeros(n, bool)
                mask[tm._indices] = True
                jit_pidx.append(self._pos[f"{key}.sig"])
                jit_masks.append(mask)
            elif kind is term.MultiSeriesKernel:
                sid = np.full(n, -1)
                for k, ix in enumerate(tm._series_index):
                    idx = np.arange(n)[ix]
                    if np.any(sid[idx] >= 0):
                        raise _Unsupported(f"term '{key}': overlapping series")
                    sid[idx] = k
                if np.any(sid < 0):
                    raise _Unsupported(f"term '{key}': series do not cover "
                                       "all points")
                ns = tm._nseries
                alpha = [self._pos[f"{key}.alpha_{k}"] for k in range(ns)]
                beta = ([self._pos[f"{key}.beta_{k}"] for k in range(ns)]
                        if tm._with_derivative else [-1] * ns)
                g = len(groups)
                groups.append((sid, alpha, beta))
                # inner kernel linked to a private array: columns relative
                self._leaves(tm._kernel, key, "", tm._offset, g)
            elif isinstance(tm, term.Kernel):
                # kernel used directly: one series, all points, no derivative
                g = len(groups)
                groups.append((np.zeros(n, int), [-1], [-1]))
                self._leaves(tm, key, "", 0, g)     # columns already absolute
            else:
                raise _Unsupported(f"term '{key}' of type {kind.__name__}")

        cols = sorted(c for _, _, _, c0, _ in self._comps for c in (c0, c0 + 1))
        if cols != list(range(C.r)):
            raise _Unsupported("unexpected column layout of the kernels")

        # Arrays for the compiled fill
        M, G = len(self._comps), len(groups)
        S = max((len(gr[1]) for gr in groups), default=1)
        self._t = np.ascontiguousarray(C.t, float)
        self._dt = np.ascontiguousarray(C.dt, float)
        self._A0 = A0
        self._jit_pidx = np.array(jit_pidx, dtype=np.int64)
        self._jit_mask = (np.array(jit_masks).T.copy() if jit_masks
                          else np.zeros((n, 0), bool))
        self._kind = np.array([c[0] for c in self._comps], dtype=np.int64)
        self._pidx = np.array([c[1] for c in self._comps], dtype=np.int64).reshape(M, 4)
        self._eps = np.array([c[2] for c in self._comps], dtype=float)
        self._col = np.array([c[3] for c in self._comps], dtype=np.int64)
        grp = np.array([c[4] for c in self._comps], dtype=np.int64)
        self._c_start = np.array([np.searchsorted(grp, g, "left") for g in range(G)],
                                 dtype=np.int64)
        self._c_stop = np.array([np.searchsorted(grp, g, "right") for g in range(G)],
                                dtype=np.int64)
        self._sid = (np.array([gr[0] for gr in groups], dtype=np.int64)
                     if G else np.zeros((0, n), np.int64))
        self._alpha_pidx = np.full((G, S), -1, dtype=np.int64)
        self._beta_pidx = np.full((G, S), -1, dtype=np.int64)
        for g, (_, al, be) in enumerate(groups):
            self._alpha_pidx[g, :len(al)] = al
            self._beta_pidx[g, :len(be)] = be

    def _leaves(self, k, key, prefix, base, g):
        """Record the quasiperiodic components of kernel ``k`` (recursively)."""
        kind = type(k)
        if kind is term.SimpleSumKernel:
            for name, sub in k._kerneldic.items():
                self._leaves(sub, key, f"{prefix}{name}_", base, g)
        elif kind in (term.SHOKernel, term.USHOKernel):
            pidx = [self._pos[f"{key}.{prefix}{par}"] for par in ("sig", "P0", "Q")]
            self._comps.append((_SHO, pidx + [-1], k._eps, base + k._offset, g))
        elif kind is term.QuasiperiodicKernel:
            pidx = [self._pos[f"{key}.{prefix}{par}"] for par in ("a", "b", "la", "nu")]
            self._comps.append((_QP, pidx, 0.0, base + k._offset, g))
        else:
            raise _Unsupported(f"kernel {kind.__name__} in term '{key}'")

    # ------------------------------------------------------------------
    # Per call
    # ------------------------------------------------------------------
    def set_param(self, params):
        """Set all covariance parameters and factorise the covariance.

        Same as ``C.set_param(params, C.param)``: ``params`` holds every
        parameter of the covariance, in the order of ``C.param``.
        """
        p = np.asarray(params, dtype=float)
        if p.shape != (self.npar,):
            raise ValueError(f"FusedCov.set_param: expected {self.npar} "
                             f"parameters (C.param), got {p.shape}")
        C = self.C
        if self.fused and _fill(p, self._t, self._dt, self._A0,
                                self._jit_pidx, self._jit_mask, self._kind,
                                self._pidx, self._eps, self._col,
                                self._c_start, self._c_stop, self._sid,
                                self._alpha_pidx, self._beta_pidx,
                                C.A, C.U, C.V, C.phi):
            spleaf.Spleaf.set_param(C, C.A, C.U, C.V, C.phi, C.F)
        else:
            C.set_param(p, C.param)
