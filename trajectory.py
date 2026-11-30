#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Path -> trajectory (level 1): least-squares Bezier fit of the path,
duration chosen from velocity / acceleration limits.
"""

import numpy as np
from math import comb
import quadprog

from bezier import Bezier

N_MAGNETS = 30      # control points of the Bezier curve
W_SMOOTH = 1e-5     # smoothness weight
VMAX = 0.5          # rad/s
AMAX = 1.0          # rad/s^2
T_MIN = 2.0         # s


def weights(s, n):
    '''Bernstein weights of n+1 control points at progress s.'''
    return [comb(n, j) * (1 - s)**(n - j) * s**j for j in range(n + 1)]


def pathphases(Q):
    '''Progress s in [0, 1] of each path point (distance travelled so far).'''
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    return d / d[-1]


def fit_magnets(path, qmin=None, qmax=None, n_magnets=N_MAGNETS, w=W_SMOOTH):
    '''Least-squares control points, ends fixed (rest), optional joint limits.'''
    Q = np.array(path)
    n_magnets = max(7, n_magnets)

    if np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() < 1e-9:     # path does not move
        return np.tile(Q[0], (n_magnets, 1))

    s = pathphases(Q)
    n = n_magnets - 1
    A = np.array([weights(si, n) for si in s])

    P = np.zeros((n_magnets, Q.shape[1]))
    P[:3] = Q[0]
    P[-3:] = Q[-1]
    rest = Q - A[:, :3] @ P[:3] - A[:, -3:] @ P[-3:]

    # second differences P[j] - 2 P[j+1] + P[j+2]
    D = np.zeros((n - 1, n + 1))
    for j in range(n - 1):
        D[j, j:j + 3] = [1., -2., 1.]
    drest = -(D[:, :3] @ P[:3] + D[:, -3:] @ P[-3:])

    k = np.sqrt(w * len(Q))
    lhs = np.vstack([A[:, 3:-3], k * D[:, 3:-3]])
    rhs = np.vstack([rest, k * drest])

    if qmin is None or qmax is None:
        P[3:-3] = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        return P

    # QP: min 1/2 x'Hx - g'x  s.t.  qmin <= x <= qmax
    m = lhs.shape[1]
    H = lhs.T @ lhs + 1e-9 * np.eye(m)
    G = lhs.T @ rhs
    C = np.hstack([np.eye(m), -np.eye(m)])
    for j in range(Q.shape[1]):
        b = np.r_[np.full(m, qmin[j]), np.full(m, -qmax[j])]
        P[3:-3, j] = quadprog.solve_qp(H, G[:, j], C, b)[0]
    return P


def mintime(P, vmax=VMAX, amax=AMAX, nsamples=2000):
    '''Shortest T with |v| <= vmax and |a| <= amax.'''
    q1 = Bezier(list(P), t_max=1.)
    v1 = q1.derivative(1)
    a1 = v1.derivative(1)
    s = np.linspace(0., 1., nsamples)
    vpeak = max(np.abs(v1(si)).max() for si in s)
    apeak = max(np.abs(a1(si)).max() for si in s)
    return max(T_MIN, vpeak / vmax, np.sqrt(apeak / amax))


def maketraj(path, robot=None):
    '''Returns (q_of_t, vq_of_t, vvq_of_t, T).'''
    qmin = qmax = None
    if robot is not None:
        qmin, qmax = robot.model.lowerPositionLimit, robot.model.upperPositionLimit
    P = fit_magnets(path, qmin, qmax)
    T = mintime(P)
    q_of_t = Bezier(list(P), t_max=T)
    vq_of_t = q_of_t.derivative(1)
    vvq_of_t = vq_of_t.derivative(1)
    return q_of_t, vq_of_t, vvq_of_t, T
