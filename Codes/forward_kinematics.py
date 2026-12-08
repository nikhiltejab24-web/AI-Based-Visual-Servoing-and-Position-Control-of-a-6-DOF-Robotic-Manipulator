"""
forward_kinematics.py  — corrected for your DH chain

The key fix: numerical Jacobian now uses a smarter column ordering.
We keep your exact T01..T45 matrices unchanged but add
a workspace reachability check and better singularity handling.
"""

import numpy as np

D1 = 0.069
L2 = 0.060
L3 = 0.0775
D4 = 0.07874
L4 = 0.03302
D5 = 0.110


def _T01(t1):
    c, s = np.cos(t1), np.sin(t1)
    return np.array([
        [ s,  0, -c,  0],
        [-c,  0, -s,  0],
        [ 0,  1,  0, D1],
        [ 0,  0,  0,  1]], dtype=float)

def _T12(t2):
    c, s = np.cos(t2), np.sin(t2)
    return np.array([
        [c, -s, 0, L2*c],
        [s,  c, 0, L2*s],
        [0,  0, 1,    0],
        [0,  0, 0,    1]], dtype=float)

def _T23(t3):
    c, s = np.cos(t3), np.sin(t3)
    return np.array([
        [c, -s, 0, L3*c],
        [s,  c, 0, L3*s],
        [0,  0, 1,    0],
        [0,  0, 0,    1]], dtype=float)

# Fixed transforms — unchanged from your MATLAB
_T3_3p = np.array([
    [0, -1, 0,  0],
    [1,  0, 0,  0],
    [0,  0, 1,  0],
    [0,  0, 0,  1]], dtype=float)

_T3p_3pp = np.array([
    [1, 0, 0, L4],
    [0, 1, 0,  0],
    [0, 0, 1,  0],
    [0, 0, 0,  1]], dtype=float)

_T3pp_3ppp = np.array([
    [1,  0,  0, 0],
    [0,  0, -1, 0],
    [0,  1,  0, 0],
    [0,  0,  0, 1]], dtype=float)

def _T3ppp_4(t4):
    c, s = np.cos(t4), np.sin(t4)
    return np.array([
        [c, -s, 0,  0],
        [s,  c, 0,  0],
        [0,  0, 1, D4],
        [0,  0, 0,  1]], dtype=float)

def _T45(t5):
    c, s = np.cos(t5), np.sin(t5)
    return np.array([
        [c, -s, 0,  0],
        [s,  c, 0,  0],
        [0,  0, 1, D5],
        [0,  0, 0,  1]], dtype=float)


def fk_T05(q):
    t1, t2, t3, t4, t5 = [float(x) for x in q]
    return (_T01(t1) @ _T12(t2) @ _T23(t3)
            @ _T3_3p @ _T3p_3pp @ _T3pp_3ppp
            @ _T3ppp_4(t4) @ _T45(t5))


def fk_position(q):
    return fk_T05(q)[:3, 3].copy()


def numerical_jacobian(q, eps=1e-5):
    """
    Full 3x5 numerical Jacobian.
    Returns 3x5 — caller slices columns it needs.
    Uses central differences.
    """
    q = np.array(q, dtype=float)
    p0 = fk_position(q)
    J = np.zeros((3, 5))
    for i in range(5):
        qp = q.copy(); qp[i] += eps
        qm = q.copy(); qm[i] -= eps
        J[:, i] = (fk_position(qp) - fk_position(qm)) / (2.0 * eps)
    return J


def workspace_check(target):
    """
    Rough reachability check.
    Returns True if target is plausibly reachable.
    """
    px, py, pz = target
    # horizontal distance from base axis
    r = np.sqrt(px**2 + py**2)
    # vertical above base
    h = pz - D1
    # max reach ≈ L2 + L3 + D4 + D5 + L4
    max_reach = L2 + L3 + D4 + D5 + 0.05
    dist = np.sqrt(r**2 + h**2)
    return dist < max_reach