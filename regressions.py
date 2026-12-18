"""Regression cases from the external reviews of November and December 2026.

Each case was a counterexample to a listing or a statement of the first
complete draft. The listings have been repaired and the statements
corrected; the checks below test the corrected behaviour, or, where the
text now documents a limitation (the contour stopping rule), the
documented behaviour.

Run:  python3 code/regressions.py
"""
import math
import random
import warnings
from pathlib import Path

import mpmath as mp
import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
RESULTS = []


def report(name, ok, info=""):
    RESULTS.append(bool(ok))
    print(f"{'OK ' if ok else 'FAIL'} {name:64s} {info}")


def listings(script):
    """Namespace with the listings of a check script (the part before
    its helpers), without running its checks."""
    src = (HERE / script).read_text()
    cut = src.index("\n# ===================================================================== helpers")
    ns = {"__file__": str(HERE / script), "__name__": "listings"}
    exec(src[:cut], ns)
    return ns


L08, L09, L10 = listings("ch08_checks.py"), listings("ch09_checks.py"), listings("ch10_checks.py")
L11, L13 = listings("ch11_checks.py"), listings("ch13_checks.py")
mp.mp.dps = 40

# ---- 1. scaling and squaring at high order and small spread (Listings 9.2, 11.1)
for name, xs in [("spread 0", [0.0] * 201),
                 ("spread 1e-3", list(np.linspace(0, 1e-3, 201))),
                 ("spread 0.7", list(np.linspace(0, 0.7, 201)))]:
    mid, th, G = L09["dd_exp_squaring"](xs)
    q = len(xs) - 1
    scaled = mp.e ** mid * G[0, -1]            # = th^q exp[x]
    # reference: exp[x] = sum_k h_k(x)/(k+q)!, nodes small and nonnegative
    hs = [mp.mpf(1)] + [mp.mpf(0)] * 40
    for x in xs:                               # h_k of all nodes, k <= 40
        for k in range(1, 41):
            hs[k] = hs[k] + mp.mpf(x) * hs[k - 1]
    ref = sum(hs[k] / mp.factorial(k + q) for k in range(41)) * mp.mpf(th) ** q
    err = abs(scaled / ref - 1)
    report(f"9.2 squaring q=200, {name}: scaled corner accurate", err < 1e-12, f"{float(err):.1e}")
mid, th, G = L11["dd_expi_squaring"]([0.0] * 201, 1.0)
ref = mp.mpf(th) ** 200 / mp.factorial(200)
report("11.1 real-time squaring q=200, spread 0", abs(G[0, -1] / ref - 1) < 1e-12,
       f"{complex(G[0, -1]):.4e}")

# ---- 1b. second review: high order, wide spread and negative time
for q, s in ((260, 1500.0), (400, 1000.0)):
    xs = [0.0] + [s] * q
    lv = L09["dd_exp_taylor"](xs)
    # reflect x -> s - x: exp[0, s^(q)] = (-1)^q e^s g[0^(q), s] with g(y) = e^-y,
    # and g[0^(q), s] = (e^-s - sum_{k<q} (-s)^k/k!)/s^q
    mp.mp.dps = 600
    sm = mp.mpf(s)
    g = (mp.e ** -sm - sum((-sm) ** k / mp.factorial(k) for k in range(q))) / sm ** q
    ref = sm + mp.log((-1) ** q * g)
    mp.mp.dps = 40
    report(f"9.1 Taylor q={q}, s={s:g}: finite and accurate", math.isfinite(lv) and abs(lv - ref) < 1e-9,
           f"{abs(lv - float(ref)):.1e}")
xs = [0.2 + 1e-3 * j / 150 for j in range(151)]
T = L08["dd_contour"](np.exp, xs)
mp.mp.dps = 60
xm = [mp.mpf(x) for x in xs]
c = sum(xm) / len(xm)
hs = [mp.mpf(1)] + [mp.mpf(0)] * 30
for x in xm:
    for k in range(1, 31):
        hs[k] += (x - c) * hs[k - 1]
ref = mp.e ** c * sum(hs[k] / mp.factorial(k + 150) for k in range(31))
mp.mp.dps = 40
report("8.2 contour q=150: no underflow to zero", abs(T / complex(ref) - 1) < 1e-12, f"{abs(T):.4e}")
E4 = [0.0, 1.0, 2.5, 4.0]
for tt in (50.0, -50.0):
    mid, th, G = L11["dd_expi_squaring"](E4, tt)
    val = (-1j * tt) ** 3 * np.exp(-1j * tt * mid) * th ** -3 * G[0, -1]
    ex = sum(mp.e ** (-1j * tt * e) / mp.fprod(e - f for f in E4 if f != e) for e in E4)
    report(f"11.1 real-time squaring at t={tt:g}", abs(val - complex(ex)) / (abs(tt) ** 3 / 6) < 1e-13)

# ---- 2. contour stopping rule (Listing 8.2): documented aliasing
f = lambda z: 1 + z ** 32
T = L08["dd_contour"](f, [0.0], R=1.0)
report("8.2 contour: f=1+z^32 aliases at N=16,32 (documented)", abs(T - 2) < 1e-12, f"{T:.3g}")
T = L08["dd_contour"](f, [0.0], R=1.0, N=64)
report("8.2 contour: with N=64 > 32 the value is exact", abs(T - 1) < 1e-14, f"{T:.3g}")

# ---- 3. Loewner matrix with a wide spectrum (Listing 10.1)
Lw = L10["loewner_exp"](np.array([-1000.0, 0.0]))
ref = (1 - math.exp(-1000)) / 1000
report("10.1 Loewner exp[-1000, 0] finite and accurate",
       np.isfinite(Lw).all() and abs(Lw[0, 1] / ref - 1) < 1e-14, f"{Lw[0, 1]:.6g}")
lam = np.array([-3.0, -3.0 + 1e-9, 0.5, 700.0])
Lw = L10["loewner_exp"](lam)
ok = True
for i in range(4):
    for j in range(4):
        a, b = mp.mpf(lam[i]), mp.mpf(lam[j])
        r = mp.e ** a if a == b else (mp.e ** a - mp.e ** b) / (a - b)
        ok &= abs(Lw[i, j] / r - 1) < 1e-13
report("10.1 Loewner: confluent, clustered and large eigenvalues", ok)

# ---- 4. walk sums: grouped convergence versus absolute convergence (Thm 10.8)
V = np.array([[0, 1, 1, 1], [1, 0, 1, -1], [1, 1, 0, 1], [1, -1, 1, 0]], float)
ok = abs(np.linalg.norm(V, 2) - math.sqrt(5)) < 1e-12
ok &= abs(max(np.linalg.eigvalsh(np.abs(V))) - 3) < 1e-12
c = 2.8                                       # f(z) = 1/(c - z), dd = c^-(q+1)
grouped = [abs(np.linalg.matrix_power(V, q)[0, 0]) / c ** (q + 1) for q in (40, 80, 120)]
absolute = [np.linalg.matrix_power(np.abs(V), q)[0, 0] / c ** (q + 1) for q in (40, 80, 120)]
ok &= grouped[-1] < 1e-5 and absolute[2] > absolute[1] > absolute[0] > 1
report("10.8 Neumann series converges, absolute walk sum diverges", ok,
       f"{grouped[-1]:.1e} vs {absolute[-1]:.1e}")

# ---- 5. Sambe cutoff needs K >= q max|m_r| (Cor. 11.17)
Om, t = 1.0, 0.3
X = np.array([[0, 1], [1, 0]], complex)


def sambe_first_order(K):
    """First-order term of <1|U(t)|0> for H(t) = 2 cos(2 Om t) X, from
    the Sambe space truncated to |k| <= K (harmonics m = +-2)."""
    ks = list(range(-K, K + 1))
    tot = 0
    for k in ks:                               # one event 0 -> 1, k: 0 -> +-2
        if k in (2, -2):
            # walk weight -i t * <1|X|0> * dd_{-it}[E_0 - 0, E_1 - k Om] with D = 0
            a, b = 0.0, -k * Om
            w = (np.exp(-1j * t * a) - np.exp(-1j * t * b)) / (a - b)
            tot += np.exp(-1j * k * t * Om) * w
    return tot


exact = -1j * 2 * math.sin(2 * Om * t) / (2 * Om)   # -i int_0^t 2cos(2 Om s) ds
report("11.17 Sambe: K=1 loses first order, K=2 reproduces it",
       sambe_first_order(1) == 0 and abs(sambe_first_order(2) - exact) < 1e-14,
       f"{exact:.6g}")

# ---- 6. PMR Hermiticity for a three-cycle, and the Pauli phase (Prop. 12.2, Ex. 12.3)
rng = np.random.default_rng(3)
A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
H = A + A.conj().T
P = np.roll(np.eye(3), 1, axis=0)             # cyclic shift
Pi = P.T


def d_of(Pm):                                  # d_P(z') = <z'|H|P^{-1} z'>
    Pinv = Pm.T
    return np.array([H[z, int(np.argmax(Pinv @ np.eye(3)[z]))] for z in range(3)])


DP, DPi = np.diag(d_of(P)), np.diag(d_of(Pi))
ok = np.allclose(DP.conj(), P @ DPi @ Pi) and not np.allclose(DP.conj(), Pi @ DPi @ P)
Hrec = sum(np.diag(d_of(M)) @ M for M in (np.eye(3), P, Pi))
ok &= np.allclose(Hrec, H)
report("12.2 PMR: D_P* = P D_{P^-1} P^-1 for a three-cycle", ok)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0])
report("12.3 Pauli phase: Y = (-i) Z X", np.allclose(Y, -1j * Z @ X))

# ---- 7. QMC with zero amplitudes (Listing 13.1)
E = np.zeros(4)
ops = [(3, np.array([-1.0, 0.0, 0.0, -1.0]))]    # flips both qubits; zero on {1, 2}
s = L13["PMRQMC"](E, ops, beta=1.0, seed=5)
zs = s.path(1, [0, 0])
ok = s.logamp(zs, [0, 0]) == -math.inf
try:
    for _ in range(3000):
        L13["pmr_move"](s)
        assert math.isfinite(s.logw(s.dd, s.path(s.z0, s.S), s.S))
except Exception as e:                         # pragma: no cover
    ok = False
    print("   ", repr(e))
report("13.1 QMC: zero-amplitude proposals rejected, chain stays in support", ok)

# ---- 8. thermal domination needs an absolute value (Section 4.5)
tau, nodes = 1.0, [0.0, 0.0]                   # q = 1: dd_{-tau}[0,0] = -tau
w = -tau * math.exp(0)
report("4.5 signed thermal weight is negative for odd q", w < 0 and abs(w) == 1)

# ---- 9. no exact complex mean value theorem (Theorem 3.2)
d = (mp.e ** (1j * 2 * mp.pi) - 1) / (2 * mp.pi)
report("3.2 exp(iz)[0, 2pi] = 0 while |f'| = 1 on the hull", abs(d) < 1e-30)

# ---- 10. gap ratios at finite temperature (Section 13.6)
mp.mp.dps = 60
En = [0, 10, 11, 12]
Oel = {(0, 1): mp.e ** -260, (1, 2): 1, (1, 3): 1}
Oel.update({(j, i): v for (i, j), v in list(Oel.items())})


def C(tau_, beta):
    Zp = sum(mp.e ** (-beta * e) for e in En)
    return sum(mp.e ** (-beta * En[m]) * mp.e ** (-tau_ * (En[n] - En[m])) * v ** 2
               for (m, n), v in Oel.items()) / Zp


ok = True
for beta in (40, 50):
    M = [mp.quad(lambda x: x ** k * C(x, beta), [0, 1, 5, beta / 2]) for k in range(5)]
    R = [(k + 1) * M[k] / M[k + 1] for k in range(4)]
    ok &= all(R[k] > R[k + 1] for k in range(3)) and R[0] < 1.21 and R[-1] > 1
report("13.6 monotone, stable gap ratios far below the gap 10", ok)



# =====================================================================
# Cases from the external review of December 2026
# =====================================================================
# ---- review of December 2026: ch01-05
def case_ch05_asymptotics_needs_bounded_variance():
    """Thm 5.18 does not extend to variance ~ n^2: n=99, 50 nodes at +99 and 50 at -99."""
    import mpmath as mp
    with mp.workdps(30):
        n = 99; h = mp.mpf(n + 1) / 2
        mgf = mp.quad(lambda b: mp.exp((h - 1) * mp.log(b * (1 - b)) + n * (2 * b - 1) - mp.log(mp.beta(h, h))),
                      [0, 0.5, 0.7, 0.85, 1])
        val = mp.log(mgf)
    ok = abs(val - mp.mpf("36.96546")) < 5e-6 and abs(n * n / (2 * n) - 49.5) < 1e-12
    return ok, f"log(n! e^[x]) = {mp.nstr(val, 10)} vs sigma^2/(2n) = 49.5"


def case_ch02_error_is_coefficient_times_omega():
    """f = t^2, nodes 0,1, x = 3: f[0,1,3] = 1 but the error is 6 = 1 * omega(3)."""
    f = lambda t: t * t
    c01 = (f(1) - f(0)) / 1; c13 = (f(3) - f(1)) / 2; coef = (c13 - c01) / 3
    err = f(3) - (f(0) + c01 * 3)
    return coef == 1 and err == 6 == coef * 3 * 2, f"coef={coef}, err={err}"


def case_ch04_potential_limit_fails_on_interval():
    """Chebyshev points, q even: omega(0) = 0 while exp(-U(0)) = 1/2; off the interval the limit holds."""
    import numpy as np
    q = 200
    x = np.cos((2 * np.arange(q + 1) + 1) * np.pi / (2 * q + 2))
    off = float(np.exp(np.mean(np.log(np.abs(2.0 - x)))))
    on0 = float(np.min(np.abs(x)))                  # a root at 0 (up to rounding)
    ok = abs(off - (2 + np.sqrt(3)) / 2) < 1e-10 and on0 < 1e-15
    return ok, f"|omega(2)|^(1/(q+1)) = {off:.12f}, min|x_j| = {on0:.1e}"


# ---- review of December 2026: ch06-09
import math


from fractions import Fraction


from pathlib import Path


import mpmath as mp


import numpy as np


def case_taylor_tiny_spread():
    """9.1: x = (0, 1e-200) used to return nan/inf; log exp[x] = s/2 + O(s^2)."""
    L09 = listings("ch09_checks.py")
    vals = [(s, L09["dd_exp_taylor"]([0.0, s])) for s in (1e-200, 1e-50, 1e-10)]
    ok = all(math.isfinite(v) and abs(v - s / 2) <= s * s + 1e-15 * s for s, v in vals)
    ok &= L09["dd_exp_taylor"]([3.0] * 8) == 3.0 - math.lgamma(8)   # exact confluence
    return ok, " ".join(f"{v:.3e}" for _, v in vals)


def case_squaring_scale_inside():
    """9.2: x = (0, 1000 x 400) overflowed at entry (1, 257) when scaling
    after the square; scaling first gives finite, accurate entries."""
    L09 = listings("ch09_checks.py")
    mid, th, G = L09["dd_exp_squaring"]([0.0] + [1000.0] * 400)
    with mp.workdps(40):
        v = mp.e**mid * mp.mpf(th)**-256 * mp.mpf(G[1, 257])
        err = abs(v / (mp.e**1000 / mp.factorial(256)) - 1)
    try:
        L09["dd_exp_squaring"]([0.0] + [1000.0] * 500)      # s/2 + theta = 756
        raised = False
    except OverflowError:
        raised = True
    return bool(np.isfinite(G).all() and err < 1e-12 and raised), f"{float(err):.1e}"


def case_enclosure_zero_value():
    """8.4: cos[-0.3, 0.3] = 0 looped forever; now raises at maxprec,
    and atol gives a certified enclosure of zero."""
    L08 = listings("ch08_checks.py")
    iv = L08["iv"]
    try:
        L08["dd_enclosure"](iv.cos, [-0.3, 0.3])
        raised = False
    except RuntimeError:
        raised = True
    F = L08["dd_enclosure"](iv.cos, [-0.3, 0.3], atol=1e-20)
    return bool(raised and F.a <= 0 <= F.b), f"width {float(F.delta.b):.1e}"


def case_contour_alias_documented():
    """8.2 (documented limitation): 1 + z^32 at 0 with R = 1 stops at 2."""
    L08 = listings("ch08_checks.py")
    T16 = L08["dd_contour"](lambda z: 1 + z**32, [0.0], R=1.0)
    T64 = L08["dd_contour"](lambda z: 1 + z**32, [0.0], R=1.0, N=64)
    return bool(abs(T16 - 2) < 1e-14 and abs(T64 - 1) < 1e-14), f"{T16.real:.3f} {T64.real:.3f}"


def case_node_condition_zero_limit():
    """7.2: kappa_abs = 2/|h| for (t-1)^2 at (1, 1+h): not bounded as nodes coalesce."""
    h = Fraction(1, 10**6)
    F = ((h)**2 - 0) / h
    d0, d1 = F / h, (2 * h - F) / h
    return bool(d0 == d1 == 1 and (d0 + d1) / F == 2 / h), str((d0 + d1) / F)


# ---- review of December 2026: ch10-12
import math


import numpy as np


def case_expi_local_offsets():
    """Listing 11.1 must centre local offsets E - E_min, not the computed
    midpoint: for E = (2^53, 2^53 + 2), t = 1 the midpoint rounds to 2^53
    and the scaled nodes would have moduli 0 and 1 (outside the disc of
    radius 1/2).  The weight must also match the exact value."""
    E = [2.0**53, 2.0**53 + 2]
    mid = (max(E) + min(E)) / 2
    e0, th, G = L11["dd_expi_squaring"](E, 1.0)       # noqa: F821
    val = (-1j / th) * np.exp(-1j * e0) * G[0, 1]
    # exact: (e^{-i(e0+2)} - e^{-i e0}) / 2 = e^{-i e0} (e^{-2i} - 1) / 2
    ref = np.exp(-1j * e0) * (np.exp(-2j) - 1) / 2
    ok = mid == 2.0**53 and e0 == 2.0**53 and abs(val - ref) < 1e-15
    return ok, f"mid={mid!r} err={abs(val - ref):.1e}"


def case_envelope_bound_needs_representation():
    """Thm 12.18 / Thm 10.9: a smooth f vanishing on I = [-1/2, 1/2] has all
    B_q(f; I) = 0, but f(X) = I for the Pauli flip X (D_0 = 0, V = X)."""
    def f(x):
        x = np.asarray(x, float)
        out = np.zeros_like(x)
        m = np.abs(x) > 0.5
        out[m] = np.exp(4 / 3 - 1 / (x[m]**2 - 0.25))
        return out
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    lam, Q = np.linalg.eigh(X)
    fX = Q @ np.diag(f(lam)) @ Q.T
    ok = np.all(f(np.linspace(-0.5, 0.5, 2001)) == 0) and np.allclose(fX, np.eye(2), atol=1e-15)
    return ok, f"f(X) = {np.round(fX, 15).tolist()}"


def case_matsubara_identity_check():
    """Ch12 notation: at A = B = I, C^u(0) = beta Z, G(0) = beta, chi = 0."""
    rng = np.random.default_rng(3)
    M = rng.standard_normal((4, 4)); H = (M + M.T) / 2
    b = 1.3
    E = np.linalg.eigvalsh(H)
    Z = np.exp(-b * E).sum()
    Cu = sum(b * np.exp(-b * e) for e in E)          # -sum_n e^{-b}[E_n, E_n]
    G = Cu / Z
    chi = G - b
    ok = abs(Cu - b * Z) < 1e-12 * Z and abs(G - b) < 1e-14 and abs(chi) < 1e-14
    return ok, f"Cu/(bZ)={Cu / (b * Z):.15f}"


# ---- review of December 2026: ch13
def case_fidsus_regrouped():
    """Ch13 (13.9): sum_k J_k cut by cut (13.8) equals the regrouped
    quadratic-count form, at 50 digits, with repeated energies; and the
    regrouped form is all one sign."""
    import random
    import mpmath as mp

    def D(L, c):                         # e^{-c}[L], Opitz matrix, confluent-safe
        n = len(L)
        Zm = mp.zeros(n)
        for i in range(n):
            Zm[i, i] = -c * L[i]
            if i + 1 < n:
                Zm[i, i + 1] = -c
        return mp.expm(Zm)[0, n - 1]

    rr = random.Random(11)
    worst, signs_ok = mp.mpf(0), True
    with mp.workdps(50):
        for t in range(12):
            q = rr.randint(2, 7)
            x = [mp.mpf(rr.choice([0, 1, 2.5]) if t % 2 else rr.uniform(-2, 2)) for _ in range(q)]
            x.append(x[0])
            b = mp.mpf(rr.uniform(0.3, 6))
            h = b / 2
            cut = mp.fsum(D(x[k + 1:][:r + 1], h) * mp.fsum(D(x[k + 1:][r:] + x[1:k + 1] + [m], h)
                                                            for m in x[1:k + 1])
                          for k in range(1, q) for r in range(q - k))
            terms = [D(x[j:], h) * (j - m) * D(x[1:j + 1] + [x[m]], h)
                     for j in range(2, q + 1) for m in range(1, j)]
            W = D(x, b)
            signs_ok &= all(tt * W >= 0 for tt in terms)
            worst = max(worst, abs(cut - mp.fsum(terms)) / abs(cut))
    ok = signs_ok and worst < mp.mpf(10)**-45
    return ok, f"max rel diff {mp.nstr(worst, 2)}, signs ok {signs_ok}"


# ---- review of December 2026: ch14-15
import math


import numpy as np


def case_winding_tower_complex_activity():
    """Listing 15.2 must keep the imaginary part: q=3, E=0, beta=1, A=i."""
    P = np.poly([0.0, 0.0, 0.0]).astype(complex)
    P[-1] -= 1j
    lam = np.roots(P)
    om = np.exp(-lam).sum() - 3.0
    ref = complex(-0.0041666604036400, -0.4999917328065270)
    ok = abs(om - ref) < 1e-12
    return ok, f"Omega = {om:.10f}"


def case_loop_expansion_branch():
    """Thm 15.9: series = continued log, which differs from the principal log."""
    z = 1 + 1j
    V = np.kron(np.eye(8), np.array([[0, 1], [1, 0]], complex))
    tr = -sum(np.trace(np.linalg.matrix_power(V / z, L)) / L for L in range(1, 300))
    pl = np.log(np.linalg.det(z * np.eye(16) - V) / z**16)
    ok = abs(tr - pl - 2j * math.pi) < 1e-12
    return ok, f"series - principal log = {tr - pl:.3g}"


def case_oaa_step_error():
    """Cor 14.5 circuit: one OAA round on a block A/2 with ||A-U|| <= eta
    gives an isometry within 5 eta/2 of |0>U (eta <= 1/10)."""
    import scipy.linalg as sl
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(50):
        n = 3
        G = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        U = sl.expm(-1j * (G + G.conj().T) / 2)
        eta = rng.uniform(1e-3, 0.1)
        E = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        A = U + eta * E / np.linalg.norm(E, 2)
        S1 = sl.sqrtm(np.eye(n) - A @ A.conj().T / 4)
        S2 = sl.sqrtm(np.eye(n) - A.conj().T @ A / 4)
        W = np.block([[A / 2, S1], [S2, -A.conj().T / 2]])
        R = np.diag([1.0] * n + [-1.0] * n)
        Wa = -W @ R @ W.conj().T @ R @ W
        err = np.linalg.norm(Wa[:, :n] - np.vstack([U, np.zeros((n, n))]), 2)
        worst = max(worst, err / eta)
    return worst <= 2.5, f"max error/eta = {worst:.2f}"


def case_lindblad_complex_jump_node():
    """Prop 15.1: H=0, L=diag(1,i) gives lambda_01 = -1-i (not an energy difference)."""
    L = np.diag([1, 1j])
    rho = np.array([[0, 1], [0, 0]], complex)
    out = L @ rho @ L.conj().T - 0.5 * (L.conj().T @ L @ rho + rho @ L.conj().T @ L)
    return abs(out[0, 1] - (-1 - 1j)) < 1e-15, f"{out[0, 1]}"


for _case in (case_ch05_asymptotics_needs_bounded_variance, case_ch02_error_is_coefficient_times_omega, case_ch04_potential_limit_fails_on_interval, case_taylor_tiny_spread, case_squaring_scale_inside, case_enclosure_zero_value, case_contour_alias_documented, case_node_condition_zero_limit, case_expi_local_offsets, case_envelope_bound_needs_representation, case_matsubara_identity_check, case_fidsus_regrouped, case_winding_tower_complex_activity, case_loop_expansion_branch, case_oaa_step_error, case_lindblad_complex_jump_node):
    try:
        _ok, _info = _case()
    except Exception as _e:
        _ok, _info = False, f"error: {_e!r}"
    report(_case.__doc__.strip().splitlines()[0][:64] if _case.__doc__ else _case.__name__, _ok, _info)

print()
print(f"{sum(RESULTS)}/{len(RESULTS)} checks passed")
