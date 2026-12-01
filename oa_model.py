from collections.abc import Callable

import numpy as np
import scipy.fft as spfft
from numpy.fft import fft, ifft
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import fsolve


def wrap_angle(theta):
    """Wrap to (-\\pi, \\pi]``."""
    return np.angle(np.exp(1j * theta))


def cosine_kernel(A: float, N: int) -> np.ndarray:
    x = np.linspace(-np.pi, np.pi, N, endpoint=False)
    return (1 + A * np.cos(x)) / N


def fractional_roll(field: np.ndarray, shift: float) -> np.ndarray:
    """Translate a periodic field by a real number along the ring."""
    N = field.shape[-1]
    kfreq = np.fft.fftfreq(N, d=1.0 / N)
    return ifft(fft(field) * np.exp(-1j * kfreq * shift))


def cosine_kernel_fft(A: float, N: int) -> np.ndarray:
    return fft(np.fft.ifftshift(cosine_kernel(A, N)))


def random_initial_phases(N: int, seed: int = 1349) -> np.ndarray:
    x = np.linspace(-np.pi, np.pi, N, endpoint=False)
    noise = np.random.RandomState(seed).random_sample(N)
    return 6.0 * np.exp(-0.76 * x**2) * (noise - 0.5)


def kuramoto_kernel(
    omega: np.ndarray, alpha: float, kernel_fft: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    cis_neg_alpha = np.exp(-1j * alpha)

    def f(theta):
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        u = cos_t + 1j * sin_t
        Z = spfft.ifft(spfft.fft(u) * kernel_fft)
        pair = np.imag(Z * np.conj(u) * cis_neg_alpha)
        return omega + pair

    return f


def integrate_oa(
    z0: np.ndarray,
    kernel_fft: np.ndarray,
    beta: float,
    D: float,
    t_span: tuple[float, float],
    t_eval: ArrayLike,
    Omega: float,
    control: Callable[[float, np.ndarray], np.ndarray] | None = None,
    rtol: float = 1e-7,
    atol: float = 1e-10,
    method: str = "RK45",
) -> tuple[np.ndarray, np.ndarray]:
    N = z0.shape[0]

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        z = y[:N] + 1j * y[N:]
        dz = oa_rhs(z, kernel_fft, beta, D, Omega)
        if control is not None:
            dz = dz - 1j * control(t, z) * z
        return np.concatenate([np.real(dz), np.imag(dz)])

    y0 = np.concatenate([np.real(z0), np.imag(z0)])
    sol = solve_ivp(rhs, t_span, y0, t_eval=t_eval, method=method, rtol=rtol, atol=atol)
    Z = sol.y[:N].T + 1j * sol.y[N:].T
    return sol.t, Z


def ring_mean_field(theta: np.ndarray, kernel_fft: np.ndarray) -> np.ndarray:
    return ifft(fft(np.exp(-1j * theta)) * kernel_fft)


def position_from_field(field: np.ndarray, x: np.ndarray) -> np.ndarray:
    r = np.abs(field)
    w = 1.0 - r
    return np.angle(np.sum(w * np.exp(1j * x), axis=-1))


def de_phase_solution(theta: np.ndarray) -> np.ndarray:
    """Phases relative to the global order parameter (rotating coordinate system), wrapped to [0, 2pi)."""
    Z = np.exp(1j * theta).mean(axis=1)
    psi = np.unwrap(np.angle(Z))
    theta_unwrap = np.unwrap(theta, axis=0)
    theta_detr = theta_unwrap - psi[:, None]
    return theta_detr % (2 * np.pi)


def oa_rhs(
    z: np.ndarray, kernel_fft: np.ndarray, beta: float, D: float, Omega: float = 0.0
) -> np.ndarray:
    """Right-hand side of the OA field equation."""
    W = ifft(fft(z) * kernel_fft)
    return (1j * Omega - D) * z + 0.5j * (
        W * np.exp(-1j * beta) + np.conj(W) * np.exp(1j * beta) * z**2
    )


def find_stationary_chimera(
    A: float,
    beta: float,
    D: float,
    N: int,
    x: np.ndarray,
    w0_guess: complex = 0.6 + 0.0j,
    w1_guess: complex = 0.2 + 0.1j,
    Omega_guess: float = -0.72,
) -> tuple[np.ndarray, float, float, complex, float]:
    r"""Stationary chimera of the OA equation from Laing's paper
    the initial guesses for w_0, w_1 were taken from Strogatz's paper.

    Forward integration does not find this state: it is stationary only in a frame
    rotating at an unknown \\Omega. For the cosine kernel the
    mean field is W(x) = w_0 + w_1 \\cosx and \\Im w_0 = 0 , and each z(x) is the root

    z(x) = [(D - i \\Omega) - \\sqrt((D - i \Omega)^2 + |W|^2)] / (i \\conj(W) e^{i \\beta}).
    """
    cosx = np.cos(x)

    def z_of_W(W, Omega):
        s = D - 1j * Omega
        disc = np.sqrt(s**2 + np.abs(W) ** 2)
        return (s - disc) / (1j * np.conj(W) * np.exp(1j * beta))

    def residual(p):
        w0 = p[0]
        w1 = p[1] + 1j * p[2]
        Omega = p[3]
        W = w0 + w1 * cosx
        z = z_of_W(W, Omega)
        w0_new = np.sum(z) / N
        w1_new = A * np.sum(z * cosx) / N
        w0_diff = w0_new - w0
        w1_diff = w1_new - w1

        return [
            w0_diff.real,
            w1_diff.real,
            w1_diff.imag,
            w0_new.imag,
        ]

    p0 = [np.real(w0_guess), np.real(w1_guess), np.imag(w1_guess), Omega_guess]
    sol, _, ier, msg = fsolve(residual, p0, full_output=True)
    if ier != 1:
        raise RuntimeError(f"fsolve failed: ier={ier} msg={msg}")
    w0 = sol[0]
    w1 = sol[1] + 1j * sol[2]
    Omega = sol[3]
    W = w0 + w1 * cosx
    z = z_of_W(W, Omega)
    return z, Omega, w0, w1, float(np.max(np.abs(residual(sol))))


def spectral_derivative(field: np.ndarray, L, N) -> np.ndarray:
    N = field.shape[0]
    kfreq = L * np.fft.fftfreq(N, d=L / N)
    return ifft(1j * kfreq * fft(field))


def drift_zeros(phis: np.ndarray, v: np.ndarray) -> list[tuple[float, bool]]:
    """Zeros of the gamma function"""
    end = phis[0] + 2 * np.pi
    spline = CubicSpline(np.append(phis, end), np.append(v, v[0]), bc_type="periodic")
    roots = spline.roots(extrapolate=False)
    roots = roots[np.diff(roots, append=roots[:1] + 2 * np.pi) > 1e-9]
    return [
        (float(wrap_angle(r)), bool(s < 0)) for r, s in zip(roots, spline(roots, 1))
    ]


def inner_product(a: np.ndarray, b: np.ndarray, dx: float) -> float:
    """Inner product ``<a, b> = Re sum conj(a) b dx``."""
    return float(np.real(np.sum(np.conj(a) * b)) * dx)


def cosine_kernel_dense_matrix(A: float, N: int) -> np.ndarray:
    r"""Convolution with the cosine kernel N x N matrix."""
    x = np.linspace(-np.pi, np.pi, N, endpoint=False)
    return (1 + A * np.cos(x[:, None] - x[None, :])) / N


def _cmul(m) -> np.ndarray:
    """Real 2N x 2N block multiplied by \\eta."""
    mr, mi = np.diag(m.real), np.diag(m.imag)
    return np.block([[mr, -mi], [mi, mr]])


def _cconj(N: int) -> np.ndarray:
    """Real 2N x 2N block of complx conjugation."""
    return np.block([[np.eye(N), np.zeros((N, N))], [np.zeros((N, N)), -np.eye(N)]])


def _blk(G: np.ndarray) -> np.ndarray:
    Z = np.zeros_like(G)
    return np.block([[G, Z], [Z, G]])


def analytic_jacobian(
    z: np.ndarray, G: np.ndarray, beta: float, D: float, Omega: float
) -> np.ndarray:
    N = z.shape[0]
    W = G @ z
    Jx = (1j * Omega - D) + 1j * np.exp(1j * beta) * np.conj(W) * z
    c2 = 0.5j * np.exp(-1j * beta) * np.ones(N)
    c3 = 0.5j * np.exp(1j * beta) * z**2
    GG = _blk(G)
    return _cmul(Jx) + _cmul(c2) @ GG + _cmul(c3) @ _cconj(N) @ GG


def analytic_adjoint(
    z: np.ndarray, G: np.ndarray, beta: float, D: float, Omega: float
) -> np.ndarray:
    r"""Real 2N x 2N matrix of the adjoint operator:

    L^dag xi = conj(J) xi - (i/2) e^{i beta} G*xi + (i/2) e^{i beta} G*(z^2 conj(xi)).
    """
    N = z.shape[0]
    W = G @ z
    Jx = (1j * Omega - D) + 1j * np.exp(1j * beta) * np.conj(W) * z
    c2 = -0.5j * np.exp(1j * beta) * np.ones(N)
    c3 = 0.5j * np.exp(1j * beta) * z**2
    GG = _blk(G)
    return _cmul(np.conj(Jx)) + GG @ _cmul(c2) + GG @ _cmul(c3) @ _cconj(N)


def _to_complex(y: np.ndarray) -> np.ndarray:
    N = y.shape[0] // 2
    return y[:N] + 1j * y[N:]


def calculate_v_w(z: np.ndarray, L: float, N: int) -> tuple[np.ndarray, np.ndarray]:
    v = -spectral_derivative(z, L, N)
    w = 1j * z
    return v, w


def position_response(
    Jdag: np.ndarray, J: np.ndarray, v: np.ndarray, w: np.ndarray, dx: float
):
    r"""Postiion and phase sensitivities Q, R of the stationary chimera.

    # Jdag's two zero eigenvectors calced with SVD

    # Fix Q, R by biorthogonality with the tangent vectors
       v = -z' (translation) and w = i z (rotation):
        <Q, v> = 1, <Q, w> = 0,   <R, v> = 0, <R, w> = 1
    """

    _, _, Vh = np.linalg.svd(Jdag)
    u1 = _to_complex(Vh[-1])
    u2 = _to_complex(Vh[-2])

    P2 = np.array(
        [
            [inner_product(u1, v, dx), inner_product(u1, w, dx)],
            [inner_product(u2, v, dx), inner_product(u2, w, dx)],
        ]
    )
    a = np.linalg.solve(P2.T, [1.0, 0.0])
    Q = a[0] * u1 + a[1] * u2
    b = np.linalg.solve(P2.T, [0.0, 1.0])
    R = b[0] * u1 + b[1] * u2

    eigs = np.linalg.eigvals(J)
    eigs = eigs[np.argsort(-np.real(eigs))]

    return Q, R, eigs
