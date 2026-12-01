"""Closed-form cross-model alignment (Plato's Key & Plato's Imprint) and geometry diagnostics.

Implements:
  1. Centered Orthogonal Procrustes + global Frobenius scale (Plato's Key).
  2. Spectrally Whitened Procrustes with scale-invariant damping (Plato's Imprint).
  3. Shuffled-anchor and random-orthogonal negative controls.
  4. Geometry diagnostics: Participation Ratio (effective rank), Linear CKA, and mutual kNN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _svd(mat: np.ndarray, compute_uv: bool = True):
    """Thin SVD using CUDA float32 for large LLM matrices (>=256) and CPU float64 for small ones."""
    if torch is not None and torch.cuda.is_available() and min(mat.shape) >= 256:
        t = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32)).cuda()
        if not compute_uv:
            s = torch.linalg.svdvals(t)
            return s.cpu().numpy().astype(np.float64)
        u, s, vt = torch.linalg.svd(t, full_matrices=False)
        return (
            u.cpu().numpy().astype(np.float64),
            s.cpu().numpy().astype(np.float64),
            vt.cpu().numpy().astype(np.float64),
        )
    return np.linalg.svd(mat, full_matrices=False, compute_uv=compute_uv)


@dataclass(frozen=True)
class AlignmentMap:
    """Closed-form linear map h_hat_dst = mu_dst + (h_src - mu_src) @ matrix."""

    mu_src: np.ndarray  # [d_src]
    mu_dst: np.ndarray  # [d_dst]
    matrix: np.ndarray  # [d_src, d_dst]
    scale: float
    method: str
    alpha: float = 0.0
    gamma: float = 0.0
    rank: int | None = None

    def map_states(self, h_src: np.ndarray) -> np.ndarray:
        """Map hidden states [N, d_src] from source space into destination space."""
        x = np.asarray(h_src, dtype=np.float64)
        return self.mu_dst + (x - self.mu_src) @ self.matrix

    def map_direction(self, v_src: np.ndarray) -> np.ndarray:
        """Map a difference/steering direction [d_src] from source into destination space.

        Because v_src = mu_src^+ - mu_src^-, the global center mu_src cancels out.
        """
        v = np.asarray(v_src, dtype=np.float64)
        return v @ self.matrix


def _center(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x64 = np.asarray(x, dtype=np.float64)
    mu = x64.mean(axis=0)
    return x64 - mu, mu


def fit_orthogonal_procrustes(
    x_a: np.ndarray,
    x_b: np.ndarray,
    rank: int | None = None,
) -> AlignmentMap:
    """Fit Plato's Key: centered orthogonal Procrustes rotation + global Frobenius scale.

    Supports both equal and unequal hidden dimensions (d_a != d_b) via thin SVD.
    Optional `rank` projects each cloud onto its top-r principal components first.
    """
    xc, mu_a = _center(x_a)
    yc, mu_b = _center(x_b)

    if rank is not None:
        return fit_whitened_procrustes(x_a, x_b, alpha=0.0, gamma=0.0, rank=rank)

    # Cross-covariance X_c^T Y_c = U Sigma V^T -> R = U V^T
    cross = xc.T @ yc
    u, _, vt = _svd(cross)
    r = u @ vt

    norm_a = float(np.linalg.norm(xc, ord="fro"))
    norm_b = float(np.linalg.norm(yc, ord="fro"))
    scale = (norm_b / norm_a) if norm_a > 1e-12 else 1.0

    return AlignmentMap(
        mu_src=mu_a,
        mu_dst=mu_b,
        matrix=scale * r,
        scale=scale,
        method="orthogonal_procrustes",
        alpha=0.0,
        gamma=0.0,
        rank=None,
    )


def fit_whitened_procrustes(
    x_a: np.ndarray,
    x_b: np.ndarray,
    alpha: float = 0.5,
    gamma: float = 1e-2,
    rank: int | None = None,
) -> AlignmentMap:
    """Fit Plato's Imprint Spectrally Whitened Procrustes map.

    Equation 02 of Vernij (2026):
      X_c = U_A Sigma_A V_A^T,   Y_c = U_B Sigma_B V_B^T
      X_tilde = X_c V_A (Sigma_A^2 + gamma_A I)^(-alpha/2)
      Y_tilde = Y_c V_B (Sigma_B^2 + gamma_B I)^(-alpha/2)
      R = U V^T from SVD(X_tilde^T Y_tilde)
      M = s * V_A (Sigma_A^2 + gamma_A I)^(-alpha/2) R (Sigma_B^2 + gamma_B I)^(+alpha/2) V_B^T

    Notice that setting alpha=0 and full rank reduces cleanly to vanilla orthogonal Procrustes
    within the shared empirical span of the anchors.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0, got {gamma}.")

    xc, mu_a = _center(x_a)
    yc, mu_b = _center(x_b)

    _, sa, vta = _svd(xc)
    _, sb, vtb = _svd(yc)

    # Centered matrix of N rows has rank at most N - 1 (drop the exact-zero N-th singular value)
    max_r = max(1, min(xc.shape[0] - 1, len(sa), len(sb)))
    r = max_r if rank is None else min(rank, max_r)

    sa = sa[:r]
    sb = sb[:r]
    va = vta[:r].T  # [d_a, r]
    vb = vtb[:r].T  # [d_b, r]

    sa2 = sa ** 2
    sb2 = sb ** 2
    gamma_a = gamma * float(np.mean(sa2)) if len(sa2) > 0 else 0.0
    gamma_b = gamma * float(np.mean(sb2)) if len(sb2) > 0 else 0.0

    # Avoid 0**(-alpha/2) if degenerate singular values exist
    inv_a = np.where(sa2 + gamma_a > 1e-18, (sa2 + gamma_a) ** (-0.5 * alpha), 0.0)
    inv_b = np.where(sb2 + gamma_b > 1e-18, (sb2 + gamma_b) ** (-0.5 * alpha), 0.0)
    fwd_b = (sb2 + gamma_b) ** (0.5 * alpha)

    x_tilde = (xc @ va) * inv_a[None, :]  # [N, r]
    y_tilde = (yc @ vb) * inv_b[None, :]  # [N, r]

    u, _, vt = _svd(x_tilde.T @ y_tilde)
    rot = u @ vt  # [r, r]

    # Unscaled map M0 = V_A diag(inv_a) R diag(fwd_b) V_B^T
    m0 = (va * inv_a[None, :]) @ rot @ (fwd_b[:, None] * vb.T)

    # Global Frobenius radius match on centered training clouds
    mapped_norm = float(np.linalg.norm(xc @ m0, ord="fro"))
    target_norm = float(np.linalg.norm(yc, ord="fro"))
    scale = (target_norm / mapped_norm) if mapped_norm > 1e-12 else 1.0

    return AlignmentMap(
        mu_src=mu_a,
        mu_dst=mu_b,
        matrix=scale * m0,
        scale=scale,
        method="whitened_procrustes" if alpha > 0 else "pca_procrustes",
        alpha=alpha,
        gamma=gamma,
        rank=rank,
    )


def fit_shuffled_control(
    x_a: np.ndarray,
    x_b: np.ndarray,
    alpha: float = 0.0,
    gamma: float = 1e-2,
    rank: int | None = None,
    seed: int = 123,
) -> AlignmentMap:
    """Negative control: fit the exact same map after breaking anchor correspondence."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x_b))
    if alpha > 0.0 or rank is not None:
        amap = fit_whitened_procrustes(x_a, x_b[perm], alpha=alpha, gamma=gamma, rank=rank)
    else:
        amap = fit_orthogonal_procrustes(x_a, x_b[perm])
    return AlignmentMap(
        mu_src=amap.mu_src,
        mu_dst=amap.mu_dst,
        matrix=amap.matrix,
        scale=amap.scale,
        method=f"shuffled_{amap.method}",
        alpha=amap.alpha,
        gamma=amap.gamma,
        rank=amap.rank,
    )


def fit_shuffled_controls_batch(
    x_a: np.ndarray,
    x_b: np.ndarray,
    seeds: Sequence[int],
    alpha: float = 0.0,
    gamma: float = 1e-2,
    rank: int | None = None,
) -> list[AlignmentMap]:
    """Fit many shuffled-anchor controls while reusing the invariant SVDs of X_c and Y_c."""
    xc, mu_a = _center(x_a)
    yc, mu_b = _center(x_b)
    norm_a = float(np.linalg.norm(xc, ord="fro"))
    norm_b = float(np.linalg.norm(yc, ord="fro"))
    use_gpu = torch is not None and torch.cuda.is_available() and min(xc.shape[1], yc.shape[1]) >= 256

    if alpha == 0.0 and rank is None:
        scale = (norm_b / norm_a) if norm_a > 1e-12 else 1.0
        maps: list[AlignmentMap] = []
        if use_gpu:
            txc_t = torch.from_numpy(np.ascontiguousarray(xc.T, dtype=np.float32)).cuda()
            tyc = torch.from_numpy(np.ascontiguousarray(yc, dtype=np.float32)).cuda()
            for s in seeds:
                rng = np.random.default_rng(s)
                perm = torch.from_numpy(rng.permutation(len(yc))).cuda()
                u, _, vt = torch.linalg.svd(txc_t @ tyc[perm], full_matrices=False)
                mat = (scale * (u @ vt)).cpu().numpy().astype(np.float64)
                maps.append(
                    AlignmentMap(
                        mu_src=mu_a,
                        mu_dst=mu_b,
                        matrix=mat,
                        scale=scale,
                        method="shuffled_orthogonal_procrustes",
                        alpha=0.0,
                        gamma=0.0,
                        rank=None,
                    )
                )
            return maps

        for s in seeds:
            rng = np.random.default_rng(s)
            perm = rng.permutation(len(yc))
            u, _, vt = _svd(xc.T @ yc[perm])
            maps.append(
                AlignmentMap(
                    mu_src=mu_a,
                    mu_dst=mu_b,
                    matrix=scale * (u @ vt),
                    scale=scale,
                    method="shuffled_orthogonal_procrustes",
                    alpha=0.0,
                    gamma=0.0,
                    rank=None,
                )
            )
        return maps

    # Precompute the SVDs of xc and yc ONCE (row-shuffling yc leaves sb, vb invariant!)
    _, sa, vta = _svd(xc)
    _, sb, vtb = _svd(yc)
    max_r = max(1, min(xc.shape[0] - 1, len(sa), len(sb)))
    r = max_r if rank is None else min(rank, max_r)

    sa, sb = sa[:r], sb[:r]
    va, vb = vta[:r].T, vtb[:r].T
    sa2, sb2 = sa ** 2, sb ** 2
    gamma_a = gamma * float(np.mean(sa2)) if len(sa2) > 0 else 0.0
    gamma_b = gamma * float(np.mean(sb2)) if len(sb2) > 0 else 0.0

    inv_a = np.where(sa2 + gamma_a > 1e-18, (sa2 + gamma_a) ** (-0.5 * alpha), 0.0)
    inv_b = np.where(sb2 + gamma_b > 1e-18, (sb2 + gamma_b) ** (-0.5 * alpha), 0.0)
    fwd_b = (sb2 + gamma_b) ** (0.5 * alpha)

    x_tilde = (xc @ va) * inv_a[None, :]
    y_tilde = (yc @ vb) * inv_b[None, :]
    left_mat = va * inv_a[None, :]
    right_mat = fwd_b[:, None] * vb.T
    xc_left = xc @ left_mat
    method_name = "shuffled_whitened_procrustes" if alpha > 0 else "shuffled_pca_procrustes"

    maps = []
    if use_gpu:
        tx_t = torch.from_numpy(np.ascontiguousarray(x_tilde.T, dtype=np.float32)).cuda()
        ty = torch.from_numpy(np.ascontiguousarray(y_tilde, dtype=np.float32)).cuda()
        t_left = torch.from_numpy(np.ascontiguousarray(left_mat, dtype=np.float32)).cuda()
        t_right = torch.from_numpy(np.ascontiguousarray(right_mat, dtype=np.float32)).cuda()
        t_xcl = torch.from_numpy(np.ascontiguousarray(xc_left, dtype=np.float32)).cuda()
        t_fwdb = torch.from_numpy(np.ascontiguousarray(fwd_b, dtype=np.float32)).cuda()
        for s in seeds:
            rng = np.random.default_rng(s)
            perm = torch.from_numpy(rng.permutation(len(y_tilde))).cuda()
            u, _, vt = torch.linalg.svd(tx_t @ ty[perm], full_matrices=False)
            rot = u @ vt
            mapped_norm = float(torch.linalg.norm((t_xcl @ rot) * t_fwdb.unsqueeze(0), ord="fro").item())
            scale = (norm_b / mapped_norm) if mapped_norm > 1e-12 else 1.0
            mat = (scale * (t_left @ rot @ t_right)).cpu().numpy().astype(np.float64)
            maps.append(
                AlignmentMap(
                    mu_src=mu_a,
                    mu_dst=mu_b,
                    matrix=mat,
                    scale=scale,
                    method=method_name,
                    alpha=alpha,
                    gamma=gamma,
                    rank=rank,
                )
            )
        return maps

    for s in seeds:
        rng = np.random.default_rng(s)
        perm = rng.permutation(len(y_tilde))
        u, _, vt = _svd(x_tilde.T @ y_tilde[perm])
        rot = u @ vt
        m0 = left_mat @ rot @ right_mat
        mapped_norm = float(np.linalg.norm((xc_left @ rot) * fwd_b[None, :], ord="fro"))
        scale = (norm_b / mapped_norm) if mapped_norm > 1e-12 else 1.0
        maps.append(
            AlignmentMap(
                mu_src=mu_a,
                mu_dst=mu_b,
                matrix=scale * m0,
                scale=scale,
                method=method_name,
                alpha=alpha,
                gamma=gamma,
                rank=rank,
            )
        )
    return maps


def fit_random_orthogonal_control(
    x_a: np.ndarray,
    x_b: np.ndarray,
    seed: int = 456,
) -> AlignmentMap:
    """Negative control: random semi-orthogonal rotation with matched Frobenius scale."""
    xc, mu_a = _center(x_a)
    yc, mu_b = _center(x_b)
    d_a, d_b = xc.shape[1], yc.shape[1]

    rng = np.random.default_rng(seed)
    # Fast exact Haar-distributed semi-orthogonal matrix via QR decomposition
    if d_a >= d_b:
        g = rng.standard_normal((d_a, d_b))
        if torch is not None and torch.cuda.is_available() and d_b >= 256:
            q, r_mat = torch.linalg.qr(torch.from_numpy(g.astype(np.float32)).cuda())
            signs = torch.sign(torch.diagonal(r_mat))
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            r = (q * signs.unsqueeze(0)).cpu().numpy().astype(np.float64)
        else:
            q, r_mat = np.linalg.qr(g)
            signs = np.sign(np.diag(r_mat))
            signs[signs == 0] = 1.0
            r = q * signs[None, :]
    else:
        g = rng.standard_normal((d_b, d_a))
        if torch is not None and torch.cuda.is_available() and d_a >= 256:
            q, r_mat = torch.linalg.qr(torch.from_numpy(g.astype(np.float32)).cuda())
            signs = torch.sign(torch.diagonal(r_mat))
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            r = (q * signs.unsqueeze(0)).T.cpu().numpy().astype(np.float64)
        else:
            q, r_mat = np.linalg.qr(g)
            signs = np.sign(np.diag(r_mat))
            signs[signs == 0] = 1.0
            r = (q * signs[None, :]).T

    norm_a = float(np.linalg.norm(xc, ord="fro"))
    norm_b = float(np.linalg.norm(yc, ord="fro"))
    scale = (norm_b / norm_a) if norm_a > 1e-12 else 1.0

    return AlignmentMap(
        mu_src=mu_a,
        mu_dst=mu_b,
        matrix=scale * r,
        scale=scale,
        method="random_orthogonal",
    )


def participation_ratio(x: np.ndarray) -> float:
    """Effective rank PR = (sum sigma_i^2)^2 / sum sigma_i^4 on centered activations."""
    xc, _ = _center(x)
    s = _svd(xc, compute_uv=False)
    s2 = s ** 2
    denom = float(np.sum(s2 ** 2))
    if denom <= 1e-18:
        return 0.0
    return float((np.sum(s2) ** 2) / denom)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Centered Linear CKA similarity in [0, 1]."""
    xc, _ = _center(x)
    yc, _ = _center(y)
    hsic_xy = float(np.linalg.norm(xc.T @ yc, ord="fro") ** 2)
    hsic_xx = float(np.linalg.norm(xc.T @ xc, ord="fro"))
    hsic_yy = float(np.linalg.norm(yc.T @ yc, ord="fro"))
    denom = hsic_xx * hsic_yy
    if denom <= 1e-18:
        return 0.0
    return hsic_xy / denom


def mutual_knn_similarity(x: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    """Mutual k-nearest-neighbor overlap (Huh et al., PRH primary metric)."""
    xc, _ = _center(x)
    yc, _ = _center(y)
    n = xc.shape[0]
    if n <= k:
        raise ValueError(f"Need n > k for mKNN; got n={n}, k={k}.")

    # Cosine similarity on centered vectors
    xn = xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)
    yn = yc / np.maximum(np.linalg.norm(yc, axis=1, keepdims=True), 1e-12)
    sim_x = xn @ xn.T
    sim_y = yn @ yn.T
    np.fill_diagonal(sim_x, -np.inf)
    np.fill_diagonal(sim_y, -np.inf)

    nn_x = np.argpartition(-sim_x, kth=k, axis=1)[:, :k]
    nn_y = np.argpartition(-sim_y, kth=k, axis=1)[:, :k]

    overlaps = [len(set(nn_x[i]).intersection(set(nn_y[i]))) / k for i in range(n)]
    return float(np.mean(overlaps))


def proportional_layer(layer_idx: int, num_layers_src: int, num_layers_dst: int) -> int:
    """Map a layer index in source model to the proportional depth in destination model."""
    if num_layers_src <= 1 or num_layers_dst <= 1:
        return 0
    return int(round(layer_idx * (num_layers_dst - 1) / (num_layers_src - 1)))
