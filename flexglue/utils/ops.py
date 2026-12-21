import inspect
import math
import mmap
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F

NN_BLOCK_ENTRIES = 4096 * 4096


def _mapped_local_checkpoint(weights: str) -> bool:
    """Use mapping only for modern local files under the original CPU/FP32 setup."""
    path = Path(weights)
    return (
        path.is_file()
        and hasattr(mmap, "MAP_PRIVATE")
        and callable(getattr(torch.serialization, "get_default_mmap_options", None))
        and callable(getattr(torch, "get_default_device", None))
        and zipfile.is_zipfile(path)
        and torch.get_default_dtype() == torch.float32
        and torch.get_default_device().type == "cpu"
        and torch.serialization.get_default_mmap_options() == mmap.MAP_PRIVATE
    )


def _read_state_dict(weights: str, *, allow_mmap: bool = False) -> dict:
    if Path(weights).exists():
        if allow_mmap and _mapped_local_checkpoint(weights):
            return torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        return torch.load(weights, map_location="cpu", weights_only=True)
    return torch.hub.load_state_dict_from_url(
        weights, map_location="cpu", weights_only=True
    )


def load_state_dict(
    weights: str, prefix: str, *, state_dict=None, allow_mmap: bool = False
) -> dict:
    """Load or reuse a CPU state dict and keep the entries under prefix."""
    if state_dict is None:
        state_dict = _read_state_dict(weights, allow_mmap=allow_mmap)
    state_dict = {
        k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)
    }
    if not state_dict:
        raise KeyError(f"No weights with prefix {prefix!r} in {weights}.")
    return state_dict


def _unique_storage(tensors) -> bool:
    seen = set()
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
            return False
        if tensor.numel() == 0:
            continue
        key = (tensor.device, tensor.untyped_storage().data_ptr())
        if key in seen:
            return False
        seen.add(key)
    return True


def _can_assign(module, state_dict: dict) -> bool:
    target = module.state_dict()
    if set(state_dict) != set(target):
        return False
    if not _unique_storage(target.values()) or not _unique_storage(state_dict.values()):
        return False
    for name, source in state_dict.items():
        destination = target.get(name)
        if destination is None or not isinstance(source, torch.Tensor):
            return False
        if (
            source.device != destination.device
            or source.dtype != destination.dtype
            or source.layout != destination.layout
            or source.shape != destination.shape
            or source.stride() != destination.stride()
            or source.storage_offset() != destination.storage_offset()
        ):
            return False
    return True


def load_into_module(
    module,
    state_dict: dict,
    weights: str,
    *,
    strict: bool = True,
    source_unique: bool = True,
    allow_assign: bool = False,
):
    """Assign only an exact, untied CPU/FP32 mapped subset during construction."""
    assign = (
        allow_assign
        and source_unique
        and _mapped_local_checkpoint(weights)
        and "assign" in inspect.signature(module.load_state_dict).parameters
        and _can_assign(module, state_dict)
    )
    if assign:
        incompatible = module.load_state_dict(state_dict, strict=strict, assign=True)
    else:
        incompatible = module.load_state_dict(state_dict, strict=strict)
    return incompatible, assign


def normalize_keypoints(kpts: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """Normalize points (b, ..., 2) of a (w, h) image with size (b, 2), to [-1, 1]."""
    size = size.view(size.shape[0], *[1] * (kpts.dim() - 2), 2)
    return kpts / size * 2 - 1


def denormalize_keypoints(kpts: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """Denormalize points (b, ..., 2) from [-1, 1] to pixels of a (w, h) image."""
    size = size.view(size.shape[0], *[1] * (kpts.dim() - 2), 2)
    return (kpts + 1) / 2 * size


def cell_centers(h: int, w: int, scale: tuple, device=None) -> torch.Tensor:
    """Normalized (x, y) centers (h*w, 2) of an h x w grid, divided by (sx, sy)."""
    y, x = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    xy = torch.stack([(x + 0.5) / scale[0], (y + 0.5) / scale[1]], -1)
    return xy.flatten(0, 1) * 2 - 1


def to_hwc(x: torch.Tensor) -> torch.Tensor:
    """(b, c, h, w) -> (b, h, w, c)."""
    return x.permute(0, 2, 3, 1)


def to_chw(x: torch.Tensor) -> torch.Tensor:
    """(b, h, w, c) -> (b, c, h, w)."""
    return x.permute(0, 3, 1, 2)


def sample_features(features: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample (B, C, H, W) features at points (B, N, 2) in [-1, 1]."""
    out = F.grid_sample(
        features, pts[:, None], "bilinear", padding_mode="border", align_corners=False
    )
    return out[:, :, 0].transpose(1, 2)


def sorted_entmax15_threshold(ys: torch.Tensor) -> torch.Tensor:
    """Exact 1.5-entmax threshold from scores sorted in descending order."""
    if ys.dtype in (torch.float16, torch.bfloat16):
        ys = ys.float()
    rho = torch.arange(1, ys.shape[-1] + 1, device=ys.device, dtype=ys.dtype)
    mean = ys.cumsum(-1) / rho
    mean_sq = ys.square().cumsum(-1) / rho
    tau = mean - ((1 - rho * (mean_sq - mean.square())) / rho).clamp_min(0).sqrt()
    support = (tau <= ys).sum(-1, keepdim=True)
    return tau.gather(-1, support - 1)


def entmax15_threshold(
    y: torch.Tensor, k: int = 512, exact: bool = False
) -> torch.Tensor:
    """Tau of entmax15 = (y - tau)_+^2 from the top k, exact if the support is <= k."""
    if y.shape[-1] <= k:
        return sorted_entmax15_threshold(y.sort(-1, descending=True).values)
    yk = y.topk(k + exact, dim=-1).values
    tau = sorted_entmax15_threshold(yk[..., :k])
    if exact:  # full sort where the support extends past the top k (host sync)
        redo = (yk[..., k:] > tau).squeeze(-1)
        if redo.any():
            tau[redo] = sorted_entmax15_threshold(
                y[redo].sort(-1, descending=True).values
            )
    return tau


def entmax15_window_readout(
    logits,
    grid,
    hw,
    radius: int = 1,
    k: int = 512,
    *,
    threshold=sorted_entmax15_threshold,
) -> tuple:
    """1.5-entmax expected position (B, N, 2) and mass (B, N) around the argmax."""
    low_precision = logits.dtype in (torch.float16, torch.bfloat16)
    if logits.shape[-1] > k:  # maximum and threshold from the same (sorted) top-k
        topv, topi = logits.topk(k, dim=-1)
        vmax, idx = topv[..., :1], topi[..., :1]
        values = topv.float() if low_precision else topv
        max_value = vmax.float() if low_precision else vmax
        tau = threshold((values - max_value) / 2)
    else:
        vmax, idx = logits.max(-1, keepdim=True)
        values = logits.float() if low_precision else logits
        max_value = vmax.float() if low_precision else vmax
        tau = entmax15_threshold((values - max_value) / 2, k)
    h, w = hw
    r = torch.arange(-radius, radius + 1, device=logits.device)
    ny = (idx // w)[..., None] + r[:, None]
    nx = (idx % w)[..., None] + r[None, :]
    inside = ((ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)).flatten(-2)
    nidx = (ny.clamp(0, h - 1) * w + nx.clamp(0, w - 1)).flatten(-2)
    window = logits.gather(-1, nidx)
    if low_precision:
        window = window.float()
    window = (window - max_value) / 2
    p = (window - tau).clamp_min(0).square()  # entmax sums to 1
    position = (p[..., None] * grid[nidx]).sum(-2) / p.sum(-1, keepdim=True)
    mass = (p * inside).sum(-1)  # clamped border cells count once
    if low_precision:
        position = position.to(torch.promote_types(logits.dtype, grid.dtype))
        mass = mass.to(logits.dtype)
    return position, mass


def sq_dist_gemm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Squared dist (B, M, N) of x (B, M, D) and y (B, N, D) in one GEMM, no sqrt."""
    ones_x, ones_y = x.new_ones(*x.shape[:-1], 1), y.new_ones(*y.shape[:-1], 1)
    xa = torch.cat([-2 * x, x.square().sum(-1, keepdim=True), ones_x], -1)
    ya = torch.cat([y, ones_y, y.square().sum(-1, keepdim=True)], -1)
    return xa @ ya.mT


def sq_dist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Squared distances (B, M, N) of x (B, M, D) and y (B, N, D), from differences.

    Slower than sq_dist_gemm but exact, also where float32 matrix multiplications
    run in TF32 (e.g. ONNX Runtime on CUDA by default). One coordinate at a time,
    without (B, M, N, D) intermediates.
    """
    if x.shape[-1] == 0:  # Preserve the empty sum of the original implementation.
        return 0
    dist = (x[..., 0, None] - y[..., 0][:, None]).square()
    for i in range(1, x.shape[-1]):
        dist.add_((x[..., i, None] - y[..., i][:, None]).square())
    return dist


def is_set(threshold) -> bool:
    """Whether an optional threshold is on: positive, or a tensor (traced input)."""
    return isinstance(threshold, torch.Tensor) or (
        threshold is not None and threshold > 0
    )


def mutual_nn(dist: torch.Tensor, *, return_distances: bool = False):
    """Mutual NN indices, optionally followed by row/column minimum distances.

    Non-mutual indices are -1; optional distances still describe the nearest
    neighbor before mutual filtering. Eager PyTorch follows argmin/min NaN
    behavior. Sanitize NaNs before export: ONNX runtimes can differ.
    """
    m0, m1 = dist.argmin(2), dist.argmin(1)
    minima = ()
    if return_distances:
        minima = (
            dist.gather(2, m0[..., None]).squeeze(2),
            dist.gather(1, m1[:, None]).squeeze(1),
        )
    return *mutual_indices(m0, m1), *minima


def mutual_indices(m0: torch.Tensor, m1: torch.Tensor) -> tuple:
    """Keep nearest-neighbor indices only where the reverse index agrees."""
    mutual0 = torch.arange(m0.shape[1], device=m0.device) == m1.gather(1, m0)
    mutual1 = torch.arange(m1.shape[1], device=m1.device) == m0.gather(1, m1)
    return torch.where(mutual0, m0, -1), torch.where(mutual1, m1, -1)


def blocked_mutual_nn(x: torch.Tensor, y: torch.Tensor, distance) -> tuple:
    """Reduce sparse distances in row blocks, preserving first-index ties."""
    entries = NN_BLOCK_ENTRIES
    if (
        x.device.type == "cpu"
        and x.dtype == y.dtype == torch.float32
        and distance is sq_dist
    ):
        entries = min(entries, 1024 * 1024)
    block_size = max(1, min(2048, entries // (x.shape[0] * y.shape[1])))
    rows = []
    minimum = x.new_full(y.shape[:2], torch.inf)
    columns = torch.zeros(y.shape[:2], device=y.device, dtype=torch.long)
    for start in range(0, x.shape[1], block_size):
        tile = distance(x[:, start : start + block_size], y).detach()
        tile.nan_to_num_(nan=torch.inf, posinf=torch.inf, neginf=torch.inf)
        rows.append(tile.argmin(dim=2))
        value, index = tile.min(dim=1)
        columns = torch.where(value < minimum, index + start, columns)
        minimum = torch.minimum(minimum, value)
        del tile
    return mutual_indices(torch.cat(rows, dim=1), columns)


def inside_border(
    pts: torch.Tensor, size: torch.Tensor, border: torch.Tensor
) -> torch.Tensor:
    """Points (B, ..., 2) in pixels at least border (B,) pixels inside (w, h) images."""
    size = size.view(size.shape[0], *[1] * (pts.dim() - 2), 2)
    border = border.view(size.shape[0], *[1] * (pts.dim() - 1))
    return ((pts > border) & (pts < size - border)).all(-1)  # image edges at 0 and size


def grid_sources(grid: torch.Tensor) -> torch.Tensor:
    """Normalized source position (B, H, W, 2) of every cell of a grid (B, H, W, 2)."""
    h, w = grid.shape[1:3]
    centers = cell_centers(h, w, scale=(w, h), device=grid.device)
    return centers.view(1, h, w, 2).expand_as(grid)


def sample_cells(weights: torch.Tensor, n: int) -> tuple:
    """Sample at most n unique cells of (B, N) weights: indices (B, n), (B, n, 2)."""
    n = min(n, weights.shape[1])
    idx = torch.multinomial(weights.clamp_min(1e-12), n, replacement=False)
    return idx, idx[..., None].expand(-1, -1, 2)


def lattice_kde(
    points: torch.Tensor, weights: torch.Tensor, std: float
) -> torch.Tensor:
    """Weighted gaussian kde (B, N) of points (B, N, D) in [-1, 1] at themselves."""
    if not math.isfinite(std) or std <= 0 or not 0 < std * std < math.inf:
        raise ValueError("std must be finite, positive and have a finite square.")
    b, n, d = points.shape
    pitch = std / 2  # splat to a lattice, blur it, read it back: cost independent of N
    size = math.ceil(2 / pitch) + 2
    if size**d > torch.iinfo(torch.int64).max:
        raise ValueError("std produces an unrepresentable lattice.")
    # Validate kernel arithmetic before allocating the lattice or indexing it.
    s = math.sqrt(std**2 - pitch**2 / 3)
    r = math.ceil(3 * s / pitch)
    precision = torch.finfo(torch.float32)
    # Pitch conversion and multiplication each round once to float32.
    max_root = math.sqrt(precision.max) / (1 + precision.eps / 2) ** 2
    if r * pitch > max_root or 2 * s * s > precision.max:
        raise ValueError("std exceeds the finite float32 kernel range.")
    u = ((points.float() + 1) / pitch).clamp(0, size - 1 - 1e-4)
    base, frac = u.floor().long(), u.frac()
    # Below this precision bound, the existing upper margin stays representable.
    if (size - 1) * precision.eps >= 1e-4:
        # Float32 can round to the final cell: keep its mass at the upper corner.
        if size >= 2**63 - 2**39:
            # A rounded 2**63 cannot be represented by the int64 conversion.
            base = torch.where(u >= float(2**63), size - 1, base)
        frac = torch.where(base >= size - 1, 1.0, frac)
        base = base.clamp(max=size - 2)
    corners = torch.cartesian_prod(
        *[torch.arange(2, device=points.device)] * d
    ).reshape(-1, d)
    strides = size ** torch.arange(d - 1, -1, -1, device=points.device)
    point_idx = (base * strides).sum(-1)
    corner_idx = (corners * strides).sum(-1)
    idx = (point_idx[..., None] + corner_idx).flatten(1)  # (B, N * 2^d)
    tent = torch.where(corners.bool(), frac[:, :, None], 1 - frac[:, :, None]).prod(-1)
    lattice = u.new_zeros(b, size**d)
    lattice.scatter_add_(1, idx, (tent * weights[..., None].float()).flatten(1))
    # splat and read tents add pitch^2 / 6 each
    k = torch.arange(-r, r + 1, device=points.device, dtype=lattice.dtype) * pitch
    kernel = (std / s * torch.exp(-(k**2) / (2 * s**2))).view(1, 1, -1)
    lattice = lattice.view(b, *[size] * d)
    for dim in range(1, d + 1):
        x = lattice.movedim(dim, -1)
        x = F.conv1d(x.reshape(-1, 1, size), kernel, padding=r).view(x.shape)
        lattice = x.movedim(-1, dim)
    lattice = lattice.reshape(b, -1)
    return (lattice.gather(1, idx).view_as(tent) * tent).sum(-1)


def kde_weights(
    dense_p2d0_n1: torch.Tensor,
    dense_p2d1_n0: torch.Tensor,
    scores: torch.Tensor,
    num_samples: int,
    std: float = 0.1,
    min_density: float = 5e-4,
    expansion: int = 4,
) -> torch.Tensor:
    """RoMa v2's balanced sampling weights (B, N) of the valid (score > 0) cells."""
    valid = (scores > 0).float()
    pool = valid.sum(1).clamp(max=expansion * num_samples)
    scale = pool / valid.sum(1).clamp_min(1)  # density in samples of RoMa's pool
    min_support = (min_density * pool)[:, None]  # RoMa: 10 of a 4 x 5000 pool
    points = []
    for i, grid in enumerate((dense_p2d0_n1, dense_p2d1_n0)):
        pair = [grid_sources(grid).flatten(1, 2), grid.flatten(1, 2)]
        points.append(torch.cat([pair[i], pair[1 - i]], -1))  # (x0, x1) normalized
    points = torch.cat(points, 1)
    # Rejected NaNs must not reach lattice indices or zero-weight splats.
    points = points.masked_fill((valid[..., None] == 0) & points.isnan(), 0)
    density = lattice_kde(points, valid, std) * scale[:, None]  # unweighted
    balance = torch.where(density < min_support, 1e-7, 1 / (density + 1))
    return balance * valid  # valid cells only, no extra confidence weighting


def identity_matches(
    kpts0: torch.Tensor, kpts1: torch.Tensor, scores: torch.Tensor, threshold: float
) -> dict:
    """Row k of kpts0 matches row k of kpts1 if its score is above threshold."""
    valid = scores > threshold
    matches = torch.where(valid, torch.arange(valid.shape[1], device=valid.device), -1)
    scores = torch.where(valid, scores, 0)
    return {
        "keypoints0": kpts0,
        "keypoints1": kpts1,
        "matches0": matches,
        "matches1": matches,
        "matching_scores0": scores,
        "matching_scores1": scores,
    }


def pack_matches(pred: dict) -> dict:
    """Copy of pred with LightGlue-style lists matches (S, 2) and scores (S,) (sync)."""
    matches0, scores0 = pred["matches0"], pred["matching_scores0"]
    valid = matches0 > -1
    matches = [
        torch.stack([torch.where(v)[0], m[v]], -1) for v, m in zip(valid, matches0)
    ]
    scores = [s[v] for s, v in zip(scores0, valid)]
    return {**pred, "matches": matches, "scores": scores}
