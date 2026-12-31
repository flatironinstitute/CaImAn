"""Low-memory mode for offline CNMF-E (ring-model / ``corr_pnr`` pipeline).

A single switch that trades sequential disk I/O for resident memory inside the
offline CNMF-E pipeline (``CNMF.fit`` with ``method_init='corr_pnr'`` and the
ring background model). The algorithm (the sequence of computations, update
rules and convergence criteria) is unchanged; only *where* the big dense
intermediates live and *how* they are streamed is different:

- the decimated movie ``Y_ds`` is built block-by-block onto disk
  (bit-identical values to the stock in-RAM ``downscale``)
- the correlation image is computed in a streaming two-pass manner over frame
  blocks (identical math, float64 accumulators; differs from stock by ~1e-7
  float32 reduction-order rounding only)
- the ring-model matrices (``X`` in ``compute_W``) and the background matrix
  ``B`` are disk-backed memmaps; every product/update is evaluated blockwise
- the per-seed buffers ``Ain/Cin/Sin/Cin_raw`` live on disk
- ``A`` stays sparse throughout (the stock code's two ``A.toarray()`` detours
  are skipped; values are identical)

Enable it *before* the CNMF object is constructed:

>>> import caiman.low_memory as lm
>>> lm.enable()          # or set env var CAIMAN_LOW_MEMORY=1 before import

Disable with ``lm.disable()``. With the flag off (and the env var unset), all
code paths are identical to stock CaImAn 1.13.2.

Scratch files are created under ``~/caiman_data/temp/low_memory`` and removed
at interpreter exit. Matrices passed to CaImAn's update functions use the
standard ``*_d1_.._d2_.._d3_1_order_C_frames_..mmap`` naming so that
``caiman.mmapping.load_memmap`` (used by ``parallel_dot_product``) can re-open
them by filename.
"""
import atexit
import os
import tempfile

import numpy as np
import scipy.sparse as spr

_LOW_MEMORY = False
_CREATED: list = []
_CLEANUP_REGISTERED = False

# fixed frame count per streaming block: the streaming passes must use a
# *constant* RAM budget independent of the FOV size (that is the whole point
# for large recordings). 256 frames of any reasonable FOV is a few tens of MiB.
DEFAULT_BLOCK_FRAMES = 256

# Strength profiles. Selection via CAIMAN_LOW_MEMORY which accepts, besides
# 0/1, a profile name; per-knob env vars (CAIMAN_LM_BLOCK,
# CAIMAN_LM_SVD_MIN_BYTES) override the selected profile.
#   off / 0           stock behavior (streaming disabled)
#   conservative      smallest RAM footprint, most IO passes
#   balanced          validated default (97173-frame real job, 322GB -> 115GB)
#   fast              large-RAM machines, fewer IO passes
PROFILES = {
    "conservative": {"block_frames": 64,   "svd_min_bytes": 0},
    "balanced":     {"block_frames": 256,  "svd_min_bytes": 8 << 30},
    "fast":         {"block_frames": 1024, "svd_min_bytes": 32 << 30},
}
DEFAULT_PROFILE = "balanced"


def active_profile() -> str:
    """Resolve the profile name from CAIMAN_LOW_MEMORY ('1' -> default)."""
    v = os.environ.get("CAIMAN_LOW_MEMORY", "").strip().lower()
    if v in ("", "1", "true", "yes", "on"):
        return DEFAULT_PROFILE
    if v in ("0", "false", "no", "off"):
        return "off"
    if v in PROFILES:
        return v
    return DEFAULT_PROFILE


def profile_settings() -> dict:
    """Effective settings dict: profile defaults overridden by per-knob env."""
    name = active_profile()
    if name == "off":
        return {}
    settings = dict(PROFILES[name])
    v = os.environ.get("CAIMAN_LM_BLOCK", "").strip()
    if v.isdigit() and int(v) > 0:
        settings["block_frames"] = int(v)
    v = os.environ.get("CAIMAN_LM_SVD_MIN_BYTES", "").strip()
    if v.lstrip("-").isdigit():
        settings["svd_min_bytes"] = int(v)
    return settings


def _env_flag():
    v = os.environ.get("CAIMAN_LOW_MEMORY", "").strip().lower()
    # Any non-off value enables the mode: a bare "1", a boolean word, or a
    # strength profile name ("conservative"/"balanced"/"fast"). Only explicit
    # off values disable it. (The old "1/true/yes/on" whitelist silently
    # disabled every gate when a profile name was injected.)
    return v not in ("", "0", "false", "no", "off")


def is_enabled() -> bool:
    return _LOW_MEMORY or _env_flag()


def enable():
    """Turn low-memory mode on."""
    global _LOW_MEMORY
    _LOW_MEMORY = True


def disable():
    """Turn low-memory mode off (stock behavior)."""
    global _LOW_MEMORY
    _LOW_MEMORY = False


def stream_block(d_pixels):
    """Frames per streaming block. Constant in d_pixels; resolved from the
    active profile, overridable via env var CAIMAN_LM_BLOCK."""
    return int(profile_settings().get("block_frames", DEFAULT_BLOCK_FRAMES))


def chunk_slices(n, block=None, d_pixels=None):
    """Yield slices covering range(n) in blocks of at most `block` frames."""
    if block is None:
        block = stream_block(d_pixels)
    for s in range(0, n, block):
        yield slice(s, min(s + block, n))


def available_memory(prefer_cgroup=True):
    """Available memory for block-size heuristics, cgroup-aware when possible.

    CaImAn's own chunk sizing (spatial/temporal ``bl_siz2`` and the patch
    ``npx_per_proc`` fallback) reads ``psutil.virtual_memory().available``,
    which reports the *host* figure. Inside a memory-limited cgroup (the
    production CNMF controller sets MemoryMax=470 GiB) that overstates what a
    worker may allocate, so blocks are sized too large and the per-block
    temporaries approach the cgroup limit. This returns the smaller of the
    psutil figure and the cgroup allowance (limit - anon - 1 GiB working
    reserve; reclaimable page cache is excluded). Falls back to psutil when no
    cgroup v2 files are readable.
    """
    psutil_available = None
    try:
        import psutil
        psutil_available = int(psutil.virtual_memory().available)
    except Exception:
        psutil_available = None
    cgroup_available = None
    if prefer_cgroup:
        try:
            lines = open("/proc/self/cgroup", encoding="utf-8").read().splitlines()
            rel = ""
            for line in lines:
                if line.startswith("0::"):
                    rel = line[3:].strip().lstrip("/")
                    break
            base = "/sys/fs/cgroup" + ("/" + rel if rel else "")
            limit = None
            raw = open(base + "/memory.max", encoding="utf-8").read().strip()
            if raw and raw != "max":
                limit = int(raw)
            if limit is not None:
                anon = 0
                for entry in open(base + "/memory.stat", encoding="utf-8"):
                    if entry.startswith("anon "):
                        anon = int(entry.split()[1])
                        break
                cgroup_available = max(0, limit - anon - (1 << 30))
        except Exception:
            cgroup_available = None
    candidates = [v for v in (psutil_available, cgroup_available) if v is not None]
    if not candidates:
        return 0
    return min(candidates)


# --------------------------------------------------------------------------
# scratch file management
# --------------------------------------------------------------------------

def _scratch_dir():
    # follow CAIMAN_DATA when set (the pipeline points it at a large scratch
    # disk), so streaming files land on the same volume as CaIman's own memmaps
    root = os.environ.get("CAIMAN_DATA") or os.path.join(
        os.path.expanduser("~/caiman_data"))
    d = os.path.join(root, "temp", "low_memory")
    os.makedirs(d, exist_ok=True)
    return d


def _register_cleanup():
    global _CLEANUP_REGISTERED
    if not _CLEANUP_REGISTERED:
        atexit.register(_cleanup)
        _CLEANUP_REGISTERED = True


def _cleanup():
    for f in list(_CREATED):
        try:
            os.remove(f)
        except OSError:
            pass
    _CREATED.clear()


def _new_matrix_path(name, d, T):
    import caiman.paths
    base = f"lm{os.getpid()}_{name}"
    fn = caiman.paths.memmap_frames_filename(base, (d, 1), T, 'C')
    return os.path.join(_scratch_dir(), fn)


def disk_matrix(d, T, name="B"):
    """(d, T) C-order float32 memmap whose .mmap filename is decodable by
    ``caiman.mmapping.load_memmap`` (required when the matrix is passed to
    CaImAn update functions that use ``parallel_dot_product``)."""
    _register_cleanup()
    p = _new_matrix_path(name, d, T)
    X = np.memmap(p, mode='w+', dtype=np.float32, shape=(d, T), order='C')
    X[:] = 0
    X.flush()
    _CREATED.append(p)
    return X


def disk_array(shape, dtype=np.float32, name="arr"):
    """Self-describing .npy memmap for internal (not filename-decoded) arrays."""
    _register_cleanup()
    fd, p = tempfile.mkstemp(prefix=f"lm{os.getpid()}_{name}_", suffix=".npy",
                             dir=_scratch_dir())
    os.close(fd)
    X = np.lib.format.open_memmap(p, mode="w+", dtype=dtype, shape=tuple(shape))
    X.flush()
    del X
    _CREATED.append(p)
    return np.load(p, mmap_mode="r+")


def discard(*arrays):
    """Delete the backing files of one or more memmaps (best effort)."""
    for X in arrays:
        try:
            p = X.filename
        except AttributeError:
            continue
        if p is None:
            continue
        try:
            del X
        except Exception:
            pass
        try:
            os.remove(p)
        except OSError:
            pass
        if p in _CREATED:
            _CREATED.remove(p)


# --------------------------------------------------------------------------
# blockwise primitives
# --------------------------------------------------------------------------

def flat_block(Y3d, s):
    """(d1, d2, b) frame block -> (d1*d2, b) float32 copy in F-order pixel
    layout (pixel p = r + c*d1), matching the stock
    ``Y.reshape((-1, T), order='F')`` column semantics."""
    blk = np.asarray(Y3d[..., s], dtype=np.float32)
    return blk.reshape((-1, blk.shape[-1]), order='F')


def upsample_block(Fblk, d1s, d2s, factor, d1t, d2t):
    """(d1s*d2s, b) F-order block -> space-upsampled (d1t*d2t, b) block,
    replicating ``np.repeat(np.repeat(img, f, 0), f, 1)[:d1t, :d2t]``."""
    b = Fblk.shape[-1]
    img = Fblk.reshape((d1s, d2s, b), order='F')
    up = np.repeat(np.repeat(img, factor, 0), factor, 1)[:d1t, :d2t]
    return up.reshape((-1, b), order='F')


def downscale_to_disk(Y3d, ssub, tsub, name="Yds"):
    """Disk-backed equivalent of ``initialization.downscale(Y, (ssub, ssub,
    tsub), opencv=False)`` for a (d1, d2, T) memmap. Bit-identical values
    (space decimation via ``utilities.decimation_matrix``, then temporal block
    means). Returns a (d1_ds, d2_ds, T_ds) .npy memmap."""
    from caiman.source_extraction.cnmf.utilities import decimation_matrix
    d1, d2, T = Y3d.shape
    ds_mat = decimation_matrix((d1, d2), ssub) if ssub > 1 else None
    d1_ds = (d1 - 1) // ssub + 1
    d2_ds = (d2 - 1) // ssub + 1
    T_ds = T // tsub + (T % tsub > 0)
    out = disk_array((d1_ds, d2_ds, T_ds), np.float32, name=name)
    for s in chunk_slices(T_ds, d_pixels=d1_ds * d2_ds):
        Yg = np.asarray(Y3d[..., (s.start * tsub):min(s.stop * tsub, T)],
                        dtype=np.float32)
        Yg = np.asarray(Yg.reshape((d1 * d2, -1), order='F'))
        if ds_mat is not None:
            Yg = np.asarray(ds_mat.dot(Yg))
        blk = np.empty((d1_ds * d2_ds, s.stop - s.start), np.float32)
        for jj, j in enumerate(range(s.start, s.stop)):
            g = slice(j * tsub - s.start * tsub,
                      min((j + 1) * tsub, T) - s.start * tsub)
            blk[:, jj] = Yg[:, g].mean(axis=1)
        out[..., s] = blk.reshape((d1_ds, d2_ds, -1), order='F')
    out.flush()
    return out


def streamed_local_correlations_transposed(data_tfirst, block=None,
                                           block_transform=None):
    """Two-pass streaming equivalent of
    ``summary_images.local_correlations_fft`` (eight_neighbours=True,
    swap_dim=False semantics) for a (T, d1, d2) array/memmap, never holding
    more than ``block`` frames in RAM.

    ``block_transform(i0, blk)`` optionally transforms each (b, d1, d2) RAM
    block on read (used for the seed-time thresholding that stock applies to a
    full temporary copy).
    """
    import cv2
    T, d1, d2 = data_tfirst.shape
    sz = np.ones((3, 3), np.float32)
    sz[1, 1] = 0
    MASK = cv2.filter2D(np.ones((d1, d2), np.float32), -1, sz, borderType=0)

    def _blocks():
        for s in chunk_slices(T, block, d_pixels=d1 * d2):
            blk = np.asarray(data_tfirst[s], dtype=np.float32)
            if block_transform is not None:
                blk = np.asarray(block_transform(s.start, blk), dtype=np.float32)
            yield blk

    # pass 1: per-pixel time-mean (float64 accumulators)
    mean = np.zeros((d1, d2), np.float64)
    for blk in _blocks():
        mean += blk.sum(axis=0, dtype=np.float64)
    mean /= T

    # pass 2: per-pixel time-std
    var = np.zeros((d1, d2), np.float64)
    for blk in _blocks():
        var += ((blk - mean) ** 2).sum(axis=0, dtype=np.float64)
    std = np.sqrt(var / T)
    std[std == 0] = np.inf

    # pass 3: mean(Yconv * Y) with full-movie standardization
    acc = np.zeros((d1, d2), np.float64)
    for blk in _blocks():
        Yb = (blk - mean) / std
        Yconv = np.stack([cv2.filter2D(img, -1, sz, borderType=0) for img in Yb])
        acc += (Yconv * Yb).sum(axis=0, dtype=np.float64)
    Cn = (acc / T) / MASK
    return Cn.astype(np.float32)


# --------------------------------------------------------------------------
# ring model (compute_W / compute_B) on disk
# --------------------------------------------------------------------------

def ring_b0(Y3d, A, C):
    """Stock ``compute_W`` baseline: b0 = mean_t(Y) - A @ mean_t(C), with
    pixels in F-order. ``Y3d`` is a (d1, d2, T) memmap."""
    m = np.asarray(np.mean(Y3d, axis=2), dtype=np.float32).ravel(order='F')
    return m - np.asarray(A.dot(np.asarray(C.mean(1), dtype=np.float32).ravel()))


def build_X_disk(Y3d, A, C, b0, ssub_B, name="X"):
    """X = ds(Y_flat) - ds(A) @ C - ds(b0) on disk, shape (d_ds2, T_ds).

    Replicates the X built inside stock ``compute_W`` for tsub=1 (the only
    value used by the CNMF-E ring-model calls)."""
    from caiman.source_extraction.cnmf.utilities import decimation_matrix
    d1, d2, T = Y3d.shape
    dsB = decimation_matrix((d1, d2), ssub_B)
    d1s2 = (d1 - 1) // ssub_B + 1
    d2s2 = (d2 - 1) // ssub_B + 1
    A = spr.csc_matrix(A)
    dsA = dsB.dot(A) if A.size > 0 else None
    b0s = np.asarray(dsB.dot(np.asarray(b0, dtype=np.float32)))
    X = disk_array((d1s2 * d2s2, T), np.float32, name=name)
    for s in chunk_slices(T, d_pixels=d1s2 * d2s2):
        blk = np.asarray(dsB.dot(flat_block(Y3d, s)))
        if dsA is not None:
            blk -= np.asarray(dsA.dot(np.asarray(C[:, s], dtype=np.float32)))
        blk -= b0s[:, None]
        X[:, s] = blk
    X.flush()
    return X


def compute_W_ring_disk(X, dims2, radius):
    """Per-pixel ring solve on a disk-backed X; bit-identical to the per-pixel
    math in stock ``compute_W`` (data_fits_in_memory branch). Returns a csr
    float32 W of shape (d1*d2, d1*d2) over the (downsampled) pixel grid."""
    from skimage.morphology import disk
    from caiman.utils.stats import pd_solve
    d1, d2 = dims2
    ring = disk(radius + 1)
    ring[1:-1, 1:-1] -= disk(radius)
    ringidx = [i - radius - 1 for i in np.nonzero(ring)]

    def indices_of_pixels_on_ring(pixel):
        x = pixel % d1 + ringidx[0]
        y = pixel // d1 + ringidx[1]
        inside = (x >= 0) * (x < d1) * (y >= 0) * (y < d2)
        return x[inside] + y[inside] * d1

    Q = []
    for p in range(d1 * d2):
        index = indices_of_pixels_on_ring(p)
        B = np.asarray(X[index])
        tmp = np.array(B.dot(B.T))
        tmp[np.diag_indices(len(tmp))] += float(np.trace(tmp)) * 1e-5
        tmp2 = np.asarray(X[p])
        data = pd_solve(tmp, B.dot(tmp2))
        Q.append((index, data))
    indices, data = np.array(Q, dtype=object).T
    indptr = np.concatenate([[0], np.cumsum(list(map(len, indices)))])
    indices = np.concatenate(indices)
    data = np.concatenate(data)
    return spr.csr_matrix((data, indices, indptr), dtype='float32')


def build_B2_disk(Y3d, b0, W, A, C, ssub_B, name="Bds"):
    """Phase-1 background matrix on disk:

        B = (-b0 - upsample(W @ (ds(Y_flat - A@C) - ds(b0)))) + Y_flat

    replicating stock ``B = compute_B(b0, W, B1); B += Y_ds_flat`` elementwise
    (same operation order). Returns a (d1*d2, T) .mmap memmap."""
    from caiman.source_extraction.cnmf.utilities import decimation_matrix
    d1, d2, T = Y3d.shape
    dsB = decimation_matrix((d1, d2), ssub_B)
    d1s2 = (d1 - 1) // ssub_B + 1
    d2s2 = (d2 - 1) // ssub_B + 1
    b0s = np.asarray(dsB.dot(np.asarray(b0, dtype=np.float32)))
    A = spr.csc_matrix(A)
    B = disk_matrix(d1 * d2, T, name=name)
    for s in chunk_slices(T, d_pixels=d1 * d2):
        Yblk = flat_block(Y3d, s)
        B1blk = Yblk - np.asarray(A.dot(np.asarray(C[:, s], dtype=np.float32)))
        Xb = np.asarray(dsB.dot(B1blk)) - b0s[:, None]
        Wb = np.asarray(W.dot(Xb))
        up = upsample_block(Wb, d1s2, d2s2, ssub_B, d1, d2) if ssub_B > 1 else Wb
        blk = -np.asarray(b0)[:, None] - up
        blk += Yblk  # "Y-B" (stock does B += Y_flat)
        B[:, s] = blk
    B.flush()
    return B


def build_B1_disk(Y3d, A, C, name="B1"):
    """B = Y_flat - A@C on disk (used when the ring model is disabled)."""
    d1, d2, T = Y3d.shape
    A = spr.csc_matrix(A)
    B = disk_matrix(d1 * d2, T, name=name)
    for s in chunk_slices(T, d_pixels=d1 * d2):
        B[:, s] = flat_block(Y3d, s) - np.asarray(
            A.dot(np.asarray(C[:, s], dtype=np.float32)))
    B.flush()
    return B


def residual_disk(B2d, A, C, d1, d2, name="resid"):
    """R = B - A@C written as a (d1, d2, T) .npy memmap (the F-order reshape
    of the stock ``(B - A.dot(C)).reshape(Y_ds.shape, order='F')``), blockwise."""
    T = B2d.shape[1]
    A = spr.csc_matrix(A)
    R = disk_array((d1, d2, T), np.float32, name=name)
    for s in chunk_slices(T, d_pixels=d1 * d2):
        blk = np.asarray(B2d[:, s]) - np.asarray(
            A.dot(np.asarray(C[:, s], dtype=np.float32)))
        R[..., s] = blk.reshape((d1, d2, -1), order='F')
    R.flush()
    return R


def build_phase2_disk(Y_full, Y_ds, ssub, A, C, tsub, T, total_frames,
                      b0, W, ssub_B, keep_neg, name="Bfull"):
    """Second CNMF-E initialization phase (full temporal resolution) on disk.

    Replicates stock lines (``C = repeat(C, tsub)``, ``B = Ys - A@C``,
    ``B = compute_B(b0, W, B)``, ``B0 = -B``, spatial upsample by ``ssub``,
    ``B += Y_flat``) blockwise, in one pass. Returns ``(B6, B0neg)`` where B6
    is a (d_full, T) .mmap memmap and B0neg is a (d_ds, T) .npy memmap (or
    None when keep_neg is False).
    """
    from caiman.source_extraction.cnmf.utilities import decimation_matrix
    d1f, d2f, _ = Y_full.shape
    d1s, d2s, _ = Y_ds.shape
    dfull = d1f * d2f
    dds = d1s * d2s
    d1s2 = (d1s - 1) // ssub_B + 1
    d2s2 = (d2s - 1) // ssub_B + 1
    dsB2 = decimation_matrix((d1s, d2s), ssub_B)
    b0s2 = np.asarray(dsB2.dot(np.asarray(b0, dtype=np.float32)))
    A = spr.csc_matrix(A)
    if T > total_frames:
        C = np.repeat(C, tsub, 1)[:, :T]
    else:
        C = C
    B6 = disk_matrix(dfull, T, name=name)
    B4 = disk_array((dds, T), np.float32, name="B4ds")
    B0neg = disk_array((dds, T), np.float32, name="B0neg") if keep_neg else None
    for s in chunk_slices(T, d_pixels=max(dfull, dds)):
        YblkF = flat_block(Y_full, s)                       # (dfull, b)
        if T > total_frames and ssub > 1:
            # space-only downscale of the full-res block (== stock downscale
            # of the whole movie, bit-identical per column)
            from caiman.source_extraction.cnmf.utilities import decimation_matrix as _dm
            ds_s = _dm((d1f, d2f), ssub)
            Ys_blk = np.asarray(ds_s.dot(YblkF))
        else:
            Ys_blk = flat_block(Y_ds, s) if T <= total_frames else YblkF
        B3blk = Ys_blk - np.asarray(A.dot(np.asarray(C[:, s], dtype=np.float32)))
        X3blk = np.asarray(dsB2.dot(B3blk)) - b0s2[:, None]
        Wb = np.asarray(W.dot(X3blk))
        up = upsample_block(Wb, d1s2, d2s2, ssub_B, d1s, d2s) if ssub_B > 1 else Wb
        B4blk = -np.asarray(b0)[:, None] - up               # stock post-compute_B
        B4[:, s] = B4blk
        if B0neg is not None:
            B0neg[:, s] = -B4blk                            # stock B0 = -B
        if ssub > 1:
            B6blk = upsample_block(B4blk, d1s, d2s, ssub, d1f, d2f) + YblkF
        else:
            B6blk = B4blk + YblkF
        B6[:, s] = B6blk
    B4.flush()
    B6.flush()
    if B0neg is not None:
        B0neg.flush()
    discard(B4)
    return B6, B0neg


def lowrank_bg_disk(B2d, nb):
    """Low-rank background reduction on a disk-backed (d, T) matrix.

    Stock uses sklearn NMF (float64, RAM-bound); this uses the stock code's own
    alternative branch (``scipy.sparse.linalg.svds``) wrapped in a blockwise
    LinearOperator, so it works on arbitrarily long movies. Returns
    (b_in (d, nb), f_in (nb, T)) float32."""
    d, T = B2d.shape

    def matvec(v):
        v = np.asarray(v, dtype=np.float32).ravel()
        out = np.zeros(d, np.float32)
        for s in chunk_slices(T, d_pixels=d):
            out += np.asarray(B2d[:, s]).dot(v[s])
        return out

    def rmatvec(v):
        v = np.asarray(v, dtype=np.float32).ravel()
        out = np.zeros(T, np.float32)
        for s in chunk_slices(T, d_pixels=d):
            out[s] = np.asarray(B2d[:, s]).T.dot(v)
        return out

    from scipy.sparse.linalg import LinearOperator, svds
    op = LinearOperator((d, T), matvec=matvec, rmatvec=rmatvec, dtype=np.float32)
    u, s, vt = svds(op, k=nb)
    order = np.argsort(-s)
    b_in = np.ascontiguousarray(u[:, order], dtype=np.float32)
    f_in = np.ascontiguousarray((s[order][:, None] * vt[order]), dtype=np.float32)
    return b_in, f_in


def sparse_A_from_frames(Ain_memmap, num_neurons, d1, d2):
    """Sparse (d1*d2, num_neurons) matrix with A[p, k] = Ain[k, r, c]
    (p = r + c*d1), value-identical to the stock dense
    ``np.reshape(Ain[:n], (-1, d1*d2), order='F').transpose()``."""
    from scipy.sparse import coo_matrix
    rows_all, cols_all, vals_all = [], [], []
    for k in range(num_neurons):
        flat = np.asarray(Ain_memmap[k], np.float32).reshape((-1,), order='F')
        nz = np.nonzero(flat)[0]
        rows_all.append(nz)
        cols_all.append(np.full(len(nz), k, dtype=np.int64))
        vals_all.append(flat[nz])
    rows = np.concatenate(rows_all) if rows_all else np.empty(0, np.int64)
    cols = np.concatenate(cols_all) if cols_all else np.empty(0, np.int64)
    vals = np.concatenate(vals_all) if vals_all else np.empty(0, np.float32)
    return coo_matrix((vals, (rows, cols)), shape=(d1 * d2, num_neurons)).tocsc()


def movie_to_disk(images, name="Yinit"):
    """Copy a (d1, d2, T) float32 movie (memmap or ndarray) to a fresh .npy
    disk array blockwise and return the memmap view."""
    d1, d2, T = images.shape
    Yd = disk_array((d1, d2, T), np.float32, name=name)
    for s in chunk_slices(T, d_pixels=d1 * d2):
        Yd[..., s] = images[..., s]
    Yd.flush()
    return Yd


def streamed_svd_rows(Y2d, row_indices, nb, n_iter=3, block=None, seed=0):
    """Randomized SVD of the row-submatrix Y2d[row_indices, :] without ever
    materializing it. Returns (U_nb (n_rows, nb), s (nb,), Vt (nb, T)) with
    f = Vt (nb x T) as the temporal background basis.

    Y2d: (d, T) memmap/array; row_indices: 1-D int array of rows to use.

    Rows are processed in sequential row-panel order: a panel of consecutive
    rows is viewed (zero-copy) from Y2d, the 2-D products run directly on the
    strided memmap view (numpy reads it page-by-page), and only the requested
    rows are gathered from each small result.  The earlier per-frame-block
    fancy gather ``Y2d[np.ix_(rows, frame_block)]`` touched every requested
    row with stride T*4 bytes and forced one page read per requested row per
    small frame slice (~20x slower on a disk-backed movie; measured 465 s ->
    21 s for a 258k-row, 34982-frame case).  Row-side products keep the same
    ascending frame-block accumulation order as before; the column-side
    products (Y^T @ Q and Bt = Q^T @ Y) now accumulate over row panels
    instead of a single full-row gemm, which only changes float32 reduction
    order at the ~1e-6 relative level (same order as
    streamed_local_correlations_transposed).

    row_indices must be unique (the callers pass np.flatnonzero results);
    the output row order follows row_indices.

    RAM: O(panel * T * 4) is a virtual view only; one frame block of the
    panel is touched at a time (~128 MiB cap for the panel) + O(d_nb * k).
    """
    rng = np.random.default_rng(seed)
    T = Y2d.shape[1]
    d_rows = Y2d.shape[0]
    row_indices = np.asarray(row_indices)
    n_rows = len(row_indices)
    block = block or stream_block(d_rows)
    p = min(4, max(0, n_rows - nb))
    k = nb + p
    Omega = rng.standard_normal((T, k)).astype(np.float32)

    # membership/position maps over the physical rows of Y2d.  The usual
    # caller (np.flatnonzero(not_px)) passes ascending rows; positions keep
    # the caller's row order for any ordering.
    row_mask = np.zeros(d_rows, dtype=bool)
    row_mask[row_indices] = True
    out_pos = np.full(d_rows, -1, dtype=np.int64)
    out_pos[row_indices] = np.arange(n_rows, dtype=np.int64)
    panel = max(1, (128 << 20) // max(1, T * 4))

    def _row_panels():
        """Yield (out_positions, row_sel, panel) per row panel.

        ``panel`` is a raw (memmap) view of all rows in the panel; products
        run on the view directly (zero-copy; the 2-D gemm on a strided view
        is faster than copying a selected subset of rows first) and the
        requested rows are taken from the result.  ``row_sel`` is the boolean
        mask of requested rows inside the panel and ``out_positions`` the
        output row index of each of them.
        """
        for r0 in range(0, d_rows, panel):
            r1 = min(r0 + panel, d_rows)
            sel = row_mask[r0:r1]
            if not sel.any():
                continue
            yield out_pos[r0:r1][sel], sel, Y2d[r0:r1]


    def _frame_blocks():
        for sl in chunk_slices(T, block, d_pixels=d_rows):
            yield sl.start, sl.stop

    def apply_Yt(vec_or_mat_cols):
        """Y2d[rows, :] @ cols -> (n_rows, k); frame blocks accumulate in
        ascending order (per-row arithmetic unchanged)."""
        cols = vec_or_mat_cols
        out = np.zeros((n_rows, cols.shape[1]), np.float32)
        for pos, sel, view in _row_panels():
            acc = np.zeros((view.shape[0], cols.shape[1]), np.float32)
            for s, e in _frame_blocks():
                acc += np.asarray(view[:, s:e], np.float32) @ cols[s:e]
            out[pos] = acc[sel]
        return out

    def apply_YtT(mat_rows):
        """Y2d[rows, :].T @ mat_rows -> (T, k), accumulated over row panels."""
        out = np.zeros((T, mat_rows.shape[1]), np.float32)
        for pos, sel, view in _row_panels():
            w = np.zeros((view.shape[0], mat_rows.shape[1]), np.float32)
            w[sel] = mat_rows[pos]
            for s, e in _frame_blocks():
                out[s:e] += np.asarray(view[:, s:e], np.float32).T @ w
        return out

    Q = apply_Yt(Omega)                       # (n_rows, k)
    Q, _ = np.linalg.qr(Q)
    for _ in range(n_iter):
        Z = apply_YtT(Q)                      # (T, k)
        Z, _ = np.linalg.qr(Z)
        Q = apply_Yt(Z)                       # (n_rows, k)
        Q, _ = np.linalg.qr(Q)
    Bt = np.zeros((k, T), np.float32)
    for pos, sel, view in _row_panels():
        w = np.zeros((view.shape[0], k), np.float32)
        w[sel] = Q[pos]
        for s, e in _frame_blocks():
            Bt[:, s:e] += w.T @ np.asarray(view[:, s:e], np.float32)
    Ub, s_vals, Vt = np.linalg.svd(Bt, full_matrices=False)
    U = Q @ Ub[:, :nb]
    Vt = Vt[:nb]
    s_vals = s_vals[:nb]
    # NOTE: 不做 abs——abs 会破坏 U 的正交性。符号规范交给调用方（背景分解
    # 的非负性由 spatial.py 侧用 HALS 精修处理）。
    return U, s_vals, Vt
