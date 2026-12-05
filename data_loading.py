"""Memory-light access to the large demand tensors (E1).

`dd_*.npy` of the NYC scenario are float64 (10080, 242, 242) = 4.7 GB each.  They are opened
with ``mmap_mode='r'`` and every full-array reduction is streamed in chunks of whole minutes.
Small arrays (grid scenarios) keep the original in-memory numpy expressions so results stay
bit-identical.
"""
import numpy as np

STREAM_THRESHOLD_BYTES = 256 * 1024 * 1024
CHUNK_STEPS = 720


def load_demand(path, mmap=True):
    """Open a demand tensor; large arrays stay memory mapped, small ones are loaded."""
    array = np.load(path, mmap_mode="r" if mmap else None)
    if mmap and array.nbytes <= STREAM_THRESHOLD_BYTES:
        array = np.array(array)
    return array


def _is_large(dd):
    return dd.nbytes > STREAM_THRESHOLD_BYTES


def mean_std_over_time(dd, chunk=CHUNK_STEPS):
    """np.mean(dd, axis=0), np.std(dd, axis=0) without materialising dd or dd - mean."""
    if not _is_large(dd):
        return np.mean(dd, axis=0), np.std(dd, axis=0)
    total = np.zeros(dd.shape[1:], dtype=np.float64)
    for a in range(0, dd.shape[0], chunk):
        total += np.sum(dd[a:a + chunk], axis=0, dtype=np.float64)
    mean = total / dd.shape[0]
    squares = np.zeros_like(total)
    for a in range(0, dd.shape[0], chunk):
        squares += np.sum((dd[a:a + chunk] - mean[None]) ** 2, axis=0)
    return mean, np.sqrt(squares / dd.shape[0])


def weighted_series(dd, weights, chunk=CHUNK_STEPS):
    """sum_{ij} dd[t, i, j] * weights[i, j] for every t, streamed in chunks."""
    out = np.empty(dd.shape[0], dtype=np.float64)
    w = np.asarray(weights)[None]
    for a in range(0, dd.shape[0], chunk):
        out[a:a + chunk] = np.sum(np.asarray(dd[a:a + chunk]) * w, axis=(1, 2))
    return out


def total_series(dd, chunk=CHUNK_STEPS):
    out = np.empty(dd.shape[0], dtype=np.float64)
    for a in range(0, dd.shape[0], chunk):
        out[a:a + chunk] = np.sum(np.asarray(dd[a:a + chunk]), axis=(1, 2))
    return out
