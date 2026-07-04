# compression/quantization.py
import numpy as np
from sklearn.cluster import KMeans
import torch

def quantize_layer_weights(layer, k=32, init='linear'):
    """
    layer: CompressedLinear instance (weight and mask exist)
    returns: updates layer.codebook (np.array shape (k,)), layer.indices (np.int32 array same shape as weight)
    """
    W = (layer.weight.detach().cpu().numpy() * layer.mask.cpu().numpy())
    flat = W.flatten()
    # consider only nonzero (kept) weights for clustering
    nz_idx = np.nonzero(flat)[0]
    if nz_idx.size == 0:
        # nothing to quantize
        layer.codebook = np.zeros(k, dtype=np.float32)
        layer.indices = np.zeros_like(W, dtype=np.int32)
        return
    vals = flat[nz_idx].reshape(-1,1).astype(np.float32)
    # initialize centroids
    if init == 'linear':
        mn, mx = vals.min(), vals.max()
        init_centroids = np.linspace(mn, mx, k).reshape(-1,1)
        kmeans = KMeans(n_clusters=min(k, len(vals)), init=init_centroids[:min(k,len(vals)),:], n_init=1, random_state=0)
    else:
        kmeans = KMeans(n_clusters=min(k, len(vals)), random_state=0)
    kmeans.fit(vals)
    centers = kmeans.cluster_centers_.reshape(-1).astype(np.float32)
    labels = kmeans.labels_
    # build indices array (fill with 0 where pruned)
    idxs = np.zeros(flat.shape, dtype=np.int32)
    idxs[nz_idx] = labels.astype(np.int32)
    idxs = idxs.reshape(W.shape)
    layer.codebook = centers
    layer.indices = idxs
    # Optionally convert layer.weight to codebook lookups (non-differentiable). For fine-tuning, you can keep indices + update centroids by gradients grouped by label.
    return

def reconstruct_weight_from_codebook(layer):
    if layer.codebook is None or layer.indices is None:
        return
    wb = layer.codebook[layer.indices] * (layer.mask.cpu().numpy())
    with torch.no_grad():
        layer.weight.data.copy_(torch.from_numpy(wb).to(layer.weight.device))
