# compression/linear.py
import torch
import torch.nn as nn
import numpy as np

class CompressedLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
        # mask: 1 keeps weight, 0 pruned (buffer, not a parameter)
        self.register_buffer('mask', torch.ones_like(self.weight.data))
        # quantization metadata (populated during quantization)
        self.codebook = None       # numpy array of centroids
        self.indices = None        # uint array same shape as weight containing codebook indices
        self.reset_parameters()
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1/np.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
    def forward(self, x):
        # masked weight ensures pruned weights are zeroed
        return nn.functional.linear(x, self.weight * self.mask, self.bias)
    def apply_prune_mask(self, threshold):
        # zeros out small-magnitude weights and updates mask
        with torch.no_grad():
            keep_mask = (self.weight.abs() >= threshold).float()
            self.mask.data.copy_(keep_mask)
            self.weight.data.mul_(keep_mask)
    def set_mask_from_sparsity(self, sparsity_ratio):
        # keep top (1 - sparsity_ratio) of absolute weights
        with torch.no_grad():
            w = self.weight.abs().view(-1)
            k = int((1.0 - sparsity_ratio) * w.numel())
            if k < 1:
                threshold = float('inf')
            else:
                threshold = torch.kthvalue(w, w.numel()-k+1)[0].item()
            self.apply_prune_mask(threshold)
    def export_sparse_csr(self):
        # returns (values, col_idx_deltas, row_ptr) similar to CSR but with relative index diffs per row
        W = (self.weight * self.mask).cpu().numpy()  # out x in
        values = []
        col_diffs = []
        row_ptr = [0]
        for r in range(W.shape[0]):
            row = W[r]
            nz_cols = np.nonzero(row)[0]
            last = -1
            for c in nz_cols:
                values.append(row[c])
                diff = c - last if last >= 0 else c
                col_diffs.append(diff)
                last = c
            row_ptr.append(len(values))
        return np.array(values, dtype=np.float32), np.array(col_diffs, dtype=np.int32), np.array(row_ptr, dtype=np.int32)
