# compression/pruning.py
import torch
import numpy as np

def prune_model_magnitude(model, sparsity_dict=None, global_sparsity=None):
    """
    model: nn.Module (MLP with CompressedLinear or nn.Linear)
    sparsity_dict: dict(layer_name -> sparsity float in [0,1])
    global_sparsity: float, if provided override per-layer and apply globally by threshold over all weights
    """
    # if global sparsity requested, compute global threshold
    if global_sparsity is not None:
        all_weights = []
        for name, p in model.named_parameters():
            if 'weight' in name:
                all_weights.append(p.detach().abs().view(-1))
        all_concat = torch.cat(all_weights)
        k = int((1.0 - global_sparsity) * all_concat.numel())
        if k < 1:
            thresh = float('inf')
        else:
            thresh = torch.kthvalue(all_concat, all_concat.numel()-k+1)[0].item()
    for name, module in model.named_modules():
        if hasattr(module, 'weight'):
            sp = None
            if sparsity_dict and name in sparsity_dict:
                sp = sparsity_dict[name]
            if global_sparsity is not None:
                # apply threshold
                if isinstance(module, torch.nn.Linear):
                    mask = (module.weight.data.abs() >= thresh).float()
                    module.weight.data.mul_(mask)
                    # attach mask if it's CompressedLinear; otherwise set param to gated param
                    if hasattr(module, 'register_buffer'):
                        # for standard nn.Linear we can't easily register buffer now; prefer using CompressedLinear
                        pass
                else:
                    pass
            else:
                if sp is not None and hasattr(module, 'set_mask_from_sparsity'):
                    module.set_mask_from_sparsity(sp)
    return model
