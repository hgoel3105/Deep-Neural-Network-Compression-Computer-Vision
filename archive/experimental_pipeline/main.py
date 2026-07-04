# main.py (simplified)
import argparse
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
from models.mlp import MLP
from compression.linear import CompressedLinear
from compression.pruning import prune_model_magnitude
from compression.quantization import quantize_layer_weights, reconstruct_weight_from_codebook
from utils.io import save_compressed_npz, huffman_compress_npz

def train_epoch(model, opt, loader, device):
    model.train()
    total = 0; correct = 0; loss_sum=0.0
    for x,y in loader:
        x = x.to(device).float()
        y = y.to(device).long()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        pred = logits.argmax(dim=1)
        total += x.shape[0]
        correct += (pred==y).sum().item()
        loss_sum += loss.item()*x.shape[0]
    return loss_sum/total, correct/total

def eval_model(model, loader, device):
    model.eval()
    total=0; correct=0
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device).float()
            y = y.to(device).long()
            logits = model(x)
            pred = logits.argmax(dim=1)
            total += x.shape[0]
            correct += (pred==y).sum().item()
    return correct/total

def run_pipeline(data_dir, device='cuda'):
    (X_train,y_train),(X_test,y_test),feat_dim = __import__('data').__dict__['make_feature_dataloaders'](data_dir)
    # wrap in dataloaders
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=128, shuffle=True)
    test_loader  = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)), batch_size=128)
    # Baseline
    model = MLP(input_dim=feat_dim, hidden_dims=[1024,512], num_classes=len(np.unique(y_train))).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(10):
        train_epoch(model,opt,train_loader,device)
    base_acc = eval_model(model, test_loader, device)
    print("Baseline acc:", base_acc)
    # Replace linears with CompressedLinear (recreate model)
    comp_model = MLP(input_dim=feat_dim, hidden_dims=[1024,512], num_classes=len(np.unique(y_train)),
                    use_compressed_linear=True, compressed_linear_cls=CompressedLinear).to(device)
    # copy weights from baseline
    def copy_params(src, dst):
        for (n1,m1),(n2,m2) in zip(src.named_modules(), dst.named_modules()):
            if isinstance(m1, torch.nn.Linear) and isinstance(m2, CompressedLinear):
                m2.weight.data.copy_(m1.weight.data)
                if m1.bias is not None:
                    m2.bias.data.copy_(m1.bias.data)
    copy_params(model, comp_model)
    # Apply pruning: e.g. global sparsity 0.9 (prune 90% weights)
    from compression.pruning import prune_model_magnitude
    prune_model_magnitude(comp_model, global_sparsity=0.9)
    # Fine-tune pruned network
    opt = torch.optim.SGD(comp_model.parameters(), lr=1e-3, momentum=0.9)
    for epoch in range(5):
        train_epoch(comp_model,opt,train_loader,device)
    acc_after_prune = eval_model(comp_model, test_loader, device)
    print("After prune acc:", acc_after_prune)
    # Quantize layers
    layers = [(n,m) for n,m in comp_model.named_modules() if isinstance(m, CompressedLinear)]
    layer_dict = {}
    for name,layer in layers:
        quantize_layer_weights(layer, k=32, init='linear')
        reconstruct_weight_from_codebook(layer)
        # Save metadata for serialization
        values, col_diffs, row_ptr = layer.export_sparse_csr()
        layer_dict[name] = {'values':values, 'col_diffs':col_diffs, 'row_ptr':row_ptr, 'codebook': getattr(layer,'codebook', np.array([]))}
    save_compressed_npz('compressed_model.npz', layer_dict, meta={'num_classes': comp_model.fc3.out_features})
    huffman_compress_npz('compressed_model.npz', 'compressed_model.huff')
