# data/__init__.py
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import torch.nn as nn
import numpy as np

class FruitsDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        # expected structure: root_dir/train/<class>/*.jpg and root_dir/test/<class>/*.jpg
        self.root = os.path.join(root_dir, split)
        self.samples = []
        classes = sorted(os.listdir(self.root))
        self.class_to_idx = {c:i for i,c in enumerate(classes)}
        for c in classes:
            p = os.path.join(self.root, c)
            for fn in os.listdir(p):
                if fn.lower().endswith(('png','jpg','jpeg')):
                    self.samples.append((os.path.join(p,fn), self.class_to_idx[c]))
        self.transform = transform or transforms.Compose([
            transforms.Resize((128,128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406],
                                 std=[0.229,0.224,0.225]),
        ])
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img, label

def make_feature_extractor(backbone_name='resnet18', device='cuda'):
    # returns (model, feature_dim)
    if backbone_name == 'resnet18':
        model = models.resnet18(pretrained=True)
        # remove the final fc
        feat_dim = model.fc.in_features
        model.fc = nn.Identity()
    elif backbone_name == 'mobilenet_v2':
        model = models.mobilenet_v2(pretrained=True)
        feat_dim = model.classifier[1].in_features
        model.classifier = nn.Identity()
    else:
        raise ValueError(backbone_name)
    model = model.to(device).eval()
    return model, feat_dim

def extract_features(loader, model, device='cuda'):
    # returns features (N, D) and labels (N,)
    all_feats = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            feats = model(imgs)
            all_feats.append(feats.cpu().numpy())
            all_labels.append(labels.numpy())
    X = np.concatenate(all_feats, axis=0)
    y = np.concatenate(all_labels, axis=0)
    return X, y

def make_feature_dataloaders(data_dir, backbone='resnet18', batch_size=64, device='cuda'):
    train_ds = FruitsDataset(data_dir, 'train')
    test_ds  = FruitsDataset(data_dir, 'test')
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    model, feat_dim = make_feature_extractor(backbone, device=device)
    X_train, y_train = extract_features(train_loader, model, device=device)
    X_test, y_test   = extract_features(test_loader, model, device=device)
    return (X_train, y_train), (X_test, y_test), feat_dim
