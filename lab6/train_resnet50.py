# train_resnet50_torch.py
import os, csv, math, random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models, transforms
from PIL import Image


NUM_CLASSES = 6
IMG_SIZE = 224
BATCH = 32
EPOCHS = 10
SEED = 0

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def read_pairs(data_dir):
    data_dir = Path(data_dir)
    labels = {}
    with open(data_dir/"labels.txt", newline="") as f:
        for row in csv.reader(f):
            if not row: continue
            img_id, y = row[0].strip(), int(row[1].strip())
            labels[img_id] = y
    pairs = []
    for k,v in labels.items():
        p = data_dir / f"{k}.png"
        if p.exists():
            pairs.append((str(p), v))
    return pairs

class SignsDS(Dataset):
    def __init__(self, pairs, training=False):
        self.pairs = pairs
        # ImageNet statistics
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        aug = []
        if training:
            aug += [
                transforms.RandomResizedCrop(IMG_SIZE, scale=(0.9, 1.05), ratio=(0.95, 1.05)),
                transforms.RandomAffine(degrees=10, translate=(0.06, 0.06), scale=(0.92, 1.08)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.03),
                # no horizontal flip to avoid swapping left/right
            ]
        else:
            aug += [transforms.Resize((IMG_SIZE, IMG_SIZE))]
        self.tf = transforms.Compose(aug + [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def __len__(self): return len(self.pairs)

    def __getitem__(self, i):
        path, y = self.pairs[i]
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)       # <-- convert here
        img = self.tf(pil)               # <-- pass PIL to transforms
        return img, y

def make_model():
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    net = models.resnet50(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, NUM_CLASSES)
    return net

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    ce = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += ce(logits, y).item() * y.size(0)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return loss_sum/total, correct/total

def train(data_path, out_path, epochs=EPOCHS, batch=BATCH):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    pairs = read_pairs(data_path)
    # stratified split
    labels = [y for _,y in pairs]
    # simple 80/20 split with fixed seed
    n = len(pairs); n_val = max(1, int(0.2*n))
    random.Random(SEED).shuffle(pairs)
    val_pairs = pairs[:n_val]; train_pairs = pairs[n_val:]

    train_ds = SignsDS(train_pairs, training=True)
    val_ds   = SignsDS(val_pairs,   training=False)
    train_ld = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0, pin_memory=True)
    val_ld   = DataLoader(val_ds,   batch_size=batch, shuffle=False, num_workers=0, pin_memory=True)

    model = make_model().to(device)
    # warmup: train head heavier
    params = [
        {"params": [p for n,p in model.named_parameters() if n.startswith("fc.")], "lr": 3e-3},
        {"params": [p for n,p in model.named_parameters() if not n.startswith("fc.")], "lr": 3e-4},
    ]
    print("FUCK")
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    print("FUCK2")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    print("FUCK3")
    ce = nn.CrossEntropyLoss()
    print("FUCKFUCKcccc")
    best_acc, best_state = 0.0, None
    for ep in range(1, epochs+1):
        model.train()
        running = 0.0; seen = 0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = ce(logits, y)
            loss.backward()
            opt.step()
            running += loss.item() * y.size(0); seen += y.size(0)
        print("FUCKFaa")
        sched.step()
        print("FUCKFab")
        val_loss, val_acc = evaluate(model, val_ld, device)
        tr_loss = running/seen
        print(f"Epoch {ep:02d}/{epochs}  train_loss={tr_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu() for k,v in model.state_dict().items()}

    # save best
    if best_state is None:
        best_state = model.state_dict()
    print("FUCKFUCK")
    torch.save({"state_dict": best_state, "num_classes": NUM_CLASSES}, out_path)
    print("FUCKFUCKFFFFFFUUUUUCCCKKKKK!")
    print(f"Saved best model to {out_path} (val_acc={best_acc:.4f})")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--model_out", default="resnet50_signs.pt")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    args = ap.parse_args()
    train(args.data_path, args.model_out, args.epochs, args.batch)
