"""Train one small ResNet on a CIFAR-10 subset with one regularizer setting.

Saves per-example losses of members (training examples) and non-members
(held-out examples never used in training) so that attack.py can run the
membership inference attack, plus accuracy numbers for the generalization gap.

Examples:
    python train.py --reg weight_decay --strength 0.005 --seed 0
    python train.py --reg none --device cpu          # force CPU
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# --------------------------------------------------------------- device
def get_device(requested="auto"):
    """Pick the fastest available device: CUDA (NVIDIA / Colab), MPS (Apple M-series), else CPU."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------------------------------------------- data
def load_cifar10(root=DATA_DIR):
    from torchvision.datasets import CIFAR10  # imported lazily
    tr = CIFAR10(root, train=True, download=True)
    te = CIFAR10(root, train=False, download=True)
    f = lambda d: (torch.tensor(d.data).permute(0, 3, 1, 2).float() / 255.0,
                   torch.tensor(d.targets))
    return f(tr), f(te)


def fake_cifar(n_train=2000, n_test=500, seed=0):
    """Random class-dependent images. ONLY for smoke-testing the code."""
    g = torch.Generator().manual_seed(seed)
    protos = torch.rand(10, 3, 32, 32, generator=g)

    def make(n):
        y = torch.randint(0, 10, (n,), generator=g)
        x = (protos[y] * 0.5 + torch.rand(n, 3, 32, 32, generator=g) * 0.5)
        return x, y
    return make(n_train), make(n_test)


def normalize(x):
    m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def augment(x, level):
    """GPU augmentation. level 1 = flip, 2 = + random crop, 3 = + random erasing."""
    if level <= 0:
        return x
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    if level >= 2:  # random crop with 4-pixel padding
        xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
        i = torch.randint(0, 9, (n,), device=x.device)
        j = torch.randint(0, 9, (n,), device=x.device)
        idx = torch.arange(32, device=x.device)
        rows = (i.view(-1, 1) + idx.view(1, -1))  # n x 32
        cols = (j.view(-1, 1) + idx.view(1, -1))
        x = xp[torch.arange(n, device=x.device).view(-1, 1, 1, 1),
               torch.arange(3, device=x.device).view(1, 3, 1, 1),
               rows.view(n, 1, 32, 1), cols.view(n, 1, 1, 32)]
    if level >= 3:  # random erasing of an 8x8 patch
        ci = torch.randint(0, 25, (n,), device=x.device)
        cj = torch.randint(0, 25, (n,), device=x.device)
        idx = torch.arange(32, device=x.device)
        rm = ((idx.view(1, -1) >= ci.view(-1, 1)) & (idx.view(1, -1) < ci.view(-1, 1) + 8))
        cm = ((idx.view(1, -1) >= cj.view(-1, 1)) & (idx.view(1, -1) < cj.view(-1, 1) + 8))
        mask = (rm.view(n, 1, 32, 1) & cm.view(n, 1, 1, 32))
        x = x.masked_fill(mask, 0.5)
    return x


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                    nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        out = self.b2(self.c2(out))
        return F.relu(out + (x if self.sc is None else self.sc(x)))


class SmallResNet(nn.Module):
    """Small ResNet (~0.7M parameters): 3 stages x 2 blocks, widths 32/64/128."""
    def __init__(self, dropout=0.0, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(32), nn.ReLU())
        cfg = [(32, 32, 1), (32, 32, 1), (32, 64, 2), (64, 64, 1),
               (64, 128, 2), (128, 128, 1)]
        self.blocks = nn.Sequential(*[Block(*c) for c in cfg])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.blocks(self.stem(normalize(x)))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(self.drop(x))


# ------------------------------------------------------------- evaluate
@torch.no_grad()
def per_example_loss_acc(model, x, y, bs=500):
    model.eval()
    losses, correct = [], 0
    for k in range(0, len(x), bs):
        out = model(x[k:k + bs])
        losses.append(F.cross_entropy(out, y[k:k + bs], reduction="none"))
        correct += (out.argmax(1) == y[k:k + bs]).sum().item()
    return torch.cat(losses).cpu().numpy(), correct / len(x)


# ----------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reg", default="none",
                   choices=["none", "weight_decay", "augmentation", "dropout",
                            "label_smoothing", "early_stopping"])
    p.add_argument("--strength", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_train", type=int, default=5000)
    p.add_argument("--base_epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                   help="auto = CUDA, then Apple MPS, then CPU")
    p.add_argument("--fake_data", action="store_true",
                   help="random data, only to smoke-test the pipeline")
    a = p.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = get_device(a.device)
    print(f"device: {dev}", flush=True)

    (xtr, ytr), (xte, yte) = (fake_cifar(2 * a.n_train, 500, a.seed) if a.fake_data
                              else load_cifar10())
    # Permutation generated on the CPU for reproducibility on every backend.
    perm = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(a.seed))
    mem, non = perm[:a.n_train], perm[a.n_train:2 * a.n_train]
    xm, ym = xtr[mem].to(dev), ytr[mem].to(dev)       # members (training set)
    xn, yn = xtr[non].to(dev), ytr[non].to(dev)       # non-members (never trained on)
    xte, yte = xte.to(dev), yte.to(dev)

    wd = a.strength if a.reg == "weight_decay" else 0.0
    drop = a.strength if a.reg == "dropout" else 0.0
    ls = a.strength if a.reg == "label_smoothing" else 0.0
    aug = int(a.strength) if a.reg == "augmentation" else 0
    # Early stopping: stop after `strength` epochs. Note that the one-cycle learning
    # rate is still planned for base_epochs, so an early stop happens at a high LR.
    # This is a known property of this design and is discussed in the report.
    stop = int(a.strength) if a.reg == "early_stopping" else a.base_epochs
    stop = min(stop, a.base_epochs)

    model = SmallResNet(dropout=drop).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9,
                          weight_decay=wd, nesterov=True)
    steps_per_epoch = (a.n_train + a.bs - 1) // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.base_epochs * steps_per_epoch, pct_start=0.15)

    t0 = time.time()
    for ep in range(stop):
        model.train()
        order = torch.randperm(a.n_train).to(dev)
        for k in range(0, a.n_train, a.bs):
            idx = order[k:k + a.bs]
            xb = augment(xm[idx], aug)
            loss = F.cross_entropy(model(xb), ym[idx], label_smoothing=ls)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if (ep + 1) % 10 == 0 or ep + 1 == stop:
            _, tr_acc = per_example_loss_acc(model, xm, ym)
            _, te_acc = per_example_loss_acc(model, xte, yte)
            print(f"epoch {ep+1}/{stop} train_acc={tr_acc:.3f} test_acc={te_acc:.3f} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

    # Final evaluation ALWAYS on clean (un-augmented) images with plain cross-entropy
    # (no label smoothing), so the attack sees comparable losses across all models.
    lm, tr_acc = per_example_loss_acc(model, xm, ym)
    ln, non_acc = per_example_loss_acc(model, xn, yn)
    _, te_acc = per_example_loss_acc(model, xte, yte)

    tag = f"{a.reg}_{a.strength:g}_seed{a.seed}"
    os.makedirs(os.path.join(a.out, "losses"), exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "losses", tag + ".npz"),
                        member_loss=lm, nonmember_loss=ln)
    meta = dict(reg=a.reg, strength=a.strength, seed=a.seed, n_train=a.n_train,
                epochs_run=stop, train_acc=tr_acc, test_acc=te_acc,
                heldout_acc=non_acc, gap=tr_acc - te_acc,
                n_params=sum(p.numel() for p in model.parameters()),
                device=dev, seconds=round(time.time() - t0, 1), fake_data=a.fake_data)
    with open(os.path.join(a.out, "losses", tag + ".json"), "w") as f:
        json.dump(meta, f)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()