"""Dataset loaders (MNIST, CIFAR-10) and cached test-latent extraction."""
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

_ROOT = "./data"


def get_loaders(dataset, batch):
    if dataset == "mnist":
        train_tf = transforms.Compose([
            transforms.RandomAffine(0, translate=(0.1, 0.1)), transforms.ToTensor()])
        test_tf = transforms.ToTensor()
        tr = datasets.MNIST(_ROOT, train=True, download=True, transform=train_tf)
        te = datasets.MNIST(_ROOT, train=False, download=True, transform=test_tf)
    else:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
            transforms.ToTensor()])
        test_tf = transforms.ToTensor()
        tr = datasets.CIFAR10(_ROOT, train=True, download=True, transform=train_tf)
        te = datasets.CIFAR10(_ROOT, train=False, download=True, transform=test_tf)
    # num_workers=0: avoids /dev/shm worker aborts when 8 processes load at once
    tl = DataLoader(tr, batch_size=batch, shuffle=True, num_workers=0, drop_last=True)
    el = DataLoader(te, batch_size=batch, shuffle=False, num_workers=0)
    return tl, el


@torch.no_grad()
def extract_latents(codec, loader, device, n_max):
    """Run the encoder over a loader; return clean latents Z [N,K] complex + labels + images."""
    codec.eval()
    Zs, Ys, imgs = [], [], []
    for x, y in loader:
        x = x.to(device)
        z = codec.encode(x)
        Zs.append(z)
        Ys.append(y.to(device))
        imgs.append(x)
        if sum(len(t) for t in Zs) >= n_max:
            break
    Z = torch.cat(Zs)[:n_max]
    Y = torch.cat(Ys)[:n_max]
    X = torch.cat(imgs)[:n_max]
    return Z, Y, X
