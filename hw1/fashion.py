"""Задания 1 и 3. Измерения на FashionMNIST до обучения и после каждой эпохи."""

import argparse
import csv
import itertools
import math
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import FashionMNIST

from hw1.optimizers import Adam, AdamW, Momentum, RMSProp

ACTIVATIONS = {
    "ReLU": nn.ReLU(),
    "Tanh": nn.Tanh(),
    "Identity": nn.Identity(),
    "LeakyReLU": nn.LeakyReLU(0.1),
}
INITIALIZATIONS = ("constant", "normal", "xavier", "fan_in")
OPTIMIZERS = {
    "SGD": (torch.optim.SGD, 0.03),
    "Momentum": (Momentum, 0.01),
    "RMSProp": (RMSProp, 0.0003),
    "Adam": (Adam, 0.001),
    "AdamW": (AdamW, 0.001),
}


class BaseNetwork(nn.Module):
    def __init__(
        self, act_fn, input_size=784, num_classes=10, hidden_sizes=(512, 256, 256, 128)
    ):
        super().__init__()
        sizes = [input_size, *hidden_sizes]
        self.layers = nn.ModuleList()
        for n_in, n_out in itertools.pairwise(sizes):
            self.layers.extend([nn.Linear(n_in, n_out), deepcopy(act_fn)])
        self.layers.append(nn.Linear(sizes[-1], num_classes))

    def forward(self, x, outputs=None):
        x = x.flatten(1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if outputs is not None:
                prefix = "L" if isinstance(layer, nn.Linear) else "A"
                outputs[f"{prefix}{i // 2 + 1}"] = x
        return x


def initialize(model, activation, method):
    """Смещений на старте нет. Последний слой выдаёт линейные логиты."""
    gains = {
        "ReLU": math.sqrt(2),
        "Tanh": 5 / 3,
        "Identity": 1.0,
        "LeakyReLU": math.sqrt(2 / (1 + 0.1**2)),
    }
    for layer in model.layers:
        if not isinstance(layer, nn.Linear):
            continue
        nn.init.zeros_(layer.bias)
        if method == "constant":
            nn.init.constant_(layer.weight, 0.001)
        elif method == "normal":
            nn.init.normal_(layer.weight, std=0.01)
        elif method == "xavier":
            nn.init.xavier_normal_(layer.weight)
        elif method == "fan_in":
            gain = 1.0 if layer is model.layers[-1] else gains[activation]
            nn.init.normal_(layer.weight, std=gain / math.sqrt(layer.in_features))
        else:
            raise ValueError(method)


def diagnostics(model, x, y):
    outputs = {}
    loss = F.cross_entropy(model(x, outputs), y)
    gradients = torch.autograd.grad(loss, tuple(outputs.values()))
    for (name, output), grad in zip(outputs.items(), gradients):
        yield {
            "layer": name,
            "output_rms": output.detach().square().mean().sqrt().item(),
            "grad_rms": grad.square().mean().sqrt().item(),
        }


def load_data(root, limit):
    # В стандартном списке зеркал torchvision для этого набора только HTTP.
    FashionMNIST.mirrors = ["https://fashion-mnist.s3.eu-central-1.amazonaws.com/"]
    dataset = FashionMNIST(root, train=True, download=True)
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(2026))
    valid, train = order[:5000], order[5000:][:limit]
    x = dataset.data[train].float() / 255
    std, mean = torch.std_mean(x, unbiased=False)
    train_set = ((x - mean) / std, dataset.targets[train])
    valid_set = (
        (dataset.data[valid].float() / 255 - mean) / std,
        dataset.targets[valid],
    )
    return train_set, valid_set


def train_epoch(model, optimizer, dataset, batch_size, generator):
    x, y = dataset
    model.train()
    loss_sum = norm_sum = 0.0
    batches = torch.randperm(len(y), generator=generator).split(batch_size)
    for indices in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[indices]), y[indices])
        loss.backward()
        # Общая L2-норма всех градиентов до шага, без обрезания.
        norms = [p.grad.norm() for p in model.parameters()]
        norm_sum += torch.stack(norms).norm().item()
        loss_sum += loss.item() * len(indices)
        optimizer.step()
    if not math.isfinite(loss_sum + norm_sum):
        raise FloatingPointError("Ошибка или норма градиента стала NaN или бесконечной")
    return loss_sum / len(y), norm_sum / len(batches)


@torch.no_grad()
def evaluate(model, dataset):
    model.eval()
    x, y = dataset
    logits = torch.cat([model(batch) for batch in x.split(1024)])
    loss = F.cross_entropy(logits, y).item()
    accuracy = (logits.argmax(dim=1) == y).float().mean().item()
    return loss, accuracy


def weights(model):
    return torch.cat(
        [
            layer.weight.detach().flatten()
            for layer in model.layers
            if isinstance(layer, nn.Linear)
        ]
    )


def histograms(snapshots):
    # Общие границы гарантируют сопоставимость частот и охватывают все веса.
    radius = max(w.abs().max().item() for w in snapshots.values())
    edges = torch.linspace(-radius, radius, 301)
    for (optimizer, seed, epoch), w in snapshots.items():
        counts = torch.histogram(w, bins=edges).hist
        for left, right, count in zip(edges, edges[1:], counts):
            yield {
                "optimizer": optimizer,
                "seed": seed,
                "epoch": epoch,
                "left": left.item(),
                "right": right.item(),
                "count": int(count),
            }


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    train, valid = load_data(args.data, args.limit)
    probe = tuple(t[:512] for t in train)
    history, layers, snapshots = [], [], {}
    for activation, act_fn in ACTIVATIONS.items():
        for init in INITIALIZATIONS:
            compare = activation == "ReLU" and init == "fan_in"
            for seed in args.seeds:
                config = {"activation": activation, "init": init, "seed": seed}
                torch.manual_seed(seed)
                base = BaseNetwork(act_fn)
                initialize(base, activation, init)
                layers.extend({**config, **row} for row in diagnostics(base, *probe))
                for name in OPTIMIZERS if compare else ["SGD"]:
                    model = deepcopy(base)
                    cls, lr = OPTIMIZERS[name]
                    optimizer = cls(model.parameters(), lr=lr)
                    generator = torch.Generator().manual_seed(seed)
                    if compare:
                        snapshots[name, seed, 0] = weights(model)
                    for epoch in range(1, args.epochs + 1):
                        loss, grad = train_epoch(
                            model, optimizer, train, args.batch_size, generator
                        )
                        val_loss, acc = evaluate(model, valid)
                        history.append(
                            dict(
                                **config,
                                optimizer=name,
                                epoch=epoch,
                                train_loss=loss,
                                val_loss=val_loss,
                                val_accuracy=acc,
                                grad_norm=grad,
                            )
                        )
                    if compare:
                        snapshots[name, seed, args.epochs] = weights(model)
                    print(
                        activation,
                        init,
                        seed,
                        name,
                        f"CE={val_loss:.4f} acc={acc:.2%}",
                        flush=True,
                    )

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "diagnostics.csv", layers)
    write_csv(args.out / "history.csv", history)
    write_csv(args.out / "weights.csv", list(histograms(snapshots)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("hw1/results/fashion"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--limit", type=int, help="Сократить train для пробного запуска"
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("Размеры выборки и батча и число эпох должны быть положительными")
    torch.set_num_threads(4)
    run(args)
