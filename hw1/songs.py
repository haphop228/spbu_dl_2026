"""Прогноз года песни по таблицам соревнования."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from hw1.optimizers import AdamW


def load_data(data):
    train = pd.read_csv(data / "train_x.csv", index_col=0)
    years = pd.read_csv(data / "train_y.csv", index_col=0)["year"]
    test = pd.read_csv(data / "test_x.csv", index_col="id")
    for frame in (train, years, test):
        if frame.index.hasnans or not frame.index.is_unique:
            raise ValueError("В таблицах нужны уникальные индексы без пропусков")
    if set(train.index) != set(years.index):
        raise ValueError("Индексы в train_x и train_y не совпадают")
    if set(train.columns) != set(test.columns) or train.empty:
        raise ValueError("Наборы признаков train и test должны совпадать")
    if len(train) < 3 or test.empty:
        raise ValueError("Нужно хотя бы три строки train и одна строка test")

    # Совмещаем год с признаками по индексу. Сами индексы в сеть не передаём.
    x = torch.from_numpy(train.to_numpy(dtype="float32", copy=True))
    y = torch.from_numpy(years.loc[train.index].to_numpy(dtype="float32", copy=True))
    x_test = torch.from_numpy(test[train.columns].to_numpy(dtype="float32", copy=True))
    if not all(torch.isfinite(t).all() for t in (x, y, x_test)):
        raise ValueError("Признаки и годы должны быть конечными числами")
    return x, y, x_test, test.index


def transform(x_train, x_eval):
    """Масштаб определяем только по обучающей части, сжимаем длинные хвосты."""
    std, mean = torch.std_mean(x_train, dim=0, unbiased=False)
    scale = torch.where(std > 0, std, 1.0)
    return torch.asinh((x_train - mean) / scale), torch.asinh((x_eval - mean) / scale)


def scores(predictions, years):
    # В файл соревнования попадают только целые годы.
    error = predictions.round() - years
    mse = error.square().mean()
    return {
        "mse": mse.item(),
        "mae": error.abs().mean().item(),
        "rmse": mse.sqrt().item(),
    }


def fit(x, y, x_eval, optimizer_class, epochs, args, y_eval=None):
    # Одинаковые начальные веса, маски dropout и порядок примеров для сравнения.
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    x, x_eval = transform(x, x_eval)
    center, scale = y.mean(), y.std(unbiased=False).clamp_min(1.0)
    y_scaled = (y - center) / scale
    model = nn.Sequential(
        nn.Linear(x.shape[1], 256),
        nn.LayerNorm(256),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(256, 128),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(128, 1),
    )
    optimizer = optimizer_class(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.MSELoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        for batch in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[batch]).squeeze(1), y_scaled[batch])
            loss.backward()
            optimizer.step()

        # При обучении на всех данных test нужен только после последней эпохи.
        if y_eval is None and epoch < epochs:
            continue
        model.eval()
        with torch.no_grad():
            outputs = torch.cat([model(b) for b in x_eval.split(args.batch_size)])
            pred = outputs.squeeze(1) * scale + center
        if not torch.isfinite(pred).all():
            raise ValueError("Модель выдала некорректный прогноз")
        pred = pred.clamp(y.min(), y.max())
        if y_eval is not None:
            history.append({"epoch": epoch, **scores(pred, y_eval)})
    return pred, history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Папка с CSV конкурса")
    parser.add_argument("--out", type=Path, default=Path("results/songs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("--epochs, --batch-size и --lr должны быть положительными")

    x, y, x_test, test_ids = load_data(args.data)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(args.seed))
    n_valid = max(1, len(x) // 5)
    valid, train = order[:n_valid], order[n_valid:]
    x_train, y_train, x_valid, y_valid = x[train], y[train], x[valid], y[valid]
    baseline = y_train.mean().round()
    report = {
        "seed": args.seed,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "metric": "mse",
        "n_train": len(train),
        "n_valid": len(valid),
        "baseline_year": int(baseline.item()),
        "baseline": scores(baseline, y_valid),
    }
    print("Константный прогноз", report["baseline"])
    for name, optimizer in (("torch", torch.optim.AdamW), ("custom", AdamW)):
        _, history = fit(
            x_train, y_train, x_valid, optimizer, args.epochs, args, y_valid
        )
        best = min(history, key=lambda row: row["mse"])
        report[name] = {"history": history, "best": best}
        print(name, best)

    # Обучаем одну модель с собственным AdamW с нуля на всём train.
    epochs = report["custom"]["best"]["epoch"]
    pred, _ = fit(x, y, x_test, AdamW, epochs, args)
    submission = pd.DataFrame({"index": test_ids, "year": pred.round().long().tolist()})
    args.out.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.out / "submission.csv", index=False)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
