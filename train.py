"""Two-process training with torch.distributed (gloo) on Windows.

Run: python train.py --procs 2 --out reports/distributed.json
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.utils.data import DistributedSampler, TensorDataset


class TinyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(16 * 8 * 8, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def make_data(n: int = 768, seed: int = 3) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 32, 32, generator=generator)
    label = (x.mean(dim=(1, 2, 3)) + 0.25 * torch.randn(n, generator=generator)) > 0
    x[label] += 0.35
    return TensorDataset(x, label.long())


def _loss(model, loader, device) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            total += nn.functional.cross_entropy(model(batch_x.to(device)), batch_y.to(device)).item() * len(batch_y)
            count += len(batch_y)
    return total / max(count, 1)


def worker(rank: int, world: int, data_file: str, out_file: str) -> None:
    init_file = Path(data_file).with_name("init")
    dist.init_process_group(
        "gloo",
        init_method=f"file:///{init_file.as_posix().lstrip('/')}",
        rank=rank,
        world_size=world,
        timeout=__import__("datetime").timedelta(minutes=5),
    )
    try:
        torch.manual_seed(rank + 1)
        dataset = torch.load(data_file, weights_only=False)
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True)
        loader = torch.utils.data.DataLoader(dataset, batch_size=64, sampler=sampler)
        model = nn.parallel.DistributedDataParallel(TinyCNN())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

        started = time.perf_counter()
        losses = []
        for _epoch in range(2):
            model.train()
            sampler.set_epoch(_epoch)
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
            losses.append(round(_loss(model, loader, "cpu"), 4))
        checksum = round(float(model.module.head[-1].weight.detach().sum()), 4)
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, {"rank": rank, "samples": len(sampler),
                                           "losses": losses, "checksum": checksum})
        if rank == 0:
            elapsed = round(time.perf_counter() - started, 3)
            payload = {
                "world_size": world,
                "backend": dist.get_backend(),
                "samples": len(dataset),
                "epochs": 2,
                "seconds": elapsed,
                "samples_per_second": round(len(dataset) * 2 / elapsed, 1),
                "ranks": sorted(gathered, key=lambda item: item["rank"]),
            }
            Path(out_file).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--procs", type=int, default=2)
    parser.add_argument("--out", default="reports/distributed.json")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        data_file = str(Path(tmp) / "data.pt")
        torch.save(make_data(), data_file)
        mp.spawn(worker, args=(args.procs, data_file, str(out.resolve())),
                 nprocs=args.procs, join=True)
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
