# PyTorch distributed

Two-process DDP over gloo, with identical weight checksums.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py          # http://127.0.0.1:8800
pytest -q
```

## What it shows

- torch.multiprocessing.spawn with a file init method.
- DistributedSampler splits 768 samples across two ranks.
- DDP averages gradients every step.
- A post-training checksum must match across ranks.

## Result

| Metric | Value |
|---|---|
| World size | 2 |
| Backend | gloo |
| Samples | 768 |
| Throughput | ~2,010 /s |

Part of [AI Portfolio Lab](https://github.com/Irfandroid/ai-portfolio-lab). MIT licensed.
