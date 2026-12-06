# DNS-Cache-Poisoning-Detection

Reproduction, padding implementation, and runtime optimization of the DNS cache-poisoning deep-learning use case in Chapter 5 of [AI for Cybersecurity: A Handbook of Use Cases](https://psucybersecuritylab.github.io/book.pdf).
Original Repo: [AIforCybersecurity](https://github.com/PSUCyberSecurityLab/AIforCybersecurity)

## Versions

This repo holds four versions of the project:

- `Windowed/` — the original Chapter 5 sliding-window pipeline.
- `WindowedOptimized/` — the same sliding-window method with the optimized extraction, deduplication, bit conversion, storage.
- `Padded/` — the unoptimized zero-padded, length-matched session pipeline.
- `PaddedOptimized/` — the same padded method with the optimizations applied.

## Running

Install dependencies once from the repository root:

```
pip install -r requirements.txt
```

PyShark also needs Wireshark/tshark on PATH for the two unoptimized versions.

Each version reads the shared captures from the root `data/` folder and writes its own artifacts to its local `data/` folder. Run the commands from inside the chosen version folder:

```
cd Windowed          # or WindowedOptimized, Padded, PaddedOptimized
python chop-by-session.py
python process-to-datasets.py
python train-classifiers.py
python load-model.py --n 0 --k <model-id>
python run-time-optimization.py --n 0 --k <model-id>
python load-optimized-model.py --n 0 --k <model-id>
```

`--jobs` and `--cpu-num` are optional where a script exposes them. The optimized versions are fast without these options.
