## WindowedOptimized file variants

Run all commands from `WindowedOptimized/`. The shared capture files are read from `../data`; generated arrays and models are written to the local `data/` and `model/` folders.

### Standard optimized windowing

`chop-by-session.py`, `process-to-datasets.py`, `train-classifiers.py`, and `load-model.py` are the default pipeline. They create windows from the full session corpus, then split those windows into train, validation, and test sets.

`train-classifiers-mod.py` is a parallel-run helper for this same data layout. It trains one window size / step size / dataset combination per invocation instead of training the full grid in one run:

```bash
python train-classifiers-mod.py --window-size 4 --window-step 1 --ss 0
```

### Split-before-window variants (`-mod2`)

The `-mod2` scripts are separate variants for the window-after-split experiment. They split raw sessions into test and four folds before windowing, remove windows shared across partitions, and write per-fold train/validation files.

Use the three `-mod2` scripts together; their outputs are not compatible with the default training and loading scripts:

```bash
python process-to-datasets-mod2.py --cpu-num 1 --test-fraction 0.20 --seed 3
python train-classifiers-mod2.py --window-size 4 --window-step 1 --ss 0
python load-model-mod2.py --n 0 --k 0 --window-size 4 --window-step 1 --ss 0
```

`train-classifiers-mod2.py` and `load-model-mod2.py` require explicit `--window-size`, `--window-step`, and `--ss` values. Models are written under `model/ws<size>-step<step>-ss<ss>/`. `load-model-mod2.py` reports out-of-fold validation results and the averaged four-model test result.
