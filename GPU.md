# GPU training and validation

This package was statically reviewed. No local model execution or GPU runtime validation was performed. Commands below are for your target machine.

## Environment

Use a CUDA-enabled PyTorch installation matching your GPU and NVIDIA driver. One baseline consistent with the other repositories is Python 3.10/3.11 and Torch 2.5.1 with CUDA 12.1 wheels:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-gpu.txt
```

This is a dependency baseline, not a claim of a tested environment. For newer GPU architectures use a current supported build from the [official PyTorch selector](https://pytorch.org/get-started/locally/) and install `requirements.txt` instead of the baseline pins. Archived install commands are on the [official previous-versions page](https://pytorch.org/get-started/previous-versions/).

## Scan backend

- `torch`: portable reference recurrence implemented using checkpointed prefix-scan chunks. Runs on CPU or CUDA without extensions, but large images can be slow.
- `cuda`: upstream Mamba-1 selective scan. Recommended for full-size experiments on a compatible Linux CUDA machine. Missing kernels raise an error; there is no automatic algorithm substitution.

Install the optional CUDA scan after PyTorch. Follow the [upstream build instructions](https://github.com/state-spaces/mamba), ensuring the selected release has `selective_scan_cuda`. For upstream versions that make the Mamba-1 extension opt-in:

```bash
# Linux shell; match your CUDA toolkit/compiler to the installed Torch build.
MAMBA_KEEP_CUDA_BUILD=TRUE python -m pip install -r requirements-cuda-scan.txt --no-build-isolation
```

The optional source build is not a native Windows support claim. On Windows use `--backend torch`, or use a compatible Linux/WSL CUDA setup for the extension. This project calls only the selective scan operator; it does not require a replacement pretrained backbone. See [THIRD_PARTY.md](THIRD_PARTY.md).

## Prepare data

Supply your own datasets and train/validation manifests; see [README.md](README.md) and [docs/DATASETS.md](docs/DATASETS.md). Point `gpu_config.json` at the manifests. The default class order is ISPRS six-class; use the LoveDA config for seven-class raw labels. Paths inside a config resolve relative to that config file.

## Target-machine commands

```bash
python gpu.py doctor
python gpu.py train --dry-run
python gpu.py train
python gpu.py train --device cuda:1 --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
python gpu.py validate --checkpoint artifacts/gpu/best.pt --manifest data/potsdam/manifests/val.json
python gpu.py predict --checkpoint artifacts/gpu/best.pt --image data/example.tif
```

`doctor` queries the selected CUDA device. `doctor --probe` additionally opts into a tiny matrix forward/backward kernel diagnostic, not model validation. `--dry-run` prints the native command without importing Torch or reading datasets. GPU commands never fall back silently to CPU. The launcher runs relative data/argument paths from the repository root.

For the complete dataset profiles:

```bash
python run.py train --config configs/potsdam.json --device cuda:0 --backend cuda
python run.py train --config configs/vaihingen.json --device cuda:0 --backend cuda
python run.py train --config configs/loveda.json --device cuda:0 --backend cuda
```

## Memory and precision

The starting GPU profile uses batch 2, 256x256 crops, full configured model widths, four decoder stages and all method modules, FP32, block checkpointing, CPU inference accumulation, and 256x256 tiles with 64-pixel overlap. It is not the paper's batch-8/512x512 protocol and has no measured memory guarantee. Lower the batch size first if needed; changes to crop size, patch selection or architecture change the experiment and should be logged.

`--precision fp16` and `--precision bf16` opt into mixed precision. Losses, selective recurrence, K-means and graph/prototype reductions use FP32. FP16 uses gradient scaling, with unscale before clipping. BF16 requires device/build support. CUDA recurrence, reference recurrence and AMP agreement have not been tested for this package. Retry FP32 if instability occurs and inspect input scales/label IDs.

## Checkpoints

`last.pt` and `best.pt` include model, optimizer, cosine scheduler, scaler, model configuration, class metadata and Python/NumPy/Torch/CUDA/DataLoader RNG state. Resume is at epoch boundaries. Use the same epoch schedule, data semantics, batch/worker/crop settings, precision and visible GPU count for continuation; exact bitwise reproducibility across devices or software versions is not promised. Backend can be changed explicitly when loading, with floating-point differences expected. Never use a partial pretrained load as a substitute for optimizer resume.

## Numerical checks on the target machine

These supplied checks were not executed locally:

```bash
python tools/check_runtime.py --device cuda:0 --backend torch
python tools/check_runtime.py --device cuda:0 --backend cuda
```

They exercise a compact complete model, finite loss/gradients, border-safe relations, all-ignore loss handling and, for the CUDA option, a small reference/kernel scan comparison. Passing them does not establish dataset accuracy or a paper-result reproduction.
