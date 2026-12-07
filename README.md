# ReSMamba: Relational Structure-Aware Mamba Network

PyTorch code accompanying **Relational Structure-Aware Mamba Network for Semantic Segmentation of Remote Sensing Images**.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Validation](#validation-status) | [Citation](#citation)

## Overview

ReSMamba combines a hierarchical Structure-Aware Topology Mamba (STMamba) encoder, relational feature refinement (RFM), Structure-Aware Semantic Assembly (SASA), and Directional Connectivity Prediction Modules (DCPM) for remote sensing semantic segmentation.

This package provides the model, a composite segmentation/connectivity loss, training with checkpoint resumption, original-size evaluation, overlapping tiled inference, ISPRS/LoveDA data readers, GPU configuration, and an offline interactive demo. Code and documentation are in English.

The supplied paper does not specify every architectural setting or release pretrained weights with the attachment. [Implementation notes](docs/IMPLEMENTATION.md) record the choices used here, including widths, patch graphs, prototype alignment and loss reduction. This source package does not claim an exact reconstruction of unavailable historical source, reproduced paper scores, or measured throughput.

## Interactive demo

Open [demo.html](demo.html) locally after downloading the repository. It works offline and lets you inspect a procedural scene, semantic reference labels, boundaries, and 4/8-neighbor connectivity. The initial view is explicitly a method illustration; it contains no model prediction.

To train a compact version containing all model components and generate a viewer with actual held-out synthetic predictions on your target GPU:

```bash
python demo.py --device cuda:0 --backend torch --epochs 5
```

Open `artifacts/demo/ReSMamba_Demo.html`. The reference scan backend runs on a CUDA tensor without extensions, but can be slow. On a Linux CUDA setup with the optional scan installed, use `--backend cuda`. The compact demo has reduced channel widths and four synthetic classes; its output is not a remote sensing benchmark result. No pretrained checkpoint is bundled. See [DEMO.md](DEMO.md).

## Method

| Paper component | Implementation | Source |
| --- | --- | --- |
| STMamba, Eqs. 1-12 | Independent local-window/global branches, horizontal/vertical/diagonal/antidiagonal selective recurrences, shared directional readout, gated fusion and MLP | [stmamba.py](resmamba/stmamba.py), [scan.py](resmamba/scan.py) |
| RFM, Fig. 3 and Algorithm 1 | Cross-scale difference responses, channelwise patch comparison against mean response, expanded binary masks | [refinement.py](resmamba/refinement.py) |
| SASA, Eqs. 13-18 | Entropy-ranked patches, degree-normalized sparse graph aggregation, class-aligned K-means, cosine prototype reconstruction | [assembly.py](resmamba/assembly.py) |
| DCPM, Eqs. 19-23 | Per-class directional edge logits, border-safe 4/8-neighbor aggregation, learned fusion and spatial refinement | [connectivity.py](resmamba/connectivity.py) |
| Composite loss, Eqs. 24-27 | CE + squared-denominator soft Dice + masked multiclass connectivity BCE at four decoder scales | [losses.py](resmamba/losses.py) |

The state recurrence is implemented directly in PyTorch. The optional CUDA path calls the upstream Mamba-1 `selective_scan_fn` operator; it uses the same recurrence and does not substitute a convolution for the scan. Connectivity uses eight sparse local relations per pixel instead of allocating dense pixel-by-pixel adjacency matrices.

## Installation

Use Python 3.10+ in a virtual environment. Install an appropriate PyTorch build for your target GPU before the remaining dependencies. [GPU.md](GPU.md) gives CUDA installation and training commands.

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
```

`backend: "torch"` works without compiled extensions and can execute on CPU or CUDA. `backend: "cuda"` requires the optional `mamba-ssm` selective scan extension; a missing extension raises an error. See [THIRD_PARTY.md](THIRD_PARTY.md). CPU execution must be requested explicitly with the native entry point, for example `python run.py train --config configs/potsdam.json --device cpu`. The `gpu.py` launcher always requires CUDA.

## Data preparation

Download datasets separately and respect their terms. No benchmark images or labels are included. Create nonempty JSON manifests whose paths are relative to the manifest:

```json
[
  {"image": "../images/scene01.tif", "mask": "../labels/scene01.png", "group": "scene01"}
]
```

Split original scene groups before producing patches. Every patch from one scene must keep the same `group`. Training rejects image paths, mask paths or scene groups shared across train, validation and optional test manifests. Duplicate image and mask paths within a split are also rejected.

Images are HWC PNG/JPEG/TIFF or NumPy arrays. Set `data.channels` to the actual band order and `data.image_scale` to the input radiometric range. The reader rejects nonfinite values or scaled values outside `[0,1]`; it does not implicitly convert multispectral TIFFs to RGB. Model normalization is saved in the checkpoint. Vaihingen imagery is typically IRRG; do not interpret it as RGB when checking band order or normalization.

### ISPRS Potsdam and Vaihingen

The default configs read the six exact ISPRS RGB label colors. Unknown colors raise an error. For already indexed labels use `label_mode: "indexed"` with IDs 0..5 and 255 for ignored pixels.

| ID | Class | RGB label |
| ---: | --- | --- |
| 0 | Impervious surfaces | 255,255,255 |
| 1 | Buildings | 0,0,255 |
| 2 | Low vegetation | 0,255,255 |
| 3 | Trees | 0,255,0 |
| 4 | Cars | 255,255,0 |
| 5 | Clutter/background | 255,0,0 |

Build manifests from directories with matching relative image/mask stems:

```bash
python prepare_data.py manifest --images data/potsdam/images --masks data/potsdam/labels --image-glob "**/*.tif" --mask-extension .tif --output data/potsdam/all.json
python prepare_data.py split --manifest data/potsdam/all.json --output data/potsdam/manifests --val-fraction 0.2
```

The split helper creates a source-group validation split for software use; it does not reconstruct the paper's exact experimental split. Keep benchmark test scenes separate. Standard ISPRS image and label filenames can have different prefixes/suffixes; use `--mask-suffix` if applicable or construct an explicit manifest mapping. The helper never renames source files. For previously cropped patches, use `--group-regex` with a capture group identifying the original source scene. See [DATASETS.md](docs/DATASETS.md).

### LoveDA

Arrange the published data under `data/loveda/raw/{Train,Val}/{Urban,Rural}/{images_png,masks_png}`:

```bash
python prepare_data.py loveda --root data/loveda/raw --output data/loveda/manifests
```

Raw mask IDs 1..7 map to internal IDs 0..6 in the order background, building, road, water, barren, forest, agriculture; raw 0 is ignored. Public test labels are not synthesized. `run.py predict` writes an extra `raw_ids.png` for LoveDA checkpoints; check the benchmark submission specification separately.

## Training

The paper reports Adam, learning rate `1e-4`, weight decay `5e-3`, cosine annealing, 300 epochs, batch size 8, and 512x512 inputs. These optimization settings are provided in the dataset configs. Architecture settings, loss weights and patch sampling details that are not specified in the paper are documented separately.

```bash
python run.py train --config configs/potsdam.json --device cuda:0 --backend cuda
python run.py train --config configs/vaihingen.json --device cuda:0 --backend cuda
python run.py train --config configs/loveda.json --device cuda:0 --backend cuda
```

A smaller-crop starting profile keeps the same model widths/depths:

```bash
python gpu.py train
python gpu.py train --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
```

The GPU profile uses batch size 2 and 256x256 crops, so it changes the spatial training protocol. Its memory usage has not been measured. Checkpoints contain model/optimizer/scheduler/scaler states, resolved data settings, class metadata and RNG states. Resume is supported at epoch boundaries with matching model, precision, data semantics and schedule. Last and best-validation checkpoints are saved as `last.pt` and `best.pt`; metrics go to `history.jsonl`.

The source starts with Xavier initialization. If a compatible encoder checkpoint is available, set `training.pretrained` to its path. The loader reports matching keys and rejects a file with no matching encoder tensors; it does not pretend that an unrelated ImageNet backbone is compatible. No ImageNet weights were supplied with the attachment.

## Evaluation

Evaluate the selected checkpoint on a held-out manifest:

```bash
python gpu.py validate --checkpoint artifacts/gpu/best.pt --manifest data/potsdam/manifests/val.json --output artifacts/potsdam_val.json
python run.py evaluate --checkpoint artifacts/potsdam/best.pt --manifest data/potsdam/manifests/val.json --device cuda:0 --size 512 --mode resize
```

The first command uses overlapping 256x256 tiles; the second resizes each scene to 512x512 and restores predictions to its original size. These are different evaluation protocols. Dataset-level OA, mIoU, mF1, per-class IoU/F1, valid-pixel count and confusion matrix are exported. Classes with neither target nor prediction support are excluded from macro means; six-class ISPRS evaluation includes clutter. Inference accumulation stays on CPU, and one tile at a time enters the GPU.

## Inference

```bash
python gpu.py predict --checkpoint artifacts/gpu/best.pt --image data/example.tif --output artifacts/example
```

Outputs: `labels.png` with internal IDs, `color.png`, `overlay.png`, `probabilities.npy`, and `metadata.json`. Palette and band metadata come from the training checkpoint. Overlays show the first three selected bands and may be false color.

## Repository structure

```text
configs/                 Dataset-specific optimization profiles
resmamba/                Network, losses, data, inference and training
docs/                    Dataset and paper-to-code implementation notes
tools/check_source.py    Static checks without importing project modules
tools/check_runtime.py   Target-machine numerical checks (not run locally)
run.py                   Train / evaluate / predict
gpu.py                   Consistent CUDA launcher and device diagnostics
gpu_config.json          Smaller-crop CUDA scan profile
demo.py                  Compact full-model procedural training demo
demo.html                Offline connectivity and segmentation viewer
```

## Validation status

Source preparation uses static review only: Python AST parsing, local import paths, configuration structure, documented entry points, and demo JavaScript syntax. No model forward/backward pass, training, inference, CUDA probe, dataset evaluation or runtime check was run locally. No measured benchmark metrics, memory requirement or pretrained weights are claimed. See [VALIDATION.md](VALIDATION.md).

## Citation

```bibtex
@article{wang2026resmamba,
  author = {Wang, Zhen and Li, Ruixiang and Yuan, ShenAo and Li, Jiayuan and Wang, Xiaotian and Xu, Nan},
  title = {Relational Structure-Aware Mamba Network for Semantic Segmentation of Remote Sensing Images},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  volume = {19},
  year = {2026},
  doi = {10.1109/JSTARS.2026.3650916}
}
```

## License

Source code is distributed under the [MIT License](LICENSE). Dataset licenses, the article's publication license and optional third-party dependencies remain separate; see [THIRD_PARTY.md](THIRD_PARTY.md).
