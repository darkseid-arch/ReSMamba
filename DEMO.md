# Offline and model demos

## Open the offline viewer

Download [demo.html](demo.html) and open it in a current browser. No server, network, package installation or model execution is required. GitHub's file viewer displays HTML source; download it first.

The initial input and reference mask are procedural illustrations. The prediction panel remains empty, and no model score is displayed. Hover over reference pixels to inspect border-safe same-class connectivity, choose 4 or 8 neighbors, filter a class, change opacity, or toggle reference boundaries. Connectivity links illustrate target construction from the reference, not learned edge probabilities.

You may load an input image plus actual grayscale class-ID PNG reference/prediction masks of the same size. Select the appropriate class preset first. Label 255 is ignored in the reference. Do not load colorized masks as class IDs. Current-pair mIoU and OA are computed only after a prediction and valid reference are loaded; they are not aggregate benchmark metrics. Uploaded files stay in the browser.

## Generate actual synthetic-model output

After installing dependencies on your target machine:

```bash
python demo.py --device cuda:0 --backend torch --epochs 5
# Optional accelerated backend after installing the CUDA scan:
python demo.py --device cuda:0 --backend cuda --epochs 5
```

The script trains on procedural seeds 21-28, selects a checkpoint using seeds 801-802, and exports a prediction for held-out seed 901. Seed 901 is never used for gradient updates or best-checkpoint selection. Seeds 901-902 are recorded as a held-out test manifest. The generated viewer embeds actual input/reference/prediction PNGs and works offline.

The demo keeps all four encoder/decoder stages and STMamba/RFM/SASA/DCPM, with widths 16/32/64/128, one block per stage, state dimension 4, decoder width 16 and four synthetic classes. These are reduced demonstration settings, not paper experiments. Five epochs do not guarantee good synthetic accuracy. The viewer does not fabricate a score or substitute reference labels as predictions.

Outputs are under `artifacts/demo/`, including config/manifests, synthetic PNGs, model checkpoints, history and `ReSMamba_Demo.html`. No pretrained checkpoint or measured prediction is bundled with this release, because the model demo was not run locally.
