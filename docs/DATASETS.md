# Dataset conventions

## Sources and splits

Obtain datasets from their maintainers and follow their terms:

- [ISPRS Potsdam](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx)
- [ISPRS Vaihingen](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-vaihingen.aspx)
- [LoveDA](https://github.com/Junjue-Wang/LoveDA)

The manuscript gives no exact source-scene identifiers for its train/validation/test setup. Its Potsdam description states 24 train and 24 test tiles and 140 training patches; these counts do not define a reproducible scene split. The Vaihingen paragraph mentions 24 bands despite the three-channel input elsewhere. The official Vaihingen TOP description identifies three bands corresponding to near-infrared, red and green. Use the actual files and explicit `channels` selection; no 24-band stack is fabricated here.

Reserve validation scenes from labeled training scenes, before extracting patches. Do not use hidden-test scenes to select checkpoints. Manifest `group` values must identify original scenes, not patch filenames. Group-disjoint checks cannot detect a user-supplied wrong scene ID, renamed duplicate image, or overlapping geospatial content; inspect your split provenance. A generic random split is a software convenience, not a reconstructed paper protocol.

## Manifest schema

Each manifest is a nonempty JSON list. Required keys: `image`, `mask`, `group`. Paths resolve relative to the manifest. The generic builder matches relative stems and supports a mask suffix; it does not guess ISPRS source-name mappings. For example:

```json
[
  {"image": "../images/scene_01_patch_0001.tif", "mask": "../labels/scene_01_patch_0001.png", "group": "scene_01"}
]
```

Do not add precomputed patches from the same source to multiple splits. Crop code pads small images on the right/bottom with zero image values and ignore-index labels, then draws random training crops. Validation reads original sizes. Set `data.patches_per_scene` to draw multiple random crops from each original scene per epoch; this is not a claim about the paper's unpublished sampling details. Existing 512x512 patch manifests normally use one sample per entry.

## Images

HWC arrays only. Three selected bands are used by default. Multiband TIFFs are read without implicit RGB conversion. For Potsdam RGBIR arrays already ordered RGBIR, `[0,1,2]` selects RGB; verify the actual channel order. Vaihingen TOP `[0,1,2]` is usually IRRG, requiring appropriate interpretation and normalization. The model's default mean/std values are conventional RGB initialization choices; replace them when your spectral/statistical preprocessing differs. All normalization settings are stored with the model.

`image_scale: 255` assumes 8-bit radiometry. Use another scale for other ranges; nonfinite or out-of-range scaled inputs are rejected. CHW TIFFs and arbitrary geospatial reprojection/resampling are not implemented. Source image/label dimensions must match exactly. Training datasets are read on demand; original large TIFFs still require host memory to decode.

## Masks

- `isprs`: exact RGB palette listed in README. Color masks should be RGB files; indexed/palette files can instead be converted once to the documented indexed IDs. Unknown RGB colors are rejected.
- `indexed`: single-channel integer IDs 0..C-1 plus `ignore_index` (255 by default).
- `loveda`: original single-channel IDs 0..7; 0 maps to ignored pixels, 1..7 map to 0..6. Do not apply this conversion twice to an already converted label file.

Palette/RGB masks are never interpolated with bilinear interpolation. Connectivity targets use nearest-neighbor semantic labels at each decoder scale and exclude ignored/border endpoints. Label 255 is not a semantic class.

## Metrics and export

Metrics aggregate one confusion matrix over every valid pixel in the specified manifest. Macro means exclude classes with zero prediction and target support; classes with a nonempty union and zero true positives contribute zero. ISPRS uses all six configured classes including clutter, without boundary erosion. This must be stated if comparing to protocols that exclude clutter or erode labels.

LoveDA classes are background, building, road, water, barren, forest and agriculture. Test masks are not public in the original benchmark workflow; the adapter only constructs labeled Train/Val manifests. Prediction `raw_ids.png` adds one back to internal IDs. The viewer is not a submission packager and the code does not invent test scores. Check the current benchmark submission format with the dataset maintainers.
