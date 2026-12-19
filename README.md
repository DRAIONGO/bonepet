# BonePet

BonePet estimates bone [¹⁸F]FDG uptake (SUVbw) voxel-wise from CT alone. It takes a CT volume in
Hounsfield units and returns an SUV map on a 3 mm RAS grid. This repository contains the
inference code and model weights; the results reported in the accompanying paper correspond to
**BonePet 1.0.0**.

> **Research and teaching use only.** BonePet is not a medical device and has not been approved
> for clinical use. Its outputs must not be used for diagnosis or treatment decisions.

## Models

| File | Model in the paper | Training step | Description |
|---|---|---|---|
| `A.pt` | BaseUNet | 4,000 | Randomly initialized 3D U-Net SUV regressor |
| `B.pt` | BonePT | 4,000 | 3D U-Net initialized from BoneMet-CT, trained with L2-SP |
| `E.pt` | DualExp | 4,000 | Routed dual-expert network: background expert, high-uptake expert, CT router |
| `router.pt` | CT router (frozen) | 11,000 | CT-only high-uptake classifier that provides the CT-derived score |

All four models share the nnU-Net v1 3D U-Net backbone. File checksums and provenance are listed
in `weights/SHA256SUMS` and `weights/release.json`.

## Installation

Python ≥ 3.11 and PyTorch ≥ 2.6 are required. Install a PyTorch build that matches your hardware
first (see https://pytorch.org), then:

```bash
git clone https://github.com/DRAIONGO/bonepet.git
cd bonepet
python -m pip install .
```

The `nnunet` package (1.7.1) is installed as a dependency and supplies the network backbone. On
import it prints a notice about unset nnU-Net data paths; this does not affect BonePet.

### Model weights

Download the four weight files from the
[v1.0.0 release](https://github.com/DRAIONGO/bonepet/releases/tag/v1.0.0) into `weights/` and
verify them:

```bash
cd weights && shasum -a 256 -c SHA256SUMS   # or: sha256sum -c SHA256SUMS
```

## Usage

### SUV estimation

```bash
bonepet infer --ct ct.nii.gz --checkpoint weights/E.pt --out predicted_suv.nii.gz --device cuda:0
```

- Input: a 3D CT NIfTI in HU. It is resampled (linear interpolation) to a 3 mm grid if needed.
- Output: a float32 NIfTI on the 3 mm grid with estimated SUVbw clipped to 0–30.
- The model is read from the checkpoint; `--arm A|B|E` can be given as a consistency check.
- `--device cpu` is supported. `--tile-batch` (default 4) sets the number of 64³ tiles per
  forward pass and controls memory use. On CUDA, inference uses BF16 autocast, as in the paper.

### CT-derived score

```bash
bonepet score --ct ct.nii.gz --checkpoint weights/router.pt --out ct_score.nii.gz --device cuda:0
```

The output is a 0–1 probability map on the same 3 mm grid. In the paper, the score was analysed
within CT-derived bone; the low- and high-score thresholds were 0.361328125 and 0.69921875.

### Bone region

The estimates are intended for bone. In the paper, evaluation was restricted to bone segmented on
CT with TotalSegmentator (https://github.com/wasserth/TotalSegmentator), intersected with measured
SUV ≥ 0.01; high uptake was defined as measured SUV ≥ 2.5. TotalSegmentator is not part of
BonePet; apply your own bone mask, resampled to the output grid, when analysing the results.

## Scope of this release

This repository provides inference only. Training, data preparation, and evaluation code, as well
as the training data, are not included.

## Reproducibility

The paper's results were computed with PyTorch 2.6.0 (CUDA 12.4), NumPy 2.2.6, and NiBabel 5.5.0.
CPU inference uses two threads with fixed seeds.

## License

- Code: [PolyForm Noncommercial License 1.0.0](LICENSE).
- Model weights: [CC BY-NC-SA 4.0](weights/LICENSE).

Both permit non-commercial uses such as research and teaching. BonePT, DualExp, and the CT router
were initialized from BoneMet-CT weights (CC BY-NC 4.0). Attributions for third-party components,
which are not included in this repository, are given in [NOTICE.md](NOTICE.md).
