# Notices

BonePet 1.0.0 — Copyright 2026 DRAIONGO (https://github.com/DRAIONGO/bonepet).

- Source code in this repository: PolyForm Noncommercial License 1.0.0 (`LICENSE`).
- Model weights released with BonePet (`A.pt`, `B.pt`, `E.pt`, `router.pt`): Creative Commons
  Attribution-NonCommercial-ShareAlike 4.0 International (`weights/LICENSE`).

## Third-party components (not included in this repository)

BonePet does not redistribute third-party source code or third-party model weights.

### nnU-Net (software dependency)

The U-Net backbone of all BonePet models is the nnU-Net v1 `Generic_UNet` class, imported at run
time from the separately installed `nnunet` package (version 1.7.1, Apache License 2.0,
https://github.com/MIC-DKFZ/nnUNet). No nnU-Net source code is included here.

> Isensee F, Jaeger PF, Kohl SAA, et al. nnU-Net: a self-configuring method for deep
> learning-based biomedical image segmentation. Nat Methods. 2021;18:203–211.
> https://doi.org/10.1038/s41592-020-01008-z

### BoneMet-CT pretrained weights (initialization source)

BonePT (`B.pt`), the two experts of DualExp (`E.pt`, initialized from BonePT), and the CT router
(`router.pt`) were initialized from the BoneMet-CT bone metastasis detection model (Task503,
fold 0), which is licensed under Creative Commons Attribution-NonCommercial 4.0 International
(CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/). The original BoneMet-CT weights
are not redistributed and are not needed to run BonePet; users who require them must obtain
them separately from the original authors under their license terms.

Changes made: new single-channel (SUV regression or classification) output heads were created,
and all parameters were further trained on paired [18F]FDG PET/CT data (BonePT with L2-SP
regularization toward the BoneMet-CT parameters). BaseUNet (`A.pt`) does not use BoneMet-CT
weights.

> Lee JO, Kim DH, Chae HD, et al. Bone metastasis detection at CT with deep learning models
> trained using multicenter, multimodal reference standards: development and evaluation.
> Radiol Artif Intell. 2026;8(3):e250283. https://doi.org/10.1148/ryai.250283

### Training data

No image data are included. The public development and external datasets, with their versions,
access links, and data licenses, are listed in the accompanying paper (Additional file 1:
Table S10).
