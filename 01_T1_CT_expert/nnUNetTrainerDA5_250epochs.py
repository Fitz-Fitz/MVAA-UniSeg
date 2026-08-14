import torch

from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerDA5 import (
    nnUNetTrainerDA5,
)


class nnUNetTrainerDA5_250epochs(nnUNetTrainerDA5):
    """nnU-Net DA5 (heavy data augmentation) trainer, shortened to 250 epochs.

    DA5 is the nnU-Net authors' "heavy augmentation" data-augmentation recipe:
    on top of the default pipeline it adds stronger / extra spatial and
    intensity transforms (more aggressive rotation+scaling, additive brightness,
    sharpening, blank-rectangle / median-filter / inversion transforms, etc.).
    It is the standard remedy for small-cohort overfitting and for hardening a
    model against distribution shift on a HIDDEN test set.

    The base ``nnUNetTrainerDA5`` inherits the stock 1000-epoch schedule. For the
    T1 (Cardiac CT, Dataset011_MVAACT) experiments we train for 250 epochs to
    match the T1-001 baseline (``nnUNetTrainer_250epochs``) so the augmentation
    is the *only* changed variable and the CV is calibration-comparable. Only the
    epoch budget is overridden (exactly like the built-in
    ``nnUNetTrainerDA5_10epochs`` debug variant) — the PolyLR scheduler reads
    ``self.num_epochs`` so the LR decay also rescales to the 250-epoch horizon.

    Discovered via the ssl_t1/pylib tree-shadow on PYTHONPATH; writes to a
    DISTINCT trainer dir
    (``nnUNetTrainerDA5_250epochs__nnUNetPlans__3d_fullres``) so it does NOT
    clobber the T1-001 baseline.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
