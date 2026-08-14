"""nnU-Net trainer variants for the MVAA joint CT+TEE universal model.

Two groups of files:

* trainer_dodnet.py / trainer_uniseg.py / trainer_mvaa_uniseg.py — the three arms of the
  task-conditioning ablation. All three subclass the same parent, inherit an identical recipe
  (dual selective KD, 1:1 CT/TEE streams, DA5, losses, dataset, epoch budget) and override
  nothing but `build_network_architecture`, so the network is the only variable. Shared setup
  lives in ablation_base.py.

* every other file — the production recipe that produced the submitted checkpoints, from the
  plain joint trainer up to the warm-started selective-KD trainer.
"""
