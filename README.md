<div align="center">

# 🥇 MVAA-UniSeg

### A Query-Conditioned Universal Model with Modality-Specific Experts for Mitral Valve Segmentation


Han Wu<sup>1,4</sup> &nbsp;&nbsp; Dinggang Shen<sup>1,2,3</sup>

<sup>1</sup>ShanghaiTech University &nbsp;·&nbsp; <sup>2</sup>Shanghai United Imaging Intelligence<br>
<sup>3</sup>Shanghai Clinical Research and Trial Center &nbsp;·&nbsp; <sup>4</sup>Lingang Laboratory


[![1st Place](https://img.shields.io/badge/1st%20Place-MVAA%202026-FFD700.svg)](https://www.codabench.org/competitions/17301/)
[![Challenge](https://img.shields.io/badge/MICCAI%202026-MVAA%20Challenge-4c8cbf.svg)](https://www.codabench.org/competitions/17301/)
[![Paper](https://img.shields.io/badge/Paper-OpenReview-b31b1b.svg)](https://openreview.net/forum?id=k7LkfRfUpR)

**Official implementation of the winning solution of the MICCAI 2026 MVAA challenge**<br>
1st of 38 teams on the hidden final-test set &nbsp;·&nbsp; 1st of 56 teams in the validation phase

</div>


## Results

The tables below are our own tabulation of the full per-metric leaderboards, kept for the detail the
official summary does not print. The organizers' official preliminary result, published 2026-08-15,
places our entry **1st overall (94.07)** among the 35 technically valid teams.

Each task is measured by the Dice similarity coefficient (DSC), the Hausdorff distance (HD), and the
average surface distance (ASD). Teams are ranked independently on each metric, and every rank is turned
into points on a linear scale (100 for the first place, 60 for the tenth) and averaged. Task 2 is built
on a public dataset, so every eligible team is given full marks there and it carries no ordering: **the
final ranking rests on the six Task 1 and Task 3 ranks alone**, which is what the first **Avg rank**
column reports. The second column averages all nine ranks and is given for reference only, since Task 2
still says something about the models even though it cannot separate teams. Within each column, the best
value among the listed teams is <mark>highlighted</mark> and the second best is
<ins>underlined</ins>.

### Final test phase, 38 teams, hidden set

<table>
<thead>
<tr>
<th rowspan="2" align="center">#</th>
<th rowspan="2" align="left">Team</th>
<th colspan="2" align="center">Avg rank ↓</th>
<th colspan="3" align="center">Task 1: cardiac CT</th>
<th colspan="3" align="center">Task 2: 3D TEE</th>
<th colspan="3" align="center">Task 3: surgical video</th>
</tr>
<tr>
<th align="center">T1 + T3</th><th align="center">T1 + T2 + T3<br>(reference)</th>
<th align="center">DSC ↑ (%)</th><th align="center">HD ↓ (mm)</th><th align="center">ASD ↓ (mm)</th>
<th align="center">DSC ↑ (%)</th><th align="center">HD ↓ (mm)</th><th align="center">ASD ↓ (mm)</th>
<th align="center">DSC ↑ (%)</th><th align="center">HD ↓ (px)</th><th align="center">ASD ↓ (px)</th>
</tr>
</thead>
<tbody>
<tr><td align="center"><b>1</b></td><td align="left"><b>Fitz (ours)</b></td><td align="center"><mark><b>3.00</b></mark></td><td align="center"><mark><b>3.00</b></mark></td><td align="center"><mark><b>85.36</b></mark></td><td align="center">5.07</td><td align="center"><mark><b>0.341</b></mark></td><td align="center"><ins>90.02</ins></td><td align="center"><ins>6.15</ins></td><td align="center"><ins>0.295</ins></td><td align="center"><ins>85.01</ins></td><td align="center"><ins>162.09</ins></td><td align="center">36.139</td></tr>
<tr><td align="center">2</td><td align="left">wyss520</td><td align="center"><ins>3.50</ins></td><td align="center"><ins>4.89</ins></td><td align="center">84.62</td><td align="center">5.10</td><td align="center">0.444</td><td align="center">86.08</td><td align="center">8.97</td><td align="center">0.529</td><td align="center"><mark><b>85.46</b></mark></td><td align="center">167.57</td><td align="center"><mark><b>28.481</b></mark></td></tr>
<tr><td align="center">3</td><td align="left">mgazda</td><td align="center">4.33</td><td align="center">5.33</td><td align="center"><ins>84.94</ins></td><td align="center"><ins>4.96</ins></td><td align="center">0.404</td><td align="center">85.83</td><td align="center">9.17</td><td align="center">0.497</td><td align="center">83.86</td><td align="center">170.50</td><td align="center">35.771</td></tr>
<tr><td align="center">4</td><td align="left">liyilin</td><td align="center">8.50</td><td align="center">10.78</td><td align="center">83.90</td><td align="center">5.95</td><td align="center">0.554</td><td align="center">85.69</td><td align="center">10.41</td><td align="center">0.512</td><td align="center">84.60</td><td align="center"><mark><b>146.30</b></mark></td><td align="center"><ins>31.177</ins></td></tr>
<tr><td align="center">5</td><td align="left">aes2604</td><td align="center">9.83</td><td align="center">11.00</td><td align="center">83.89</td><td align="center">5.83</td><td align="center">0.519</td><td align="center">85.74</td><td align="center">9.32</td><td align="center">0.535</td><td align="center">83.34</td><td align="center">173.07</td><td align="center">36.512</td></tr>
<tr><td align="center">6</td><td align="left">hars25</td><td align="center">10.00</td><td align="center">7.33</td><td align="center">84.43</td><td align="center"><mark><b>4.94</b></mark></td><td align="center">0.416</td><td align="center"><mark><b>94.64</b></mark></td><td align="center"><mark><b>3.15</b></mark></td><td align="center"><mark><b>0.137</b></mark></td><td align="center">81.51</td><td align="center">243.28</td><td align="center">105.187</td></tr>
<tr><td align="center">7</td><td align="left">lizheng167</td><td align="center">10.50</td><td align="center">16.89</td><td align="center">82.66</td><td align="center">5.25</td><td align="center"><ins>0.360</ins></td><td align="center">81.41</td><td align="center">11.76</td><td align="center">0.769</td><td align="center">84.69</td><td align="center">181.59</td><td align="center">60.443</td></tr>
<tr><td align="center">8</td><td align="left">lyuyangtong</td><td align="center">11.33</td><td align="center">18.33</td><td align="center">84.15</td><td align="center">6.45</td><td align="center">0.554</td><td align="center">78.18</td><td align="center">17.50</td><td align="center">1.070</td><td align="center">81.74</td><td align="center">177.77</td><td align="center">34.686</td></tr>
<tr><td align="center">9</td><td align="left">xuhui</td><td align="center">11.83</td><td align="center">14.89</td><td align="center">84.08</td><td align="center">5.33</td><td align="center">0.478</td><td align="center">85.28</td><td align="center">10.43</td><td align="center">0.546</td><td align="center">80.13</td><td align="center">278.82</td><td align="center">61.115</td></tr>
<tr><td align="center">10</td><td align="left">cjunxiao</td><td align="center">12.50</td><td align="center">13.67</td><td align="center">83.85</td><td align="center">6.28</td><td align="center">0.506</td><td align="center">85.22</td><td align="center">9.04</td><td align="center">0.563</td><td align="center">80.70</td><td align="center">184.46</td><td align="center">38.447</td></tr>
</tbody>
</table>

### Validation phase, 56 teams, public leaderboard

<table>
<thead>
<tr>
<th rowspan="2" align="center">#</th>
<th rowspan="2" align="left">Team</th>
<th colspan="2" align="center">Avg rank ↓</th>
<th colspan="3" align="center">Task 1: cardiac CT</th>
<th colspan="3" align="center">Task 2: 3D TEE</th>
<th colspan="3" align="center">Task 3: surgical video</th>
</tr>
<tr>
<th align="center">T1 + T3</th><th align="center">T1 + T2 + T3<br>(reference)</th>
<th align="center">DSC ↑ (%)</th><th align="center">HD ↓ (mm)</th><th align="center">ASD ↓ (mm)</th>
<th align="center">DSC ↑ (%)</th><th align="center">HD ↓ (mm)</th><th align="center">ASD ↓ (mm)</th>
<th align="center">DSC ↑ (%)</th><th align="center">HD ↓ (px)</th><th align="center">ASD ↓ (px)</th>
</tr>
</thead>
<tbody>
<tr><td align="center"><b>1</b></td><td align="left"><b>Fitz (ours)</b></td><td align="center"><mark><b>2.17</b></mark></td><td align="center"><mark><b>2.33</b></mark></td><td align="center"><mark><b>86.67</b></mark></td><td align="center"><mark><b>4.15</b></mark></td><td align="center">0.256</td><td align="center">86.22</td><td align="center"><mark><b>9.07</b></mark></td><td align="center"><mark><b>0.479</b></mark></td><td align="center"><mark><b>83.23</b></mark></td><td align="center"><ins>65.44</ins></td><td align="center"><ins>10.685</ins></td></tr>
<tr><td align="center">2</td><td align="left">wyss520</td><td align="center"><ins>4.33</ins></td><td align="center"><ins>4.22</ins></td><td align="center">86.42</td><td align="center">4.36</td><td align="center">0.267</td><td align="center"><mark><b>86.51</b></mark></td><td align="center"><ins>9.15</ins></td><td align="center">0.518</td><td align="center"><ins>83.17</ins></td><td align="center"><mark><b>63.57</b></mark></td><td align="center"><mark><b>10.139</b></mark></td></tr>
<tr><td align="center">3</td><td align="left">mgazda</td><td align="center">4.50</td><td align="center">10.67</td><td align="center"><ins>86.53</ins></td><td align="center"><ins>4.25</ins></td><td align="center"><mark><b>0.246</b></mark></td><td align="center">84.50</td><td align="center">10.20</td><td align="center">0.603</td><td align="center">81.66</td><td align="center">68.15</td><td align="center">11.706</td></tr>
<tr><td align="center">4</td><td align="left">ne_gi_chi__</td><td align="center">6.00</td><td align="center">6.11</td><td align="center">86.34</td><td align="center">4.42</td><td align="center">0.255</td><td align="center">86.26</td><td align="center">9.59</td><td align="center">0.526</td><td align="center">82.29</td><td align="center">67.91</td><td align="center">11.181</td></tr>
<tr><td align="center">5</td><td align="left">willenhou</td><td align="center">8.00</td><td align="center">10.56</td><td align="center">86.11</td><td align="center">4.36</td><td align="center">0.268</td><td align="center">85.20</td><td align="center">9.92</td><td align="center">0.566</td><td align="center">81.64</td><td align="center">67.68</td><td align="center">11.169</td></tr>
<tr><td align="center">6</td><td align="left">Team-medlab-4599</td><td align="center">8.33</td><td align="center">8.89</td><td align="center">86.17</td><td align="center">4.39</td><td align="center">0.265</td><td align="center">85.75</td><td align="center">9.69</td><td align="center">0.542</td><td align="center">82.04</td><td align="center">71.38</td><td align="center">11.082</td></tr>
<tr><td align="center">7</td><td align="left">xiaoji</td><td align="center">8.67</td><td align="center">10.67</td><td align="center">86.36</td><td align="center">4.36</td><td align="center">0.264</td><td align="center">85.18</td><td align="center">9.80</td><td align="center">0.550</td><td align="center">81.55</td><td align="center">68.99</td><td align="center">11.969</td></tr>
<tr><td align="center">8</td><td align="left">cjunxiao</td><td align="center">10.50</td><td align="center">10.56</td><td align="center">86.29</td><td align="center">4.46</td><td align="center">0.253</td><td align="center">85.42</td><td align="center">9.59</td><td align="center">0.555</td><td align="center">81.70</td><td align="center">71.99</td><td align="center">12.221</td></tr>
<tr><td align="center">9</td><td align="left">xuhui</td><td align="center">14.00</td><td align="center">16.33</td><td align="center">86.19</td><td align="center">4.26</td><td align="center"><ins>0.250</ins></td><td align="center">85.37</td><td align="center">10.96</td><td align="center">0.579</td><td align="center">81.21</td><td align="center">95.19</td><td align="center">13.691</td></tr>
<tr><td align="center">10</td><td align="left">aes2604</td><td align="center">15.00</td><td align="center">11.33</td><td align="center">86.00</td><td align="center">4.46</td><td align="center">0.276</td><td align="center"><ins>86.31</ins></td><td align="center">9.42</td><td align="center"><ins>0.513</ins></td><td align="center">81.99</td><td align="center">70.18</td><td align="center">12.282</td></tr>
</tbody>
</table>

---

## Dataset

MVAA asks for the same anatomical structure, the mitral valve, to be segmented in three modalities that
differ in dimensionality, label set, and amount of supervision.

| | Task 1: cardiac CT | Task 2: 3D TEE | Task 3: surgical video |
|---|---|---|---|
| Data | 3D volume | 3D volume | 2D frame |
| Target | binary valve | anterior + posterior leaflet | binary valve |
| Labeled | 27 volumes | 105 volumes | 180 frames (118 with valve) |
| Unlabeled | 1040 volumes | n/a | 1379 frames |
| Held-out, validation phase | 30 | 20 | 48 |
| Hidden set, final test phase | not released | not released | not released |

No ground truth is released for either phase, so all scores above come from the challenge evaluation
server. The data is distributed by the challenge organizers and is **not redistributed here**. Request
access through the challenge platform: https://www.codabench.org/competitions/15662/

---

## Repository layout

```
01_T1_CT_expert/            Task-1 CT expert: VolumeFusion pre-training + the PreInit nnU-Net trainers
02_T3_frame_expert/         Task-3 frame expert: supervised, semi-supervised, boundary fine-tuning
  dinov3_arch/                torch-only DINOv3 ViT (transcribed from timm) + DINOv2 SSL losses
03_MVAA_UniSeg/             the joint CT + TEE universal model
  nets/                       net_dodnet / net_uniseg / net_mvaa_uniseg — the three task-conditioning
                                settings, on one shared ResEnc-M trunk
  trainers/                   the three matched ablation trainers + the production recipe

common/                     data preparation (nnU-Net datasets, LORO splits) + path config

THIRD_PARTY.md              third-party components, licences, and citation obligations
NOTICE                      attribution notices required by Apache-2.0 dependencies
LICENSE                     Apache License 2.0
CITATION.cff                how to cite this work
requirements.txt            the pinned Python environment used for training
```

---

## Reproducing

The challenge data must be obtained from the organizers (<https://github.com/db0725/MVAA>) and is
not included here; place it under `$MVAA_ROOT/00_data/reference_data/` following the layout in
`common/mvaa_paths.py`. Then:

```bash
export MVAA_ROOT=/path/to/your/mvaa_root
export PYTHONPATH=$PWD/common:$PWD/03_MVAA_UniSeg:$PWD/01_T1_CT_expert:$PWD/02_T3_frame_expert:$PYTHONPATH
export nnUNet_raw=$MVAA_ROOT/20_nnunet/raw
export nnUNet_preprocessed=$MVAA_ROOT/20_nnunet/preprocessed
export nnUNet_compile=f                       # torch.compile is not usable in this stack
pip install -r requirements.txt               # torch 2.3.1+cu121; see the header of requirements.txt
```

One entry point per stage; full option lists sit in each script's module docstring:

| stage | entry point |
|---|---|
| Data preparation | `common/build_nnunet_t1.py` · `build_nnunet_t2.py` · `build_t3_data.py` · `make_splits.py` |
| Task-1 CT expert | `01_T1_CT_expert/mt_volf_train.py` (VolumeFusion pre-training), then `nnUNetv2_train 11 3d_fullres <F> -tr nnUNetTrainerDA5_PreInitED_250epochs -p nnUNetPlans` |
| MVAA-UniSeg members (joint CT + TEE) | `nnUNetv2_train 11 3d_fullres <F> -p nnUNetResEncUNetMPlans -tr nnUNetTrainerMVAAUniSeg_v3_150epochs` / `…_ResEncMBigPatch_250epochs` / `…_ResEncMBigPatchPT3_250epochs` |
| Task-conditioning ablation | same command with `-tr nnUNetTrainerDoDNet` / `nnUNetTrainerUniSeg` / `nnUNetTrainerMVAAUniSeg` (shared epoch budget via `MVAA_ABLATION_EPOCHS`) |
| Task-3 frame experts (6 LORO folds) | `02_T3_frame_expert/t3_train.py` → `t3_ssl_predict.py` → `t3_train_uni.py` / `t3_train_dinov2_ssl.py` → `t3_train_boundary_ws.py` / `t3_train_dinov2.py` |

Custom nnU-Net trainers are discovered by placing the trainer files (or a shadow package) on the
nnU-Net trainer path (`nnunetv2/training/nnUNetTrainer/variants/…`). The nnU-Net members are
evaluated at `checkpoint_final.pth`; the 2D boundary fine-tunes use `last.pt`.


## Licence and attribution

This repository is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and
[`NOTICE`](NOTICE)).

It builds on third-party research code and pre-trained backbones with their own licences and
citation requirements — in particular nnU-Net, `segmentation_models_pytorch`, `timm`, DINOv2 and
DINOv3. **Read [`THIRD_PARTY.md`](THIRD_PARTY.md) before you redistribute anything derived from this
repository or any weights trained with it.** Notably, the DINOv3 backbone weights are covered by a
separate, more restrictive Meta licence and are **not** redistributed here.

## Citation

**Proceedings version (LNCS 17268)**

```bibtex
@InProceedings{WuHan_MVAAUniSeg_MICCAISAT2026,
        author = { Wu, Han AND Shen, Dinggang},
        title = { { MVAA-UniSeg: A Query-Conditioned Universal Model with Modality-Specific Experts for Mitral Valve Segmentation } },
        booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
        year = {2026},
        publisher = {Springer Nature Switzerland},
        volume = {LNCS 17268},
        month = {pending},
        page = {pending}
}
```

**Workshop version (OpenReview)**

```bibtex
@inproceedings{wu2026mvaauniseg,
  title     = {{MVAA-UniSeg}: A Query-Conditioned Universal Model with Modality-Specific
               Experts for Mitral Valve Segmentation},
  author    = {Wu, Han and Shen, Dinggang},
  booktitle = {MICCAI Workshop on Medical World Models (MWM)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=k7LkfRfUpR}
}
```

## Acknowledgements

We thank the MVAA 2026 organizers for the challenge and the data. This work builds on
[nnU-Net](https://github.com/MIC-DKFZ/nnUNet), [DoDNet](https://github.com/jianpengz/DoDNet),
[UniMatch](https://github.com/LiheYoung/UniMatch), [DINOv3](https://github.com/facebookresearch/dinov3)
and [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch).

## Contact

Questions about the code are welcome in the
[issue tracker](https://github.com/Fitz-Fitz/MVAA-UniSeg/issues).
