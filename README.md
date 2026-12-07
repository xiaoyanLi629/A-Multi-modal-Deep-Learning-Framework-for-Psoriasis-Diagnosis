<div align="center">

# PsACasNet

**Separating psoriatic arthritis from psoriasis with unaffected fingernails: a multi-modal network over clinical indicators, infrared spectra and electron microscopy**

<p>
  <a href="https://doi.org/10.1109/BIBM66473.2025.11357204"><img alt="Venue: IEEE BIBM 2025" src="https://img.shields.io/badge/IEEE%20BIBM-2025-1f6feb"></a>
  <a href="https://doi.org/10.1109/BIBM66473.2025.11357204"><img alt="DOI 10.1109/BIBM66473.2025.11357204" src="https://img.shields.io/badge/DOI-10.1109%2FBIBM66473.2025.11357204-00629b"></a>
  <img alt="Language: Python" src="https://img.shields.io/badge/language-Python-3776ab">
  <img alt="Framework: PyTorch" src="https://img.shields.io/badge/framework-PyTorch-ee4c2c">
</p>

<p>
  <a href="https://lixiaoyan629.com/projects/psoriasis/"><img alt="Project page" src="https://img.shields.io/badge/Project%20page-lixiaoyan629.com-f277c8?style=for-the-badge"></a>
  <a href="https://doi.org/10.1109/BIBM66473.2025.11357204"><img alt="Paper" src="https://img.shields.io/badge/Paper-IEEE%20Xplore-1f6feb?style=for-the-badge"></a>
</p>

<picture>
  <source srcset="docs/assets/hero.webp" type="image/webp">
  <img src="docs/assets/hero.gif" alt="Animated explainer in four steps. First, the three measurements taken from one nail clipping: an SEM image of the nail surface, an infrared spectrum and five clinical values, as printed in Figure 1 of the paper. Second, the five spectral features read from the amide I, amide II and disulfide bands, and the panels of Figure 2 that compare them between the two groups. Third, the network drawn from the code in this repository, with the name, width and parameter count of each module, from an EfficientNet-B0 trunk to two fusion stages and one probability. Fourth, Table II for the 25 test patients, seven configurations with their accuracy and a 95 percent interval, next to the ROC curves of Figure 3B."" width="720">
</picture>

<sub>The sample, the inputs, the network and the test result (Table II of the paper, 25 test patients). The SEM image, the spectrum, the example clinical values, the panels of Figure 2 and the ROC curves are crops of the paper&#39;s own figures, as printed. Module names, widths and parameter counts were counted from the code in this repository, and the 95% intervals were calculated for this page. No activation or prediction is shown, because the trained weights and the patient data are not public.</sub>

<sub>The <a href="https://lixiaoyan629.com/projects/psoriasis/">project page</a> has the interactive figures: a switchboard of the seven modality combinations, with intervals and parameter counts, and the five spectral features placed on the spectrum printed in Figure 1.</sub>

</div>

## At a glance

| Item | Detail |
|---|---|
| Task | Classify patients as psoriatic arthritis (PsA) or psoriasis (PsO) from five clinical variables, five infrared-spectral features and a scanning electron microscopy (SEM) image of the unaffected right middle fingernail. |
| Cohort | 124 patients, split 79 / 20 / 25 into training, validation and test sets. |
| Best result | 92.0% test accuracy for Clinical+Spectral and for Spectral+Image (Table II of the paper). |
| Full model | 88.0% accuracy with all three modalities, below those two combinations. |
| Single modalities | Spectral 84.0%, image 72.0%, clinical 52.0%. |
| Code | PyTorch model and ablation script, SHAP and UMAP scripts, classical-model baselines and a statistical analysis. The patient data are not included. |

The test set has 25 patients, so one patient corresponds to four percentage points. The paper names the moderate sample size and the need for external validation as limitations; see [Limitations](#limitations). Some settings in the code differ from the paper's description; the paper is the reference for the reported experiments.

## Contents

- [Overview](#overview)
- [Method](#method)
- [Data](#data)
- [Results](#results)
- [Installation and usage](#installation-and-usage)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Citation](#citation)
- [Licence](#licence)
- [Contact](#contact)

## Overview

Psoriatic arthritis develops in a share of patients with psoriasis, and telling the two conditions apart early matters for treatment. The authors ask whether fingernails that look unaffected already differ between the two groups. From each patient they took a small piece of the unaffected right middle fingernail, measured its keratin chemistry by micro-FTIR spectroscopy and its surface by scanning electron microscopy, and combined these with five clinical variables in a network called PsACasNet.

The main experiment is an ablation over seven modality combinations. Combinations that include the infrared spectral features reach 84.0% accuracy or more, and those without reach 76.0% or less. The full three-modality network scores 88.0%, below the two best two-modality combinations (92.0%); the authors attribute this to redundancy and model complexity with limited data, and they do not test that explanation with a further experiment.

## Method

The paper describes three encoders and a two-stage fusion that goes from molecular to morphological to clinical information (Sections II-D and II-E).

```mermaid
flowchart LR
    S["Spectral features (5)<br/>3-layer encoder, 16-d"] --> F1
    I["SEM image 224 x 224<br/>EfficientNet-B0 and attention, 64-d"] --> F1
    F1["Stage 1: biological fusion<br/>32-d"] --> F2
    C["Clinical variables (5)<br/>2-layer encoder, 16-d"] --> F2
    F2["Stage 2: clinical fusion"] --> O["PsA or PsO"]
```

<div align="center">
  <img src="docs/assets/architecture.jpg" alt="Architecture diagram: an SEM image passes through EfficientNet-B0 and an attention block, spectral data through a three-layer encoder, clinical data through a two-layer encoder; spectral and image features meet in a biological fusion block, then join the clinical features in a clinical fusion block and a classification layer." width="900">
  <br><sub>Figure 1 of the paper. Reproduced from the authors' paper, &copy; 2025 IEEE.</sub>
</div>

According to the paper, a two-layer network encodes the clinical values (5 to 32 to 16 units) and a three-layer network the spectral features (5 to 64 to 32 to 16 units). EfficientNet-B0, pretrained on ImageNet, encodes the SEM image, and an attention step weights the 1,280-dimensional vector before it is reduced to 64 values. In stage 1 the spectral and image vectors (16 + 64 = 80 values) are fused into a 32-dimensional representation, and in stage 2 that representation is combined with the clinical vector to give the prediction. The order is a design choice motivated by a molecular-to-clinical progression. The ablation tests whether adding modalities helps; it does not compare this fusion order with alternatives.

<div align="center">
  <picture>
    <source srcset="docs/assets/image_encoder.webp" type="image/webp">
    <img src="docs/assets/image_encoder.gif" alt="Animation of the image branch in three steps. The SEM image printed in Figure 1 is resized to a square and becomes an array of 3 by 224 by 224 numbers. The nine stages of EfficientNet-B0 are drawn to scale as slabs whose height is the side of the feature map (224 down to 7) and whose width is the number of channels (3 up to 1,280), with the parameter count of each stage. The 1,280 pooled values then feed two small networks, a gate ending in a sigmoid and a projection, whose 64 outputs are multiplied. The cells are empty; no activations are shown."" width="720">
  </picture>
  <br><sub>The image branch as released in the code (lines 89 to 105 and 226 to 231 of enhanced_multimodal_fusion.py; Section II-D and Figure 1 of the paper). The picture is the SEM image printed in Figure 1. Layer names, tensor shapes and parameter counts were counted by building the model class with random weights; no activation, weight or prediction is shown.</sub>
</div>

<div align="center">
  <picture>
    <source srcset="docs/assets/fusion.webp" type="image/webp">
    <img src="docs/assets/fusion.gif" alt="Animation of the two fusion stages and of the parameter counts, in three steps. Rows of empty cells show the widths: 64 image values and 16 spectral values make 80, narrowed to 48 and to 32 in stage 1; 32 values and 16 clinical values make 48, narrowed to 24, to 8 and to one number in stage 2. A last step shows how the 4,362,885 parameters of the network are shared among its seven modules."" width="720">
  </picture>
  <br><sub>The two fusion stages with the widths of the released code, one cell per value: 80 to 48 to 32 in stage 1 and 32 + 16 = 48 to 24 to 8 to 1 in stage 2 (Equations 7 and 8 and Figure 1 of the paper). Parameter counts were counted from the code; the cells are empty because no activations are available.</sub>
</div>

The paper reports training with Adam (learning rate 1e-4) and cosine annealing, batch size 8, up to 200 epochs with early stopping (patience 20), and a loss that adds L2 and attention regularisation to binary cross-entropy.

## Data

Fingernail clippings were collected between November 2023 and August 2024 from healthy volunteers, from PsO patients with dermatologist-confirmed silvery scales, and from PsA patients diagnosed by the CASPAR criteria. The classification task compares the two patient groups; the healthy nails serve as the reference for the spectral calculations. Patients had been treatment-naive for three months, and those with comorbidities such as cancer, hepatitis, renal insufficiency or nail infection were excluded. The unaffected distal 1 to 3 mm of the nail was washed, dried and stored at &minus;20 &deg;C. Ethics approval was granted by Xiangya Hospital (#202308636).

The model uses three kinds of input.

- The clinical variables are gender, age, BMI, PASI and BSA.
- The spectral features come from micro-FTIR in attenuated total reflectance mode: for the amide I and amide II bands a peak position (called "structure" in the code) and a band area (called "content"), plus a disulfide content.
- The SEM images show the surface of the nail plate and are resized to 224 &times; 224 pixels.

<div align="center">
  <img src="docs/assets/cohort_features.jpg" alt="Ten panels comparing PsA and PsO: a stacked bar chart of gender, box plots with jittered points for age, BMI, PASI, BSA, and for the amide I and II structure and content and the disulfide content, each annotated with a test p value." width="900">
  <br><sub>Figure 2 of the paper. PsA versus PsO for gender (A), age (B), BMI (C), PASI (D), BSA (E) and the five spectral features (F to J). &copy; 2025 IEEE.</sub>
</div>

The two groups do not differ in gender, age or BMI (p = 0.44, 0.78, 0.6). In Figure 2, BSA differs slightly (p = 0.035) and PASI does not (p = 0.16). Amide I content, amide II content and disulfide content differ strongly (p below 2.2 &times; 10<sup>&minus;16</sup>).

**The patient data are not part of this repository**, and the paper does not state a data-availability policy. The scripts expect the following layout, in which `背面` and `腹面` are the dorsal and ventral image folders:

```text
data/
├── clinical_data.csv
└── SEM/
    ├── PSA/
    │   ├── 背面/<number>.tif      # dorsal side
    │   └── 腹面/<number>.tif      # ventral side
    └── PSO/
        ├── 背面/<number>.tif
        └── 腹面/<number>.tif
```

`clinical_data.csv` needs the columns `Patient_ID`, `Disease_Group` (`PSA` or `PSO`), `Gender` (numeric), `Age`, `BMI`, `PASI`, `BSA`, `Amide_Bond_1_Structure`, `Amide_Bond_1_Content`, `Amide_Bond_2_Structure`, `Amide_Bond_2_Content` and `Disulfide_Bond_Content`. The image file for a patient is found by removing the `Disease_Group` prefix from `Patient_ID`, so `Patient_ID` must be the group label followed by the file number. Patients without both a dorsal and a ventral image are skipped.

## Results

**Ablation over modality combinations** (Table II of the paper; 25 test patients):

| Modalities | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | AUC |
|---|---:|---:|---:|---:|---:|
| Clinical + Spectral | 92.0 | 93.8 | 93.8 | 93.8 | 0.993 |
| Spectral + Image | 92.0 | 93.8 | 93.8 | 93.8 | 0.979 |
| All three (PsACasNet) | 88.0 | 84.2 | 100.0 | 91.4 | 0.965 |
| Spectral | 84.0 | 87.5 | 87.5 | 87.5 | 0.958 |
| Clinical + Image | 76.0 | 72.7 | 100.0 | 84.2 | 0.819 |
| Image | 72.0 | 71.4 | 93.8 | 81.1 | 0.646 |
| Clinical | 52.0 | 64.3 | 56.2 | 60.0 | 0.514 |

The paper does not state the class counts of the test set. The precision and recall values are consistent with 16 PsO and 9 PsA test patients and PsO as the positive class. On that reading, 92.0%, 88.0% and 84.0% are 23, 22 and 21 correct predictions out of 25, and their Wilson 95% intervals (75 to 98%, 70 to 96% and 65 to 94%) overlap, so the three best results cannot be told apart on this test set. These counts and intervals are derived from the table and are not reported in the paper.

<div align="center">
  <img src="docs/assets/results_overview.jpg" alt="Three-part figure: training and validation accuracy curves for the seven configurations, ROC curves for the seven configurations, and UMAP projections of clinical, spectral and combined features coloured by disease group." width="900">
  <br><sub>Figure 3 of the paper. (A) Training and validation accuracy, (B) ROC curves, (C) UMAP of clinical, spectral and combined features. &copy; 2025 IEEE.</sub>
</div>

**Classical classifiers.** The paper also lists results for six classical classifiers (SVM 65.8%, down to a decision tree at 47.4%). The script and outputs for this experiment are in `classical_models/`.

**Interpretation.** The paper reports a Spearman correlation of 0.84 between PASI and BSA and strong correlations among the spectral features, and the SHAP analysis in Figure 4B ranks the infrared-spectral features above the clinical variables.

<div align="center">
  <img src="docs/assets/interpretability.jpg" alt="Left, a correlation heatmap of nine clinical and spectral variables; right, a SHAP beeswarm plot ranking the amide II and disulfide content features above the clinical variables." width="900">
  <br><sub>Figure 4 of the paper. (A) Spearman correlations among clinical and spectral variables, (B) SHAP values. &copy; 2025 IEEE.</sub>
</div>

## Installation and usage

The full experiment was not re-run for this README because the patient data are not public. `requirements.txt` lists more packages than the scripts import (`grad-cam`, `efficientnet-pytorch` and `tqdm` are not used); the following are sufficient:

```bash
git clone https://github.com/xiaoyanLi629/A-Multi-modal-Deep-Learning-Framework-for-Psoriasis-Diagnosis.git
cd A-Multi-modal-Deep-Learning-Framework-for-Psoriasis-Diagnosis

pip install torch torchvision numpy pandas scikit-learn matplotlib seaborn pillow opencv-python

# additional packages for the SHAP, UMAP and statistical scripts
pip install shap umap-learn scipy openpyxl   # openpyxl is used by the statistical analysis to write .xlsx files
```

The scripts default to a data folder three levels above the working directory (`../../../data`), which is the authors' layout. The simplest way to use your own copy is to pass the paths explicitly. Run from the repository root, with the data laid out as in [Data](#data):

```bash
python - <<'EOF'
from enhanced_multimodal_fusion import MultiModalExperiment

experiment = MultiModalExperiment(data_path="data", output_path="enhanced_results")
experiment.run_complete_ablation_study()   # trains the seven modality combinations
EOF
```

This writes checkpoints (`best_<mode>_model.pth`), plots, reports and `ablation_study_summary.csv` to `enhanced_results/`. EfficientNet-B0 weights are downloaded by torchvision on first use. The SHAP and UMAP scripts read those checkpoints:

```bash
python - <<'EOF'
from shap_analysis import SHAPAnalyzer
SHAPAnalyzer(data_path="data", model_path="enhanced_results/models").run_complete_analysis()

from umap_visualization import UMAPVisualizer
UMAPVisualizer(data_path="data", model_path="enhanced_results/models").run_complete_umap_analysis()
EOF
```

The classical baselines and the statistical analysis have their own folders and default paths; edit the `data_path` argument in each script or pass it to the class:

```bash
cd classical_models && python clinical_classification.py
cd statistical_analysis && python comprehensive_analysis.py
```

## Repository layout

```text
.
├── enhanced_multimodal_fusion.py   # model, dataset, training, ablation over seven modality combinations
├── shap_analysis.py                # SHAP for the tabular models (clinical, spectral, clinical + spectral)
├── run_shap_analysis.py            # runner for shap_analysis.py with a dependency check
├── umap_visualization.py           # UMAP of input features and of learned image features
├── classical_models/               # six classical classifiers on the clinical variables, with results
├── statistical_analysis/           # group comparisons and random forest on all ten variables, with results
├── umap_visualizations/            # saved UMAP images
├── SHAP_README.md                  # notes on the SHAP analysis
├── generate_english_diagram.py     # script behind model_architecture.png and ablation_flow.png
└── docs/assets/                    # images used in this README
```

The trained checkpoints, ablation outputs, SHAP outputs and patient data are not stored in the repository. `research_paper_technical_details.md`, `detailed_model_architecture.md` and the architecture PNGs are earlier working drafts; the paper is the reference for the method and the results.

## Limitations

- **A small test set.** There are 25 test patients from one split, and the Wilson intervals of the three best configurations overlap. The authors themselves name the moderate sample size and the need for external validation as limitations.
- **The full model is not the best.** The three-modality network scores below two two-modality combinations, and no other fusion design is compared, so the results do not show that the hierarchical molecular-to-clinical design is better than simpler fusion.
- **Group differences, not a diagnostic test.** The results are group-level differences in a cohort collected in one study period. The paper does not evaluate use in a clinical workflow, and the authors list data expansion and external validation as future work.
- **Reproducibility.** The patient data are not available in this repository. Some settings in the code differ from the paper's description; the paper is the reference for the reported experiments.

## Citation

If you use this work, please cite the paper:

```bibtex
@inproceedings{li2025psacasnet,
  author    = {Li, Xiaoyan and Liu, RuiZhen and Jiang, Cuicui and Chen, Zijing and Lahr, Rebecca and Kuang, YeHong and Xu, Liwen},
  title     = {A Multi-modal Deep Learning Framework for Psoriasis Diagnosis by Integrating Unaffected Fingernail Morphology and Clinical Indicators},
  booktitle = {2025 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
  pages     = {1048--1053},
  year      = {2025},
  publisher = {IEEE},
  address   = {Wuhan, China},
  doi       = {10.1109/BIBM66473.2025.11357204}
}
```

## Licence

The repository does not yet contain a licence file for the code, so no licence is granted by default. The figures reproduced from the paper are &copy; 2025 IEEE.

## Contact

Questions and bug reports are welcome as [GitHub issues](https://github.com/xiaoyanLi629/A-Multi-modal-Deep-Learning-Framework-for-Psoriasis-Diagnosis/issues). The corresponding authors of the paper are Liwen Xu and YeHong Kuang. The project page is <https://lixiaoyan629.com/projects/psoriasis/>.
