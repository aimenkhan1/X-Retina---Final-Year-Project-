
# X-Retina

## An Explainable Deep Learning Framework for Diabetic Retinopathy Grading and Lesion Localization

**Final Year Project (FYP) | FAST-NUCES, Karachi | Fall 2026**

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange.svg)](https://pytorch.org/)
[![Google Colab](https://img.shields.io/badge/Environment-Google%20Colab-yellow.svg)](https://colab.research.google.com/)
![Research](https://img.shields.io/badge/Project-Research-purple)
![FYP-I](https://img.shields.io/badge/FYP--I-Classification%20Completed-green)
![FYP-II](https://img.shields.io/badge/FYP--II-Planned-lightgrey)

---

## 1. Project Overview

X-Retina is a research-oriented deep learning framework designed for automated Diabetic Retinopathy (DR) severity grading and explainable lesion localization using retinal fundus images.

Diabetic Retinopathy is a diabetes-related eye disease that can lead to permanent vision loss if not detected and treated early. Although deep learning models have demonstrated promising results in automated DR classification, several challenges remain:

- Severe class imbalance across DR severity grades.
- Limited generalization across different retinal datasets.
- Insufficient recognition of minority severity classes.
- Limited interpretability of model predictions.
- Insufficient quantitative validation of lesion localization.
- Lack of statistical validation of reported performance improvements.

X-Retina investigates these challenges through a systematic experimental framework combining convolutional neural networks, Transformer-based feature modeling, attention mechanisms, class-imbalance handling, ordinal severity-aware inference, and statistical evaluation.

The project is divided into two phases:

- **FYP-I:** Classification foundation, experimental comparison, hybrid architecture development, and inference optimization.
- **FYP-II:** Explainable AI, quantitative lesion localization, architectural ablation, external benchmarking, and dashboard development.

---

## 2. Project Information

| Attribute | Details |
|---|---|
| Project Name | X-Retina |
| Project Type | Research |
| Research Area | Artificial Intelligence and Computer Vision |
| Domain | Medical Image Analysis |
| Institution | FAST-NUCES, Karachi |
| Academic Session | Fall 2026 |
| Framework | PyTorch |
| Development Environment | Google Colab |
| SDG Alignment | SDG 3 — Good Health and Well-Being |

### Research Team

| Name | Student ID |
|---|---|
| Aiman Nadeem Khan | 23K-0876 |
| Amna Rais | 23K-0824 |
| Maheen Sodha | 23K-0822 |

---

## 3. Research Objectives

The primary objectives of X-Retina are to:

1. Develop a reproducible deep learning pipeline for five-class DR severity grading.
2. Investigate the impact of class imbalance on minority-grade recognition.
3. Compare Cross-Entropy Loss, Focal Loss, class weighting, and feature-space SMOTE.
4. Establish a strong EfficientNet-B4 classification baseline.
5. Investigate cross-dataset generalization between APTOS and EyePACS.
6. Develop a hybrid EfficientNet-B4 architecture incorporating SE, CBAM, and Transformer-based feature modeling.
7. Investigate inference-time optimization using Test-Time Augmentation and ordinal severity-aware prediction.
8. Statistically evaluate performance differences using paired bootstrap analysis.
9. Generate interpretable visual explanations using Explainable AI techniques.
10. Quantitatively evaluate lesion localization using expert-annotated lesion masks.
11. Develop a research demonstration dashboard for DR grading and visualization.

Objectives 1–8 constitute the classification foundation developed during FYP-I. Objectives 9–11 are reserved for FYP-II.

---

## 4. Diabetic Retinopathy Severity Grades

X-Retina performs five-class ordinal classification.

| Grade | Severity | Description |
|---|---|---|
| 0 | No DR | No visible signs of diabetic retinopathy |
| 1 | Mild | Early-stage retinal abnormalities |
| 2 | Moderate | Increased retinal abnormalities |
| 3 | Severe | Advanced non-proliferative diabetic retinopathy |
| 4 | Proliferative | Advanced disease involving abnormal blood vessel growth |

Unlike conventional categorical classification, DR grading has an inherent ordinal relationship. Predicting Grade 3 instead of Grade 2 is generally a smaller severity error than predicting Grade 0 instead of Grade 4.

This motivates the use of Quadratic Weighted Kappa and ordinal severity-aware inference.

---

## 5. Datasets

X-Retina utilizes publicly available retinal fundus image datasets.

| Dataset | Images | Purpose | Status |
|---|---:|---|---|
| APTOS 2019 | 3,662 | DR classification and evaluation | Used in FYP-I |
| EyePACS | 35,126 | Large-scale DR classification and evaluation | Used in FYP-I |
| IDRiD | Lesion-annotated subset | Quantitative lesion localization | FYP-II |
| Messidor-2 | External dataset | Independent external validation | FYP-II |

The combined labeled classification dataset contains **38,788 retinal fundus images**.

### Dataset Sources

- APTOS 2019: https://www.kaggle.com/competitions/aptos2019-blindness-detection
- EyePACS: https://www.kaggle.com/competitions/diabetic-retinopathy-detection
- IDRiD: https://idrid.grand-challenge.org/
- Messidor-2: https://www.adcis.net/en/third-party/messidor2/

Dataset files are not distributed through this repository. Users must obtain the datasets from their respective sources and comply with their licensing and usage requirements.

### Class Distribution

| DR Grade | APTOS | EyePACS | Combined |
|---|---:|---:|---:|
| Grade 0 | 1,805 | 25,810 | 27,615 |
| Grade 1 | 370 | 2,443 | 2,813 |
| Grade 2 | 999 | 5,292 | 6,291 |
| Grade 3 | 193 | 873 | 1,066 |
| Grade 4 | 295 | 708 | 1,003 |
| **Total** | **3,662** | **35,126** | **38,788** |

The distribution demonstrates substantial class imbalance, particularly for Grades 1, 3, and 4.

### Dataset Splitting

A fixed 70/15/15 training, validation, and testing strategy is used.

| Dataset | Training | Validation | Testing |
|---|---:|---:|---:|
| APTOS | 2,563 | 549 | 550 |
| EyePACS | 24,588 | 5,268 | 5,270 |
| **Combined** | **27,151** | **5,817** | **5,820** |

Patient-aware splitting is applied where patient identifiers are available to prevent images belonging to the same patient from appearing across different partitions.

The split manifest is frozen in `split_v1.csv` to maintain consistency across experiments.

Validation data is used for model selection and threshold optimization, while test data is reserved for final evaluation.

---

## 6. Image Preprocessing

A standardized preprocessing pipeline is applied to retinal fundus images to reduce unwanted variations in illumination, image dimensions, and background regions.

The preprocessing stages include:

1. Black border removal using intensity-based cropping.
2. Square padding to preserve the retinal image aspect ratio.
3. Resizing to 512 × 512 pixels for processed image storage.
4. Contrast Limited Adaptive Histogram Equalization (CLAHE).
5. Circular masking to suppress irrelevant background regions.
6. JPEG storage with quality set to 95.
7. Model-specific resizing and normalization during data loading.

### Preprocessing Configuration

| Parameter | Value |
|---|---|
| Cropping Threshold | 10 |
| Processed Image Resolution | 512 × 512 |
| Model Input Resolution | 380 × 380 |
| CLAHE Clip Limit | 2.0 |
| CLAHE Tile Grid | 8 × 8 |
| Circular Masking | Enabled |
| JPEG Quality | 95 |

CLAHE is applied to the brightness channel to improve local contrast while preserving retinal color information.

Training-time augmentation is applied only to training samples. Test-Time Augmentation is investigated separately during inference.

---

## 7. Research Methodology

The overall research pipeline is organized as follows:

```mermaid
flowchart TD
    A[Retinal Fundus Images] --> B[Image Preprocessing]
    B --> C[Frozen Dataset Splits]
    C --> D[EfficientNet-B4 Baseline]
    D --> E[Class-Imbalance Experiments]
    E --> F[Hybrid Architecture]
    F --> G[Inference Optimization]
    G --> H[Classification Evaluation]
    H --> I[Paired Bootstrap Analysis]
    I --> J[FYP-I Classification Foundation]
    J -.-> K[FYP-II Explainable AI]
    K -.-> L[Lesion Localization]
    L -.-> M[External Benchmarking]
    M -.-> N[Dashboard]
```

### FYP-I Experimental Components

- APTOS-only EfficientNet-B4 baseline.
- Cross-dataset evaluation on EyePACS.
- Combined APTOS and EyePACS training.
- Cross-Entropy Loss experiments.
- Focal Loss experiments.
- Class-weighted classification experiments.
- Feature-space SMOTE experiments.
- Expected-grade prediction and threshold optimization.
- Test-Time Augmentation.
- Hybrid EfficientNet-B4 + SE + CBAM + Transformer.
- Hybrid feature-space SMOTE experiments.
- Paired bootstrap statistical evaluation.

---

## 8. Model Architectures

### 8.1 Baseline: EfficientNet-B4

EfficientNet-B4 is used as the primary classification backbone because of its compound scaling strategy and ability to extract complex visual features efficiently.

The baseline architecture provides a reference against which class-imbalance techniques, inference strategies, and hybrid architectural modifications are evaluated.

Conceptual architecture:

```text
Retinal Fundus Image
         |
         v
EfficientNet-B4 Backbone
         |
         v
Feature Aggregation
         |
         v
Classification Head
         |
         v
Five DR Severity Probabilities
```

### 8.2 Proposed Hybrid Architecture

The hybrid model integrates:

- **EfficientNet-B4:** Extraction of retinal visual features.
- **Squeeze-and-Excitation (SE):** Channel-wise feature recalibration.
- **Convolutional Block Attention Module (CBAM):** Channel and spatial attention.
- **Transformer:** Modeling relationships between extracted visual features.
- **Classification Head:** Five-class DR severity prediction.

Conceptual architecture:

```mermaid
flowchart TD
    A[Retinal Fundus Image] --> B[EfficientNet-B4]
    B --> C[SE Attention]
    C --> D[CBAM Attention]
    D --> E[Transformer Feature Modeling]
    E --> F[Feature Aggregation]
    F --> G[Classification Head]
    G --> H[Five DR Grade Probabilities]
```

The hybrid architecture contains approximately **19.91 million parameters**.

The architecture is designed to investigate whether combining local convolutional feature extraction, attention-based feature refinement, and Transformer-based contextual modeling improves DR classification.

The individual contribution of each architectural component will be investigated through systematic ablation during FYP-II.

---

## 9. Class-Imbalance Handling

The following techniques are investigated to address the unequal distribution of DR severity grades.

### 9.1 Cross-Entropy Loss

Cross-Entropy Loss serves as the standard classification objective and experimental reference.

### 9.2 Focal Loss

Focal Loss reduces the contribution of easily classified samples and places greater emphasis on difficult samples.

This is investigated to determine whether the model can improve recognition of underrepresented severity grades.

### 9.3 Class Weighting

Class weighting assigns different importance to severity classes during training, allowing errors on minority classes to contribute more strongly to the classification loss.

### 9.4 Feature-Space SMOTE

Synthetic Minority Over-sampling Technique (SMOTE) is applied to extracted training feature vectors rather than directly to retinal images.

The experimental procedure consists of:

1. Training a feature extraction model.
2. Extracting feature vectors from training images.
3. Generating synthetic minority-class feature vectors.
4. Training classification heads using the resulting feature distributions.
5. Evaluating on unchanged validation and test samples.

Both baseline and hybrid feature representations are investigated.

The hybrid SMOTE experiments compare:

- Original hybrid classifier.
- Control classification head without SMOTE.
- Full SMOTE.
- Partial SMOTE.
- Class-weighted classification head.

Multi-seed experiments using seeds 42, 43, and 44 are conducted for the classification-head comparisons.

SMOTE is restricted to training features to prevent validation and test data leakage.

---

## 10. Prediction Recipes

Four inference strategies are investigated to determine how model probabilities can be converted into final DR severity grades without retraining the underlying model.

| Recipe | TTA | Argmax | Expected Grade | Optimized Thresholds |
|---|:---:|:---:|:---:|:---:|
| A | No | Yes | No | No |
| B | Yes | Yes | No | No |
| C | No | No | Yes | Yes |
| D | Yes | No | Yes | Yes |

### Recipe A — Argmax

Selects the DR severity grade with the highest predicted probability.

### Recipe B — TTA + Argmax

Generates predictions from four versions of the same retinal image:

- Original image.
- Horizontal flip.
- Vertical flip.
- Combined horizontal and vertical flip.

The predicted probabilities are averaged before applying argmax.

### Recipe C — Expected Grade + Optimized Thresholds

Calculates a continuous expected severity score using all five predicted probabilities:

$$
E = \sum_{k=0}^{4} kP_k
$$

Where:

- $k$ represents the DR severity grade.
- $P_k$ represents the predicted probability of grade $k$.
- $E$ represents the expected severity score.

The continuous score is converted into a discrete DR grade using optimized thresholds determined from validation data.

### Recipe D — TTA + Expected Grade + Optimized Thresholds

Combines Test-Time Augmentation, expected-grade calculation, and optimized thresholds.

```mermaid
flowchart TD
    A[Input Retinal Image] --> B[Four Image Versions]
    B --> C[Model Predictions]
    C --> D[Average Probabilities]
    D --> E[Expected Severity Score]
    E --> F[Optimized Thresholds]
    F --> G[Final DR Grade]
```

Recipe D achieved the strongest reported hybrid-model QWK results on APTOS and EyePACS during FYP-I.

Thresholds are determined using validation data and remain fixed during final test evaluation.

---

## 11. Training Configuration

The primary classification experiments use the following reference configuration.

| Parameter | Configuration |
|---|---|
| Backbone | EfficientNet-B4 |
| Input Resolution | 380 × 380 |
| Number of Classes | 5 |
| Batch Size | 16 |
| Optimizer | AdamW |
| Initial Learning Rate | 0.0001 |
| Weight Decay | 0.0001 |
| Reference Epoch Budget | 16 |
| Learning Rate Scheduling | Cosine Annealing |
| Mixed Precision Training | Enabled |
| Gradient Clipping | 1.0 |
| Early Stopping Patience | 7 |
| Model Selection Metric | Validation QWK |
| Reference Random Seed | 42 |

Individual experiments may use different loss functions, epoch counts, and classification-head training settings.

The initial hybrid experiment was conducted for eight epochs using Cross-Entropy Loss.

Experiment-specific settings are maintained in the corresponding notebooks and configuration files.

---

## 12. Evaluation Metrics

The classification framework is evaluated using multiple complementary metrics.

| Metric | Purpose |
|---|---|
| Accuracy | Overall percentage of correctly classified images |
| Quadratic Weighted Kappa (QWK) | Agreement between predicted and actual ordinal severity grades |
| Macro F1-Score | Equal-weight evaluation of performance across all five classes |
| Per-Class Recall | Ability to correctly identify each DR severity grade |
| Confusion Matrix | Analysis of classification errors between severity grades |

### Quadratic Weighted Kappa

QWK is used as the primary evaluation metric because it penalizes larger severity-grade disagreements more heavily than smaller disagreements.

Accuracy alone may be misleading for imbalanced datasets because a model can achieve high accuracy while performing poorly on minority severity grades.

### Paired Bootstrap Analysis

Paired bootstrap analysis is used to assess the statistical reliability of observed performance differences.

The procedure consists of:

1. Resampling test cases with replacement.
2. Evaluating competing prediction methods on the same resampled cases.
3. Calculating the difference in their evaluation metrics.
4. Repeating the process across bootstrap iterations.
5. Estimating a 95% confidence interval for the performance difference.

A confidence interval entirely above zero supports a statistically significant improvement.

An interval containing zero indicates insufficient evidence to establish a statistically significant difference.

The classification-head comparisons use 1,000 bootstrap iterations.

Paired bootstrap analysis evaluates the reliability of improvements; it does not directly improve model predictions.

---

## 13. FYP-I Experimental Results

### 13.1 Initial Baseline and Cross-Dataset Evaluation

The initial EfficientNet-B4 baseline was trained using APTOS and evaluated on both the internal APTOS test set and the unseen EyePACS test set.

| Metric | APTOS Internal Test | EyePACS Cross-Dataset Test |
|---|---:|---:|
| Accuracy | 80.4% | 70.7% |
| QWK | 0.859 | 0.365 |
| Macro F1-Score | 0.635 | 0.301 |

The substantial reduction in QWK and Macro F1 on EyePACS demonstrates the challenge of cross-dataset generalization.

These findings motivated subsequent combined-dataset training and hybrid architecture experiments.

### 13.2 Final Hybrid Classification Results

The strongest reported hybrid-model results were obtained using Recipe D.

| Dataset | QWK |
|---|---:|
| APTOS | **0.910** |
| EyePACS | **0.776** |

These results correspond to dataset-specific held-out test evaluations following combined-dataset training.

They should not be interpreted as independent external validation because both datasets contribute to the training framework.

Independent external validation using Messidor-2 is reserved for FYP-II.

### 13.3 Statistical Evaluation

The paired bootstrap analysis supported a statistically significant QWK improvement for the hybrid Recipe D comparison on EyePACS.

The reported 95% confidence interval for the improvement was:

```text
[+0.003, +0.025]
```

The corresponding improvement on APTOS was statistically inconclusive.

These findings demonstrate the importance of reporting statistical uncertainty rather than relying exclusively on point estimates.

### 13.4 Hybrid SMOTE Comparison

The hybrid feature-space SMOTE experiments investigated whether synthetic minority-class feature vectors improved classification performance.

Reported EyePACS QWK results under Recipe C:

| Method | QWK |
|---|---:|
| Original Hybrid Classifier | **0.762** |
| Control Classification Head | 0.758 |
| Full SMOTE | 0.739 |
| Partial SMOTE | 0.749 |
| Class Weighting | 0.757 |

Although SMOTE improved recognition of certain minority grades, it did not consistently improve overall ordinal classification performance.

This highlights the trade-off between minority-class recall and overall severity-grading agreement.

---

## 14. Key Research Findings

The FYP-I experiments provide the following observations:

- Dataset imbalance significantly affects minority-grade recognition.
- Strong internal classification performance does not guarantee cross-dataset generalization.
- Combined-dataset training provides a broader classification foundation.
- Feature-space SMOTE may improve minority-grade recall without improving overall QWK.
- Ordinal severity-aware inference provides an alternative to conventional argmax classification.
- Combining TTA with expected-grade prediction and optimized thresholds produced the strongest reported hybrid results.
- Paired bootstrap analysis provides additional evidence regarding the reliability of performance improvements.
- Architectural ablation is necessary before attributing improvements to individual hybrid components.
- Independent external evaluation and quantitative lesion localization remain essential future research tasks.

---

## 15. Repository Structure

```text
X-Retina---Final-Year-Project-/
|
├── notebooks/
│   ├── 00_colab_setup.ipynb
│   └── Experimental notebooks (01–11)
│
├── src/
│   ├── Data loading and preprocessing modules
│   ├── Classification model modules
│   ├── Loss and class-imbalance modules
│   ├── Training and evaluation modules
│   ├── heads.py
│   ├── xai/                 # FYP-II placeholder
│   ├── ablation/            # FYP-II placeholder
│   └── benchmark/           # FYP-II placeholder
│
├── configs/                 # YAML experiment configurations
├── tests/                   # Module-level tests
├── data/                    # Dataset documentation
├── outputs/                 # Generated experiment artifacts
├── docs/                    # Research and project documentation
├── dashboard/               # FYP-II placeholder
│
├── requirements.txt
├── .gitignore
└── README.md
```

Raw datasets, large processed images, and model checkpoints are maintained outside GitHub.

---

## 16. Experimental Notebooks

The notebooks are organized sequentially to support reproducible experimentation.

The notebook collection covers:

| Experimental Stage | Purpose |
|---|---|
| Colab Setup | Environment initialization and repository access |
| Dataset Acquisition | Download and organization of retinal datasets |
| Preprocessing | Standardized retinal image preparation |
| Dataset Splitting | Frozen training, validation, and testing partitions |
| Data Loading | Dataset classes and model input preparation |
| Baseline Training | EfficientNet-B4 classification |
| Combined-Dataset Training | APTOS and EyePACS classification |
| Class-Imbalance Experiments | Focal Loss and class weighting |
| Inference Optimization | TTA and expected-grade thresholding |
| Baseline SMOTE | Feature-space oversampling experiments |
| Hybrid Architecture | EfficientNet-B4 + SE + CBAM + Transformer |
| Hybrid SMOTE | Hybrid feature-space oversampling experiments |

The exact notebook filenames and execution settings are available in the `notebooks/` directory.

---

## 17. Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Image Processing | OpenCV, Pillow |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Machine Learning | Scikit-learn |
| Class Imbalance | Imbalanced-learn |
| Visualization | Matplotlib |
| Configuration | YAML |
| Experiment Environment | Google Colab |
| Version Control | Git and GitHub |
| Shared Storage | Google Drive |

The complete dependency list is maintained in `requirements.txt`.

---

## 18. Installation and Setup

### Option A — Google Colab

Google Colab is the primary development and experimentation environment.

[![Open Setup Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aimenkhan1/X-Retina---Final-Year-Project-/blob/main/notebooks/00_colab_setup.ipynb)

Repository access is required while the repository remains private.

#### One-Time Setup

1. Accept the GitHub repository invitation.
2. Obtain access to the shared Google Drive folder.
3. Add a shortcut named `XRetina_Shared` to My Drive.
4. Open Google Colab.
5. Navigate to the Secrets section.
6. Configure the following credentials:

| Secret | Purpose |
|---|---|
| `GITHUB_TOKEN` | Authorized GitHub repository access |
| `KAGGLE_USERNAME` | Kaggle authentication |
| `KAGGLE_KEY` | Kaggle API authentication |

7. Enable notebook access for the required secrets.
8. Open `notebooks/00_colab_setup.ipynb`.
9. Execute the setup notebook.
10. Enable a GPU runtime for model training.

Never hardcode credentials inside notebooks or commit them to GitHub.

### Option B — Local Environment

Clone the repository:

```bash
git clone https://github.com/aimenkhan1/X-Retina---Final-Year-Project-.git
cd X-Retina---Final-Year-Project-
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure dataset and output paths before executing the experimental notebooks.

GPU-enabled PyTorch installation may require additional environment-specific configuration.

---

## 19. Data and Artifact Management

The project separates source code from large experimental artifacts.

### GitHub

Used for:

- Source code.
- Experimental notebooks.
- Configuration files.
- Documentation.
- Tests.
- Lightweight experiment summaries.

### Google Drive

The shared folder `XRetina_Shared/` is used for:

- Raw retinal datasets.
- Processed images.
- Frozen split manifests.
- Extracted feature vectors.
- Model checkpoints.
- Training histories.
- Generated predictions.
- Evaluation outputs.

Large datasets and checkpoints are excluded from version control.

The shared Drive folder must be accessible before running experiments that depend on existing datasets or trained models.

---

## 20. Team Development Workflow

The project follows a collaborative Git-based development workflow.

### Branch Management

Each team member works on an individual development branch.

Example branches:

```text
aiman/data
maheen/trainer
amna/baseline
```

Direct commits to `main` should be avoided.

### Pull Requests

- Complete and validate the assigned experimental stage.
- Commit changes to the relevant development branch.
- Create a pull request into `main`.
- Review and merge the changes before starting dependent stages.

### Colab Session Workflow

At the beginning of each session:

1. Execute the project bootstrap cell.
2. Clone or update the repository.
3. Mount the shared Google Drive.
4. Install required dependencies.
5. Confirm the correct development branch.
6. Execute the relevant experiment.

The bootstrap workflow provides the helper:

```python
git_push("Descriptive commit message")
```

The helper is designed to prevent direct pushes to `main`.

### Notebook Hygiene

Clear unnecessarily large notebook outputs before committing.

Optional automatic output stripping:

```bash
pip install nbstripout
nbstripout --install
```

This reduces repository size and helps minimize notebook merge conflicts.

---

## 21. Reproducibility and Data Leakage Prevention

The experimental methodology incorporates the following practices:

- Fixed dataset split manifests.
- Patient-aware splitting where identifiers are available.
- Consistent preprocessing configurations.
- Training-only class-imbalance transformations.
- Validation-based model selection.
- Validation-based threshold optimization.
- Unchanged held-out test partitions.
- Recorded experiment configurations.
- Multi-seed classification-head comparisons.
- Paired bootstrap statistical analysis.
- Separation of source code and experimental artifacts.

These practices support fair comparisons between experimental methods.

Complete reproducibility remains dependent on dataset access, software versions, hardware configuration, random seeds, and availability of the corresponding model checkpoints.

---

## 22. Project Status

### FYP-I — Classification Foundation

- [x] Literature review and research gap identification
- [x] Dataset acquisition
- [x] Dataset organization and preprocessing
- [x] CLAHE-based image enhancement
- [x] Frozen dataset splitting
- [x] Data loading pipeline
- [x] EfficientNet-B4 baseline
- [x] Cross-dataset evaluation
- [x] Combined-dataset training
- [x] Focal Loss experiments
- [x] Class weighting experiments
- [x] Baseline feature-space SMOTE
- [x] Test-Time Augmentation
- [x] Expected-grade prediction
- [x] Optimized severity thresholds
- [x] Four prediction recipes
- [x] Initial hybrid architecture
- [x] Hybrid feature-space SMOTE
- [x] Paired bootstrap analysis
- [x] Classification performance evaluation
- [ ] Final report submission

### FYP-II — Explainability and Extended Validation

- [ ] Systematic architectural ablation
- [ ] Individual SE contribution analysis
- [ ] Individual CBAM contribution analysis
- [ ] Individual Transformer contribution analysis
- [ ] Grad-CAM implementation
- [ ] Grad-CAM++ implementation
- [ ] Score-CAM implementation
- [ ] Saliency map implementation
- [ ] Lesion localization visualization
- [ ] Quantitative evaluation against IDRiD lesion masks
- [ ] Dice coefficient evaluation
- [ ] Independent external evaluation on Messidor-2
- [ ] Literature benchmarking
- [ ] Research demonstration dashboard
- [ ] Final framework evaluation

---

## 23. FYP-II Research Roadmap

### 23.1 Architectural Ablation

Systematically evaluate the contribution of individual hybrid architecture components under controlled experimental conditions.

Planned comparisons include the EfficientNet-B4 backbone, attention mechanisms, Transformer-based feature modeling, and their combinations.

### 23.2 Explainable Artificial Intelligence

Investigate visual explanation techniques including:

- Grad-CAM
- Grad-CAM++
- Score-CAM
- Saliency Maps

These techniques will be used to investigate which retinal regions contribute to the model's classification decisions.

### 23.3 Quantitative Lesion Localization

Visual explanations will be compared against expert-annotated lesion masks from IDRiD.

Relevant lesion categories include:

- Microaneurysms.
- Hemorrhages.
- Hard exudates.
- Soft exudates.

Quantitative overlap evaluation using the Dice coefficient is planned to assess the correspondence between highlighted regions and annotated lesions.

Explanation heatmaps are not assumed to be equivalent to clinically validated lesion segmentation masks.

### 23.4 External Validation

Messidor-2 will be used to investigate model generalization to an independent retinal dataset.

The evaluation protocol will account for differences in label definitions and dataset characteristics.

### 23.5 Benchmarking

The proposed framework will be compared against relevant published approaches using compatible evaluation protocols wherever possible.

### 23.6 Research Dashboard

A demonstration dashboard is planned to provide:

- Retinal fundus image upload.
- Predicted DR severity grade.
- Predicted class probabilities.
- Visual explanation heatmaps.
- Lesion localization visualization.
- Research-oriented interpretation of predictions.

The dashboard will be intended for research demonstration rather than clinical deployment.

---

## 24. FYP-I Academic Timeline

| Week | Dates | Milestone |
|---|---|---|
| 8 | 5–11 October 2026 | Dataset acquisition and preprocessing |
| 9 | 12–18 October 2026 | Data loaders and training pipeline |
| 10 | 19–25 October 2026 | Working prototype and intermediate results |
| 11–12 | 26 October–8 November 2026 | Mid-term evaluation |
| 13–15 | November 2026 | Classification experiments and model development |
| 16 | 30 November–4 December 2026 | Experimental consolidation and report draft |
| Finals | 15–26 December 2026 | Final report and evaluation |

Project planning documents are maintained in:

```text
docs/calendar/
docs/planning/XRetina_FYP-I_Team_Workplan.xlsx
```

---

## 25. Current Limitations

The current framework has several limitations:

- Minority-grade recognition remains challenging because of substantial class imbalance.
- Performance varies across datasets and imaging conditions.
- Feature-space SMOTE does not consistently improve overall ordinal classification performance.
- The initial hybrid architecture has not yet undergone complete component-wise ablation.
- TTA increases inference-time computational cost.
- Optimized thresholds may be sensitive to dataset distribution changes.
- Independent external validation on Messidor-2 remains pending.
- Quantitative lesion localization has not yet been completed.
- Visual explanations have not yet been clinically validated.
- Experimental performance does not establish clinical diagnostic reliability.

These limitations form part of the motivation for FYP-II.

---

## 26. Ethical Considerations and Medical Disclaimer

X-Retina is an academic research project developed for the investigation of deep learning methods in retinal image analysis.

It is not a clinically approved medical device and must not be used as a replacement for professional ophthalmological diagnosis, medical screening, or treatment decisions.

Model predictions and future explanation heatmaps may contain errors and require appropriate expert validation.

All datasets must be used in accordance with their original licensing, privacy, and ethical requirements.

---

## 27. Repository Access and Privacy

This repository is maintained for academic research and collaborative development.

The `docs/proposal/` directory may contain personal information associated with project documentation.

Before making the repository publicly accessible:

- Remove confidential and personally identifiable information.
- Review repository history for previously committed sensitive information.
- Verify dataset redistribution permissions.
- Remove exposed credentials or access tokens.
- Review institutional and project publication requirements.

Keep the repository private until the necessary approvals and privacy checks have been completed.

---

## 28. Citation

If referencing this project in academic work, the following provisional citation may be used:

```bibtex
@misc{xretina2026,
  author       = {Khan, Aiman Nadeem and Rais, Amna and Sodha, Maheen},
  title        = {X-Retina: An Explainable Deep Learning Framework
                  for Diabetic Retinopathy Grading and Lesion Localization},
  year         = {2026},
  howpublished = {Final Year Project, FAST-NUCES, Karachi},
  note         = {Academic research project, FYP-I}
}
```

This citation describes the academic project and does not imply publication in a peer-reviewed journal.

---

## 29. Acknowledgements

The X-Retina team acknowledges:

- FAST-NUCES, Karachi.
- Project supervisors and faculty members.
- The creators and contributors of APTOS, EyePACS, IDRiD, and Messidor-2.
- The open-source machine learning and computer vision communities.

---

## 30. Project Summary

X-Retina investigates a reproducible and severity-aware deep learning framework for Diabetic Retinopathy grading.

FYP-I establishes the classification foundation through baseline development, combined-dataset training, class-imbalance experiments, hybrid architecture development, inference optimization, and statistical evaluation.

FYP-II will extend this foundation through architectural ablation, Explainable AI, quantitative lesion localization, independent external validation, and a research demonstration dashboard.

---

**X-Retina | FAST-NUCES Karachi | Final Year Project 2026–2027**

*Towards accurate, explainable, and generalizable diabetic retinopathy grading.*
