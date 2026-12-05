# HAM10000 Skin Lesion Classification

A deep learning project for multi-class skin lesion classification using the **HAM10000 dataset**. This project explores multiple deep learning architectures, experiments with training strategies and data augmentation, compares individual model performance, and combines the strongest models using an ensemble approach.

The main goal was to experiment with different approaches and identify the most effective solution for classifying seven skin lesion categories.

The final three-model ensemble achieved **87.82% Accuracy**, **82.85% Balanced Accuracy**, and **80.21% Macro F1-score** on the test set.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Project Objectives](#project-objectives)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Data Preparation](#data-preparation)
- [Class Imbalance Handling](#class-imbalance-handling)
- [Data Augmentation](#data-augmentation)
- [Training Strategy](#training-strategy)
- [Model Architectures](#model-architectures)
- [Individual Model Comparison](#individual-model-comparison)
- [Ensemble Learning](#ensemble-learning)
- [Final Results](#final-results)
- [Project Structure](#project-structure)
- [Technologies](#technologies)
- [Limitations and Medical Disclaimer](#limitations-and-medical-disclaimer)
- [Dataset Reference](#dataset-reference)

---

## Project Overview

Skin lesion classification is an important computer vision task that involves identifying different types of skin lesions from medical images.

In this project, deep learning models were trained to classify dermatoscopic images into seven diagnostic categories.

Several architectures and training configurations were explored. The final comparison focused on three models:

- EfficientNetB2
- EfficientNetB0
- ConvNeXtTiny

After evaluating their individual performance, an ensemble approach using equal-weight soft voting was implemented to combine their predictions.

The ensemble achieved better overall classification performance than any of the individual models.

## Project Objectives

The main objectives were:

- Develop a multi-class skin lesion classification system.
- Experiment with different deep learning architectures.
- Investigate the impact of data augmentation on model generalization.
- Address class imbalance using balanced class weights.
- Apply fine-tuning and learning rate scheduling.
- Compare models using classification and computational metrics.
- Explore ensemble learning to improve classification performance.
- Evaluate the final approach using a separate test set.

## Dataset

The project uses the **HAM10000 (Human Against Machine with 10,000 training images)** dataset.

It contains **10,015 dermatoscopic images** distributed across seven diagnostic categories.

The dataset includes image metadata such as image identifiers, diagnostic labels, lesion identifiers, age, and sex.

### Diagnostic Categories

| Label | Diagnosis |
|---|---|
| `akiec` | Actinic keratoses |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis-like lesions |
| `df` | Dermatofibroma |
| `nv` | Melanocytic nevi |
| `mel` | Melanoma |
| `vasc` | Vascular lesions |

### Dataset Distribution

The dataset is significantly imbalanced, with some diagnostic categories containing substantially more images than others.

This imbalance was an important consideration during training and evaluation.

## Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the dataset before model training.

The analysis included:

- Examining the distribution of the seven diagnostic categories.
- Investigating the available metadata.
- Examining lesion identifiers.
- Understanding class imbalance.
- Visualizing representative images.

These steps helped guide the data preparation process and the selection of appropriate training strategies.

## Data Preparation

The dataset was prepared using TensorFlow and Keras.

The main preprocessing steps included:

1. Loading the metadata CSV file.
2. Mapping image identifiers to their corresponding image files.
3. Checking image availability.
4. Converting diagnostic labels into numerical class indices.
5. Preparing the image input pipeline.
6. Resizing images to **336 × 336**.
7. Splitting the dataset into training, validation, and test subsets.

### Data Splitting

To reduce the risk of data leakage, `StratifiedGroupKFold` was used with `lesion_id` as the grouping variable.

This ensures that images belonging to the same lesion are kept within the same subset rather than being distributed across training, validation, and test sets.

Stratification was also used to preserve the distribution of diagnostic categories as much as possible.

The dataset was divided approximately as follows:

- 80% Training
- 10% Validation
- 10% Testing

The test set was kept separate for final evaluation.

## Class Imbalance Handling

The HAM10000 dataset contains a considerable imbalance between diagnostic categories.

To address this issue, balanced class weights were calculated using Scikit-learn's `compute_class_weight`.

The resulting weights were passed to the training process through Keras' `class_weight` argument.

This assigns greater importance to underrepresented classes during training and helps reduce the tendency of models to favor majority classes.

## Data Augmentation

Data augmentation was applied to training images to increase visual diversity and improve model generalization.

The augmentation pipeline included:

- Random cropping.
- Horizontal flipping.
- Vertical flipping.
- Random rotation.
- Brightness adjustment.
- Contrast adjustment.
- Saturation adjustment.
- Hue adjustment.

The transformations were applied probabilistically.

Validation and test images were not augmented. They were only resized and prepared for evaluation.

### Augmentation Example

The following image shows an original image alongside four augmented variations.

![Data Augmentation Examples](outputs/single_image_four_augs.png)

## Training Strategy

All three final comparison models were trained using TensorFlow and Keras with ImageNet-pretrained weights.

The training process incorporated several techniques intended to improve optimization, stability, and generalization.

### Training Configuration

| Parameter | Configuration |
|---|---|
| Framework | TensorFlow / Keras |
| Input Resolution | 336 × 336 |
| Batch Size | 8 |
| Optimizer | AdamW |
| Weight Decay | 0.05 |
| Global Gradient Clipping | 1.0 |
| Peak Learning Rate | 5e-5 |
| Minimum Learning Rate | 1e-6 |
| Epochs | 20 |
| Precision Policy | Mixed Float16 |
| Output Activation | Softmax |
| Number of Classes | 7 |

### Warmup Cosine Learning Rate Schedule

A custom Warmup Cosine learning rate schedule was implemented.

It consists of two stages:

1. **Warmup:** Gradually increases the learning rate during the first 5% of training steps.
2. **Cosine Decay:** Gradually decreases the learning rate from its peak value toward the minimum learning rate.

This provides a gradual start to optimization followed by a controlled learning rate reduction.

### Exponential Moving Average (EMA)

A custom callback named `EMAValBest` was implemented to maintain an exponential moving average of model weights.

At the end of each epoch, both the original model weights and EMA weights were evaluated on the validation dataset.

The selection score was calculated as:

\[
Score = \frac{Balanced\ Accuracy + Macro\ F1}{2}
\]

The callback retained whichever weight set achieved the better validation score and restored the best-performing weights at the end of training.

This allowed checkpoint selection to consider both class balance and macro-level classification performance.

## Model Architectures

Three architectures were selected for the final comparison.

### 1. EfficientNetB2

EfficientNetB2 was used as one of the main architectures.

Its classification head consisted of:

- Global Average Pooling.
- Dropout (0.4).
- Dense output layer with seven units and Softmax activation.

### 2. EfficientNetB0

EfficientNetB0 was included to investigate the performance of a more compact EfficientNet architecture.

Its classification head consisted of:

- Global Average Pooling.
- Dropout (0.4).
- Dense output layer with seven units and Softmax activation.

### 3. ConvNeXtTiny

ConvNeXtTiny was selected as a more advanced convolutional architecture.

Its classification head consisted of:

- Global Average Pooling.
- Dropout (0.3).
- Dense layer with 256 units and GELU activation.
- Dropout (0.3).
- Dense output layer with seven units and Softmax activation.

ConvNeXtTiny achieved the strongest individual overall classification performance among the three evaluated architectures.

## Individual Model Comparison

All three models were evaluated using the same test dataset.

The comparison considered classification performance, probability quality, model complexity, storage requirements, and inference speed.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Overall classification accuracy |
| Top-2 Accuracy | Whether the correct class appears among the two highest predictions |
| Balanced Accuracy | Average recall across all classes |
| Macro Precision | Average precision across classes |
| Macro Recall | Average recall across classes |
| Macro F1 | Average F1-score across classes |
| Weighted F1 | F1-score weighted by class support |
| Macro ROC-AUC | Average one-vs-rest ROC-AUC |
| Weighted ROC-AUC | Support-weighted ROC-AUC |
| Macro PR-AUC | Macro average precision |
| Weighted PR-AUC | Support-weighted average precision |
| Multiclass Brier | Multiclass probability error; lower is better |

### Overall Performance Comparison

The following visualization compares the three architectures using their overall classification metrics, with particular attention to Macro F1 and Balanced Accuracy.

![Overall Model Comparison](outputs/plots/2_overall_metrics.png)

### Confusion Matrices

Confusion matrices were used to examine the classification behavior of each model across the seven diagnostic categories.

They provide a more detailed view of correct predictions and misclassifications for individual classes.

![Confusion Matrices](outputs/plots/6_confusion_matrices.png)

### Detailed Model Comparison

| Model | Accuracy | Top-2 Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EfficientNetB2 | 0.8443 | 0.9621 | 0.7830 | 0.7146 | 0.7830 | 0.7430 | 0.8465 |
| EfficientNetB0 | 0.8573 | 0.9541 | 0.7878 | 0.7623 | 0.7878 | 0.7632 | 0.8499 |
| ConvNeXtTiny | **0.8683** | **0.9631** | **0.7998** | **0.7832** | **0.7998** | **0.7890** | **0.8667** |

### Additional Evaluation Metrics

| Model | Macro ROC-AUC | Weighted ROC-AUC | Macro PR-AUC | Weighted PR-AUC | Brier Score |
|---|---:|---:|---:|---:|---:|
| EfficientNetB2 | 0.9659 | 0.9573 | 0.8259 | 0.9123 | 0.2521 |
| EfficientNetB0 | **0.9721** | 0.9578 | 0.8412 | 0.9141 | **0.2256** |
| ConvNeXtTiny | 0.9714 | **0.9647** | **0.8622** | **0.9196** | 0.2433 |

### Model Complexity and Inference Performance

| Model | Parameters (M) | Model Size (MB) | Time / 1000 Images (s) | Images / Second |
|---|---:|---:|---:|---:|
| EfficientNetB2 | 7.7784 | 155.8179 | 7.4829 | 133.6378 |
| EfficientNetB0 | 4.0585 | 81.4442 | **6.7941** | **147.1855** |
| ConvNeXtTiny | 28.0188 | 561.0603 | 7.9074 | 126.4635 |

### Individual Model Analysis

The comparison revealed different strengths among the architectures:

- **ConvNeXtTiny** achieved the strongest overall individual classification performance, including the highest Accuracy, Balanced Accuracy, Macro F1, and Weighted F1.
- **EfficientNetB0** provided the fastest inference and the smallest model size. It also achieved the best Brier Score and Macro ROC-AUC.
- **EfficientNetB2** provided competitive results but did not outperform the other architectures across most of the evaluated metrics.

Additional evaluation visualizations are available in the `outputs/plots/` directory.

## Ensemble Learning

After evaluating the individual architectures, different model combinations were explored.

Combining two models did not provide sufficiently strong results compared with the best individual architecture.

Therefore, the final approach combined all three models:

- EfficientNetB2
- EfficientNetB0
- ConvNeXtTiny

### Equal-Weight Soft Voting

The ensemble uses equal-weight soft voting.

Each model produces a probability distribution over the seven diagnostic categories. These probability distributions are averaged, and the class with the highest average probability is selected as the final prediction.

The ensemble probability is calculated as:

\[
P_{ensemble} =
\frac{
P_{B2} + P_{B0} + P_{ConvNeXt}
}{3}
\]

The final predicted class is:

\[
\hat{y} = \arg\max(P_{ensemble})
\]

### Implementation

```python
p_b2 = models["EfficientNetB2"].predict(
    test_ds, verbose=1
)

p_b0 = models["EfficientNetB0"].predict(
    test_ds, verbose=1
)

p_conv = models["ConvNeXtTiny"].predict(
    test_ds, verbose=1
)

ensemble_probs = (
    p_b2 + p_b0 + p_conv
) / 3

ensemble_preds = np.argmax(
    ensemble_probs,
    axis=1
)
```

This approach combines the predictive strengths of the three architectures instead of relying on a single model.

## Final Results

The equal-weight three-model ensemble achieved the best overall result in the project.

### Ensemble Test Performance

| Metric | Score |
|---|---:|
| Accuracy | **0.8782** |
| Top-2 Accuracy | 0.9621 |
| Balanced Accuracy | **0.8285** |
| Macro Precision | 0.7886 |
| Macro Recall | 0.8285 |
| Macro F1 | **0.8021** |
| Weighted F1 | 0.8738 |
| Macro ROC-AUC | 0.9808 |
| Weighted ROC-AUC | 0.9687 |
| Macro PR-AUC | 0.8820 |
| Weighted PR-AUC | 0.9321 |
| Multiclass Brier | **0.1818** |

### Key Findings

Compared with the best individual model, ConvNeXtTiny, the ensemble improved:

- Accuracy from 86.83% to 87.82%.
- Balanced Accuracy from 79.98% to 82.85%.
- Macro F1 from 78.90% to 80.21%.

The ensemble also achieved a lower multiclass Brier score, indicating improved probability error under the evaluation method used.

These results demonstrate the potential benefit of combining different architectures for imbalanced multi-class image classification.

**The final selected approach is the equal-weight ensemble of EfficientNetB2, EfficientNetB0, and ConvNeXtTiny.**

The ensemble requires all three models during inference, so its storage and computational requirements are greater than those of a single architecture.

## Project Structure

The main project files are organized as follows:

```text
SkinLesion_Classification/
│
├── data/
│   ├── HAM10000_metadata.csv
│   └── HAM10000_all_images/
│       └── HAM10000_all_images/
│           └── [image files]
│
├── outputs/
│   ├── single_image_four_augs.png
│   │
│   ├── models/
│   │   ├── best_convnext.weights.h5
│   │   ├── best_efficientnetb0.weights.h5
│   │   └── best_efficientnetb2.weights.h5
│   │
│   └── plots/
│       ├── 1_size_speed.png
│       ├── 2_overall_metrics.png
│       ├── 3_f1_per_class.png
│       ├── 4_f1_heatmap.png
│       ├── 5_class_metrics_heatmap.png
│       ├── 6_confusion_matrices.png
│       ├── 7_roc_curves.png
│       ├── 8_pr_curves.png
│       ├── 9_brier_score.png
│       ├── 10_radar.png
│       ├── 11_tradeoff.png
│       └── 12_agreement.png
│
├── notebooks/
│   └── [Project notebooks]
│
└── README.md
```

The dataset directory is not reproduced in full because it contains the image files.

### Saved Model Weights

The trained weights are saved separately:

- `best_convnext.weights.h5`
- `best_efficientnetb0.weights.h5`
- `best_efficientnetb2.weights.h5`

These are weights-only files, not standalone model files. To use them, the corresponding model architecture must first be recreated with the same configuration, followed by loading the weights.

For example:

```python
model.load_weights(
    "outputs/models/best_efficientnetb2.weights.h5"
)
```

The same procedure applies to the other two architectures.

### Additional Visualizations

The `outputs/plots/` directory contains additional evaluation visualizations, including:

- Per-class F1 comparisons.
- F1 and class-metrics heatmaps.
- ROC and Precision-Recall curves.
- Brier score comparisons.
- Radar charts.
- Model trade-off analysis.
- Model prediction agreement.

These additional plots are available in the repository but are not all embedded in this README, keeping the project page focused and easy to navigate.

## Technologies

The project was developed using:

- **Python** — Main programming language.
- **TensorFlow** — Deep learning framework.
- **Keras** — Model construction and training.
- **NumPy** — Numerical operations.
- **Pandas** — Dataset and metadata processing.
- **Scikit-learn** — Data splitting, class weighting, and evaluation metrics.
- **Matplotlib** — Data visualization.
- **Seaborn** — Statistical visualization.

## Limitations and Medical Disclaimer

Although the models achieved promising classification results, several limitations should be considered:

- The models were trained and evaluated using the HAM10000 dataset and may not generalize equally well to images from different sources or acquisition conditions.
- Class imbalance remains an important challenge, particularly for underrepresented diagnostic categories.
- High overall accuracy does not guarantee equally strong performance for every diagnostic category.
- The ensemble requires more storage and inference resources than a single architecture.
- Predictions are based on image patterns and should not be interpreted as definitive medical diagnoses.

**Medical Disclaimer:** This project is intended for educational and research purposes only. It is an experimental machine learning system and must not be used as a substitute for professional medical evaluation, diagnosis, or treatment.

## Dataset Reference

The HAM10000 dataset used in this project was obtained from Zenodo:

[HAM10000 Dataset — Zenodo](https://zenodo.org/records/17702692)

Original dataset name: **HAM10000 — Human Against Machine with 10,000 training images**.

---

## Conclusion

This project explored several deep learning approaches for skin lesion classification, focusing on experimentation, performance evaluation, and model comparison.

After exploring different architectures and training configurations, three models were selected for the final comparison. ConvNeXtTiny achieved the strongest individual classification performance, while EfficientNetB0 offered a smaller model and faster inference.

Finally, equal-weight soft voting across all three architectures produced the best overall classification performance, reaching **87.82% Accuracy**, **82.85% Balanced Accuracy**, and **80.21% Macro F1-score**.

The project demonstrates the value of systematic experimentation and model ensembling when developing deep learning solutions for imbalanced medical image classification tasks.