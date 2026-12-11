
# Retinal OCT Disease Classification Using CNN and Apache Spark

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-E25A1C?style=flat-square&logo=apachespark&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success?style=flat-square)

## Project Overview

This project investigates the application of deep learning and big data analytics to retinal disease classification using Optical Coherence Tomography (OCT) images.

Apache Spark was used for large-scale dataset exploration, data quality assessment, and dataset preparation, while TensorFlow and Keras were used to develop, train, and evaluate Convolutional Neural Networks (CNNs).

The study focuses on reliable medical image classification by investigating data leakage, duplicate images, identifier-grouped dataset splitting, hyperparameter optimization, image resolution, and data augmentation.

The final CNN achieved **85.45% test accuracy** on 12,108 held-out OCT images.

## Project Highlights

| Metric | Result |
|---|---:|
| Original dataset | 84,484 images |
| Duplicate images removed | 7,807 |
| Final dataset | 76,677 images |
| Diagnostic categories | 4 |
| CNN experimental configurations | 5 |
| Best validation accuracy | 85.90% |
| Final test accuracy | 85.45% |
| Final test loss | 0.4163 |
| Shared identifiers across final splits | 0 |

## Diagnostic Categories

The CNN classifies retinal OCT images into four diagnostic categories:

| Category | Description |
|---|---|
| CNV | Choroidal Neovascularization |
| DME | Diabetic Macular Edema |
| DRUSEN | Deposits beneath the retinal pigment epithelium |
| NORMAL | Retinal images without the target disease findings |

<p align="center">
  <img src="figures/representative_oct_images.png" alt="Representative retinal OCT images across four diagnostic categories" width="95%">
</p>

<p align="center">
  <em>Representative OCT images across CNV, DME, DRUSEN, and NORMAL diagnostic categories.</em>
</p>

## Research Questions

1. How does identifier-grouped splitting compare with conventional random image splitting?
2. Which retinal disease categories are most challenging for the CNN to classify?
3. How does image resolution affect classification performance?
4. How do learning rate, dropout, and translation augmentation influence CNN performance?
5. How can duplicate removal and identifier-grouped splitting reduce the risk of data leakage?

## Dataset

The project uses the publicly available Retinal OCT dataset introduced by Kermany et al.

- [Kaggle Dataset](https://www.kaggle.com/datasets/paultimothymooney/kermany2018)
- [Original Mendeley Dataset](https://data.mendeley.com/datasets/rscbjbr9sj/3)

The original dataset contains 84,484 retinal OCT images distributed across four diagnostic categories.

### Exploratory Data Analysis

Apache Spark and Python were used to investigate:

- Diagnostic class distributions
- Dataset partition distributions
- Images associated with individual identifiers
- Image dimensions
- Image brightness and contrast
- Image intensity distributions
- Duplicate images
- Identifier overlap between dataset partitions

<p align="center">
  <img src="figures/class_distribution.png" alt="Retinal OCT class distribution" width="85%">
</p>

<p align="center">
  <em>Distribution of images across the four diagnostic categories.</em>
</p>

## Methodology

The experimental workflow consisted of the following stages:

1. Dataset ingestion and exploration using Apache Spark.
2. Image metadata extraction and data quality assessment.
3. Identifier overlap investigation.
4. Identifier-grouped training, validation, and test splitting.
5. Duplicate image removal.
6. Image preprocessing and baseline CNN development.
7. Hyperparameter and image resolution experiments.
8. Model selection using validation performance.
9. Final evaluation on the held-out test dataset.

### Data Leakage Prevention

Random image splitting can place images associated with the same identifier into multiple dataset partitions. This introduces a risk of data leakage and potentially misleading model evaluation.

The project investigated identifier-grouped splitting to prevent shared identifiers across training, validation, and test datasets.

| Shared identifiers | Random split | Grouped split |
|---|---:|---:|
| Training and validation | 2,856 | 0 |
| Training and testing | 2,864 | 0 |
| Validation and testing | 2,115 | 0 |

The identifier-grouped approach eliminated observed identifier overlap across the final dataset partitions.

### Duplicate Removal

A total of 7,807 duplicate images were removed during dataset preparation.

| Dataset split | Before removal | After removal |
|---|---:|---:|
| Training | 57,068 | 52,325 |
| Validation | 13,818 | 12,244 |
| Testing | 13,598 | 12,108 |
| **Total** | **84,484** | **76,677** |

### Final Dataset Distribution

| Dataset split | Images | Percentage |
|---|---:|---:|
| Training | 52,325 | 68.24% |
| Validation | 12,244 | 15.97% |
| Testing | 12,108 | 15.79% |
| **Total** | **76,677** | **100%** |

## CNN Model Development

Convolutional Neural Networks were developed using TensorFlow and Keras to learn visual features associated with retinal abnormalities.

The experimental study investigated:

- Baseline CNN performance
- Dropout regularization
- Learning rate optimization
- Higher image resolution
- Translation-based data augmentation

The baseline model established a reference point for evaluating subsequent experimental configurations.

<p align="center">
  <img src="figures/baseline_training_curves.png" alt="Baseline CNN training and validation curves" width="90%">
</p>

## Hyperparameter Optimization

Three configurations were evaluated to investigate the effects of learning rate and dropout regularization.

| Configuration | Learning rate | Dropout | Validation accuracy |
|---|---:|---:|---:|
| Baseline CNN | 0.001 | 0.3 | 84.49% |
| Higher dropout | 0.001 | 0.5 | **85.90%** |
| Lower learning rate | 0.0001 | 0.3 | 32.26% |

Increasing dropout from 0.3 to 0.5 produced the strongest validation performance among the evaluated hyperparameter configurations.

<p align="center">
  <img src="figures/hyperparameter_comparison.png" alt="CNN hyperparameter comparison" width="90%">
</p>

## Experimental Results

Five CNN experimental configurations were evaluated.

| Experiment | Epochs trained | Best epoch | Validation accuracy | Validation loss |
|---|---:|---:|---:|---:|
| Higher dropout | 14 | 11 | **85.90%** | **0.4034** |
| Baseline CNN | 15 | 12 | 84.49% | 0.4345 |
| Higher resolution (224 × 224) | 20 | 17 | 84.05% | 0.4157 |
| Translation augmentation | 17 | 14 | 81.11% | 0.5111 |
| Lower learning rate | 6 | 3 | 32.26% | 1.9648 |

<p align="center">
  <img src="figures/final_experiment_comparison.png" alt="Final CNN experimental performance comparison" width="95%">
</p>

### Key Findings

- Higher dropout achieved the best validation accuracy and lowest validation loss among the tested configurations.
- Increasing image resolution did not improve validation accuracy over the baseline.
- Translation augmentation reduced validation accuracy under the evaluated configuration.
- The lower learning rate configuration performed poorly within its evaluated training schedule.
- Identifier-grouped splitting eliminated observed identifier overlap between dataset partitions.

These findings apply to the experimental configurations evaluated in this study and do not establish that the selected hyperparameters are globally optimal.

## Final Model Evaluation

The higher dropout CNN was selected for final evaluation based on its validation performance.

| Model parameter | Value |
|---|---:|
| Selected model | Higher dropout CNN |
| Input image size | 128 × 128 |
| Learning rate | 0.001 |
| Dropout | 0.5 |
| Best epoch | 11 |
| Validation accuracy | 85.90% |
| Validation loss | 0.4034 |
| Test images | 12,108 |
| **Test accuracy** | **85.45%** |
| **Test loss** | **0.4163** |

The difference between validation and test accuracy was approximately 0.45 percentage points, indicating similar aggregate performance across these two dataset partitions.

### Actual vs. Predicted Classifications

<p align="center">
  <img src="figures/actual_vs_predicted_oct.png" alt="Actual and predicted retinal OCT classifications" width="95%">
</p>

<p align="center">
  <em>Visual comparison of actual diagnostic labels and CNN predictions.</em>
</p>

## Technologies

| Technology | Application |
|---|---|
| Python | Data processing and model development |
| Apache Spark | Large-scale dataset analysis |
| PySpark | Distributed data processing |
| TensorFlow | Deep learning |
| Keras | CNN development and training |
| Jupyter Notebook | Experimental development |
| Google Colab | Computational environment |
| GitHub | Version control and project documentation |

## Repository Structure

```text
retinal-oct-cnn-spark/
│
├── figures/
│   ├── representative_oct_images.png
│   ├── actual_vs_predicted_oct.png
│   ├── class_distribution.png
│   ├── dataset_partition_heatmap.png
│   ├── baseline_training_curves.png
│   ├── hyperparameter_comparison.png
│   ├── final_experiment_comparison.png
│   └── Additional exploratory visualizations
│
├── notebooks/
│   ├── Sabina_Retinal_OCT_Analysis.ipynb
│   └── Samantha_Retinal_OCT_Evaluation.ipynb
│
├── results/
│   ├── spark_dataset_summary.csv
│   ├── split_summary.csv
│   ├── deduplication_summary.csv
│   ├── deduplicated_manifest.csv
│   ├── random_vs_grouped_split_comparison.csv
│   ├── hyperparameter_comparison.csv
│   ├── final_experiment_comparison.csv
│   ├── final_test_results.csv
│   └── Additional experimental results
│
├── individual_reports/
│   ├── Sabina_Individual_report.pdf
│   └── Samantha_Individual_report.pdf
│
├── presentation/
│   └── Retinal_OCT_Presentation.pdf
│
├── .gitignore
└── README.md
```

## Project Resources

### Implementation

- [Dataset Analysis and CNN Experiments](notebooks/Sabina_Retinal_OCT_Analysis.ipynb)
- [Retinal OCT Evaluation](notebooks/Samantha_Retinal_OCT_Evaluation.ipynb)

### Experimental Results

- [Dataset Summary](results/spark_dataset_summary.csv)
- [Duplicate Removal Summary](results/deduplication_summary.csv)
- [Random vs. Grouped Split Comparison](results/random_vs_grouped_split_comparison.csv)
- [Hyperparameter Comparison](results/hyperparameter_comparison.csv)
- [Final Experiment Comparison](results/final_experiment_comparison.csv)
- [Final Test Results](results/final_test_results.csv)

### Reports and Presentation

- [Sabina Bimbi — Individual Report](individual_reports/Sabina_Individual_report.pdf)
- [Samantha Griffith — Individual Report](individual_reports/Samantha_Individual_report.pdf)
- [Final Project Presentation](presentation/Retinal_OCT_Presentation.pdf)

## Getting Started

Clone the repository:

```bash
git clone https://github.com/SabinaLucy/retinal-oct-cnn-spark.git
cd retinal-oct-cnn-spark
```

Download the retinal OCT dataset from Kaggle or Mendeley Data.

Open the notebooks in Jupyter Notebook or Google Colab and configure the dataset paths and required dependencies for your environment.

The repository contains the experimental notebooks, generated figures, dataset summaries, evaluation results, and project documentation.

## Limitations and Future Work

Potential directions for further research include:

- More extensive hyperparameter optimization
- Transfer learning with pretrained CNN architectures
- Additional medical image augmentation strategies
- Explainable AI techniques such as Grad-CAM
- External validation using independent retinal OCT datasets
- Further investigation of class-specific classification performance
- Evaluation of model calibration and prediction uncertainty

This project is intended for academic research and educational purposes. The trained model has not been clinically validated and is not intended for medical diagnosis.

## Team Members

| Name | GitHub |
|---|---|
| Sabina Bimbi | [SabinaLucy](https://github.com/SabinaLucy) |
| Samantha Griffith | [@sjgriff25](https://github.com/sjgriff25) |

Michigan Technological University

## References

Kermany, D. S., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell, 172*(5), 1122–1131.e9.

https://doi.org/10.1016/j.cell.2018.02.010
