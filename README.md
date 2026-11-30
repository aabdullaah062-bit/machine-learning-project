# AI-Based Candidate Search and Ranking Recruitment System

A machine learning project that evaluates the compatibility between candidate resumes and job descriptions using structured features, skill matching, and text similarity. The project compares six classification models to identify potentially relevant candidate–job matches.

**Academic project · Machine Learning · The University of Lahore**

![Python](https://img.shields.io/badge/Python-ML-blue) ![Scikit-learn](https://img.shields.io/badge/scikit--learn-Classification-orange) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626) ![Dataset](https://img.shields.io/badge/Dataset-Synthetic-lightgrey)

## Project Highlights
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aabdullaah062-bit/machine-learning-project/blob/main/candidate_matching.ipynb)

| Metric | Result |
| --- | ---: |
| Candidate resumes | 10,000 |
| Job descriptions | 2,500 |
| Candidate–job pairs | 150,000 |
| Engineered features | 10 |
| Models evaluated | 6 |
| Best test accuracy (Random Forest) | 95.79% |
| Best F1-score (Random Forest) | 95.96% |

## Overview

Manual resume screening can be time-consuming, particularly when recruiters receive large numbers of applications. This project explores how supervised machine learning can support candidate screening by comparing candidate qualifications with job requirements.

The task is formulated as binary classification: each candidate–job pair is classified as relevant (`1`) or non-relevant (`0`). The current implementation is an experimental matching model, not a deployed recruitment platform or a validated ranking engine.

## Dataset

The project uses the [Candidate–Job Matching Synthetic Dataset](https://huggingface.co/datasets/michaelozon/candidate-matching-synthetic), published by `michaelozon` on Hugging Face.

The original data contains resumes, job descriptions and matching records. Each job has 30 listed relevant resumes. An additional 30 resumes per job were sampled from those not listed as relevant to construct negative examples.

| Class | Number of pairs |
| --- | ---: |
| Positive matches | 75,000 |
| Sampled negative matches | 75,000 |
| Total | 150,000 |

The notebook downloads the source Parquet files directly from Hugging Face. The dataset documentation describes the source, preparation process and limitations.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Resume, job and match data] --> B[Exploratory data analysis]
    B --> C[Positive and negative pair construction]
    C --> D[Data merging and feature engineering]
    D --> E[Job-grouped train-test split]
    E --> F[Model-specific preprocessing]
    F --> G[Train six classifiers]
    G --> H[Evaluate and compare models]
    H --> I[Random Forest feature importance]
```

- **Data preparation:** Merge resume and job records, construct balanced candidate–job pairs, and check missing values and duplicates.
- **Feature engineering:** Calculate skill coverage, profile compatibility and text similarity using `HashingVectorizer` with L2 normalization.
- **Train-test split:** Use `GroupShuffleSplit` by job ID with a 70:30 split and random seed 42. This prevents the same job from appearing in both partitions.
- **Feature scaling:** Fit `StandardScaler` on training data for Logistic Regression, KNN and SVM; apply the fitted scaler to test data.
- **Evaluation:** Compare classifiers using accuracy, precision, recall, specificity, F1-score, ROC-AUC, average precision and confusion matrices.

The training set contains 105,000 pairs across 1,750 jobs, and the test set contains 45,000 pairs across 750 jobs.

## Feature Engineering

| Feature | Description |
| --- | --- |
| `years_experience` | Candidate's years of professional experience |
| `role_match` | Exact normalized role and job-title match |
| `seniority_match` | Match between candidate and job seniority |
| `industry_match` | Match between candidate and job industry |
| `must_have_skill_coverage` | Proportion of required skills covered |
| `nice_to_have_skill_coverage` | Proportion of preferred skills covered |
| `total_skill_overlap` | Overlap between candidate and job skills |
| `education_level` | Numerically encoded education level |
| `text_similarity` | Similarity between resume summary and job description |
| `requirements_skill_coverage` | Proportion of candidate skills appearing in job requirements |

**Target variable:** `match_label`.

## Models and Results

The following results are reported in the original project report and notebook outputs; they have not been independently rerun for this README.

| Model | Test accuracy |
| --- | ---: |
| Dummy Classifier (baseline) | 50.00% |
| Logistic Regression | 95.22% |
| Decision Tree | 95.70% |
| **Random Forest** | **95.79%** |
| K-Nearest Neighbors (KNN) | 95.29% |
| Support Vector Machine (LinearSVC) | 94.88% |

Random Forest achieved the highest reported accuracy and F1-score. Its feature importance analysis identified must-have skill coverage and total skill overlap as the two most influential inputs. These findings describe model behavior on the synthetic dataset, not causal factors in real hiring outcomes.

The notebook includes exploratory plots, model accuracy comparisons, confusion matrices, ROC curves and feature importance visualizations.

## Technologies Used

- Python, Jupyter Notebook and Google Colab
- Pandas and NumPy — data processing
- Scikit-learn — feature engineering, preprocessing, training and evaluation
- Matplotlib and Seaborn — data visualization
- Hugging Face Hub and PyArrow — dataset retrieval and Parquet loading


## Repository Structure

```text
machine-learning-project/
├── README.md
├── candidate_matching.ipynb
├── dataset_information.docx
├── project_report.pdf
├── requirements.txt
└── .gitignore
```

- [Open Notebook in Google Colab](https://colab.research.google.com/github/aabdullaah062-bit/machine-learning-project/blob/main/candidate_matching.ipynb)
- [Download Jupyter Notebook](./candidate_matching.ipynb?raw=true)
- [Download Dataset Documentation](./dataset_information.docx?raw=true)
- [Download Project Report](./project_report.pdf?raw=true)

## Getting Started

### Option 1: Google Colab

1. Download the notebook from this repository.
2. Open [Google Colab](https://colab.research.google.com/) and upload the notebook.
3. Install the dependencies if needed.
4. Load the dataset from Hugging Face, then execute the data preparation, feature engineering, training and evaluation sections in dependency order.

### Option 2: Local Jupyter Notebook

Download or clone the repository, open a terminal in its directory, and install the dependencies:

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn huggingface-hub pyarrow notebook
python -m notebook
```

Open `candidate_matching.ipynb` in Jupyter. The dataset download requires internet access.

**Reproducibility note:** The original notebook contains saved execution errors and out-of-order cells. A clean end-to-end run and compatible dependency versions have not yet been verified. The final duplicate precision-recall plotting cell also requires correction.

## Limitations and Responsible Use

- The dataset is synthetic and does not represent verified hiring decisions.
- Sampled negative pairs are not necessarily unsuitable candidates.
- Synthetic label-generation rules may overlap with engineered features, contributing to high experimental scores.
- Classification performance does not establish ranking quality, fairness or real-world recruitment accuracy.
- The model is intended for academic experimentation, not automated hiring or rejection decisions.

## Future Improvements

- Validate the models using independently labeled, real-world recruitment data obtained with appropriate permissions.
- Explore semantic embeddings for resume and job-description matching.
- Implement candidate ranking and evaluate it using ranking-specific metrics.
- Develop a recruiter-facing interface with explainable matching scores and human review.
- Evaluate fairness, bias and generalization before considering practical deployment.

## Contributors

- Abdullah Shahzad
- Huda bint Abdul Ghaffar

Developed as a Machine Learning course project at The University of Lahore.

## Acknowledgments

Thanks to the dataset creator, `michaelozon`, for making the synthetic candidate-matching dataset available on Hugging Face. Refer to the original dataset repository for its usage and licensing terms.
