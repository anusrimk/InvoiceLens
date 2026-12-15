# InvoiceLens — Intelligent Invoice Scan Quality & Routing System

**Computer Vision · Optical Character Recognition · Natural Language Processing · Machine Learning · MLOps**

## Project Overview

InvoiceLens is an intelligent document-processing system designed to improve the reliability and efficiency of invoice and receipt processing in banking and back-office operations.

The system combines Computer Vision and Natural Language Processing to evaluate the quality of scanned documents, extract meaningful textual information and automatically recommend the appropriate processing queue using machine learning.

Unlike conventional OCR systems that directly extract text from scanned documents, InvoiceLens introduces a quality assessment mechanism before text extraction. This helps identify unreliable scans and reduces the risk of incorrect information entering downstream financial workflows.

The project includes an interactive Streamlit application that allows users to explore dataset images, upload new documents, simulate poor scanning conditions, visualize image-processing techniques and perform real-time classification.

## Problem Statement

Banks and financial institutions process large volumes of scanned invoices and receipts. These documents frequently suffer from:

- Poor image resolution and sharpness.
- Faint text and insufficient contrast.
- Incorrect document orientation.
- Image noise and uneven illumination.
- Inaccurate OCR extraction.
- Manual document categorization.

Processing unreliable documents can result in incorrect financial records, payment errors, operational delays and unnecessary manual intervention.

InvoiceLens addresses these challenges through an integrated scan quality assessment and intelligent document routing pipeline.

## Project Objectives

- Develop an automated and reproducible document-processing workflow.
- Identify poor-quality scans before automated document routing.
- Apply image enhancement, filtering, edge detection and contour analysis.
- Extract meaningful numerical features from document images.
- Convert scanned documents into machine-readable text using OCR.
- Implement Bag of Words, TF-IDF, n-grams and vocabulary pruning.
- Train machine learning models for quality assessment and document routing.
- Evaluate model performance using appropriate classification metrics.
- Provide an interactive interface for real-time predictions and experimentation.
- Implement foundational MLOps practices for reproducibility and model serving.

## System Architecture

The system consists of two interconnected machine learning pipelines:

### Pipeline 1 — Document Quality Assessment

Scanned Document  
↓  
Image Ingestion  
↓  
Colour Space Conversion  
↓  
Image Enhancement and Filtering  
↓  
Canny Edge Detection and Contour Analysis  
↓  
Visual Feature Extraction  
↓  
Feature Standardization  
↓  
Binary Logistic Regression  
↓  
Quality Decision — Accept or Reject

### Pipeline 2 — Intelligent Document Routing

Accepted Document  
↓  
Optical Character Recognition  
↓  
Text Extraction  
↓  
TF-IDF Vectorization  
↓  
N-grams and Vocabulary Pruning  
↓  
Multiclass Logistic Regression  
↓  
Document Routing

The final routing destinations are:

- **Tax Review:** Documents associated with taxation and tax-related transactions.
- **Card Reconciliation:** Documents associated with card-based payments.
- **General Payments:** Documents requiring general payment processing.

Rejected documents are recommended for manual review or rescanning.

## Dataset

### SROIE — Scanned Receipts OCR and Information Extraction

The project uses the SROIE dataset introduced as part of the ICDAR 2019 competition.

The dataset contains scanned retail receipts with textual and visual information, including:

- Company names.
- Business addresses.
- Transaction dates.
- Product descriptions.
- Payment information.
- Transaction totals.
- Tax-related information.

The dataset is particularly suitable for this project because it supports both image-based feature engineering and text-based document analysis.

### Dataset Labelling Strategy

The original dataset does not provide explicit scan-quality classifications or banking-specific routing labels. Therefore, automated proxy labelling is implemented.

**Quality classification labels**

| Scan condition | Class | Interpretation |
|---|---|---|
| Original | 0 | Acceptable scan |
| Blurred | 1 | Poor-quality scan |
| Faint | 1 | Poor-quality scan |
| Skewed | 1 | Poor-quality scan |

Synthetic image degradation is used to simulate common real-world scanning problems.

**Document routing labels**

| Category | Identifying terms |
|---|---|
| Tax Review | GST, SST, VAT, Tax |
| Card Reconciliation | Card, Visa, Mastercard, Debit |
| General Payments | Other payment-related documents |

This approach is known as weak supervision, where predefined rules and transformations are used to generate training labels without extensive manual annotation.

These labels serve as demonstration proxies rather than independently verified banking classifications.

## How InvoiceLens Works

### 1. Automated Data Ingestion

The system recursively discovers supported image files within the dataset directory.

The ingestion workflow includes:

- Automatic image discovery.
- Image loading and validation.
- Duplicate detection using image hashes.
- Dataset sampling.
- OCR caching.
- Training and testing dataset preparation.

The system does not require users to manually annotate or reorganize individual receipt images.

### 2. Image Representation and Colour Spaces

The system explores different image representations to understand document structure and illumination.

| Colour space | Purpose |
|---|---|
| BGR | Default OpenCV image representation |
| RGB | Image visualization |
| HSV | Colour and illumination analysis |
| Grayscale | Structural analysis and OCR preprocessing |

Grayscale is selected as the primary processing representation because receipt recognition depends predominantly on text intensity and contrast rather than colour.

### 3. Image Enhancement

Contrast Limited Adaptive Histogram Equalization (CLAHE) is applied to improve local image contrast.

CLAHE enhances faint text and compensates for uneven illumination while limiting excessive noise amplification.

Gaussian filtering is subsequently used to reduce image noise while preserving important document structures.

### 4. Edge Detection and Contour Analysis

Canny edge detection identifies significant changes in pixel intensity corresponding to text boundaries and document structures.

Contour analysis is used to identify and measure detected boundaries.

The project also includes comparative Canny threshold experiments to investigate the relationship between threshold selection, noise suppression and structural preservation.

### 5. Visual Feature Engineering

Instead of using raw image pixels directly, InvoiceLens extracts six interpretable numerical features.

| Feature | Description |
|---|---|
| Sharpness | Measures image clarity using the variance of the Laplacian |
| Contrast | Measures variation in grayscale intensity |
| Brightness | Measures average pixel intensity |
| Edge Density | Measures the proportion of detected edge pixels |
| Contour Count | Measures significant detected boundaries |
| Skew Angle | Estimates document orientation using detected lines |

These features provide a compact numerical representation of document quality.

StandardScaler is applied to standardize the features before model training.

### 6. Scan Quality Classification

A binary Logistic Regression model is trained using the extracted visual features.

The model predicts whether a document is:

- Acceptable for further processing.
- Poor quality and recommended for manual review.

Balanced class weights are used to address the imbalance introduced by synthetic image degradation.

The quality assessment mechanism acts as a preventive layer before automated document routing.

### 7. Optical Character Recognition

Tesseract OCR is used to convert document images into machine-readable text.

The OCR pipeline processes enhanced grayscale images to improve text visibility and recognition.

PyTesseract provides the integration between Python and the Tesseract OCR engine.

OCR results are cached to reduce repeated computation during experimentation.

### 8. Text Feature Engineering

The extracted text is transformed into numerical representations suitable for machine learning.

**Bag of Words**

Represents documents using the frequency of individual words.

**Term Frequency–Inverse Document Frequency (TF-IDF)**

Assigns importance to words based on their frequency within a document and their occurrence across the document collection.

**N-grams**

Captures consecutive word combinations, allowing the model to learn meaningful phrases such as "card payment" and "tax invoice".

**Vocabulary Pruning**

Removes excessively rare and common terms to reduce unnecessary features, OCR-related noise and computational complexity.

The project compares different text representations to evaluate their impact on vocabulary size and classification performance.

### 9. Intelligent Document Routing

A multiclass Logistic Regression model uses the engineered text features to predict the appropriate document processing queue.

The system displays:

- Extracted OCR text.
- Predicted document category.
- Recommended processing queue.
- Prediction probabilities for available categories.

This demonstrates how unstructured textual information can be converted into actionable operational decisions.

## Machine Learning Models

| Component | Quality Assessment | Document Routing |
|---|---|---|
| Learning type | Supervised | Supervised |
| Algorithm | Logistic Regression | Logistic Regression |
| Classification type | Binary | Multiclass |
| Input | Numerical visual features | TF-IDF text vectors |
| Output | Accept or Reject | Processing queue |
| Preprocessing | StandardScaler | Text vectorization |
| Evaluation | Accuracy, Precision, Recall | Routing accuracy |

Logistic Regression was selected because of its interpretability, computational efficiency and suitability for numerical and sparse textual features.

## Training and Evaluation Strategy

The dataset is divided into training and testing subsets using a reproducible random seed.

Original documents are split before synthetic augmentation to prevent different versions of the same receipt from appearing across training and testing subsets.

Feature preprocessing and text vectorization are fitted on training data to prevent data leakage.

### Evaluation Metrics

**Routing Accuracy**

Measures the proportion of documents assigned to their expected proxy processing queues.

**Quality Precision**

Measures how many documents predicted as poor quality are actually labelled as poor quality.

**Quality Recall**

Measures how many poor-quality documents are successfully detected.

**Quality Accuracy**

Measures the overall correctness of quality classification.

**Confusion Matrix**

Visualizes correct and incorrect classification decisions.

Quality recall is particularly important because accepting poor-quality documents may introduce unreliable OCR information into downstream financial workflows.

### Experimental Analysis

The project includes comparative experiments covering:

- Different Canny threshold combinations.
- Edge density and OCR token preservation.
- Bag of Words versus TF-IDF.
- Unigram versus unigram-bigram representations.
- Vocabulary pruning and feature dimensionality.
- Routing performance against a majority-class baseline.

Actual evaluation results are generated during notebook execution and displayed in the Streamlit application.

## Interactive Streamlit Application

InvoiceLens provides an interactive web application for exploring the complete document-processing workflow.

### Overview

Introduces the project, business problem, objectives and system architecture.

### Scan Laboratory

Allows users to:

- Select images directly from the SROIE dataset.
- Upload new receipt or invoice images.
- Simulate blurred, faint and skewed scans.
- Inspect image-processing stages.
- Adjust Canny edge detection thresholds.
- View extracted visual features.
- Perform scan quality classification.
- Extract text using OCR.
- Predict document routing categories.
- Inspect classification probabilities.

### Model Evaluation

Displays the experimental results generated during notebook execution, including:

- Routing accuracy.
- Quality precision and recall.
- Quality classification accuracy.
- Vocabulary comparison.
- Canny threshold experiments.

### Methodology and Viva

Provides explanations of the technical methodology, feature engineering techniques, design decisions, limitations and future improvements.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming language |
| OpenCV | Computer vision and image processing |
| NumPy | Numerical and image array operations |
| Pandas | Data manipulation and feature management |
| Scikit-learn | Machine learning and feature engineering |
| Tesseract OCR | Text recognition |
| PyTesseract | Python OCR integration |
| Matplotlib | Experimental visualizations |
| Streamlit | Interactive web application |
| Jupyter Notebook | Model training and experimentation |
| Joblib | Model serialization |
| JSON | Configuration and evaluation artifacts |
| Git | Version control |

## MLOps Implementation

The project incorporates foundational Machine Learning Operations practices to support maintainability and reproducibility.

| Practice | Implementation |
|---|---|
| Automated ingestion | Recursive dataset discovery |
| Modular preprocessing | Reusable pipeline functions |
| Configuration management | Centralized JSON configuration |
| Reproducibility | Fixed random seeds |
| Dependency management | Requirements file |
| Environment isolation | Python virtual environment |
| Data validation | Image validation and duplicate detection |
| Computation optimization | OCR caching |
| Model persistence | Joblib serialization |
| Experiment tracking | CSV and JSON evaluation artifacts |
| Model serving | Streamlit inference application |
| Version control | Git-compatible project structure |

Training and inference are separated so that the application can load previously trained models without retraining them for every prediction.

## Project Structure

| File or directory | Description |
|---|---|
| InvoiceLens.ipynb | Complete training, experimentation and evaluation notebook |
| app.py | Interactive Streamlit application |
| pipeline.py | Reusable image-processing and OCR functions |
| config.json | Project configurations and hyperparameters |
| requirements.txt | Python dependencies |
| README.md | Project documentation |
| .gitignore | Version control exclusions |
| data/ | SROIE dataset directory |
| artifacts/ | Generated models, cached OCR results and evaluation artifacts |

## Installation and Execution

### Prerequisites

- Python 3
- Tesseract OCR
- Jupyter Notebook
- Streamlit
- SROIE dataset

### Step 1 — Prepare the Project

Download or clone the project repository and open the InvoiceLens directory in your terminal.

Place the extracted SROIE dataset inside the data directory. Nested dataset directories are supported.

### Step 2 — Install Tesseract OCR

For macOS, execute:

    brew install tesseract

For other operating systems, install the appropriate Tesseract OCR distribution and ensure that the executable is accessible.

### Step 3 — Create a Virtual Environment

    python3 -m venv .venv
    source .venv/bin/activate

### Step 4 — Install Dependencies

    python -m pip install -r requirements.txt

### Step 5 — Train the Models

    python -m jupyter notebook

Open InvoiceLens.ipynb and execute all cells sequentially.

The notebook performs data ingestion, preprocessing, feature engineering, model training, evaluation and artifact generation.

### Step 6 — Launch the Streamlit Application

    python -m streamlit run app.py

Open the application in your browser:

http://localhost:8501

For trained-model predictions and complete evaluation results, execute the notebook before launching the application.

## Business Applications

InvoiceLens demonstrates potential applications across:

- Banking and financial operations.
- Accounts payable departments.
- Invoice verification systems.
- Retail transaction processing.
- Tax documentation workflows.
- Payment reconciliation.
- Intelligent document management.
- Back-office process automation.

By introducing quality assessment before automated routing, the system has the potential to reduce unnecessary manual intervention and improve document-processing reliability.

## Limitations

- Quality classifications are based on synthetically generated scan conditions.
- Routing labels are derived from predefined demonstration rules rather than independently verified banking annotations.
- Retail receipts may not fully represent real-world banking invoices.
- OCR performance depends on image quality, document layout and text characteristics.
- Skew detection does not currently perform automatic orientation correction.
- Prediction probabilities are not independently calibrated.
- The current implementation is a local proof of concept rather than a production banking system.

## Deployment Considerations

A production implementation would require:

- Secure document storage and encryption.
- Authentication and role-based access control.
- Protection of sensitive financial information.
- Human verification for uncertain predictions.
- Model and data drift monitoring.
- Audit logs and regulatory compliance.
- Scalable document-processing infrastructure.

The prototype recommends document processing queues and does not authorize or execute financial transactions.

## Future Scope

- Automatic document deskewing and perspective correction.
- Training with independently annotated banking documents.
- Advanced OCR and document layout recognition.
- Deep learning-based scan quality assessment.
- Automated extraction of invoice numbers, dates and payment amounts.
- Confidence-based human review mechanisms.
- Real-time model performance monitoring.
- Containerized deployment using Docker.
- Automated training pipelines using Kubeflow.
- Monitoring dashboards using Prometheus and Grafana.
- Integration with enterprise financial management systems.

## Conclusion

InvoiceLens demonstrates an integrated approach to intelligent document processing by combining visual feature engineering, OCR, textual feature engineering, supervised machine learning and foundational MLOps practices.

The system transforms unstructured scanned documents into structured quality assessments and actionable routing recommendations.

Through its interactive application and reproducible training pipeline, InvoiceLens illustrates how traditional machine learning and computer vision techniques can address practical challenges in financial document-processing workflows.

## Author

**Anusri Karmokar**

B.Tech Computer Science and Engineering  
ITM Skills University  
Batch 2023–2027

**Academic Case Study 04**

Feature Engineering & MLOps  
Applied Data Science & Emerging Technologies