# ⚖️ JusticeLens – An Explainable Hybrid Machine Learning Framework for Bail Outcome Prediction in the Indian Judiciary

<p align="center">
  <strong>A Hybrid ML–XAI Approach for Indian Bail Judgment Prediction Using TF-IDF and Structured Metadata</strong>
</p>

## 📌 Project Overview

JusticeLens is an Explainable Artificial Intelligence (XAI) based legal analytics framework designed to predict bail outcomes in the Indian judicial system using Machine Learning and Natural Language Processing.

The system combines structured legal attributes, such as accused gender, previous criminal cases, and crime type, with unstructured judicial judgment summaries to predict whether bail is likely to be granted or denied.

Unlike conventional prediction systems that provide only an output, JusticeLens integrates **SHAP (SHapley Additive exPlanations)** to explain the contribution of different features to individual predictions and improve model transparency.

The framework uses a hybrid ensemble of XGBoost, Random Forest, and Logistic Regression, along with TF-IDF-based text feature extraction, to support explainable and data-driven judicial analytics.

## 🎯 Project Objectives

- Develop a machine learning framework for Indian bail judgment prediction.
- Integrate structured legal metadata with unstructured judgment summaries.
- Extract meaningful textual features using TF-IDF.
- Apply ensemble learning to improve prediction performance.
- Handle class imbalance using SMOTE.
- Explain model predictions using SHAP.
- Develop an interactive Streamlit application for bail outcome prediction.
- Improve transparency and interpretability in legal AI applications.

## 🧠 Proposed Methodology

### 1. Dataset Collection and Storage

The project uses the Indian Bail Judgments-1200 dataset.

**Dataset characteristics:**
- 1,200 Indian bail orders.
- 78 courts.
- 28 jurisdictions.
- Judgment period: 1975–2025.

The dataset contains structured legal attributes and unstructured judgment summaries.

MongoDB is used as the document-oriented storage layer in the proposed framework.

### 2. Data Preprocessing

The dataset undergoes preprocessing to ensure consistency and quality.

Operations include:

- Removal of duplicate and incomplete records.
- Handling missing values.
- Normalization of categorical attributes.
- Conversion of bail outcomes into binary labels.
- Encoding of structured legal features.
- Class imbalance handling using SMOTE.

**Target variable:**

| Label | Meaning |
|---|---|
| 1 | Bail Granted |
| 0 | Bail Denied |

### 3. Feature Engineering and Extraction

JusticeLens integrates structured and unstructured features.

**Structured Features:**
- Accused Gender
- Previous Criminal Cases
- Crime Type

**Engineered Features:**
- Risk Score
- Gender–Crime Interaction

**Textual Features:**

TF-IDF (Term Frequency–Inverse Document Frequency) is applied to judgment summaries to extract relevant linguistic patterns.

The TF-IDF vectorizer uses a maximum of 500 textual features.

The resulting hybrid feature representation combines textual and structured legal information.

### 4. Machine Learning Models

Three supervised machine learning algorithms are implemented:

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Linear classification baseline |
| XGBoost | Gradient boosting-based classification |
| Random Forest | Ensemble tree-based classification |

### 5. Hybrid Ensemble Learning

A Soft Voting Ensemble combines the predictions of:

- XGBoost
- Random Forest
- Logistic Regression

The ensemble combines probability estimates from individual classifiers to produce the final bail outcome prediction.

This approach aims to improve predictive stability and classification performance.

### 6. Explainable AI Using SHAP

SHAP is integrated to improve the interpretability of model predictions.

It provides:

- Global feature importance.
- Individual prediction explanations.
- Feature contribution analysis.
- SHAP summary plots.
- Identification of influential legal attributes.

This helps users understand which features contribute to the model's prediction rather than relying solely on a black-box output.

### 7. Streamlit Application

The project includes an interactive Streamlit application.

Users can provide case information through a user-friendly interface, including:

- Accused Gender
- Previous Criminal Cases
- Crime Type
- Case Summary / Facts

The application processes the inputs and generates a predicted bail outcome with a confidence score using the trained model.

## 🏗️ System Architecture

```text
          INDIAN BAIL JUDGMENTS
                    |
                    v
              MONGODB STORAGE
                    |
                    v
           DATA PREPROCESSING
                    |
          +---------+----------+
          |                    |
          v                    v
   STRUCTURED FEATURES    JUDGMENT TEXT
          |                    |
          v                    v
   FEATURE ENGINEERING      TF-IDF
          |                    |
          +---------+----------+
                    |
                    v
             FEATURE FUSION
                    |
                    v
             MODEL TRAINING
                    |
          +---------+----------+
          |         |          |
          v         v          v
       XGBoost   Random     Logistic
                 Forest    Regression
          |         |          |
          +---------+----------+
                    |
                    v
             SOFT VOTING
               ENSEMBLE
                    |
                    v
             MODEL EVALUATION
                    |
                    v
               SHAP / XAI
                    |
                    v
            EXPLAINABLE RESULTS
                    |
                    v
            STREAMLIT INTERFACE
                    |
                    v
          BAIL OUTCOME PREDICTION
```

## 📊 Experimental Results

The models were evaluated using Accuracy, Precision, Recall, and F1-Score.

### Individual Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 58.58% | 0.68 | 0.61 | 0.64 |
| XGBoost | 60.25% | 0.74 | 0.55 | 0.63 |
| Random Forest | 61.09% | 0.69 | 0.66 | 0.68 |

### Final Ensemble Performance

<details>
<summary><strong>View reported ensemble results</strong></summary>

| Metric | Reported Result |
|---|---:|
| Accuracy | 96.65% |
| F1-Score | 0.97 |

The research paper reports the Soft Voting Ensemble as the final model, outperforming the individual baseline models.

</details>

**Key Findings:**

- The ensemble achieved a reported accuracy of 96.65%.
- Random Forest achieved 61.09% accuracy among the individual baseline models.
- Crime Type and Previous Criminal Cases were identified as important predictive features.
- SHAP analysis provides insights into the contribution of different features.
- Combining structured and textual features supports hybrid legal judgment analysis.

*Note: These are the experimental results reported in the research paper.*

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | XGBoost, Random Forest, Logistic Regression |
| NLP | TF-IDF |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Imbalanced Data Handling | SMOTE |
| Database | MongoDB |
| Model Serialization | Pickle, JSON |
| Frontend | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |

## 📂 Repository Structure

```text
JusticeLens/
│
├── Code/
│   ├── Main.ipynb
│   │
│   ├── app.py
│   │
│   ├── justice_lens_xgb_model.json
│   ├── justice_lens_xgb_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── indian_bail_judgments.csv
│
├── JusticeLens_Research_Paper.pdf
│
├── PUBLICATIONS.md
│
└── README.md
```

## ⚙️ Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Vasundhara2508/JusticeLens-An-Explainable-Hybrid-Machine-Learning-Framework-for-Bail-Outcome-Prediction-in-Indian-Judiciary.git
```

### Step 2: Navigate to the Project

```bash
cd JusticeLens-An-Explainable-Hybrid-Machine-Learning-Framework-for-Bail-Outcome-Prediction-in-Indian-Judiciary
```

### Step 3: Install Dependencies

```bash
pip install numpy pandas scikit-learn xgboost streamlit shap imbalanced-learn pymongo
```

### Step 4: Run the Jupyter Notebook

```bash
jupyter notebook Code/Main.ipynb
```

### Step 5: Launch the Streamlit Application

```bash
streamlit run Code/app.py
```

The application will start locally and provide an interactive interface for entering case details and viewing bail outcome predictions.

*Note: Configure the MongoDB connection and verify the dataset and model file paths before running the application.*

## 🔍 Key Features

- Hybrid structured and textual feature integration.
- TF-IDF-based legal text processing.
- XGBoost, Random Forest, and Logistic Regression.
- Soft Voting Ensemble.
- SMOTE-based class balancing.
- SHAP-based model interpretability.
- Interactive Streamlit interface.
- Bail outcome prediction with confidence scores.
- Feature importance visualization.

## ⚠️ Limitations and Ethical Considerations

- Historical judicial decisions may contain social and institutional biases.
- Model predictions do not establish legal correctness or fairness.
- Performance may vary across courts, jurisdictions, and time periods.
- The dataset size and representation may limit generalization.
- SHAP explanations describe model behavior, not legal reasoning or proof of causation.

**Important:** JusticeLens is an academic research prototype intended for judicial analytics and experimentation. It is not a substitute for legal advice, judicial discretion, or decisions made by qualified legal professionals. Its predictions must not be used as the sole basis for decisions affecting an individual's liberty.

## 🚀 Future Enhancements

- Expand the dataset with judgments from additional Indian courts.
- Integrate transformer-based legal language models.
- Introduce counterfactual and case-based explanations.
- Improve fairness evaluation and bias detection.
- Enhance multilingual judgment processing.
- Develop scalable real-time legal analytics.
- Improve model validation across different jurisdictions.

## 📄 Research Publication

**JusticeLens: A Hybrid ML–XAI Approach for Indian Bail Judgment Prediction Using TF-IDF and Structured Metadata**

Published in:

2025 1st International Conference on Advancement in Futuristic Technologies (ICAFT), Belagavi, India.

**Authors:** V. R, A. R. B, G. Devi S and N. B.

**DOI:** [10.1109/ICAFT66710.2025.11453075](https://doi.org/10.1109/ICAFT66710.2025.11453075)

**IEEE Xplore:** [Read the Published Research Paper](https://ieeexplore.ieee.org/abstract/document/11453075)

For additional publication information, refer to [PUBLICATIONS.md](PUBLICATIONS.md).

## 👩‍💻 Project Contributors

- **Vasundharadevi R**
- Abishek R B
- Gayathri Devi S


**Institution:** Vellore Institute of Technology, Chennai

**School:** School of Computer Science and Engineering

## 📌 Conclusion

JusticeLens demonstrates the application of hybrid machine learning and Explainable AI in Indian judicial analytics.

By integrating structured legal metadata, TF-IDF-based judgment representations, ensemble learning, and SHAP explanations, the framework aims to provide transparent and interpretable bail outcome predictions.

The project highlights how machine learning can support research into judicial decision patterns while emphasizing the importance of transparency, accountability, and responsible AI in high-stakes legal applications.

---

⭐ If you find this research project interesting, feel free to explore the repository and the associated IEEE publication.
