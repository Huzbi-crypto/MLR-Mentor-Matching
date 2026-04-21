# Mentor Matching and ML Evaluation Suite

This project now covers two use cases:

1. A mentor recommendation workflow built on profile similarity and clustering.
2. A broader machine learning evaluation pipeline that satisfies the assignment requirements for classification, regression, clustering, ensemble learning, and reinforcement learning.

## Project Files

- `app.py`: Streamlit interface for mentor recommendations.
- `code.py`: Main analysis script and CLI entry point.
- `mentor_data.xlsx`: Mentor dataset used for recommendation and supervised/unsupervised learning tasks.
- `requirements.txt`: Python dependencies.
- `setup.py`: Optional setup helper for creating a virtual environment and launching the app.

## Implemented Requirements

### 1. Model Implementation

- Classification:
  - K-Nearest Neighbors
  - Support Vector Machine (Linear SVM)
  - Decision Tree
- Regression:
  - Linear Regression
- Clustering:
  - K-Means
- Reinforcement Learning:
  - Q-Learning on a grid-world robotic navigation task

### 2. Ensemble Learning

- Bagging with Decision Trees
- Boosting with AdaBoost

### 3. Evaluation Metrics

- Classification:
  - Accuracy
  - Precision
  - Recall
  - F1-score
- Regression:
  - RMSE
  - MAE
  - R^2
- Clustering:
  - Silhouette Score
  - Davies-Bouldin Index
- Q-Learning:
  - Cumulative reward
  - Convergence episode
  - Greedy-policy success rate

### 4. Comparative Analysis

`code.py` prints a comparative analysis that discusses:

- Performance differences across the models
- Computational complexity tradeoffs
- Suitability for robotics-style applications

## Setup

Create and activate a virtual environment, then install the requirements:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Project

### Run in Interactive Mode

```bash
python code.py
```

This now prompts the user for:

- whether to run analysis, recommendations, or both
- the dataset path
- the number of Q-learning episodes when analysis is selected
- the number of mentor recommendations when recommendation mode is selected

### Run the Full ML Analysis

```bash
python code.py --mode analyze
```

This runs:

- Multi-class classification experiments
- Ensemble classification experiments
- Regression evaluation
- K-Means clustering search and scoring
- Q-learning navigation experiment
- Comparative analysis summary

### Run the Mentor Recommendation CLI

```bash
python code.py --mode recommend
```

### Run Both

```bash
python code.py --mode all
```

### Launch the Web App

```bash
streamlit run app.py
```

## Dataset Notes

The current dataset includes these core columns:

- `userName`
- `professionalTitle`
- `specialization`
- `techStack`
- `levelOfExperience`
- `linkedin`
- `combined_reviews`

`code.py` uses these fields in different ways:

- `specialization` is the classification target.
- `levelOfExperience` is the regression target after numeric cleaning.
- profile text fields are vectorized with TF-IDF for recommendation, classification, regression, and clustering.

## Recommendation Logic

The mentor recommendation pipeline uses:

- TF-IDF vectorization on mentor profiles
- feature scaling
- K-Means clustering
- cosine similarity ranking

It returns the top mentor matches for a user's requested specialization, tech stack, and preferred experience level.
