# 🤝 Mentor–Mentee Matching System

An **AI-powered recommendation system** that helps mentees find the most suitable mentors based on **specialization**, **tech stack**, and **experience** using **TF-IDF**, **K-Means clustering**, and **cosine similarity**.

---

## 📌 Project Structure

mentor-mentee_matching/
│── app.py             # New! Apple-inspired Web Interface (Streamlit)
│── code.py            # Original CLI-based program
│── mentor_data.xlsx   # Dataset of mentors
│── requirements.txt   # Project dependencies
│── setup.py           # Cross-platform automated setup script
└── README.md          # Project documentation

---

## 🌟 Features

- 🖥 **Clean Web Interface**: Minimalist Apple-inspired UI with light/dark mode support.
- 🔍 **Smart Recommendations**: Recommends top mentors based on similarity score.
- 🧠 **ML-powered Matching**: TF-IDF + K-Means + Cosine Similarity.
- 📊 **Cluster-based Grouping**: Intelligent grouping of mentors.
- 📎 **Detailed Profiles**: Displays name, title, tech stack, reviews, LinkedIn, etc.
- 🖥 **CLI Option**: Still works via terminal for power users.

---

## 🚀 Getting Started (Automated Setup)

The easiest way to set up and run the project on any system (Windows, macOS, or Linux) is using the included `setup.py` script.

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/Huzbi-crypto/MLR-Mentor-Matching
cd mentor-mentee_matching
```

### 2️⃣ Run the Automated Setup
This script will automatically create a virtual environment, install all dependencies, and launch the web app.
```bash
python setup.py
```

---

## 🛠 Manual Setup (Virtual Environment)

If you prefer to set it up manually, follow these steps:

### 1️⃣ Create a Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Run the Project

#### **Web Interface (Recommended)**
```bash
streamlit run app.py
```

#### **CLI Interface**
```bash
python code.py
```

---

## 🧠 How the Algorithm Works

| Stage                  | Technique Used                |
| ---------------------- | ----------------------------- |
| Profile representation | TF-IDF Vectorization          |
| Experience addition    | Numeric feature concatenation |
| Feature scaling        | StandardScaler                |
| Mentor grouping        | K-Means Clustering            |
| Mentor ranking         | Cosine Similarity             |

🔁 Recommends the **top 3 most relevant mentors** based on the mentee’s input.

---

## 📁 Dataset Requirements

Your Excel file should contain columns like:

| Column Name       | Example                                                 |
| ----------------- | ------------------------------------------------------- |
| userName          | Rahul Sharma                                            |
| professionalTitle | Senior Backend Developer                                |
| specialization    | Web Development, Microservices                          |
| techStack         | Java, SpringBoot, SQL                                   |
| levelOfExperience | 6                                                       |
| linkedin          | [https://linkedin.com/in/](https://linkedin.com/in/)... |
| combined_reviews  | Very helpful and supportive mentor                      |

---

