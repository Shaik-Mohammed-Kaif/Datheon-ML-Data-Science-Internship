# Datheon-ML-Data-Science-Internship
Machine Learning and Data Science Internship Projects – Datheon

# 🌸 DATHEON — Iris Classification & Data Intelligence Platform

\<p align="center">   \<img src="[https://img.shields.io/badge/DATHEON-AI%20%26%20Data%20Science-17243A?style=for-the-badge](https://img.shields.io/badge/DATHEON-AI%20%26%20Data%20Science-17243A?style=for-the-badge)" alt="Datheon"/>   \<img src="[https://img.shields.io/badge/Project-Machine%20Learning-D6B56D?style=for-the-badge](https://img.shields.io/badge/Project-Machine%20Learning-D6B56D?style=for-the-badge)" alt="Machine Learning"/>   \<img src="[https://img.shields.io/badge/Status-Project%20Showcase-7356A8?style=for-the-badge](https://img.shields.io/badge/Status-Project%20Showcase-7356A8?style=for-the-badge)" alt="Project Status"/> \</p>

\<p align="center">   \<b>A Complete Machine Learning & Data Science Project\</b>   \<br/>   Data Analysis · Data Cleaning · Exploratory Data Analysis · Classification · Model Evaluation · Interactive Dashboards \</p>

\<p align="center">   \<a href="[https://datheon-iris-classification.streamlit.app/](https://datheon-iris-classification.streamlit.app/)">\<b>🚀 Launch Classification App\</b>\</a>   \&nbsp; • \&nbsp;   \<a href="[https://datheon-iris-analytics-studio.streamlit.app/](https://datheon-iris-analytics-studio.streamlit.app/)">\<b>📊 Launch Analytics Studio\</b>\</a>   \&nbsp; • \&nbsp;   \<a href="[https://shaik-mohammed-kaif.github.io/Datheon-ML-Data-Science-Internship/](https://shaik-mohammed-kaif.github.io/Datheon-ML-Data-Science-Internship/)">\<b>🌐 Open Web Dashboard\</b>\</a> \</p>

---

## 📌 Project Overview

**DATHEON — Iris Classification & Data Intelligence Platform** is an end-to-end Machine Learning and Data Science project developed as part of the Datheon Machine Learning & Data Science Internship.

The project demonstrates a complete analytical workflow, beginning with raw dataset inspection and data preprocessing, followed by Exploratory Data Analysis (EDA), statistical investigation, machine learning model development, classification evaluation and interactive dashboard presentation.

The objective is to transform a structured Iris dataset into meaningful analytical insights and build a classification solution capable of distinguishing three Iris species using their numerical measurements.

The project combines Python-based data science workflows, Jupyter Notebook experimentation, machine learning techniques and interactive web-based dashboards.

## 🌐 Live Applications & Project Showcase

Explore the deployed applications and project presentations.

| Platform                     | Description                            | Live Link                                                                                                   |
| ---------------------------- | -------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Streamlit Classification App | Interactive classification application | [Launch App ↗](https://datheon-iris-classification.streamlit.app/)                                          |
| Streamlit Analytics Studio   | Interactive analytics dashboard        | [Launch Studio ↗](https://datheon-iris-analytics-studio.streamlit.app/)                                     |
| GitHub Pages Dashboard       | Main HTML dashboard                    | [Open Dashboard ↗](https://shaik-mohammed-kaif.github.io/Datheon-ML-Data-Science-Internship/)               |
| GitHub Pages Main View       | Additional dashboard page              | [Open Main Dashboard ↗](https://shaik-mohammed-kaif.github.io/Datheon-ML-Data-Science-Internship/main.html) |
| Project Presentation         | HTML-based presentation deck           | [View Presentation ↗](https://shaik-mohammed-kaif.github.io/Datheon-ML-Data-Science-Internship/deck.html)   |

> Deployment note: These links are the project URLs supplied by the developer. Availability and current deployment status may change.

---

## 🎯 Project Objectives

- Understand the structure and characteristics of the Iris dataset.
- Perform systematic data loading and inspection.
- Identify data quality issues.
- Apply appropriate data cleaning and preprocessing techniques.
- Perform Exploratory Data Analysis.
- Understand relationships between numerical features.
- Investigate species-wise statistical differences.
- Train and evaluate classification algorithms.
- Compare machine learning model performance.
- Interpret classification results.
- Present analytical findings through interactive dashboards.

## 🌺 Dataset Overview

The project focuses on the Iris flower classification problem.

The dataset contains four numerical input features and a target variable representing the flower species.

### Input Features

| Feature      | Description         |
| ------------ | ------------------- |
| Sepal Length | Length of the sepal |
| Sepal Width  | Width of the sepal  |
| Petal Length | Length of the petal |
| Petal Width  | Width of the petal  |

### Target Classes

- Iris Setosa
- Iris Versicolor
- Iris Virginica

**Problem Type:** Supervised Machine Learning

**Task:** Multi-class Classification

**Input:** Four numerical flower measurements

**Output:** Predicted Iris species

---

## 🧠 Project Workflow

The project follows a structured Data Science lifecycle.

```mermaid
flowchart TD
    A["Raw Iris Dataset"] --> B["Data Loading"]
    B --> C["Data Inspection"]
    C --> D["Data Quality Assessment"]
    D --> E["Data Cleaning"]
    E --> F["Exploratory Data Analysis"]
    F --> G["Feature Preparation"]
    G --> H["Model Training"]
    H --> I["Model Evaluation"]
    I --> J["Classification Insights"]
    J --> K["Interactive Dashboards"]
    K --> L["Project Deployment"]

    style A fill:#233047,color:#fff
    style K fill:#7356A8,color:#fff
    style L fill:#D6B56D,color:#17243A
```

## 📚 Jupyter Notebook Modules

The project is organized into dedicated notebooks to make the learning and analytical workflow reproducible.

| Notebook | Module                     | Purpose                                   |
| -------- | -------------------------- | ----------------------------------------- |
| 01       | Data Loading & Inspection  | Load dataset and understand its structure |
| 02       | Data Cleaning & Inspection | Examine and prepare the dataset           |
| 03       | Exploratory Data Analysis  | Perform statistical and visual analysis   |
| 04       | Classification Modeling    | Train and evaluate classification models  |

Explore the notebooks:

[📂 Open Jupyter Notebook Project](https://github.com/Shaik-Mohammed-Kaif/Datheon-ML-Data-Science-Internship/tree/main/Task-01-Iris-Classification/Jupyter-Notebook-Iris-Project)

## 📊 Exploratory Data Analysis

The EDA workflow investigates the statistical characteristics and relationships within the dataset.

Analysis areas include:

- Dataset structure and dimensions.
- Feature distributions.
- Species-wise comparisons.
- Histograms.
- Box plots.
- Pairwise feature relationships.
- Scatter plot analysis.
- Correlation analysis.
- Descriptive statistics.
- IQR-based outlier screening.

### Key Analytical Questions

1. Which features help distinguish the three species?
2. How do sepal and petal measurements vary by species?
3. Which features have stronger relationships?
4. Are there potential outliers?
5. Which features show overlapping distributions?

## 🤖 Machine Learning & Classification

The classification workflow investigates multiple supervised learning algorithms.

The modeling notebook defines the following baseline classifiers:

| Algorithm              | Category                     |
| ---------------------- | ---------------------------- |
| Logistic Regression    | Linear Classification        |
| Decision Tree          | Tree-Based Learning          |
| K-Nearest Neighbors    | Distance-Based Learning      |
| Support Vector Machine | Margin-Based Classification  |
| Random Forest          | Ensemble Learning            |
| Gaussian Naive Bayes   | Probabilistic Classification |
| Gradient Boosting      | Ensemble Learning            |

The modeling workflow includes:

- Stratified train-test splitting.
- 5-fold stratified cross-validation.
- Baseline model comparison.
- Hyperparameter tuning on selected models.
- Classification evaluation.
- Model selection using cross-validation Macro F1.

**Model selection principle:** The notebook's intended selection criterion is cross-validation Macro F1. The best-performing model must be determined from the executed results, not assumed in advance.

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- Confusion Matrix
- Classification Report

> Actual evaluation values should be taken from the executed model outputs. This README intentionally does not publish unverified performance metrics.

---

## 📈 Interactive Dashboard Ecosystem

The project includes Streamlit applications and static web dashboard pages to present the work through different interfaces.

### 1. Streamlit — Classification Application

[🚀 Open Classification Application](https://datheon-iris-classification.streamlit.app/)

An interactive application for the Iris classification project.

### 2. Streamlit — Analytics Studio

[📊 Open Analytics Studio](https://datheon-iris-analytics-studio.streamlit.app/)

An additional Streamlit application for the project's analytics experience.

### 3. Web Dashboard

[🌐 Open Main Dashboard](https://shaik-mohammed-kaif.github.io/Datheon-ML-Data-Science-Internship/)

### 4. Additional Dashboard View

[📊 Open Main HTML View](https://shaik-mohammed-kaif.github.io/Datheon-ML-Data-Science-Internship/main.html)

### 5. HTML Project Presentation

[🎬 Open Presentation Deck](https://shaik-mohammed-kaif.github.io/Datheon-ML-Data-Science-Internship/deck.html)

---

## 🛠️ Technology Stack

\<p>   \<img src="[https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3776AB?style=for-the-badge\&logo=python\&logoColor=white)"/>   \<img src="[https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge\&logo=jupyter\&logoColor=white)"/>   \<img src="[https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white](https://img.shields.io/badge/Pandas-150458?style=for-the-badge\&logo=pandas\&logoColor=white)"/>   \<img src="[https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white](https://img.shields.io/badge/NumPy-013243?style=for-the-badge\&logo=numpy\&logoColor=white)"/>   \<img src="[https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge\&logo=scikitlearn\&logoColor=white)"/>   \<img src="[https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)"/>   \<img src="[https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge\&logo=plotly\&logoColor=white)"/>   \<img src="[https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)"/>   \<img src="[https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge)"/>   \<img src="[https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white](https://img.shields.io/badge/GitHub-181717?style=for-the-badge\&logo=github\&logoColor=white)"/> \</p>

| Technology       | Application                               |
| ---------------- | ----------------------------------------- |
| Python           | Core programming                          |
| Jupyter Notebook | Interactive analysis and experimentation  |
| Pandas           | Data manipulation and cleaning            |
| NumPy            | Numerical computation                     |
| Matplotlib       | Data visualization                        |
| Seaborn          | Statistical visualization                 |
| Scikit-learn     | Machine learning and model evaluation     |
| Streamlit        | Interactive web applications              |
| Plotly           | Interactive charts, where used            |
| Joblib           | Model serialization, where used           |
| Git & GitHub     | Version control and project hosting       |
| GitHub Pages     | Static dashboard and presentation hosting |

---

## 📁 Repository Structure

```text
Datheon-ML-Data-Science-Internship/
│
├── .github/
│
├── Task-01-Iris-Classification/
│   │
│   ├── Dashbord/
│   │   ├── app.py
│   │   ├── main.py
│   │   ├── app.html
│   │   └── main.html
│   │
│   ├── Jupyter-Notebook-Iris-Project/
│   │   ├── 01_Data_Loading_and_Inspection.ipynb
│   │   ├── 02_Data_Cleaning_and_Inspection.ipynb
│   │   ├── 03_Exploratory_Data_Analysis.ipynb
│   │   └── 04_Classification_Modeling.ipynb
│   │
│   ├── Reports/
│   │   └── Project documentation and presentation files
│   │
│   ├── data/
│   │   ├── raw/
│   │   └── processed/
│   │
│   ├── outputs/
│   │
│   ├── src/
│   │   ├── cleaning.py
│   │   ├── data_loader.py
│   │   ├── eda.py
│   │   ├── inspection.py
│   │   ├── modeling.py
│   │   ├── run_pipeline.py
│   │   └── README.md
│   │
│   ├── requirements.txt
│   └── README.md
│
├── requirements.txt
└── README.md
```

> The tree is a documentation overview. Actual filenames and optional files may differ from the current repository revision.

---

## ⚙️ Installation & Local Setup

### Prerequisites

- Python 3.10 or a compatible Python version.
- Git.
- Jupyter Notebook or JupyterLab.
- A code editor such as VS Code.

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Shaik-Mohammed-Kaif/Datheon-ML-Data-Science-Internship.git
```

### Step 2 — Navigate to the Project

```bash
cd Datheon-ML-Data-Science-Internship
```

### Step 3 — Create a Virtual Environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

If you are using the project-specific dependency file instead:

```bash
pip install -r Task-01-Iris-Classification/requirements.txt
```

Use the dependency file that matches the application or notebook you are running.

### Step 5 — Launch Jupyter Notebook

```bash
pip install notebook
jupyter notebook
```

Open the `Jupyter-Notebook-Iris-Project` folder and execute the notebooks in sequence.

### Step 6 — Run Streamlit Applications

Run the classification application:

```bash
streamlit run Task-01-Iris-Classification/Dashbord/app.py
```

Run the analytics application separately:

```bash
streamlit run Task-01-Iris-Classification/Dashbord/main.py
```

Each application must have its required files and dependencies available at the configured paths.

---

## 🚀 Deployment Architecture

The project uses two hosting approaches.

```mermaid
flowchart TD
    A["GitHub Repository"] --> B["Streamlit Community Cloud"]
    A --> C["GitHub Pages"]

    B --> D["Classification App"]
    B --> E["Analytics Studio"]

    C --> F["Main Dashboard"]
    C --> G["Additional HTML View"]
    C --> H["Presentation Deck"]

    style A fill:#17243A,color:#fff
    style B fill:#FF4B4B,color:#fff
    style C fill:#7356A8,color:#fff
```

**Streamlit Community Cloud:** Hosts the Python-based applications.

**GitHub Pages:** Hosts static HTML dashboard and presentation pages.

---

## 📖 Learning Outcomes

This project demonstrates practical experience with:

- Python programming for Data Science.
- Data loading and inspection.
- Data quality assessment.
- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Statistical analysis.
- Data visualization.
- Supervised Machine Learning.
- Multi-class classification.
- Cross-validation.
- Hyperparameter tuning.
- Model evaluation and comparison.
- Interactive dashboard development.
- GitHub version control.
- Cloud application deployment.

## 🔮 Future Improvements

Potential future enhancements include:

- Advanced model performance monitoring.
- More detailed feature importance analysis.
- Prediction history and export functionality.
- Improved interactive model comparison.
- Additional analytical dashboard pages.
- Reproducible model training and deployment pipeline.
- Automated data validation.
- Power BI integration with verified model outputs.

These are proposed enhancements and should not be interpreted as already implemented features.

---

## 👨‍💻 Author

\<p align="center">
&#x20; \<img src="[https://github.com/Shaik-Mohammed-Kaif.png](https://github.com/Shaik-Mohammed-Kaif.png)" width="120" alt="S Mohammed Kaif GitHub Profile"/>
\</p>

\<h3 align="center">S Mohammed Kaif\</h3>

\<p align="center">   \<b>Data Science | Machine Learning | Python | Analytics\</b> \</p>

\<p align="center">   B.Tech — Computer Science Engineering (Data Science)   \<br/>   St. John's College of Engineering and Technology \</p>

\<p align="center">   \<a href="[https://github.com/Shaik-Mohammed-Kaif](https://github.com/Shaik-Mohammed-Kaif)">     \<img src="[https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge&logo=github](https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge\&logo=github)"/>   \</a>   \<a href="[https://www.linkedin.com/](https://www.linkedin.com/)">     \<img src="[https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge\&logo=linkedin\&logoColor=white)"/>   \</a> \</p>

**Project:** Datheon — Machine Learning & Data Science Internship

**Repository:** [Datheon-ML-Data-Science-Internship](https://github.com/Shaik-Mohammed-Kaif/Datheon-ML-Data-Science-Internship)

---

## 📜 Internship Context

This project is associated with the Datheon Machine Learning & Data Science Internship program.

**Program:** Machine Learning & Data Science Internship

**Organization:** Datheon

**Engagement:** Remote / Virtual Project-Based Program

**Project:** Iris Classification

---

## ⭐ Support & Acknowledgement

If you find this project useful for learning Data Science, Python, Exploratory Data Analysis or Machine Learning, consider giving the repository a ⭐ on GitHub.

Your feedback and suggestions are welcome.

\<p align="center">   \<b>DATHEON\</b>   \<br/>   \<i>Turning Data Into Intelligence.\</i>   \<br/>\<br/>   \<img src="[https://img.shields.io/badge/Built%20with-Python%20%26%20Machine%20Learning-17243A?style=flat-square](https://img.shields.io/badge/Built%20with-Python%20%26%20Machine%20Learning-17243A?style=flat-square)"/> \</p>

\<p align="center">
&#x20; © S Mohammed Kaif | Datheon Iris Classification Project
\</p>
