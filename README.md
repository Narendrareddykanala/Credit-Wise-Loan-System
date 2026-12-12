CreditWise Loan System

An end-to-end supervised Machine Learning pipeline built to predict loan approval status based on applicant financial, demographic, and credit profiles. This project covers missing value imputation, categorical encoding, Exploratory Data Analysis (EDA), feature scaling, and binary classification using Logistic Regression and Gaussian Naive Bayes.

---

## Dataset Overview
* **Total Records:** 1,000 loan applications
* **Original Features:** 20 columns (`Applicant_ID` dropped during preprocessing; 28 features after One-Hot Encoding)
* **Target Variable:** `Loan_Approved` (`No` / `Yes`)
  * **Not Approved (0):** 702 applications (70.2%)
  * **Approved (1):** 298 applications (29.8%)

---

## Project Workflow

### 1. Data Preprocessing & Feature Engineering
* **Missing Value Imputation:**
  * Numerical features imputed using `SimpleImputer(strategy="median")`
  * Categorical features imputed using `SimpleImputer(strategy="most_frequent")`
* **Feature Removal:** Dropped `Applicant_ID` as it serves only as a unique identifier.
* **Encoding:**
  * `LabelEncoder` applied to `Education_Level` and `Loan_Approved`
  * `OneHotEncoder(drop="first")` applied to `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Gender`, and `Employer_Category`
* **Train-Test Split & Scaling:**
  * Split dataset 80/20 (`train_test_split(..., test_size=0.2, random_state=42)`)
  * Standardized features using `StandardScaler`

---

### 2. Exploratory Data Analysis (EDA)

#### 1. Loan Approval Distribution
![Loan Approval Distribution](project_charts/loan_approval_distribution.png)
* The target classes show a **70.2% rejection rate** (702) vs. a **29.8% approval rate** (298).

#### 2. Loan Purpose Breakdown
![Loan Purpose Pie Chart](project_charts/loan_purpose.png)
![Loan Purpose Bar Chart](project_charts/loan_purpose_count.png)
* **Business loans** represent the largest applicant segment (252), followed by Car (199), Home (190), Education (181), and Personal (178).

#### 3. Credit Score vs. Loan Approval
![Credit Score vs Loan Approval](project_charts/loan_approval_based_on_credit_card.png)
* Applicants with higher credit scores exhibit significantly higher approval likelihood compared to lower credit score brackets.

#### 4. Top Feature Correlations with `Loan_Approved`

| Feature | Correlation | Impact |
| :--- | :---: | :--- |
| `Credit_Score` | +0.4512 | Strongest positive driver of approval |
| `Applicant_Income` | +0.1202 | Moderate positive impact |
| `Employer_Category_MNC` | +0.0690 | Slight positive impact |
| `Loan_Amount` | -0.1266 | Higher requested amounts slightly lower approval odds |
| `DTI_Ratio` | -0.4448 | Strongest negative driver of approval |

---

## Model Evaluation & Results

Both models were evaluated on the 20% unseen test set (200 samples):

| Model | Accuracy | Precision | Recall | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **86.5%** | 78.33% | **77.05%** | `[[126, 13], [14, 47]]` |
| **Gaussian Naive Bayes** | **86.5%** | **80.36%** | 73.77% | `[[128, 11], [16, 45]]` |

### Key Takeaways
* Both classifiers achieve **86.5% overall accuracy**.
* **Logistic Regression** provides slightly better **Recall (77.05%)**, capturing more eligible borrowers with fewer false negatives (14 vs. 16).
* **Gaussian Naive Bayes** achieves higher **Precision (80.36%)**, minimizing false approvals (11 vs. 13).

---

## Repository Structure

```text
CreditWise-Loan-System/
├── project_charts/
│   ├── loan_approval_distribution.png
│   ├── loan_purpose.png
│   ├── loan_purpose_count.png
│   └── loan_approval_based_on_credit_card.png
├── loan_approval_data.csv
├── loan_approval_2.ipynb
└── README.md
Tech Stack
Language: Python 3

Data Processing: NumPy, Pandas

Visualization: Matplotlib, Seaborn

Machine Learning: Scikit-learn

How to Run Locally
Clone the repository:

Bash
git clone [https://github.com/Narendrareddykanala/CreditWise-Loan-System.git](https://github.com/Narendrareddykanala/CreditWise-Loan-System.git)
cd CreditWise-Loan-System
Install dependencies:

Bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
Run the notebook:

Bash
jupyter notebook loan_approval_2.ipynb
 























