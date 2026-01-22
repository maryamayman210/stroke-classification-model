# stroke-classification-model

This project aims to predict the likelihood of a stroke based on patients’ medical and demographic data using Python and machine learning models. The goal is to help identify high-risk individuals and support preventive healthcare decisions.

---

## Dataset
- Contains **5110 patient records** with 12 columns:  
  `id, gender, age, hypertension, heart_disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status, stroke`
- **Target variable:** `stroke`  
  - 0 → No stroke  
  - 1 → Stroke
- **Features include:** age, gender, BMI, glucose level, hypertension, heart disease, marital status, work type, residence type, and smoking status.
- Small missing values in `bmi` (~4%), handled by median imputation.

---

## Tools & Libraries
- **Python**  
- **Pandas & NumPy** – data manipulation  
- **Matplotlib & Seaborn** – visualization  
- **Scikit-learn** – machine learning models (Logistic Regression, Random Forest, KNN), preprocessing, evaluation  
- **Imbalanced-learn (SMOTE)** – handling class imbalance

---

## Project Steps
1. **Data Cleaning**  
   - Dropped irrelevant column (`id`)  
   - Checked for duplicates and corrected data types
2. **Exploratory Data Analysis (EDA)**  
   - Histograms, boxplots, KDE plots for numeric features (`age`, `bmi`, `avg_glucose_level`)  
   - Countplots for categorical features (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`)  
   - Correlation heatmap to examine relationships
3. **Data Preprocessing**  
   - Train-test split (80%-20%)  
   - Imputation of missing `bmi` values using training median  
   - Encoding categorical variables (OneHot or Label Encoding)  
   - Feature scaling using StandardScaler
4. **Handling Imbalanced Data**  
   - Applied **SMOTE** on training set to create synthetic samples for minority class (`stroke = 1`)
5. **Model Training & Evaluation**  
   - Models: Logistic Regression, Random Forest, K-Nearest Neighbors (KNN)  
   - Metrics: Accuracy, Precision, Recall, F1-Score, Confusion Matrix

---

## Key Insights
- Stroke cases are the **minority class (~10%)**  
- Higher **age**, **BMI**, and **glucose levels** are associated with higher stroke risk  
- Majority of patients live in **urban areas** and are **married**  
- Handling data imbalance improved model performance  
- Visualization helps understand the distribution of features by stroke occurrence

---

## Usage
- Open the Jupyter Notebook `Stroke_Prediction_Notebook.ipynb` to:  
  - Explore full data analysis  
  - See preprocessing steps  
  - Train and evaluate models  
  - Visualize feature distributions and correlations
