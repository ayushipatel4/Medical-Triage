# DATA606 - Data Science Capstone
### At-Home Triage and Treatment Recommendation Application (ATTRA)
#### Urja Kuppa | Ayushi Mukesh Patel | Tyler Snow | Harsh Mahesh Yadav

---

### *Purpose*: 
Globally, medical facilities are inundated by the numbers of patients seeking emergency care.  Inefficient triaging causes non-emergency patient care to consume precious resources from those facing life-threatening medical situations.  To help make more efficient use of scarce resources, we offer an at-home triage and treatment recommendation application to offer initial triaging and disease identification, to recommend medications, and advise admission to a hospital, if necessary.  A literature review has demonstrated a plethora of research suggesting the effectiveness of using machine learning (ML) to assist in triaging patients for in-patient and out-patient care.  Healthcare providers are optimistic that if carefully integrated, ML triaging could assist in diverting non-emergency patients from emergency services.


### *Research Questions*: 

- What is the potential business value of deploying an at‑home disease prediction and medication recommendation tool based on the users' chief complaints in terms of user adoption, cost savings, and scalable digital healthcare services?

- How can we make the prediction process transparent, understandable, and trustworthy so patients feel confident using the system before booking appointments or spending money on emergency room visits?


> [!WARNING]
> ATTRA is a project developed for academic purposes. It is not a medical device, has not undergone clinical validation, and must not be used to make medical decisions. Users experiencing concerning symptoms should seek immediate professional medical care.

--- 

### *System Components*

#### - Diagnosis Tool (DT)
> The Diagnosis Tool predicts likely medical conditions using user symptoms, demographic details, BMI, medical history, and health-related risk factors. The system is designed to provide preliminary at-home clinical decision support and guide users toward appropriate next steps based on prediction confidence and risk severity.

> Dataset used: disease_symptom_medication_dataset_compressed.csv containing disease labels, symptom indicators, medication mappings, and emergency-related information.
Users provide:
-Selected symptoms
-Age, gender, blood group
-Height and weight for BMI calculation
-Medical history and location information
Multiple machine learning models were evaluated using stratified cross-validation, including:
-Random Forest,Extra Trees,Gradient Boosting,Logistic Regression
The best-performing model was selected based on Macro F1 score and calibrated for probability confidence estimation.
The model generates:
-Top 3 predicted diseases
-Confidence probabilities
-Severity score
-Risk classification and action timeline
-Medication recommendations and emergency indicators

> - OTHER DETAILS
Includes rule-based clinical risk scoring using factors such as:
-BMI
-Age
-Existing comorbidities
-Respiratory and cardiovascular symptoms
> Vitals interpretation logic is based on clinically accepted thresholds from AHA, WHO, CDC, ADA, and StatPearls references.
> Provides AI-generated clinical interpretation reports summarizing prediction results and health guidance.
> Supports nearby hospital and pharmacy lookup using OpenStreetMap Overpass API integration.
> Includes vitals monitoring, symptom progression tracking, downloadable health reports, and local SQLite-based patient record storage.
> Designed strictly as a decision-support prototype and not a replacement for licensed medical diagnosis or emergency care.

#### - Triage Tool (TT)
> The Triage Tool evaluates the urgency of users' symptoms and self-obtained vitals to evaluate whether they will likely be admitted or discharged from an emergency department.
> - Dataset was collected by Yale School of Medicine and available from research conducted by Hong, Haimovich, and Taylor (2018):
>   - GitHub: https://github.com/yaleemmlc/admissionprediction/tree/master
>   - Article: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0201016
> - User Input: multiple-choice, free-text, and checkbox questions for easy, efficient input.
> - Model Output: binary prediction (admission vs. discharge) and probability (model certainty)

> [!WARNING]
> This tool may assist but should NOT be solely relied on to determine whether you should seek emergency care.

### Tool Performance Summary

| Component       | Methodology                     | Features | Records | Performance |
|----------------|----------------------------------|-------|-------|-------|
| Triage Model   | XGBoost (Gradient Boosted Trees) | 220/972 | 270k/560k | AUC (.85) // Accuracy (.82) // F1 (.88) | 
| Diagnosis Tool | Symptom-based classification     | | | Prototype stage |

---

### *Repository Structure*:

```
ATTRA/
│
├── data/
│   ├── diagnosis/
│       └── dis_sympt_med_dataset.csv         # Dataset for model (see link in "Getting Started")                            
│   ├── photos/                               # Royalty‑free images for UI
│   └── triage/
│       ├── XGBoost_Triage_Model_AUC*.model   # Serialized XGBoost model for TT
│       ├── feature_*.csv                     # Feature dictionaries for TT questionnaire mapping
│       ├── response_template.csv             # Input schema for model inference
│       ├── rfe_log_complete.csv              # Comprehensive RFE log, used in triage.ipynb
│       └── yale_dataset_extracted.csv        # (Optional) Dataset for model (see link in "Getting Started") 
│
├── main.py                                   # Primary Streamlit application entry point
│
├── misc/
│   └── triage/
│       └── drugbank_ds_utils.py              # (Unused) DrugBank BaseX query utilities
│
├── pages/
│   ├── diagnosis_main.py                     # Main script for DT
│   └── triage_main.py                        # Main script for TT
│
└── src/
    ├── triage.ipynb                          # Notebook used for EDA, data cleaning, plots, etc.
    ├── triage_dataset_extract.R              # R script for feature extraction and preprocessing
    └── triage_xgb.py                         # XGBoost model utilities for training and inference
```


---

## *Getting Started*
- Install and run virtual environment (venv) for Python (recommended)
```bash
python3 -m venv venv.  # creates separate instance of python
source venv/bin/activate # activates instance
```
- Install necessary packages, e.g. streamlit.
- Clone repository:
```bash
git clone https://github.com/Harshyadav430/DATA606-Capstone-Medical-Triage.git
cd DATA606-Capstone-Medical-Triage
```
- Download following files from Google Drive:
  - dis_sympt_med_dataset.csv (https://drive.google.com/file/d/1NnLqQ1yMuP3N-vsRYp6zss0KCk8xlLvZ/view?usp=sharing)
  - yale_dataset_extracted.csv (https://drive.google.com/file/d/11n8bBRBegeLY91J6wOGDCa1VjfzGVjTo/view?usp=sharing)
- Run app:
```bash
streamlit run main.py
```
