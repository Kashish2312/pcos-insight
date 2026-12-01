"""Central configuration for PCOS INSIGHT."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"

RAW_DATASET_FILENAME = "PCOS_data_without_infertility.xlsx"
RAW_DATASET_PATH = RAW_DATA_DIR / RAW_DATASET_FILENAME
PRIMARY_SHEET_NAME = "Full_new"
INSTRUCTIONS_SHEET_NAME = "Instructions"

CLEANED_CSV_PATH = PROCESSED_DATA_DIR / "pcos_cleaned.csv"
CLEANED_EXCEL_PATH = PROCESSED_DATA_DIR / "pcos_cleaned.xlsx"

MISSING_REPORT_PATH = REPORTS_DIR / "missing_value_report.csv"
DATA_TYPE_REPORT_PATH = REPORTS_DIR / "data_type_report.csv"
DUPLICATE_REPORT_PATH = REPORTS_DIR / "duplicate_record_report.json"
TARGET_REPORT_PATH = REPORTS_DIR / "target_distribution_report.json"
OUTLIER_REPORT_PATH = REPORTS_DIR / "outlier_report.csv"
CLEANING_LOG_PATH = REPORTS_DIR / "data_cleaning_log.json"
DATASET_SUMMARY_PATH = REPORTS_DIR / "dataset_summary.json"
PREPROCESSING_SUMMARY_PATH = REPORTS_DIR / "feature_preprocessing_summary.json"

MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
MODEL_EVAL_DETAILS_PATH = REPORTS_DIR / "model_evaluation_details.json"
SYMPTOM_COMPARISON_PATH = REPORTS_DIR / "symptom_model_comparison.csv"
SYMPTOM_VS_FULL_PATH = REPORTS_DIR / "symptom_vs_full_comparison.json"
PCA_RESULTS_PATH = REPORTS_DIR / "pca_results.json"
CLUSTERING_RESULTS_PATH = REPORTS_DIR / "clustering_results.json"
XAI_GLOBAL_PATH = REPORTS_DIR / "xai_global_summary.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

IDENTIFIER_COLS = ["Sl. No", "Patient File No."]
TARGET_COL = "PCOS (Y/N)"

# Encodings documented in the Excel workbook's Instructions worksheet
BLOOD_GROUP_MAP = {
    11: "A+",
    12: "A-",
    13: "B+",
    14: "B-",
    15: "O+",
    16: "O-",
    17: "AB+",
    18: "AB-",
}

CYCLE_MAP = {
    2: "Regular (Code 2)",
    4: "Irregular (Code 4)",
    5: "Irregular / Other (Code 5)",
}

CATEGORICAL_COLS = ["Blood Group", "Cycle(R/I)"]

BINARY_COLS = [
    "Pregnant(Y/N)",
    "Weight gain(Y/N)",
    "hair growth(Y/N)",
    "Skin darkening (Y/N)",
    "Hair loss(Y/N)",
    "Pimples(Y/N)",
    "Fast food (Y/N)",
    "Reg.Exercise(Y/N)",
]

# Non-diagnostic demographic, anthropometric, vital, lifestyle & symptom features
SYMPTOM_ONLY_CANDIDATE_COLS = [
    "Age (yrs)",
    "Weight (Kg)",
    "Height(Cm)",
    "BMI",
    "Blood Group",
    "Pulse rate(bpm)",
    "RR (breaths/min)",
    "Cycle(R/I)",
    "Cycle length(days)",
    "Marraige Status (Yrs)",
    "Pregnant(Y/N)",
    "No. of aborptions",
    "Hip(inch)",
    "Waist(inch)",
    "Waist:Hip Ratio",
    "Weight gain(Y/N)",
    "hair growth(Y/N)",
    "Skin darkening (Y/N)",
    "Hair loss(Y/N)",
    "Pimples(Y/N)",
    "Fast food (Y/N)",
    "Reg.Exercise(Y/N)",
    "BP _Systolic (mmHg)",
    "BP _Diastolic (mmHg)",
]

# Diagnostic blood/hormonal assays & ultrasound variables excluded from symptom-only track
DIAGNOSTIC_EXCLUDED_COLS = [
    "Hb(g/dl)",
    "I beta-HCG(mIU/mL)",
    "II beta-HCG(mIU/mL)",
    "FSH(mIU/mL)",
    "LH(mIU/mL)",
    "FSH/LH",
    "TSH (mIU/L)",
    "AMH(ng/mL)",
    "PRL(ng/mL)",
    "Vit D3 (ng/mL)",
    "PRG(ng/mL)",
    "RBS(mg/dl)",
    "Follicle No. (L)",
    "Follicle No. (R)",
    "Avg. F size (L) (mm)",
    "Avg. F size (R) (mm)",
    "Endometrium (mm)",
]

# Plausible clinical reference ranges for flagging outliers in reports (never auto-deleting)
CLINICAL_PLAUSIBLE_BOUNDS = {
    "Age (yrs)": (15, 55),
    "Weight (Kg)": (30, 150),
    "Height(Cm)": (120, 200),
    "BMI": (12, 55),
    "Pulse rate(bpm)": (45, 130),
    "RR (breaths/min)": (10, 35),
    "Hb(g/dl)": (6.0, 18.0),
    "Cycle length(days)": (1, 15),
    "FSH(mIU/mL)": (0.1, 50.0),
    "LH(mIU/mL)": (0.01, 60.0),
    "TSH (mIU/L)": (0.01, 20.0),
    "AMH(ng/mL)": (0.01, 30.0),
    "Vit D3 (ng/mL)": (1.0, 150.0),
    "RBS(mg/dl)": (50.0, 300.0),
    "BP _Systolic (mmHg)": (70, 200),
    "BP _Diastolic (mmHg)": (40, 130),
}

# Logical UI grouping for Risk Screening & Feature Explorer
FEATURE_GROUPS_UI = {
    "Demographic & Vital Signs": [
        "Age (yrs)",
        "Marraige Status (Yrs)",
        "Blood Group",
        "Pulse rate(bpm)",
        "RR (breaths/min)",
        "BP _Systolic (mmHg)",
        "BP _Diastolic (mmHg)",
    ],
    "Menstrual & Reproductive History": [
        "Cycle(R/I)",
        "Cycle length(days)",
        "Pregnant(Y/N)",
        "No. of aborptions",
    ],
    "Physical, Symptoms & Lifestyle": [
        "Weight (Kg)",
        "Height(Cm)",
        "BMI",
        "Waist(inch)",
        "Hip(inch)",
        "Waist:Hip Ratio",
        "Weight gain(Y/N)",
        "hair growth(Y/N)",
        "Skin darkening (Y/N)",
        "Hair loss(Y/N)",
        "Pimples(Y/N)",
        "Fast food (Y/N)",
        "Reg.Exercise(Y/N)",
    ],
    "Clinical Hormones, Labs & Ultrasound": [
        "Hb(g/dl)",
        "RBS(mg/dl)",
        "I beta-HCG(mIU/mL)",
        "II beta-HCG(mIU/mL)",
        "FSH(mIU/mL)",
        "LH(mIU/mL)",
        "FSH/LH",
        "TSH (mIU/L)",
        "AMH(ng/mL)",
        "PRL(ng/mL)",
        "Vit D3 (ng/mL)",
        "PRG(ng/mL)",
        "Follicle No. (L)",
        "Follicle No. (R)",
        "Avg. F size (L) (mm)",
        "Avg. F size (R) (mm)",
        "Endometrium (mm)",
    ],
}

FEATURE_DESCRIPTIONS = {
    "Age (yrs)": "Patient age in years.",
    "Weight (Kg)": "Body weight in kilograms.",
    "Height(Cm)": "Standing height in centimeters.",
    "BMI": "Body Mass Index (kg/m²).",
    "Blood Group": "ABO/Rh blood group code (11=A+, 12=A-, 13=B+, 14=B-, 15=O+, 16=O-, 17=AB+, 18=AB-).",
    "Pulse rate(bpm)": "Resting pulse rate in beats per minute.",
    "RR (breaths/min)": "Respiratory rate in breaths per minute.",
    "Hb(g/dl)": "Hemoglobin concentration (g/dL).",
    "Cycle(R/I)": "Menstrual cycle regularity code from workbook (2=Regular, 4=Irregular, 5=Irregular/Other).",
    "Cycle length(days)": "Recorded duration of menstrual bleeding/cycle parameter in days.",
    "Marraige Status (Yrs)": "Years since marriage recorded in the clinical sheet (original column spelling preserved).",
    "Pregnant(Y/N)": "Pregnancy status at data collection (1=Yes, 0=No).",
    "No. of aborptions": "Number of prior pregnancy losses recorded.",
    "I beta-HCG(mIU/mL)": "First beta-HCG measurement (mIU/mL).",
    "II beta-HCG(mIU/mL)": "Second beta-HCG measurement (mIU/mL).",
    "FSH(mIU/mL)": "Follicle-Stimulating Hormone (mIU/mL).",
    "LH(mIU/mL)": "Luteinizing Hormone (mIU/mL).",
    "FSH/LH": "Ratio of FSH to LH.",
    "Hip(inch)": "Hip circumference in inches.",
    "Waist(inch)": "Waist circumference in inches.",
    "Waist:Hip Ratio": "Waist-to-hip circumference ratio.",
    "TSH (mIU/L)": "Thyroid-Stimulating Hormone (mIU/L).",
    "AMH(ng/mL)": "Anti-Müllerian Hormone (ng/mL).",
    "PRL(ng/mL)": "Prolactin level (ng/mL).",
    "Vit D3 (ng/mL)": "Vitamin D3 concentration (ng/mL).",
    "PRG(ng/mL)": "Progesterone level (ng/mL).",
    "RBS(mg/dl)": "Random Blood Sugar test result (mg/dL).",
    "Weight gain(Y/N)": "Self-reported recent weight gain (1=Yes, 0=No).",
    "hair growth(Y/N)": "Excess facial/body hair growth / hirsutism symptom (1=Yes, 0=No).",
    "Skin darkening (Y/N)": "Skin darkening / acanthosis nigricans symptom (1=Yes, 0=No).",
    "Hair loss(Y/N)": "Scalp hair thinning or hair loss symptom (1=Yes, 0=No).",
    "Pimples(Y/N)": "Acne or pimples symptom (1=Yes, 0=No).",
    "Fast food (Y/N)": "Regular fast-food intake indicator (1=Yes, 0=No).",
    "Reg.Exercise(Y/N)": "Regular physical exercise indicator (1=Yes, 0=No).",
    "BP _Systolic (mmHg)": "Systolic blood pressure (mmHg).",
    "BP _Diastolic (mmHg)": "Diastolic blood pressure (mmHg).",
    "Follicle No. (L)": "Antral follicle count in left ovary (ultrasound).",
    "Follicle No. (R)": "Antral follicle count in right ovary (ultrasound).",
    "Avg. F size (L) (mm)": "Average follicle diameter in left ovary (mm).",
    "Avg. F size (R) (mm)": "Average follicle diameter in right ovary (mm).",
    "Endometrium (mm)": "Endometrial thickness on ultrasound (mm).",
    "PCOS (Y/N)": "Target label indicating PCOS status (1=PCOS-positive, 0=PCOS-negative).",
}

PLAIN_ENGLISH_LABELS = {
    "Follicle No. (R)": "Right Ovary Follicle Count",
    "Follicle No. (L)": "Left Ovary Follicle Count",
    "Skin darkening (Y/N)": "Skin Darkening (Acanthosis)",
    "hair growth(Y/N)": "Excess Hair Growth (Hirsutism)",
    "Weight gain(Y/N)": "Unexplained Weight Gain",
    "Cycle(R/I)": "Menstrual Cycle Irregularity",
    "AMH(ng/mL)": "AMH Hormone Level",
    "Fast food (Y/N)": "Frequent Fast Food Intake",
    "Pimples(Y/N)": "Acne / Pimples",
    "Hair loss(Y/N)": "Hair Thinning / Loss",
    "Cycle length(days)": "Menstrual Cycle Duration",
    "FSH/LH": "FSH / LH Hormone Ratio",
    "LH(mIU/mL)": "Luteinizing Hormone (LH)",
    "FSH(mIU/mL)": "Follicle-Stimulating Hormone (FSH)",
    "BMI": "Body Mass Index (BMI)",
    "Weight (Kg)": "Body Weight",
    "Age (yrs)": "Patient Age",
    "Waist:Hip Ratio": "Waist-to-Hip Ratio",
    "Endometrium (mm)": "Endometrial Thickness",
    "Reg.Exercise(Y/N)": "Regular Exercise",
}

MODEL_SELECTION_CRITERION = (
    "Best model is selected using a screening-oriented composite score: "
    "0.45 × F1-Score + 0.30 × ROC-AUC + 0.25 × Recall (with F1-Score and ROC-AUC as tie-breakers). "
    "Raw accuracy is intentionally NOT used as the primary criterion because the cohort is imbalanced "
    "(~32.7% PCOS-positive) and missed screenings (false negatives) are more costly in screening."
)

ACADEMIC_DISCLAIMER = (
    "Academic & Research Disclaimer: PCOS INSIGHT is an experimental machine learning screening "
    "and pattern-analysis system created strictly for academic research and educational demonstration. "
    "It is NOT a medically validated diagnostic tool and must NOT replace clinical evaluation, "
    "laboratory testing, or medical advice from a qualified healthcare professional."
)

DATASET_PROVENANCE_NOTE = (
    "Historical Clinical Cohort: PCOS_data_without_infertility.xlsx (Full_new worksheet, 541 patient records "
    "collected historically across clinical fertility/gynecology centers in Kerala, India; publicly shared "
    "research dataset by Prasoon Kottarathil). Records are historical and not newly collected."
)
