# 🛡️ FraudShield AI

A machine-learning system that detects fraudulent financial transactions and serves them through a role-based monitoring dashboard (Admin / Sender / Receiver).

> **Course:** Machine Learning (AI-3202) - Complex Computing Activity
> **Department:** BS Artificial Intelligence, Dawood University of Engineering & Technology, Karachi
> **Instructor:** Engr. Hamza Farooqui

## Team

| Name | Roll No. |
|---|---|
| Muhammad Anus | 24F-AI-077 |
| Muhammad Sufyan Akhter | 24F-AI-101 |
| Syed Ammar Shah | 24F-AI-066 |
| Rana Faraz Ahmed | 24F-AI-92 |

---

## 1. Problem

Fraud is extremely rare compared with normal activity, so accuracy alone is misleading. In the dataset used here only **0.13 %** of transactions are fraudulent (8,213 of 6,362,620). The goal is to catch as much fraud as possible while keeping false alarms low.

## 2. Dataset

- **PaySim** - *Synthetic Financial Datasets For Fraud Detection* (Kaggle).
- 6,362,620 transactions, 8,213 fraudulent, no missing values.
- The file (`AIML Dataset.csv`, ~471 MB) is **not included in this repository** because of GitHub's file-size limit. Download it from Kaggle and place it next to the notebook to re-run the training.
- `sample_transactions.csv` is a small sample for trying the batch-upload feature of the dashboard.

## 3. Lab concepts integrated

| Lab | Concept | Where it is used |
|---|---|---|
| Lab 1 | Data preprocessing | Dropping ID columns, one-hot encoding of `type`, feature scaling, train/test split |
| Lab 3 | Logistic Regression | Baseline classifier |
| Lab 5 | Random Forest | Final classifier |


## 4. Method

```
PaySim CSV
   │
   ▼
Cleaning ─► Feature engineering ─► Preprocessing (StandardScaler + OneHotEncoder)
                │                                   │
                │  balanceDiffOrig                  ▼
                │  balanceDiffDest        Logistic Regression  /  Random Forest
                                                    │
                                                    ▼
                                      fraud_detection_pipeline.pkl
                                                    │
                                                    ▼
                                  Streamlit dashboard (risk tiers + review queue)
```

**Engineered features**

- `balanceDiffOrig = oldbalanceOrg - newbalanceOrig`
- `balanceDiffDest = newbalanceDest - oldbalanceDest`

These expose the mismatch between the money that left the sender and the money that arrived at the receiver, which is a strong fraud signal. They are part of the model's input columns in the final pipeline.

**Class imbalance** is handled with `class_weight='balanced'`.

## 5. Results

Hold-out test set: **1,908,786** transactions (**2,464** fraudulent), random stratified 70/30 split.

| Model | Fraud precision | Fraud recall | Fraud F1 | Frauds caught | Frauds missed | False alarms |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.02 | 0.94 | 0.04 | 2,314 | 150 | 100,343 |
| **Random Forest** | **0.88** | **0.89** | **0.89** | **2,200** | **264** | **302** |

Logistic Regression catches most fraud but raises about 44 false alarms for every real fraud, which makes it unusable in practice. Random Forest gives the better balance and is used in the dashboard.

## 6. Dashboard

Built with Streamlit. Risk tiers are derived from the predicted fraud probability:

| Probability | Risk | Action |
|---|---|---|
| < 25 % | LOW | Completed |
| 25 % - 70 % | MEDIUM | Pending review by an analyst |
| ≥ 70 % | HIGH | Blocked |

Features:

- **Sender portal** - send money with real-time risk scoring.
- **Receiver portal** - live balance and incoming activity.
- **Admin console** - live monitor, alerts, approve/reject queue, batch CSV analysis with downloadable report, and model-performance tab.

## 7. Setup and run

```bash
# 1. (optional) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. start the dashboard
streamlit run app.py
```

`app.py` and `fraud_detection_pipeline.pkl` must be in the same folder.

**Demo accounts** (for demonstration only - not real credentials)

| Role | Username | Password |
|---|---|---|
| Admin | `admin` | `admin123` |
| Sender | `sender` | `sender123` |
| Receiver | `receiver` | `receiver123` |

## 8. Repository contents

| File | Description |
|---|---|
| `FraudShield_AI.ipynb` | EDA, feature engineering, model training and evaluation |
| `app.py` | Streamlit dashboard |
| `fraud_detection_pipeline.pkl` | Trained Random Forest pipeline (preprocessing + model) |
| `sample_transactions.csv` | Small sample for the batch-upload feature |
| `requirements.txt` | Python dependencies |

## 9. Limitations

- **Random split.** The train/test split is random and stratified, not chronological, so the reported scores may be slightly optimistic compared with a real future-data setting.
- **Synthetic data.** PaySim is simulated. In it, fraudulent transfers almost always leave the destination balance unchanged, and the model has learned to rely on this pattern. Real-world data may not behave the same way.
- **Risk thresholds** (25 % and 70 %) are policy values chosen for the demo, not tuned on a validation set.
- **Demo only.** The dashboard uses in-memory simulated accounts and hard-coded demo logins.
