# 🛡️ Real-Time Credit Card Fraud Detection System

**🚀 Live Interactive Dashboard:** [Launch Streamlit Command Center](https://realtime-fraud-detection-znnw4tphjywyuzak8sxl8.streamlit.app/)

An end-to-end Fintech & Machine Learning system that detects fraudulent credit card transactions under extreme class imbalance (**0.172% fraud rate**), combining **SQL behavioral window features**, **Cost-Sensitive XGBoost**, **Isolation Forest anomaly detection**, **SHAP explainability**, and a **FastAPI + Streamlit** deployment stack.

---

## 🏗️ End-to-End Architecture

1. **SQL Behavioral Feature Store (`DuckDB`):**
   * Engineered rolling account velocity (`tx_count_1h`, `tx_count_24h`), inter-transaction time deltas (`sec_since_last_tx`), and rolling spend deviation ratios (`amount_to_avg_ratio`) using SQL window functions (`LAG`, `RANGE BETWEEN`, `ROWS BETWEEN`).
   * Enforced strict chronological splitting (first 80% past transactions for training, last 20% future transactions for out-of-time validation) to eliminate temporal leakage.
2. **Imbalanced Learning & Cost-Sensitive Modeling:**
   * Benchmarked **Baseline XGBoost**, **SMOTE + XGBoost**, **Cost-Sensitive Weighted XGBoost**, and a **Hybrid XGBoost + Isolation Forest** ensemble using **PR-AUC** and **Recall @ 0.5% FPR**.
   * Swept probability cutoffs against asymmetric banking economics (full fraud chargeback loss vs. €10 manual/OTP review cost) to select the profit-maximizing decision threshold.
3. **Production FastAPI Microservice & Interactive Dashboard:**
   * **`app/api.py`:** Sub-50ms `POST /predict` REST endpoint with Pydantic validation, tiered risk actions (`APPROVE`, `STEP_UP_OTP`, `BLOCK`), and top-3 **SHAP** reason codes.
   * **`streamlit_app.py`:** Interactive fraud command center for live transaction simulation and SHAP waterfall inspection.

---

## 📊 Out-of-Time Test Results (56,962 Future Transactions)

| Model Strategy | PR-AUC (Avg Precision) | ROC-AUC | Recall @ 0.5% FPR |
| :--- | :---: | :---: | :---: |
| Baseline XGBoost (Unweighted) | 0.7901 | 0.9839 | 81.3% |
| SMOTE + XGBoost Pipeline | 0.7829 | 0.9809 | 81.3% |
| **Cost-Sensitive XGBoost (Winner)** | **0.8008** | **0.9858** | **85.3%** |
| Hybrid (XGBoost + Isolation Forest) | 0.7818 | 0.9671 | 80.0% |

---

## 🚀 Quickstart

### Run FastAPI Scoring Server
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
