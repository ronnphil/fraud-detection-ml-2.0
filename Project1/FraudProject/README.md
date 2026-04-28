# Credit Card Fraud Detection System 🕵️‍♂️💳

## Project Overview
This project uses Machine Learning to detect fraudulent credit card transactions. Dealing with a highly imbalanced dataset (only 0.17% fraud), I engineered a Random Forest classifier that achieves **85% Recall** and **87% Precision**.

## Key Features    
* **Algorithm:** Random Forest Classifier (100 Trees)
* **Technique:** SMOTE (Synthetic Minority Over-sampling Technique) to handle class imbalance.
* **Performance:**
    * Recall: 0.85 (Caught 85% of fraud cases)
    * Precision: 0.87 (High accuracy in flagging)
    * F1-Score: 0.86

## Technologies Used
* Python
* Scikit-Learn
* Pandas
* Imbalanced-Learn (SMOTE)

## How to Run
1.  Install dependencies: `pip install -r requirements.txt`
2.  Run the training script: `python fraud_detection.py`