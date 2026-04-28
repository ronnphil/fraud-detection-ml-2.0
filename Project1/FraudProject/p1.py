# Six Features
# Transanction ID: A unique identifier for transaction
# Date and Time: When transcation occurs
# Customer ID: Each customer has unique ID
# Terminal ID: Identifier for specific device
# Transcation amount: Amount of each Transaction
# Fraud Label: A binary variable, with value 0 (valid) 1 (fradulent transaction)

# Pandas is excel but much better
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import joblib

# Load the book's simulated dataset
transactions_df = pd.read_csv("creditcard.csv")

# Spreadsheets in banks use PCA to hide columns that contain sensitive info
# to protect user privacy
print(transactions_df.head())

# returns count of each unique item in a column
print(transactions_df['Class'].value_counts())

# calculates average transcation value for fraudalent and valid transcations
print(transactions_df.groupby('Class')['Amount'].mean())

# MACHINE LEARNING FEATURE
# Average money is NOT enough to distinguish fraudelent activity

print('\n')
# 'X' is all the features but the Class
X = transactions_df.drop('Class',axis=1)
# 'y' is the target ('Class' column)
y = transactions_df['Class']

# print("Inputs shape:", X.shape) # rows # of transcations, 30 features
# print("Targets shape:", y.shape) # rows of transcations, no columns, single long list contaningg 0 ro 1

# X is the questions, Y is the answer key

# Split the data: 80% for training, 20% for testing
# random_state=42 ensures we get the same split every time (like a seed in Minecraft)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


print("--- ORIGINAL STATS ---")
print(f"Original Training Fraud Cases: {sum(y_train == 1)}")
print(f"Original Training Normal Cases: {sum(y_train == 0)}")


# ==========================================
# THE CHEAT CODE (SMOTE)
# ==========================================
print("\n--- APPLYING SMOTE... ---")
smote = SMOTE(random_state=42)

# This creates fake fraud examples so the piles are equal
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print(f"New Training Fraud Cases: {sum(y_train_resampled == 1)}")
print(f"New Training Normal Cases: {sum(y_train_resampled == 0)}")
# ==========================================

# model = DecisionTreeClassifier() # untrained

# model.fit(X_train,y_train) # fitting the model to the data
# print(model.score(X_test, y_test)) # predicts amount of valid transcations based on trained data 

# Ask the model to predict the answers for the test set
# y_predictions = model.predict(X_test)

# # Compare the predictions to the real answers
# print(confusion_matrix(y_test, y_predictions))
# # of Correct Transcations, # of false alarms (honest ppl)
# # of missed frauds, # of caught frauds

# Recall is the percentage of fraud the model CAUGHT. (So 77% Recall means we caught 77% of the bad guys. 100% would be perfect).
# Ability to catch the bad guys

# Precision is the percentage of the model tellign the truth about fraudelent transcations
# Accusing someone  

# 2. Create the "Forest" (100 trees is standard)
# n_jobs=-1 tells it to use all your computer's brain power (cores) to speed it up
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
                                  
# 3. Train the Forest
print("Training the Random Forest... (this might take a few seconds)")
rf_model.fit(X_train_resampled, y_train_resampled)

# 6. TEST IT (On the original, untouched exam)
y_predictions = rf_model.predict(X_test)

# 6. REPORT CARD
print("\n--- CONFUSION MATRIX ---")
print(confusion_matrix(y_test, y_predictions))

print("\n--- REPORT CARD ---")
print(classification_report(y_test, y_predictions))

# Save the model to a file
joblib.dump(rf_model, "fraud_detector_model.pkl")

print("\nSuccess! Model saved to 'fraud_detector_model.pkl'")