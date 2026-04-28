import joblib
import numpy as np
 o                                                                                                                                                                                           
# 1. Load saved AI model
model = joblib.load("fraud_detector_model.pkl")

print("Model loaded successfully!")

# 2. Simulate a BRAND NEW transaction
# Model expects 30 numbers (Time, V1...V28, Amount)
# New transaction (row) just came in:
new_transaction = [
    0.0,      # Time
    -1.359,   # V1
    -0.072,   # V2
    2.536,    # V3
    1.378,    # V4
    -0.338,   # V5
    0.462,    # V6
    0.239,    # V7
    0.098,    # V8
    0.363,    # V9
    0.090,    # V10
    -0.551,   # V11
    -0.617,   # V12
    -0.991,   # V13
    -0.311,   # V14
    1.468,    # V15
    -0.470,   # V16
    0.207,    # V17
    0.025,    # V18
    0.403,    # V19
    0.251,    # V20
    -0.018,   # V21
    0.277,    # V22
    -0.110,   # V23
    0.066,    # V24
    0.128,    # V25
    -0.189,   # V26
    0.133,    # V27
    -0.021,   # V28
    149.62    # Amount
]

# We have to reshape it so it looks like a single row of data
# (The model expects a list of lists)
features = np.array(new_transaction).reshape(1, -1)

# 3. Ask the model for a prediction
prediction = model.predict(features)

if prediction[0] == 0:
    print("✅ Result: Normal Transaction")
else:
    print("🚨 Result: FRAUD DETECTED!")