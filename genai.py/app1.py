import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split #training data and testing data
from sklearn.linear_model import LogisticRegression

# ---------- Website Background ----------
st.markdown("""
<style>
.stApp {
background: linear-gradient(-45deg, #667eea, #764ba2, #6dd5ed, #2193b0);
background-size: 400% 400%;
animation: gradient 10s ease infinite;
}

@keyframes gradient {
0% {background-position: 0% 50%;}
50% {background-position: 100% 50%;}
100% {background-position: 0% 50%;}
}

h1, h2, h3, p, label {
color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------- Title ----------
st.title("🎓 Student Dropout Prediction System")
st.write("This application predicts whether a student is likely to drop out based on their activity and marks.")

# ---------- Load Excel Data ----------
data = pd.read_excel("student_dropout_full_dataset.xlsx")

# ---------- Select Roll Number ----------
roll_number = st.selectbox("Select Student Roll Number", data["Roll Number"])

# ---------- Get Data of Selected Student ----------
student_data = data[data["Roll Number"] == roll_number]

login_freq = int(student_data["Login Frequency"].values[0])
assignment_percent = int(student_data["Assignment Submission Percentage"].values[0])
marks = int(student_data["Marks"].values[0])

# ---------- Display Student Information ----------
st.subheader("📊 Student Information")

st.write("Login Frequency :", login_freq)
st.write("Assignment Submission Percentage :", assignment_percent)
st.write("Marks :", marks)

# ---------- Prepare Data for Machine Learning ----------
X = data[["Login Frequency", "Assignment Submission Percentage", "Marks"]]
y = data["Dropout"].map({"No":0, "Yes":1})

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# ---------- Prediction Button ----------
if st.button("Predict Dropout Risk"):

    prediction = model.predict([[login_freq, assignment_percent, marks]])
    probability = model.predict_proba([[login_freq, assignment_percent, marks]])[0][1]

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠ This student has a HIGH risk of dropping out.")
        st.write("Dropout Probability :", round(probability*100,2), "%")
    else:
        st.success("🎉 This student has a LOW risk of dropping out.")
        st.balloons()
        st.write("Dropout Probability :", round(probability*100,2), "%")