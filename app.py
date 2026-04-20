import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from flask import Flask, request, jsonify, render_template_string
import numpy as np, pandas as pd, pickle
from tensorflow.keras.models import load_model

app = Flask(__name__)

model           = load_model("loan_model.keras")
scaler          = pickle.load(open("scaler.pkl","rb"))
FEATURE_COLUMNS = pickle.load(open("feature_columns.pkl","rb"))

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <title>Loan Default Predictor</title>
  <style>
    body{font-family:Segoe UI,sans-serif;background:#f0f4f8;margin:0}
    header{background:#2b6cb0;color:#fff;padding:1rem 2rem}
    .wrap{max-width:780px;margin:2rem auto;background:#fff;border-radius:10px;
          box-shadow:0 2px 12px rgba(0,0,0,.1);padding:2rem}
    .grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
    label{display:block;font-size:.85rem;font-weight:600;margin-bottom:.25rem}
    input,select{width:100%;padding:.5rem .7rem;border:1px solid #cbd5e0;border-radius:6px}
    button{margin-top:1.5rem;width:100%;padding:.75rem;background:#2b6cb0;
           color:#fff;border:none;border-radius:8px;font-size:1rem;cursor:pointer}
    #result{margin-top:1.5rem;padding:1rem;border-radius:8px;font-weight:600;display:none}
    .bad{background:#fff5f5;color:#c53030;border:1px solid #fc8181}
    .good{background:#f0fff4;color:#276749;border:1px solid #68d391}
  </style>
</head>
<body>
<header><h1>Loan Default Predictor</h1></header>
<div class="wrap">
  <div class="grid">
    <div><label>Age</label><input type="number" id="Age" value="35"/></div>
    <div><label>Income</label><input type="number" id="Income" value="60000"/></div>
    <div><label>Loan Amount</label><input type="number" id="LoanAmount" value="15000"/></div>
    <div><label>Credit Score</label><input type="number" id="CreditScore" value="680"/></div>
    <div><label>Months Employed</label><input type="number" id="MonthsEmployed" value="36"/></div>
    <div><label>Num Credit Lines</label><input type="number" id="NumCreditLines" value="3"/></div>
    <div><label>Interest Rate</label><input type="number" step="0.01" id="InterestRate" value="7.5"/></div>
    <div><label>Loan Term (months)</label><input type="number" id="LoanTerm" value="36"/></div>
    <div><label>DTI Ratio</label><input type="number" step="0.01" id="DTIRatio" value="0.35"/></div>
    <div><label>Has Mortgage</label>
      <select id="HasMortgage"><option value="1">Yes</option><option value="0">No</option></select></div>
    <div><label>Has Dependents</label>
      <select id="HasDependents"><option value="0">No</option><option value="1">Yes</option></select></div>
    <div><label>Has Co-Signer</label>
      <select id="HasCoSigner"><option value="0">No</option><option value="1">Yes</option></select></div>
    <div><label>Education</label>
      <select id="Education"><option>Bachelor's</option><option>Master's</option>
        <option>PhD</option><option>High School</option></select></div>
    <div><label>Employment Type</label>
      <select id="EmploymentType"><option>Full-time</option><option>Part-time</option>
        <option>Self-employed</option><option>Unemployed</option></select></div>
    <div><label>Marital Status</label>
      <select id="MaritalStatus"><option>Single</option><option>Married</option>
        <option>Divorced</option></select></div>
    <div><label>Loan Purpose</label>
      <select id="LoanPurpose"><option>Auto</option><option>Business</option>
        <option>Education</option><option>Home</option><option>Other</option></select></div>
  </div>
  <button onclick="predict()">Predict Default Risk</button>
  <div id="result"></div>
</div>
<script>
async function predict(){
  const d={
    Age:+document.getElementById("Age").value,
    Income:+document.getElementById("Income").value,
    LoanAmount:+document.getElementById("LoanAmount").value,
    CreditScore:+document.getElementById("CreditScore").value,
    MonthsEmployed:+document.getElementById("MonthsEmployed").value,
    NumCreditLines:+document.getElementById("NumCreditLines").value,
    InterestRate:+document.getElementById("InterestRate").value,
    LoanTerm:+document.getElementById("LoanTerm").value,
    DTIRatio:+document.getElementById("DTIRatio").value,
    HasMortgage:+document.getElementById("HasMortgage").value,
    HasDependents:+document.getElementById("HasDependents").value,
    HasCoSigner:+document.getElementById("HasCoSigner").value,
    Education:document.getElementById("Education").value,
    EmploymentType:document.getElementById("EmploymentType").value,
    MaritalStatus:document.getElementById("MaritalStatus").value,
    LoanPurpose:document.getElementById("LoanPurpose").value
  };
  const r=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(d)});
  const j=await r.json();
  const b=document.getElementById("result");
  b.style.display="block";
  if(j.error){b.className="bad";b.textContent="Error: "+j.error;}
  else{
    const p=(j.default_probability*100).toFixed(1);
    if(j.prediction===1){b.className="bad";b.textContent="HIGH RISK — Default Probability: "+p+"%";}
    else{b.className="good";b.textContent="LOW RISK — Default Probability: "+p+"%";}
  }
}
</script>
</body></html>
"""


def build_feature_row(data):
    categorical_multi = ["Education","EmploymentType","MaritalStatus","LoanPurpose"]
    row = {
        "Age":data["Age"],"Income":data["Income"],"LoanAmount":data["LoanAmount"],
        "CreditScore":data["CreditScore"],"MonthsEmployed":data["MonthsEmployed"],
        "NumCreditLines":data["NumCreditLines"],"InterestRate":data["InterestRate"],
        "LoanTerm":data["LoanTerm"],"DTIRatio":data["DTIRatio"],
        "HasMortgage":int(data["HasMortgage"]),"HasDependents":int(data["HasDependents"]),
        "HasCoSigner":int(data["HasCoSigner"]),"Education":data["Education"],
        "EmploymentType":data["EmploymentType"],"MaritalStatus":data["MaritalStatus"],
        "LoanPurpose":data["LoanPurpose"],
    }
    df = pd.DataFrame([row])
    df = pd.get_dummies(df, columns=categorical_multi, drop_first=True)
    df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    return df


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        df   = build_feature_row(data)
        X    = scaler.transform(df.values)
        prob = float(model.predict(X, verbose=0)[0][0])
        pred = int(prob >= 0.5)
        return jsonify({"prediction":pred,
                        "default_probability":round(prob,4),
                        "label":"Default" if pred==1 else "No Default"})
    except Exception as e:
        return jsonify({"error":str(e)}), 400


@app.route("/health")
def health():
    return jsonify({"status":"ok"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
