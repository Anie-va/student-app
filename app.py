import os
import joblib
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request

app = Flask(__name__)
model = tf.keras.models.load_model("model.keras")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

def num(label, low, high):
    return (label, low, high)

def pick(label, *options):
    return (label, dict(o.split(":", 1) for o in options))

def yesno(label):
    return pick(label, "no:No", "yes:Yes")

def scale(label):
    return num(label + " (1 = very low, 5 = very high)", 1, 5)

jobs = ("at_home:At home", "health:Health", "other:Other", "services:Services", "teacher:Teacher")
edu = " (0 = none, 4 = higher)"

FIELDS = {
    "school": pick("School", "GP:Gabriel Pereira", "MS:Mousinho da Silveira"),
    "sex": pick("Sex", "F:Female", "M:Male"),
    "age": num("Age", 15, 22),
    "address": pick("Home address", "U:Urban", "R:Rural"),
    "famsize": pick("Family size", "LE3:3 or fewer", "GT3:More than 3"),
    "Pstatus": pick("Parents", "T:Living together", "A:Apart"),
    "Medu": num("Mother's education" + edu, 0, 4),
    "Fedu": num("Father's education" + edu, 0, 4),
    "Mjob": pick("Mother's job", *jobs),
    "Fjob": pick("Father's job", *jobs),
    "reason": pick("Reason for school", "course:Course", "home:Near home", "reputation:Reputation", "other:Other"),
    "guardian": pick("Guardian", "mother:Mother", "father:Father", "other:Other"),
    "traveltime": num("Travel time (1 = under 15 min, 4 = over 1 h)", 1, 4),
    "studytime": num("Weekly study time (1 = under 2 h, 4 = over 10 h)", 1, 4),
    "failures": num("Past class failures", 0, 3),
    "schoolsup": yesno("Extra school support"),
    "famsup": yesno("Family support"),
    "paid": yesno("Extra paid classes"),
    "activities": yesno("Extracurricular activities"),
    "nursery": yesno("Attended nursery"),
    "higher": yesno("Wants higher education"),
    "internet": yesno("Internet at home"),
    "romantic": yesno("In a relationship"),
    "famrel": scale("Family relationships"),
    "freetime": scale("Free time"),
    "goout": scale("Going out"),
    "Dalc": scale("Workday alcohol use"),
    "Walc": scale("Weekend alcohol use"),
    "health": scale("Health"),
    "absences": num("Absences", 0, 93),
    "G1": num("First period grade", 0, 20),
    "G2": num("Second period grade", 0, 20),
}

def validate(form):
    values, errors = {}, []
    for name, spec in FIELDS.items():
        raw = form.get(name, "").strip()
        if len(spec) == 2:
            if raw not in spec[1]:
                errors.append(f"{spec[0]}: choose one of the options.")
            values[name] = raw
            continue
        try:
            v = float(raw)
        except ValueError:
            errors.append(f"{spec[0]}: enter a valid number.")
            continue
        if not (spec[1] <= v <= spec[2] and v.is_integer()):
            errors.append(f"{spec[0]}: enter a whole number from {spec[1]} to {spec[2]}.")
        values[name] = v
    return values, errors

def preprocess(values):
    row = []
    for col in columns:  # same column order as training
        if col in values:
            row.append(values[col])
        else:  # one-hot column such as Mjob_health
            name, category = col.split("_", 1)
            row.append(int(values[name] == category))
    return scaler.transform(np.array([row], dtype=float))

@app.route("/")
def home():
    return render_template("index.html", fields=FIELDS, errors=[], form={})

@app.route("/predict", methods=["POST"])
def predict():
    values, errors = validate(request.form)
    if errors:
        return render_template("index.html", fields=FIELDS, errors=errors, form=request.form), 400
    grade = float(model.predict(preprocess(values), verbose=0)[0][0])
    return render_template("result.html", grade=round(min(max(grade, 0), 20), 1))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
