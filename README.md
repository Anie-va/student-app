# Student Grade Predictor (ANN + Flask)
Predicts the final grade G3 (0-20) with a neural network (64-32-1) trained on the
[UCI Student Performance data](https://archive.ics.uci.edu/dataset/320/student+performance), Portuguese course (CC BY 4.0).

## Run
Put student-por.csv in this folder, then (Python 3.10-3.14):

    pip install tensorflow flask scikit-learn pandas joblib
    python train.py
    python app.py        # open http://localhost:7860

## Use
Fill in all 32 fields and press Predict.

## Deploy
Push to GitHub, then create a Docker web service on Render from the repository.
