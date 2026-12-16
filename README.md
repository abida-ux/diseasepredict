---
title: Disease Predictor
emoji: 📈
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 5.49.1
python_version: '3.12'
app_file: app.py
pinned: false
short_description: 'Predicts a likely disease from selected symptoms '
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

## Deploy on Render

This repository includes a Render Blueprint in `render.yaml`. Push or import the
project into a GitHub repository, connect that repository to Render, and create a
new Blueprint deployment. Render will install the packages in `requirements.txt`
and start the Gradio app on the port assigned by Render.

The free web service may spin down after inactivity, so its first request afterward
can take longer while the app starts.

## Experimental model training

The training command creates a separate candidate and leaves the original
`model.pkl` unchanged. Download `dataset.csv` from the
[Disease Symptom Prediction dataset on Kaggle](https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset)
and run:

```powershell
python train_candidate.py path\to\dataset.csv
```

The script removes duplicate disease/symptom rows, compares Bernoulli Naive Bayes,
logistic regression, and random forest using five-fold validation grouped by
symptom pattern, then saves a separate `model_candidate.joblib`. This helps avoid
the inflated scores caused by identical symptom rows appearing in both train and
test folds.

The dataset is licensed CC BY-SA 4.0. Attribute Pranay Patil and follow the
ShareAlike terms if redistributing adapted data or models. This dataset and model
are educational experiments, not clinically validated diagnostic tools.

To merge the candidate dataset into the existing model's coverage, run:

```powershell
python merge_candidate.py path\to\dataset.csv
```

This writes `model_merged.pkl` and `symptoms_merged.json`, which the app loads.
It preserves the original 761 disease classes, adds 17 distinct labels, and
extends the symptom vocabulary from 377 to 486 terms. Candidate-class support is
weighted to the base model's median class count; the resulting scores are
experimental and uncalibrated, not clinical probabilities.
