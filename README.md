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
