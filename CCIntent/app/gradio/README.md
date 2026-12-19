---
title: Bangla Customer Care Intent Classification
emoji: 📞
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Bangla telecom/mobile-banking intent demo + test collection
---

# Bangla Customer Care Intent Classification: routing prototype

Classifies a Bangla telecom or mobile-banking message into six intents
(`mobile_money`, `bank_service`, `telecom_sim_pack`, `security_otp`,
`complaint_helpline`, `generic_dialogue`) with the two models from our paper:

* a character n-gram TF-IDF + Linear SVM, rebuilt at start-up from `data/train_v2.csv`
  (the frozen leak-free training split, personal-data spans masked);
* the fine-tuned XLM-R base from the transformer notebook (`notebooks/02_transformers.ipynb`), loaded from the Hub.

Tabs:

* **Classify**: one message, both models side by side, each with a percentage for all six intents.
  XLM-R shows temperature-scaled probabilities; the SVM shows the softmax of its six scores (relative, not calibrated).
* **Train & Test**: train the SVM on the 1,878 training sentences (`data/train_v2.csv`) with chosen settings,
  test it on the 406 test sentences (`data/test_v2.csv`), and compare it with XLM-R on the same sentences.
  Default settings reproduce the paper: SVM 90.23 macro-F1; XLM-R 83.90 on this masked public copy (87.15 on the original text).
* **Write a test message**: collects new, human-written messages, each with the writer's intended label,
  for an external test set. Predictions appear only after saving.

Run locally: `pip install -r requirements.txt`, then
`HF_MODEL_REPO=<hf-username>/banglabert-bn-customer-care-intent python app.py`
(without `HF_MODEL_REPO` the app runs with the SVM only).
The app always opens in the light theme used in the paper; set `THEME_MODE=system` to follow the system.

Training data: Paul & Fuji (2026), *Bengali Telecom Customer Care Synthetic Speech Dataset*,
CC-BY-4.0 (text only, relabelled by the authors).
