"""Bangla Customer Care Intent Classification: demo, train-and-test, and test-data collection app.

Tab 1 "Classify": one message, both models side by side, each with a percentage for all six intents.
Tab 2 "Train & Test": train the character n-gram SVM on the training split with chosen settings,
      test it on the 406 test sentences, and compare it with the fine-tuned XLM-R on the same sentences.
Tab 3 "Write a test message": collect new, human-written messages (with the writer's intended label).
Tab 4 "About".

Settings (environment variables):
  HF_MODEL_REPO  Hugging Face repo id of the fine-tuned model, e.g. "<hf-username>/banglabert-bn-customer-care-intent" (pushed by notebooks/02_transformers.ipynb)
  SHOW_COLLECT   "1" shows the collection tab (default: shown locally and in Colab, hidden on a Hugging Face Space)
  COLLECT_DIR    folder where collected messages are written, e.g. a Google Drive folder in Colab
  THEME_MODE     "light" (default) always opens the white theme used in the paper; "system" follows the OS
  SHARE          "1" = create a free public gradio.live link (use in Colab or on a laptop)
  DATASET_REPO + HF_TOKEN  optional: also sync collected messages to a private Hugging Face dataset
Run free:  python app.py   (or the Colab notebook G14_Demo_App_Colab.ipynb)
"""
import html, json, os, re, random, threading, unicodedata, uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

from scenarios import LABELS, LABEL_GUIDE, SCENARIOS

HERE = Path(__file__).parent
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "").strip()
ON_SPACE = bool(os.environ.get("SPACE_ID"))   # set automatically by Hugging Face Spaces
# Collection is finished; on a Space (whose disk is wiped on restart) the collection tab is hidden unless asked for.
SHOW_COLLECT = os.environ.get("SHOW_COLLECT", "0" if ON_SPACE else "1") == "1"
DATASET_REPO = os.environ.get("DATASET_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN")
TEMPERATURE = 1.50        # fitted on validation in the final notebook (ECE 8.70% -> 7.73%)
HUMAN_REVIEW_BELOW = 0.60  # the notebook's routing rule: lower confidence goes to a human agent
NEAR_COPY = 0.90           # same threshold as the paper's leakage audit

# ---------------- text handling (identical to the paper) ----------------
TOKEN_RE = re.compile(r"[ঀ-৿]+|[A-Za-z]+|[০-৯0-9]+")
def nfc(s): return unicodedata.normalize("NFC", str(s))
def clean(s): return re.sub(r"\s+", " ", nfc(s)).strip()
def svm_text(s): return " ".join(TOKEN_RE.findall(clean(s)))   # preprocessing setting A

DIGITS = r"[0-9০-৯]"
def mask_private(s):
    """Mask phone/account-like numbers before anything is stored."""
    s = re.sub(rf"(?:\+?88)?0?1[3-9]{DIGITS}{{8}}|(?:\+?৮৮)?০?১[৩-৯]{DIGITS}{{8}}", "<PHONE>", s)
    return re.sub(rf"{DIGITS}{{6,}}", "<NUM>", s)

def script_of(s):
    bn = len(re.findall(r"[ঀ-৿]", s)); lat = len(re.findall(r"[A-Za-z]", s))
    if bn and lat: return "mixed"
    return "bangla" if bn else ("latin" if lat else "other")

# ---------------- data: the frozen leak-free split (public copy, names and long numbers masked) ----------------
train = pd.read_csv(HERE / "data" / "train_v2.csv")
test = pd.read_csv(HERE / "data" / "test_v2.csv")

# ---------------- classical model: char n-gram TF-IDF + Linear SVM (the paper's selected model) ----------------
DEFAULT_SVM = dict(C=0.5, class_weight="balanced", ngram="2-5")

def train_svm(C=0.5, class_weight="balanced", ngram="2-5"):
    lo, hi = map(int, ngram.split("-"))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(lo, hi), sublinear_tf=True, lowercase=False)
    svm = LinearSVC(C=float(C), class_weight=(None if class_weight == "none" else class_weight),
                    random_state=42, max_iter=20000).fit(vec.fit_transform(train.text.map(svm_text)), train.label)
    return vec, svm

SVM_VEC, SVM = train_svm(**DEFAULT_SVM)

def svm_percent(s, vec=None, svm=None):
    """An SVM gives scores, not probabilities: softmax of its six decision scores, shown as relative %."""
    vec, svm = vec or SVM_VEC, svm or SVM
    z = svm.decision_function(vec.transform([svm_text(s)]))[0]
    p = np.exp(z - z.max()); p /= p.sum()
    return {lab: float(v) for lab, v in zip(svm.classes_, p)}

# novelty: nearest training sentence by char 3-5 TF-IDF cosine (the paper's leakage-audit measure)
SIM_VEC = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(train.text.map(clean))
SIM_TRAIN = SIM_VEC.transform(train.text.map(clean))

def novelty(s):
    sims = cosine_similarity(SIM_VEC.transform([clean(s)]), SIM_TRAIN)[0]
    i = int(sims.argmax()); return float(sims[i]), train.text.iloc[i], train.label.iloc[i]

# ---------------- transformer: fine-tuned XLM-R from the Hub (optional) ----------------
XLMR, XLMR_TOK, XLMR_STATUS = None, None, "not configured (set HF_MODEL_REPO)"
if HF_MODEL_REPO:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        kw = dict(subfolder="model", token=HF_TOKEN)
        XLMR_TOK = AutoTokenizer.from_pretrained(HF_MODEL_REPO, **kw)
        XLMR = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_REPO, **kw).eval()
        XLMR_STATUS = f"loaded from {HF_MODEL_REPO}"
    except Exception as e:  # keep the app usable with the classical model alone
        XLMR, XLMR_STATUS = None, f"failed to load: {type(e).__name__}: {e}"[:300]

def xlmr_probs_batch(texts, bs=32):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = XLMR_TOK([clean(t) for t in texts[i:i + bs]], truncation=True, max_length=64, padding=True, return_tensors="pt")
            p = torch.softmax(XLMR(**enc).logits.float() / TEMPERATURE, -1).numpy()
            out += [{XLMR.config.id2label[j]: float(r[j]) for j in range(len(r))} for r in p]
    return out

def xlmr_probs(s):
    return None if XLMR is None else xlmr_probs_batch([s])[0]

def predict_all(s):
    svm_p = svm_percent(s)
    svm_label = max(svm_p, key=svm_p.get)
    probs = xlmr_probs(s)
    sim, near_text, near_label = novelty(s)
    return svm_label, probs, sim, near_text, near_label

# ---------------- storage of collected messages ----------------
LOCAL_DIR = Path(os.environ.get("COLLECT_DIR", HERE / "collected")); LOCAL_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOCAL_DIR / f"messages_{uuid.uuid4().hex[:8]}.jsonl"
LOCK, SCHEDULER = threading.Lock(), None
STORAGE = (f"folder {LOCAL_DIR}" if os.environ.get("COLLECT_DIR")
           else "local folder only (lost when the app's machine restarts; set COLLECT_DIR)")
if DATASET_REPO and HF_TOKEN:
    try:
        from huggingface_hub import CommitScheduler
        SCHEDULER = CommitScheduler(repo_id=DATASET_REPO, repo_type="dataset", folder_path=LOCAL_DIR,
                                    path_in_repo="data", every=2, private=True, token=HF_TOKEN)
        LOCK, STORAGE = SCHEDULER.lock, f"private dataset {DATASET_REPO} (synced every 2 min)"
    except Exception as e:
        STORAGE = f"local only; dataset sync failed: {type(e).__name__}"

def save_record(rec):
    with LOCK:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

# ---------------- UI callbacks ----------------
NAMES = {"mobile_money": "Mobile money", "bank_service": "Bank service", "telecom_sim_pack": "SIM & packages",
         "security_otp": "Security & OTP", "complaint_helpline": "Complaint & helpline", "generic_dialogue": "General talk"}
HINTS = {"mobile_money": "bKash, Nagad, Rocket: send money, cash in/out, wrong number",
         "bank_service": "Bank account, card, ATM, loan, DPS, cheque",
         "telecom_sim_pack": "Recharge, internet or minute pack, SIM, network",
         "security_otp": "OTP, PIN, password, locked account, fraud",
         "complaint_helpline": "Complaint, ticket, helpline, call back",
         "generic_dialogue": "Greeting, thanks, please wait, no specific service"}
esc = html.escape

def bars_html(p):
    rows = "".join(
        f'<div class="bar-row"><span class="bar-name">{NAMES[k]}</span>'
        f'<span class="bar-track"><span class="bar-fill" style="width:{v*100:.1f}%"></span></span>'
        f'<span class="bar-val">{v:.0%}</span></div>'
        for k, v in sorted(p.items(), key=lambda kv: -kv[1]))
    return f'<div class="bars">{rows}</div>'

def model_card(title, sub, p, note):
    top = max(p, key=p.get)
    return (f'<div class="mcard"><div class="mhead"><div><div class="mtitle">{title}</div><div class="msub">{sub}</div></div></div>'
            f'<div class="answer">{NAMES[top]}<span class="pct">{p[top]:.0%}</span></div>'
            f'<div class="hint">{HINTS[top]}</div>{bars_html(p)}<div class="mnote">{note}</div></div>')

EMPTY = '<div class="empty">Type a message above, or pick an example, then press <b>Classify</b>. The two models will answer here side by side.</div>'

def classify(text):
    text = (text or "").strip()
    if len(text) < 3: return EMPTY
    svm_p = svm_percent(text); svm_top = max(svm_p, key=svm_p.get)
    probs = xlmr_probs(text)
    sim, near_text, near_label = novelty(text)
    svm_card = model_card("ML model", "Character n-gram SVM", svm_p,
                          "Relative score: how strongly the SVM prefers each intent (an SVM gives scores, not probabilities).")
    if probs:
        top = max(probs, key=probs.get); conf = probs[top]
        xl_card = model_card("Transformer", "Fine-tuned XLM-R", probs, "Probability of each intent (temperature-scaled).")
        if top == svm_top:
            verdict = f'<div class="verdict ok">Both models say <b>{NAMES[top]}</b>.</div>'
        else:
            verdict = (f'<div class="verdict warn">The models disagree: ML model says <b>{NAMES[svm_top]}</b>, '
                       f'transformer says <b>{NAMES[top]}</b>.</div>')
        action = (f"Transformer is only {conf:.0%} sure, so this message would go to a <b>human agent</b>."
                  if conf < HUMAN_REVIEW_BELOW else f"Transformer is {conf:.0%} sure, so this message would go to the <b>{NAMES[top]}</b> team.")
    else:
        xl_card = f'<div class="mcard"><div class="mtitle">Transformer</div><div class="msub">{esc(XLMR_STATUS)}</div></div>'
        verdict = f'<div class="verdict ok">ML model says <b>{NAMES[svm_top]}</b>.</div>'
        action = "The transformer is not loaded, so only the ML model answered."
    novel = ("This wording is very close to a training sentence." if sim >= NEAR_COPY
             else "This is new wording: no training sentence is a near-copy of it.")
    return (verdict + f'<div class="cards">{svm_card}{xl_card}</div>'
            f'<div class="foot"><p>{action}</p><p>{novel} Closest training sentence '
            f'(similarity {sim:.2f}, {NAMES[near_label]}): <span class="bn">{esc(near_text)}</span></p></div>')

XLMR_TEST = None  # XLM-R predictions on the test split, computed once on first use

def _cm_frame(y, pred, labels):
    cm = confusion_matrix(y, pred, labels=labels)
    return pd.DataFrame(cm, index=[f"True: {NAMES[l]}" for l in labels], columns=[NAMES[l] for l in labels]).reset_index(names="")

def score_card(title, sub, f1, acc, best):
    return (f'<div class="scard{" best" if best else ""}"><div class="mtitle">{title}</div><div class="msub">{sub}</div>'
            f'<div class="big">{f1:.2f}<span>macro-F1 %</span></div>'
            f'<div class="bar-track wide"><span class="bar-fill" style="width:{f1:.1f}%"></span></div>'
            f'<div class="mnote">Accuracy {acc:.2f}%</div></div>')

def train_and_test(C, class_weight, ngram, progress=gr.Progress()):
    global XLMR_TEST
    progress(0.05, desc="Training the ML model on 1,878 sentences")
    t0 = datetime.now()
    vec, svm = train_svm(C, class_weight, ngram)
    secs = (datetime.now() - t0).total_seconds()
    progress(0.35, desc="Testing on 406 sentences")
    y = test.label.tolist(); labels = LABELS
    svm_pred = svm.predict(vec.transform(test.text.map(svm_text)))
    s_f1, s_acc = f1_score(y, svm_pred, average="macro") * 100, accuracy_score(y, svm_pred) * 100
    xl_pred = None
    if XLMR is not None:
        if XLMR_TEST is None:
            progress(0.45, desc="Testing the transformer (first time only, about 1 minute on CPU)")
            XLMR_TEST = [max(p, key=p.get) for p in xlmr_probs_batch(test.text.tolist())]
        xl_pred = XLMR_TEST
    progress(0.9, desc="Preparing results")
    cards = score_card("ML model", f"Character {ngram} SVM, C={C}, {class_weight}", s_f1, s_acc, True)
    if xl_pred is not None:
        x_f1, x_acc = f1_score(y, xl_pred, average="macro") * 100, accuracy_score(y, xl_pred) * 100
        cards = (score_card("ML model", f"Character {ngram} SVM, C={C}, {class_weight}", s_f1, s_acc, s_f1 >= x_f1)
                 + score_card("Transformer", "Fine-tuned XLM-R (seed 42)", x_f1, x_acc, x_f1 > s_f1))
    board = (f'<div class="steps-done">Trained on <b>{len(train):,}</b> sentences in {secs:.1f} s, '
             f'tested on <b>{len(test):,}</b> sentences it has never seen (no shared sentence template).</div>'
             f'<div class="cards">{cards}</div>'
             '<div class="foot"><p>Macro-F1 is the average F1 over the six intents, so every intent counts equally. '
             'With the default settings the ML model gives the paper\'s 90.23. This app uses the public copy of the data, '
             'with names and long numbers masked; there the transformer scores 83.90, and 87.15 on the original text.</p></div>')
    sp, sr, sf, ss = precision_recall_fscore_support(y, svm_pred, labels=labels, zero_division=0)
    per = pd.DataFrame({"Intent": [NAMES[l] for l in labels], "Test sentences": ss, "ML model F1 (%)": (sf * 100).round(1)})
    if xl_pred is not None:
        _, _, xf, _ = precision_recall_fscore_support(y, xl_pred, labels=labels, zero_division=0)
        per["Transformer F1 (%)"] = (xf * 100).round(1)
    per["ML precision (%)"] = (sp * 100).round(1); per["ML recall (%)"] = (sr * 100).round(1)
    counts = (train.label.value_counts().reindex(labels).rename("Training").to_frame()
              .join(test.label.value_counts().reindex(labels).rename("Test")).reset_index(names="Intent"))
    counts["Intent"] = counts["Intent"].map(NAMES)
    return (board, per, _cm_frame(y, svm_pred, labels),
            (_cm_frame(y, xl_pred, labels) if xl_pred is not None else None), counts)

def new_card():
    sid, label, situation = random.choice(SCENARIOS)
    return sid, f"**Scenario {sid}:** {situation}", label

def submit(text, intended, role, writer, sid, adversarial, consent):
    text = (text or "").strip()
    keep = gr.update()
    if not consent: return keep, "Please tick the consent box first.", keep, sid, intended
    if not (3 <= len(text) <= 300): return keep, "The message must be 3–300 characters.", keep, sid, intended
    if intended not in LABELS: return keep, "Choose the intent you meant.", keep, sid, intended
    stored = mask_private(clean(text))
    svm_label, probs, sim, _, _ = predict_all(stored)
    top = max(probs, key=probs.get) if probs else None
    save_record({"id": uuid.uuid4().hex, "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "writer": (writer or "anon").strip()[:40], "scenario_id": sid or "free", "role": role,
                 "intended_label": intended, "text": stored, "script": script_of(stored),
                 "adversarial": bool(adversarial), "max_sim_train": round(sim, 4),
                 "svm_pred": svm_label, "xlmr_pred": top, "xlmr_conf": round(probs[top], 4) if probs else None,
                 "app_version": "2.0"})
    res = (f"Saved ✅ You meant **{intended}**. "
           f"SVM said `{svm_label}` {'✔' if svm_label == intended else '✘'}"
           + (f", XLM-R said `{top}` {'✔' if top == intended else '✘'}." if top else ".")
           + f" Novelty {sim:.2f}.")
    sid2, card, lab = new_card()
    return "", res, gr.update(value=card), sid2, lab

# ---------------- layout ----------------
EXAMPLES = ["আমার বিকাশে ভুল নাম্বারে টাকা চলে গেছে", "OTP ashtese na, login korte partesi na",
            "ইন্টারনেট প্যাক কিনলাম কিন্তু ডেটা কাজ করছে না", "অনেক ধন্যবাদ, আপনি অনেক সাহায্য করেছেন",
            "আমার ডেবিট কার্ড এটিএমে আটকে গেছে", "আমি একটা অভিযোগ করতে চাই, হেল্পলাইন নাম্বার কত?"]
THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="sky", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Hind Siliguri"), "ui-sans-serif", "system-ui", "sans-serif"],
                       font_mono=[gr.themes.GoogleFont("Hind Siliguri"), "ui-sans-serif", "sans-serif"])
CSS = """
:root{--b1:#0b3a8c;--b2:#1d5fd1;--b3:#38a3f5;--soft:#eef5ff;--line:#d6e4f7}
.dark{--soft:#0f1e36;--line:#22406b}
.gradio-container{max-width:1080px!important;margin:auto!important}
.hero{background:linear-gradient(120deg,#0b3a8c 0%,#1d5fd1 55%,#38a3f5 100%);color:#fff;border-radius:18px;padding:28px 30px;margin-bottom:6px}
.hero h1{margin:0 0 6px;font-size:30px;line-height:1.15;color:#fff;font-weight:700}
.hero p{margin:0;opacity:.92;font-size:16px;max-width:760px;color:#fff}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}
.chip{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.28);border-radius:999px;padding:5px 12px;font-size:14px;color:#fff}
.guide{background:var(--soft);border:1px solid var(--line);border-radius:12px;padding:12px 16px;font-size:15px}
.guide ol{margin:0;padding-left:20px}.guide li{margin:2px 0}
.verdict{border-radius:12px;padding:12px 16px;font-size:17px;margin:4px 0 12px}
.verdict.ok{background:linear-gradient(90deg,#e3efff,#f2f8ff);color:#0b3a8c;border:1px solid #b9d3fb}
.verdict.warn{background:linear-gradient(90deg,#fff3e0,#fff9f0);color:#7a4100;border:1px solid #f5d3a3}
.dark .verdict.ok{background:#12305e;color:#dbe9ff;border-color:#2b5598}.dark .verdict.warn{background:#4a2d08;color:#ffe2b8;border-color:#7a4c12}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}
.mcard,.scard{border:1px solid var(--line);border-radius:14px;padding:18px;background:var(--block-background-fill)}
.scard.best{border:2px solid var(--b2)}
.mtitle{font-weight:700;font-size:15px;color:var(--b2)}.dark .mtitle{color:#7cb8ff}
.msub{font-size:13px;opacity:.75}
.answer{font-size:26px;font-weight:700;margin:10px 0 2px;display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.pct{font-size:18px;color:var(--b2);font-weight:600}.dark .pct{color:#7cb8ff}
.hint{font-size:13px;opacity:.75;margin-bottom:12px}
.bars{display:grid;gap:7px}
.bar-row{display:grid;grid-template-columns:minmax(0,9.5em) minmax(0,1fr) 3em;align-items:center;gap:8px;font-size:14px}
.bar-track{height:9px;background:var(--soft);border-radius:99px;overflow:hidden;display:block}
.bar-track.wide{height:10px;margin:8px 0}
.bar-fill{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#1d5fd1,#38a3f5)}
.bar-val{text-align:right;font-variant-numeric:tabular-nums}
.mnote{font-size:12.5px;opacity:.7;margin-top:12px}
.big{font-size:40px;font-weight:700;line-height:1.1;margin-top:10px}.big span{font-size:14px;font-weight:500;opacity:.7;margin-left:8px}
.foot{font-size:14px;opacity:.85;margin-top:12px}.foot p{margin:4px 0}
.bn{font-weight:500}
.empty{border:1px dashed var(--line);border-radius:14px;padding:28px;text-align:center;opacity:.8}
.steps-done{background:var(--soft);border-radius:12px;padding:10px 14px;margin-bottom:12px;font-size:15px}
.intents{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px}
.intent{border:1px solid var(--line);border-radius:12px;padding:12px 14px;background:var(--block-background-fill)}
.intent b{color:var(--b2)}.dark .intent b{color:#7cb8ff}.intent div{font-size:13px;opacity:.75;margin-top:2px}
button.primary{background:linear-gradient(90deg,#1d5fd1,#38a3f5)!important;border:none!important;color:#fff!important}
"""
# Always open in the light (white) theme, as in the paper's screenshots, even when the
# browser or operating system is set to dark mode. Set THEME_MODE=system to follow the system instead.
FORCE_LIGHT = None if os.environ.get("THEME_MODE", "light") == "system" else """
() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get("__theme") !== "light") {
    url.searchParams.set("__theme", "light");
    window.location.replace(url.href);
  }
}
"""
HERO = ('<div class="hero"><h1>Bangla customer-care intent classifier</h1>'
        '<p>Type a telecom or mobile-banking message. Our best ML model and our fine-tuned transformer each tell you '
        'which of six intents it is, with a percentage.</p><div class="chips">'
        '<span class="chip">6 intents</span><span class="chip">1,878 training sentences</span>'
        '<span class="chip">406 test sentences</span></div></div>')
INTENTS = '<div class="intents">' + "".join(f'<div class="intent"><b>{NAMES[k]}</b><div>{HINTS[k]}</div></div>' for k in LABELS) + "</div>"

with gr.Blocks(title="Bangla Customer Care Intent Classification") as demo:
    gr.HTML(HERO)
    with gr.Tab("Classify a message"):
        gr.HTML('<div class="guide"><ol><li>Type a message in Bangla, Banglish or both, or click an example.</li>'
                '<li>Press <b>Classify</b>.</li><li>Compare the two answers: the bars show the percentage for every intent.</li></ol></div>')
        inp = gr.Textbox(label="Your message", lines=2, placeholder="যেমন: আমার বিকাশে ভুল নাম্বারে টাকা চলে গেছে")
        gr.Examples(EXAMPLES, inp, label="Examples (click one)")
        btn = gr.Button("Classify", variant="primary", size="lg")
        out = gr.HTML(EMPTY)
        btn.click(classify, inp, out); inp.submit(classify, inp, out)
        with gr.Accordion("What the six intents mean", open=False):
            gr.HTML(INTENTS)
    with gr.Tab("Train & test"):
        gr.HTML('<div class="guide"><ol><li>Press <b>Train and test</b>. The ML model learns from the 1,878 training sentences.</li>'
                '<li>Both models are then tested on 406 sentences they have never seen.</li>'
                '<li>The higher macro-F1 wins. You can change the ML settings and train again.</li></ol></div>')
        with gr.Accordion("ML model settings (optional; defaults are the paper's choice)", open=False):
            with gr.Row():
                c_in = gr.Dropdown([0.1, 0.5, 1, 5], value=0.5, label="C (regularisation)")
                cw_in = gr.Radio(["balanced", "none"], value="balanced", label="Class weight")
                ng_in = gr.Radio(["2-5", "3-5", "2-4"], value="2-5", label="Character n-gram range")
        run = gr.Button("Train and test", variant="primary", size="lg")
        board = gr.HTML('<div class="empty">Results appear here after you press <b>Train and test</b>.</div>')
        per = gr.Dataframe(label="Score for each intent on the test sentences", interactive=False)
        with gr.Accordion("Confusion matrices: where each model goes wrong", open=False):
            cm_svm = gr.Dataframe(label="ML model (rows = true intent, columns = predicted)", interactive=False)
            cm_xl = gr.Dataframe(label="Transformer (rows = true intent, columns = predicted)", interactive=False)
        with gr.Accordion("How many sentences each intent has", open=False):
            counts = gr.Dataframe(interactive=False, show_label=False)
        run.click(train_and_test, [c_in, cw_in, ng_in], [board, per, cm_svm, cm_xl, counts])
    with gr.Tab("Write a test message", visible=SHOW_COLLECT):
        gr.Markdown("Help us test the models on **new wording**. Read the scenario, then write the message in "
                    "your own words, as you would really type it (Bangla, Banglish or mixed are all fine). "
                    "Do **not** enter real phone numbers, PINs, OTPs, account numbers or names. "
                    "The model's answer is shown only after you save, so it cannot influence your wording.\n\n"
                    f"<sub>Storage: {STORAGE}</sub>")
        sid_state = gr.State()
        card = gr.Markdown()
        with gr.Row():
            role = gr.Radio(["customer", "agent"], value="customer", label="Write as")
            writer = gr.Textbox(label="Writer code (anonymous, e.g. W07)", max_lines=1)
        msg = gr.Textbox(label="Your message", lines=3)
        intended = gr.Dropdown(LABELS, label="Intent you meant (pre-filled from the scenario; change it if needed)")
        with gr.Accordion("What each intent means", open=False):
            gr.Markdown("\n".join(f"- **{k}**: {v}" for k, v in LABEL_GUIDE.items()))
        with gr.Row():
            adversarial = gr.Checkbox(label="I wrote this on purpose to trick the model")
            consent = gr.Checkbox(label="I agree that this message (with no personal data) is stored for research")
        with gr.Row():
            save = gr.Button("Save message", variant="primary"); skip = gr.Button("Another scenario")
        result = gr.Markdown()
        demo.load(new_card, None, [sid_state, card, intended])
        skip.click(new_card, None, [sid_state, card, intended])
        save.click(submit, [msg, intended, role, writer, sid_state, adversarial, consent],
                   [msg, result, card, sid_state, intended])
    with gr.Tab("About"):
        gr.Markdown(f"""
### The two models
**ML model:** character n-gram TF-IDF with a Linear SVM (C=0.5, balanced class weights), trained here on the
1,878 training sentences. Test macro-F1: 90.23 on the leak-free split.
**Transformer:** fine-tuned XLM-R base, seed 42. Status: {XLMR_STATUS}.

### What the percentages mean
The transformer gives **probabilities**, softened with the temperature (1.50) fitted on validation data.
A Linear SVM gives **scores**, not probabilities, so its percentages are the softmax of its six scores:
they show how strongly it prefers each intent and are flatter than real probabilities.

### The data
2,682 sentences from a synthetic Bangla customer-care corpus (Paul & Fuji, 2026, CC-BY-4.0):
1,878 for training, 398 for validation and 406 for testing, with no sentence template shared between
training and test. Real customer messages are different, which the *Write a test message* tab measures.

### Privacy
Long digit runs and phone numbers are masked before saving. Collected messages are used only for this research.
""")

if __name__ == "__main__":
    demo.launch(share=os.environ.get("SHARE", "0") == "1", theme=THEME, css=CSS, js=FORCE_LIGHT)
