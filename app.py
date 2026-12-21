"""
Gradio demo app for the KD04403 sentiment analysis project.

Usage (after running the notebook, which saves the fine-tuned model to ./xlmr-sentiment):
    pip install -r requirements.txt
    python app.py

Models:
  * XLM-R (fine-tuned): local folder ./xlmr-sentiment (fast, gives class probabilities)
  * Qwen2.5-1.5B-Instruct: zero-shot / few-shot prompting (downloaded from Hugging Face)
"""
import re
import time

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

ENCODER_DIR = "xlmr-sentiment"
LLM_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# ---------- preprocessing (identical to the notebook) ----------
URL_RE, USER_RE = re.compile(r"https?://\S+|www\.\S+"), re.compile(r"@\w+")


def clean(text: str) -> str:
    text = URL_RE.sub("", str(text))
    text = USER_RE.sub("@user", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------- load models once at start-up ----------
enc_tok = AutoTokenizer.from_pretrained(ENCODER_DIR)
enc_model = AutoModelForSequenceClassification.from_pretrained(ENCODER_DIR).to(DEVICE).eval()
LABELS = [enc_model.config.id2label[i] for i in range(enc_model.config.num_labels)]

llm_tok = AutoTokenizer.from_pretrained(LLM_REPO, padding_side="left")
llm = AutoModelForCausalLM.from_pretrained(LLM_REPO, dtype=DTYPE, device_map="auto").eval()

SYSTEM = ("You are a sentiment classifier. The text may be in Malay, English, or a mix (code-switching). "
          f"Reply with exactly one word: {', '.join(LABELS)}.")
# Small fixed few-shot set for the demo (the notebook samples its examples from the training split)
FEW_SHOT = [("Servis laju dan staf sangat mesra!", "positive"),
            ("Barang sampai semalam, belum cuba lagi.", "neutral"),
            ("Kualiti teruk, menyesal beli.", "negative")]


def user_msg(text):
    return f"Classify the sentiment of this text.\nText: {text}\nSentiment:"


@torch.no_grad()
def predict_encoder(text):
    batch = enc_tok(text, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
    probs = torch.softmax(enc_model(**batch).logits, dim=-1)[0].tolist()
    return {LABELS[i]: p for i, p in enumerate(probs)}, ""


@torch.no_grad()
def predict_llm(text, few_shot):
    msgs = [{"role": "system", "content": SYSTEM}]
    if few_shot:
        for ex, lab in FEW_SHOT:
            msgs += [{"role": "user", "content": user_msg(ex)}, {"role": "assistant", "content": lab}]
    msgs.append({"role": "user", "content": user_msg(text)})
    prompt = llm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = llm_tok(prompt, return_tensors="pt", add_special_tokens=False).to(llm.device)
    out = llm.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=llm_tok.eos_token_id)
    raw = llm_tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    hits = [(raw.lower().find(l), l) for l in LABELS if l in raw.lower()]
    label = min(hits)[1] if hits else "neutral"
    return {l: float(l == label) for l in LABELS}, raw.strip()


def analyse(text, engine):
    text = clean(text)
    if not text:
        return {}, "", "Please enter some text."
    t0 = time.perf_counter()
    if engine.startswith("XLM-R"):
        result, raw = predict_encoder(text)
    else:
        result, raw = predict_llm(text, few_shot="few" in engine)
    return result, raw, f"{(time.perf_counter() - t0) * 1000:.0f} ms on {DEVICE.upper()}"


demo = gr.Interface(
    fn=analyse,
    inputs=[gr.Textbox(lines=3, label="Text (Malay / English / mixed)"),
            gr.Radio(["XLM-R (fine-tuned)", "Qwen2.5-1.5B zero-shot", "Qwen2.5-1.5B few-shot"],
                     value="XLM-R (fine-tuned)", label="Model")],
    outputs=[gr.Label(label="Predicted sentiment"), gr.Textbox(label="Raw LLM output"),
             gr.Textbox(label="Inference time")],
    examples=[["Servis sangat teruk, saya tak akan datang lagi!", "XLM-R (fine-tuned)"],
              ["Makanan sedap gila, harga pun berpatutan", "Qwen2.5-1.5B zero-shot"],
              ["The delivery was ok la, nothing special", "Qwen2.5-1.5B few-shot"]],
    title="Malay/English Sentiment Analyser",
    description="KD04403 Natural Language Processing group project: compare a fine-tuned encoder with a prompted LLM.",
)

if __name__ == "__main__":
    demo.launch(share=True)
