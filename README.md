# KD04403 NLP Group Project: Malay/English Sentiment Analysis with LLMs

A 3-class (positive / neutral / negative) sentiment classifier. The project compares a traditional baseline, a fine-tuned multilingual Transformer and two prompted LLMs, all on the same held-out test set.

| # | System | Approach (brief §5) | Architecture |
|---|--------|--------------------|--------------|
| 1 | TF-IDF + Logistic Regression | Traditional baseline (Hybrid) | Sparse n-gram features |
| 2 | XLM-RoBERTa-base | Full fine-tuning | Encoder-only Transformer, ~278M params |
| 3 | Qwen2.5-1.5B-Instruct (zero-shot / few-shot) | Prompt engineering | Decoder-only Transformer, dense, ~1.5B |
| 4 | Phi-3.5-mini-instruct (zero-shot / few-shot) | Prompt engineering | Decoder-only Transformer, dense, ~3.8B |

## Dataset
* **Primary:** `tyqiangz/multilingual-sentiments`, Malay subset (Hugging Face).
* **Fallback:** `cardiffnlp/tweet_eval`, sentiment config (English), loaded automatically if the primary fails.
* Preprocessing: URLs removed, mentions masked as `@user`, whitespace normalised, empty rows and duplicates removed. The TF-IDF baseline also lowercases and strips symbols.
* Test set: **300 rows (100 per class)**, stratified, held out before any training and saved as `outputs/test_set.csv`. Few-shot examples come only from the training split.

## How to run (Google Colab, recommended)
1. Upload `KD04403_Sentiment_LLM.ipynb` to Colab (or open it from GitHub).
2. *Runtime → Change runtime type → **T4 GPU***.
3. *Runtime → Run all*. Expect about 30–45 minutes. Model downloads need about 12 GB.
4. The last cell downloads `outputs.zip`, which contains every figure and table for the report:
   `results.csv`, `comparison.png`, `tradeoff.png`, `cm_*.png`, `eda.png`, `sample_outputs.csv`, `hardest_examples.csv`, `all_predictions.csv`, `xlmr_training_log.csv`.
5. Section 11 launches the Gradio demo with a public link. Take screenshots for the report and slides.

### Run the demo app locally
```bash
pip install -r requirements.txt
# copy the xlmr-sentiment/ folder saved by the notebook into this directory
python app.py
```

## Evaluation
* **NLP metrics:** Accuracy, Macro-F1, per-class precision/recall/F1, confusion matrices, and the invalid-output rate for LLMs.
* **Computational metrics:** total inference time, ms/sample, generated tokens/s, peak GPU memory, model load time, and training time for XLM-R.

## Repository structure
```
KD04403_Sentiment_LLM.ipynb   # full pipeline: data → models → evaluation → demo
app.py                        # standalone Gradio app
requirements.txt
README.md
```

## Notes for the group
* Fix `SEED = 42` so the results are reproducible, and report the GPU type you used.
* To change a model, edit `LLM_MODELS` in the config cell. For a size comparison, `Qwen/Qwen2.5-3B-Instruct` also fits on a T4.
* **AI usage declaration (brief §9):** this code scaffold was drafted with Claude (Anthropic). Record that in the report's Ethics & AI Usage section, together with the prompts you used. The experiments, results and critical analysis must be your own.
