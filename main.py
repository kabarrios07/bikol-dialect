%%writefile main.py
import math
import sqlite3
import time
import traceback
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

# Resolve paths relative to this file, not the shell's current directory.
PROJECT_DIR = Path(__file__).resolve().parent
BASE_MODEL = "facebook/nllb-200-distilled-600M"
ADAPTER_PATH = PROJECT_DIR / "artifacts" / "final_lora_adapter"
INDEX_FILE = PROJECT_DIR / "index.html"
DB_PATH = PROJECT_DIR / "translation_feedback.db"

LANG_CODE = {
    "English": "eng_Latn",
    "Bato": "eng_Latn",
    "Caramoran": "eng_Latn"
}

app = FastAPI(
    title="Bikol Dialect Neural Machine Translation API",
    version="1.0.0"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Fail early with a useful message if Phase 2's adapter was not saved.
if not (ADAPTER_PATH / "adapter_config.json").is_file():
    raise FileNotFoundError(
        f"LoRA adapter not found: {ADAPTER_PATH}\n"
        "Run the Phase 2 training/save cells first and confirm that "
        "artifacts/final_lora_adapter/ contains adapter_config.json."
    )

print(f"Loading {BASE_MODEL} and LoRA adapter from {ADAPTER_PATH}...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

model_dtype = torch.float16 if device.type == "cuda" else torch.float32
base_model = AutoModelForSeq2SeqLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=model_dtype
)
model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH))
model = model.to(device)
model.eval()

print(f"Model loaded successfully on {device}.")


class TranslationRequest(BaseModel):
    source_text: str = Field(min_length=1, max_length=2000)
    source_lang: str
    target_lang: str


class FeedbackRequest(BaseModel):
    source_text: str = Field(min_length=1, max_length=2000)
    translated_text: str = Field(min_length=1, max_length=2000)
    source_lang: str
    target_lang: str
    comment: str = Field(default="", max_length=2000)


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                source_lang TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                comment TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_feedback(item: FeedbackRequest):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO feedback (
                source_text, translated_text, source_lang,
                target_lang, comment
            ) VALUES (?, ?, ?, ?, ?)
        """, (
            item.source_text,
            item.translated_text,
            item.source_lang,
            item.target_lang,
            item.comment
        ))


init_db()


@app.get("/")
def home():
    if not INDEX_FILE.is_file():
        raise HTTPException(
            status_code=404,
            detail="index.html was not found. Run the Phase 3 HTML cell."
        )
    return FileResponse(str(INDEX_FILE))


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "device": str(device)
    }


@app.post("/api/v1/translate")
def translate(req: TranslationRequest):
    source_text = req.source_text.strip()

    if not source_text:
        raise HTTPException(status_code=400, detail="Please enter text to translate.")

    if req.source_lang not in LANG_CODE:
        raise HTTPException(status_code=400, detail="Invalid source language.")

    if req.target_lang not in LANG_CODE:
        raise HTTPException(status_code=400, detail="Invalid target language.")

    if req.source_lang == req.target_lang:
        raise HTTPException(status_code=400, detail="Choose two different languages.")

    # This task prefix matches the format used when preparing the Phase 2 corpus.
    task_text = (
        f"Translate from {req.source_lang} to {req.target_lang}: "
        f"{source_text}"
    )

    tokenizer.src_lang = LANG_CODE[req.source_lang]
    inputs = tokenizer(
        task_text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    ).to(device)

    target_id = tokenizer.convert_tokens_to_ids(LANG_CODE[req.target_lang])
    if target_id == tokenizer.unk_token_id:
        raise HTTPException(
            status_code=500,
            detail=f"Target language token {LANG_CODE[req.target_lang]} is unavailable."
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=target_id,
            max_new_tokens=128,
            num_beams=4,
            return_dict_in_generate=True,
            output_scores=True
        )
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=target_id,
                max_new_tokens=128,
                num_beams=4,
                return_dict_in_generate=True,
                output_scores=True
             )

    try:
        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=target_id,
                max_new_tokens=128,
                num_beams=4,
                return_dict_in_generate=True,
                output_scores=True
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - start_time) * 1000

        translated_text = tokenizer.batch_decode(
            outputs.sequences,
            skip_special_tokens=True
        )[0].strip()

        confidence_score = 0.0
        sequence_scores = getattr(outputs, "sequences_scores", None)
        if sequence_scores is not None:
            confidence_score = math.exp(sequence_scores[0].float().item()) * 100
            confidence_score = round(min(max(confidence_score, 0.0), 100.0), 2)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Translation failed: {type(exc).__name__}: {exc}"
        )
            
    if confidence_score >= 80:
        confidence_level = "High"
    elif confidence_score >= 50:
        confidence_level = "Medium"
    else:
        confidence_level = "Low"

    return {
        "status": "success",
        "source_text": source_text,
        "translated_text": translated_text,
        "source_lang": req.source_lang,
        "target_lang": req.target_lang,
        "confidence_score": confidence_score,
        "confidence_level": confidence_level,
        "inference_latency_ms": round(latency_ms, 2)
    }


@app.post("/api/v1/feedback")
def feedback(req: FeedbackRequest):
    if req.source_lang not in LANG_CODE or req.target_lang not in LANG_CODE:
        raise HTTPException(status_code=400, detail="Invalid language.")

    if not req.source_text.strip() or not req.translated_text.strip():
        raise HTTPException(status_code=400, detail="Translation data is required.")

    save_feedback(req)
    return {
        "status": "success",
        "message": "Feedback saved successfully."
    }
