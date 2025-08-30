#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run Phi-3-vision-instruct on symbolic_music_hard_questions.csv:
  • With image  → column pred_phi3_with_image
  • Without image → column pred_phi3_without_image
  • Computes letter-level accuracy vs truth_letter
"""

import os
import ast
import re
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

# ───────────────────────────────────────────────────────────────
from config import PHI_CSV_PATH as CSV_PATH, IMAGE_FOLDER, PHI_OUTPUT_CSV as OUTPUT_CSV, PHI_MODEL_ID as MODEL_ID, DEVICE
# ───────────────────────────────────────────────────────────────

print(f"Loading {MODEL_ID} on {DEVICE}…")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16 if DEVICE.startswith("cuda") else torch.float32,
    _attn_implementation="eager",
    use_auth_token=HF_TOKEN# disable FlashAttention2
)
processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    num_crops=4,
    use_auth_token=HF_TOKEN
)

gen_kwargs = {
    "max_new_tokens": 2,
    "do_sample": False,
    "temperature": 0.0,
}

def extract_letter(raw: str) -> str:
    m = re.search(r"\bOption\s+([A-F])\b", raw, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-F])\b", raw, re.IGNORECASE)
    return m2.group(1).upper() if m2 else "?"

def build_prompt(question: str, options: list[str], with_img: bool) -> str:
    letters = ["A","B","C","D","E","F"][:len(options)]
    opts_block = "\n".join(f"{letters[i]}. {opt}" for i,opt in enumerate(options))
    if with_img:
        return (
            "<|image_1|>\n\n"
            "You are provided with an image and a question on symbolic music theory.\n"
            "Choose the correct answer and reply with ONLY the option letter.\n\n"
            f"Question: {question}\n\n"
            f"Options:\n{opts_block}"
        )
    else:
        return (
            "You are provided with a question on symbolic music theory.\n"
            "Choose the correct answer and reply with ONLY the option letter.\n\n"
            f"Question: {question}\n\n"
            f"Options:\n{opts_block}"
        )

def phi3_answer(question: str, options: list[str], image_path: str|None) -> str:
    prompt = build_prompt(question, options, with_img=bool(image_path))
    messages = [{"role":"user","content":prompt}]

    if image_path and os.path.exists(image_path):
        img = Image.open(image_path).convert("RGB")
        inputs = processor(
            processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            [img],
            return_tensors="pt"
        ).to(DEVICE)
    else:
        inputs = processor(
            processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            return_tensors="pt"
        ).to(DEVICE)

    out_ids = model.generate(
        **inputs,
        eos_token_id=processor.tokenizer.eos_token_id,
        **gen_kwargs
    )
    gen_ids = out_ids[0][inputs["input_ids"].shape[-1]:]
    raw = processor.batch_decode(gen_ids.unsqueeze(0), skip_special_tokens=True)[0].strip()
    return extract_letter(raw)

# ─── run on dataset ─────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
df["final_options"] = df["final_options"].apply(ast.literal_eval)
df["truth_letter"]  = df["truth_letter"].str.upper().str.strip()

pred_with, pred_without = [], []

for _, row in tqdm(df.iterrows(), total=len(df), desc="Phi-3 inference"):
    qid      = row["id"]
    question = row["question"]
    opts     = row["final_options"]
    img_path = os.path.join(IMAGE_FOLDER, f"{qid}.jpg")

    pred_with.append(  phi3_answer(question, opts, img_path)  )
    pred_without.append( phi3_answer(question, opts, None)   )

df["pred_phi3_with_image"]    = pred_with
df["pred_phi3_without_image"] = pred_without
df.to_csv(OUTPUT_CSV, index=False)

acc_w  = (df["pred_phi3_with_image"]    == df["truth_letter"]).mean()*100
acc_wo = (df["pred_phi3_without_image"] == df["truth_letter"]).mean()*100
print(f"Saved → {OUTPUT_CSV}")
print(f"Accuracy WITH images:    {acc_w:.2f}%")
print(f"Accuracy WITHOUT images: {acc_wo:.2f}%")
