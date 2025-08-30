#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run Qwen-2.5-VL (Transformers, no vLLM) on data-final-options.csv
  • With image  → column pred_with_image
  • Without image → column pred_without_image
  • Computes letter-level accuracy vs truth_letter
"""
import os, ast, pandas as pd
from PIL import Image
import torch
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)
from qwen_vl_utils import process_vision_info
from tqdm import tqdm

# ───────────────────────────────────────────────────────────────────────────────
from config import QWEN_CSV_PATH as CSV_PATH, IMAGE_FOLDER, QWEN_OUTPUT_CSV as OUTPUT_CSV, DEVICE, QWEN_MODEL_NAME as MODEL_NAME
# ───────────────────────────────────────────────────────────────

print("Loading Qwen-2.5-VL model…")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype="auto",
    device_map="auto",             # GPU if available
    trust_remote_code=True
)
processor = AutoProcessor.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    use_fast=True 
)

# greedy, single-token generation (letter only)
from config import MAX_TOKENS, TEMPERATURE
GEN_KW = dict(
    max_new_tokens=MAX_TOKENS,
    do_sample=True,       # turn sampling on
    temperature=TEMPERATURE,      # or any value you like
    eos_token_id=processor.tokenizer.eos_token_id
)

def build_prompt(question: str, options: list[str], with_img: bool) -> str:
    letters      = ["A", "B", "C", "D", "E", "F"][: len(options)]
    valid_letters = ", ".join(letters)
    options_text = "\n".join(f"Option {letters[i]}: {opt}" for i, opt in enumerate(options))

    first_line = (
        "You are provided with an image and a question on symbolic music theory."
        if with_img
        else
        "You are provided with a question on symbolic music theory."
    )

    return (
        f"{first_line}\n"
        f"Please understand the full context of the "
        f"{'image provided and the ' if with_img else ''}question and please "
        f"choose the correct answer for the question from the options provided.\n"
        f"**Respond only with the option letter ({valid_letters}) and nothing else.**\n"
        f"Question: {question}\n"
        f"Options: {options_text}"
    )
    
def qwen_generate(prompt: str, pil_img: Image.Image | None) -> str:
    """Return the single letter A–F produced by Qwen-VL."""
    # package as Qwen chat template
    messages = [
        {"role": "system", "content": "You are a multiple-choice QA assistant in symbolic music theory."},
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}]
                       + ([{"type": "image", "image": pil_img}] if pil_img else [])
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    # print(f"Prompt: {text}")
    imgs, vids = process_vision_info(messages)          # vision tensors
    inputs = processor(
        text=[text],
        images=imgs,
        videos=vids,
        padding=True,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        out_ids = model.generate(**inputs, **GEN_KW)

    gen_ids = out_ids[0][inputs.input_ids.shape[-1]:]
    answer  = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return answer[:1].upper()

# ─── run the dataset ───────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
# df=df[:30]
df["final_options"]       = df["final_options"].apply(ast.literal_eval)
df["truth_letter"] = df["truth_letter"].str.upper().str.strip()

pred_with, pred_without = [], []

for _, row in tqdm(df.iterrows(), total=len(df), ncols=80,
                   desc="QA inference"):
    qid, question, opts = row["id"], row["question"], row["final_options"]

    # with image
    img_path = os.path.join(IMAGE_FOLDER, f"{qid}.jpg")
    pil_img  = Image.open(img_path) if os.path.exists(img_path) else None
    prompt   = build_prompt(question, opts, with_img=bool(pil_img))
    pred_with.append(qwen_generate(prompt, pil_img) if pil_img else "N/A")

    # without image
    prompt_no = build_prompt(question, opts, with_img=False)
    pred_without.append(qwen_generate(prompt_no, None))

# save & score
df["pred_with_image"]    = pred_with
df["pred_without_image"] = pred_without
df.to_csv(OUTPUT_CSV, index=False)
print(f"Results written → {OUTPUT_CSV}")

acc_w  = (df["pred_with_image"]    == df["truth_letter"]).mean()
acc_wo = (df["pred_without_image"] == df["truth_letter"]).mean()
print(f"Accuracy WITH images:    {acc_w*100:.2f}%")
print(f"Accuracy WITHOUT images: {acc_wo*100:.2f}%")
