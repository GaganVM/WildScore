#!/usr/bin/env python3
import os, ast, pandas as pd
from PIL import Image
from vllm import LLM, SamplingParams
from tqdm import tqdm
import transformers
import re

# import transformers.models.internvl3 as internvl_mod
# from transformers.models.internvl3 import InternVL3Processor
# setattr(internvl_mod, "InternVL3ImageProcessor", InternVL3Processor)
# create an alias so vLLM can find it
# setattr(qwen_mod, "Qwen2_5_VLImageProcessor", Qwen2_5_VLProcessor)
# from transformers.models.internvl3 import InternVL3Processor

# ───────────────────────────────────────────────────────────────────────────────
# Paths
from config import INTERNVLM_CSV_PATH as CSV_PATH, IMAGE_FOLDER, INTERNVLM_OUTPUT_CSV as OUTPUT_CSV, INTERNVLM_MODEL_NAME as MODEL_NAME
# ───────────────────────────────────────────────────────────────────────────────

# 1) Load vLLM multimodal model
print("Starting vLLM engine…")
from config import GPU_MEMORY_UTILIZATION
llm = LLM(model=MODEL_NAME, gpu_memory_utilization=GPU_MEMORY_UTILIZATION,trust_remote_code=True)

# greedy, one-token decode
from config import MAX_TOKENS, TEMPERATURE, TOP_P
sparams = SamplingParams(max_tokens=MAX_TOKENS, temperature=TEMPERATURE, top_p=TOP_P)

# 2) Helper to build prompts
def build_prompt(question: str, options: list[str], with_img: bool) -> str:
    letters = ", ".join(chr(65 + i) for i in range(len(options)))
    opts_block = "\n".join(f"{chr(65+i)}. {opt}" for i, opt in enumerate(options))

    if with_img:
        prompt = (
            "<image>\n\n"
            f"Question: {question}\n\n"
            f"Options:\n{opts_block}\n\n"
            f"Choose the correct answer and reply with ONLY the option letter ({letters})."
        )
    else:
        prompt = (
            f"Question: {question}\n\n"
            f"Options:\n{opts_block}\n\n"
            f"Choose the correct answer and reply with ONLY the option letter ({letters})."
        )
    return prompt


def build_prompt(question: str, options: list[str], with_img: bool) -> str:
    letters      = ["A", "B", "C", "D", "E", "F"][: len(options)]
    valid_letters = ", ".join(letters)
    options_text = "\n".join(f"Option {letters[i]}: {opt}" for i, opt in enumerate(options))
    image_tag = "<image>\n\n" if with_img else ""
    first_line = (
        "You are provided with an image and a question on symbolic music theory."
        if with_img
        else
        "You are provided with a question on symbolic music theory."
    )

    return (
        f"{image_tag}"
        f"{first_line}\n"
        f"Please understand the full context of the "
        f"{'image provided and the ' if with_img else ''}question and please "
        f"choose the correct answer for the question from the options provided.\n"
        f"**Respond only with the option letter ({valid_letters}) and nothing else.**\n"
        f"Question: {question}\n"
        f"Options: {options_text}"
    )
# 3) Load CSV
df = pd.read_csv(CSV_PATH)
df["final_options"]        = df["final_options"].apply(ast.literal_eval)
df["truth_letter"]  = df["truth_letter"].str.upper().str.strip()

pred_with, pred_without = [], []

# 4) Process each row
for _, row in tqdm(df.iterrows(), total=len(df), desc="Inference"):
    qid, q, opts = row["id"], row["question"], row["final_options"]

    # --- WITH image ---
    img_path = os.path.join(IMAGE_FOLDER, f"{qid}.jpg")
    prompt_img = build_prompt(q, opts, with_img=True)
    try:
        pil_img = Image.open(img_path)
    except FileNotFoundError:
        pil_img = None  # fallback to text-only if missing

    outputs = llm.generate(
        [{
            "prompt": prompt_img,
            "multi_modal_data": {"image": pil_img} if pil_img else {}
        }],
        sampling_params=sparams
    )
    raw = outputs[0].outputs[0].text
    m = re.search(r'\b([A-F])\b', raw, re.IGNORECASE)
    letter = m.group(1).upper() if m else ''
    print(letter)
    # pred_without.append(letter)
    pred_with.append(letter)

    # --- WITHOUT image ---
    prompt_noimg = build_prompt(q, opts, with_img=False)
    outputs = llm.generate(
        [{"prompt": prompt_noimg}],
        sampling_params=sparams
    )
    
    # pred_without.append(outputs[0].outputs[0].text.strip()[:1].upper())
    raw = outputs[0].outputs[0].text
# find the first standalone A–F in the response
    m = re.search(r'\b([A-F])\b', raw, re.IGNORECASE)
    letter = m.group(1).upper() if m else ''
    print(letter)
    pred_without.append(letter)

# 5) Save & score
df["pred_with_image"]    = pred_with
df["pred_without_image"] = pred_without
df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved predictions → {OUTPUT_CSV}")

acc_with    = (df["pred_with_image"]    == df["truth_letter"]).mean()
acc_without = (df["pred_without_image"] == df["truth_letter"]).mean()
print(f"Accuracy WITH images:    {acc_with*100:.2f}%")
print(f"Accuracy WITHOUT images: {acc_without*100:.2f}%")
