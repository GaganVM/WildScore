#!/usr/bin/env python3
# -*- coding: utf-8 -*-




#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, ast, base64, io, asyncio, pandas as pd
from PIL import Image
from openai import AsyncOpenAI
from tqdm.auto import tqdm
import re
# ───────────────────────── config ──────────────────────────
from config import (
    GPT_CSV_PATH as CSV_PATH, 
    IMAGE_FOLDER, 
    GPT_OUTPUT_CSV as OUTPUT_CSV, 
    GPT_MODEL_NAME as MODEL_NAME,
    PRICE_PER_1K_PROMPT, PRICE_PER_1K_COMPLETION
)
# ───────────────────────────────────────────────────────────


client = AsyncOpenAI()   # needs OPENAI_API_KEY in env

def extract_letter(raw: str) -> str:
    # look for "Option X"
    m = re.search(r"\bOption\s+([A-F])\b", raw, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # fallback: any standalone A–F
    m2 = re.search(r"\b([A-F])\b", raw, re.IGNORECASE)
    if m2:
        return m2.group(1).upper()
    return "?"   # or however you'd like to mark failures
# ---------- prompt builder ----------------------------------------------------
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

# ---------- image resize + Base-64 ----------
def encode_224(path: str) -> str | None:
    if not path or not os.path.exists(path):
        return None
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"

# ---------- one async call ----------
async def call_4o(prompt: str, b64img: str | None):
    user_content = (
        [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": b64img}},
        ]
        if b64img
        else prompt
    )
    resp = await client.chat.completions.create(
        model       = MODEL_NAME,
        messages    = [
            {"role": "system", "content": "You are a multiple-choice QA assistant in symbolic music theory."},
            {"role": "user",   "content": user_content},
        ],
        max_tokens  = 2,
        # max_completion_tokens = 2,
        temperature = 0.0,
    )
    print(resp)
    choice = resp.choices[0].message.content.strip()
    return extract_letter(choice),resp.usage


# ---------- main async driver ----------
async def main():
    # 1) load & prepare
    df = pd.read_csv(CSV_PATH)
    # df=df[:10]
    df["final_options"]      = df["final_options"].apply(ast.literal_eval)
    df["truth_letter"] = df["truth_letter"].str.upper().str.strip()

    pred_with, pred_without = [], []
    usage_w = {"prompt_tokens":0, "completion_tokens":0}
    usage_wo= {"prompt_tokens":0, "completion_tokens":0}
    # 2) loop
    for _, row in tqdm(df.iterrows(), total=len(df), desc="4o-mini eval"):
        qid, question, opts = row["id"], row["question"], row["final_options"]
      
        img_path = os.path.join(IMAGE_FOLDER, f"{qid}.jpg")
        b64img   = encode_224(img_path)

        # build prompts
        prompt_img = build_prompt(question, opts, with_img=bool(b64img))
        prompt_no  = build_prompt(question, opts, with_img=False)

        # concurrently call with and without image
        (ans_img, usage1), (ans_no, usage2) = await asyncio.gather(
            call_4o(prompt_img, b64img),
            call_4o(prompt_no,  None),
        )
        pred_with.append(ans_img)
        pred_without.append(ans_no)
        usage_w["prompt_tokens"]     += usage1.prompt_tokens
        usage_w["completion_tokens"] += usage1.completion_tokens
        usage_wo["prompt_tokens"]    += usage2.prompt_tokens
        usage_wo["completion_tokens"]+= usage2.completion_tokens

    # 3) attach, save, score
    df["pred_with_image"]    = pred_with
    df["pred_without_image"] = pred_without
    df.to_csv(OUTPUT_CSV, index=False)

    # compute accuracy
    acc_w  = (df["pred_with_image"]    == df["truth_letter"]).mean()
    acc_wo = (df["pred_without_image"] == df["truth_letter"]).mean()
    def compute_cost(usage):
        cost = (
            usage["prompt_tokens"]    / 1000 * PRICE_PER_1K_PROMPT +
            usage["completion_tokens"]/ 1000 * PRICE_PER_1K_COMPLETION
        )
        return cost

    cost_w   = compute_cost(usage_w)
    cost_wo  = compute_cost(usage_wo)
    total_cost = cost_w + cost_wo
    
    print(f"\nResults written → {OUTPUT_CSV}")
    print(f"Accuracy WITH images:    {acc_w*100:.2f}%")
    print(f"Accuracy WITHOUT images: {acc_wo*100:.2f}%")
    print(f"Total cost for both runs: ${total_cost:.4f}")

if __name__ == "__main__":
    asyncio.run(main())
