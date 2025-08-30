#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run LLaVA on symbolic music theory questions:
  • With image  → column pred_with_image
  • Without image → column pred_without_image
  • Computes letter-level accuracy vs truth_letter
"""

import os
import pandas as pd
from PIL import Image
import torch
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
from tqdm import tqdm
from config import LLAVA_CSV_PATH, IMAGE_FOLDER, LLAVA_OUTPUT_CSV, LLAVA_MODEL_ID, DEVICE, MAX_TOKENS



# Load processor and model
print(f"Loading {LLAVA_MODEL_ID} on {DEVICE}…")
processor = LlavaNextProcessor.from_pretrained(LLAVA_MODEL_ID, use_fast=True)
model = LlavaNextForConditionalGeneration.from_pretrained(
    LLAVA_MODEL_ID,
    torch_dtype=torch.float16 if DEVICE.startswith("cuda") else torch.float32,
    low_cpu_mem_usage=True
)
model.to(DEVICE)

# Function to format the prompt
# Function to format the prompt
def format_prompt(question: str, options: list[str]) -> str:
    letters = ['A', 'B', 'C', 'D', 'E', 'F']
    num_options = min(len(options), len(letters))
    options_text = "\n".join([f"Option {letters[i]}: {options[i]}" for i in range(num_options)])
    valid_letters = ", ".join(letters[:num_options])
    return (
        f"You are provided with an image and a question on symbolic music theory."
        f"Please understand the full context of the symoblic notations in the image provided and the question and please choose the correct answer for the question from the options provided.\n"
        f"**Respond only with the option letter ({valid_letters}) and nothing else.**"
        f"Question: {question}\n"
        f"Options: {options_text}"
    )

def format_prompt_without_image(question: str, options: list[str]) -> str:
    letters = ['A', 'B', 'C', 'D', 'E', 'F']
    num_options = min(len(options), len(letters))
    options_text = "\n".join([f"Option {letters[i]}: {options[i]}" for i in range(num_options)])
    valid_letters = ", ".join(letters[:num_options])
    return (
        f"You are provided with a question on symbolic music theory."
        f"Please choose the correct answer for the question from the options provided.\n"
        f"**Respond only with the option letter ({valid_letters}) and nothing else.**"
        f"Question: {question}\n"
        f"Options: {options_text}"
    )
# Function to generate answer using LLaVA
def get_llava_response(prompt: str, image_path: str) -> str:
    try:
        formatted_prompt = f"<image>\n[INST]{prompt}[/INST]"
        if image_path and os.path.exists(image_path):
            image = Image.open(image_path).convert("RGB")
        else:
            image = None  # Handles case where image is missing
        
        inputs = processor(image, formatted_prompt, return_tensors="pt").to(DEVICE)
        output = model.generate(**inputs, max_new_tokens=MAX_TOKENS)
        decoded_output = processor.decode(output[0], skip_special_tokens=True)
        print(decoded_output.strip().split("[/INST]")[1].strip())
        return decoded_output.strip().split("[/INST]")[1].strip()
    except Exception as e:
        return f"Error: {e}"

def get_llava_response_without_image(prompt: str) -> str:
    try:
        formatted_prompt = f"[INST]{prompt}[/INST]"
        inputs = processor(formatted_prompt, return_tensors="pt").to(DEVICE)
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_TOKENS,
            pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
        )
        decoded_output = processor.decode(output[0], skip_special_tokens=True)
        return decoded_output.strip().split("[/INST]")[1].strip() if "[/INST]" in decoded_output else decoded_output.strip()
    except Exception as e:
        return f"Error: {e}"

# Load your dataframe
df = pd.read_csv(LLAVA_CSV_PATH)
df["final_options"] = df["final_options"].apply(eval)
df["truth_letter"] = df["truth_letter"].str.upper().str.strip()
# Enable progress bar
tqdm.pandas()

def process_row(row):
    try:
        options = row['final_options']
        prompt = format_prompt(row['question'], options)
        image_path = os.path.join(IMAGE_FOLDER, f"{row['id']}.jpg")
        return get_llava_response(prompt, image_path)
    except Exception as e:
        return f"Error: {e}"
    
def process_row_without_image(row):
    try:
        options = row['final_options']
        prompt = format_prompt_without_image(row['question'], options)
        return get_llava_response_without_image(prompt)
    except Exception as e:
        return f"Error: {e}"

# Process all rows
pred_with, pred_without = [], []
for _, row in tqdm(df.iterrows(), total=len(df), desc="LLaVA inference"):
    pred_with.append(process_row(row))
    pred_without.append(process_row_without_image(row))

# Add predictions to dataframe
df["pred_with_image"] = pred_with
df["pred_without_image"] = pred_without

# Save results
df.to_csv(LLAVA_OUTPUT_CSV, index=False)
print(f"Saved predictions → {LLAVA_OUTPUT_CSV}")

# Compute accuracy
acc_with = (df["pred_with_image"] == df["truth_letter"]).mean()
acc_without = (df["pred_without_image"] == df["truth_letter"]).mean()
print(f"Accuracy WITH images: {acc_with*100:.2f}%")
print(f"Accuracy WITHOUT images: {acc_without*100:.2f}%")