"""
Run MiniCPM on symbolic music theory questions:
  • With image  → column pred_with_image
  • Without image → column pred_without_image
  • Computes letter-level accuracy vs truth_letter
"""

import os
import pandas as pd
from PIL import Image
import torch
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import login
from tqdm import tqdm
from dotenv import load_dotenv
from config import MINICPM_CSV_PATH, IMAGE_FOLDER, MINICPM_OUTPUT_CSV, MINICPM_MODEL_ID, DEVICE, MAX_TOKENS

# ---------------------------------------------------------------------------
# 1.  Environment & authentication
# ---------------------------------------------------------------------------
load_dotenv()                                 # .env should hold HUGGINGFACE_TOKEN=xxx
login(token=os.getenv("HUGGINGFACE_TOKEN"))   # one-time log-in for gated weights

# ---------------------------------------------------------------------------
# 2.  Load MiniCPM model & tokenizer
# ---------------------------------------------------------------------------
print(f"Loading {MINICPM_MODEL_ID} on {DEVICE}…")

model = (
    AutoModel.from_pretrained(
        MINICPM_MODEL_ID,
        trust_remote_code=True,               # enables model.chat wrapper
        attn_implementation="sdpa",           # or "flash_attention_2" if supported
        torch_dtype=torch.bfloat16 if DEVICE.startswith("cuda") else torch.float32,
        low_cpu_mem_usage=True,
    )
    .to(DEVICE)
    .eval()
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

# ---------------------------------------------------------------------------
# 3.  Prompt helpers (identical to your originals)
# ---------------------------------------------------------------------------
LETTERS = ['A', 'B', 'C', 'D', 'E', 'F']

def format_prompt(question: str, options: list[str]) -> str:
    num_options = min(len(options), len(LETTERS))
    opts = "\n".join([f"Option {LETTERS[i]}: {options[i]}" for i in range(num_options)])
    valid = ", ".join(LETTERS[:num_options])
    return (
        f"{question}\n{opts}\n\n"
        f"You are provided with a question and an image on symbolic music theory. "
        f"Think step-by-step and please choose the correct answer from the options provided. "
        f"**Respond only with the option letter ({valid})"
        f"and nothing else.**"
    )

def format_prompt_without_image(question: str, options: list[str]) -> str:
    num_options = min(len(options), len(LETTERS))
    opts = "\n".join([f"Option {LETTERS[i]}: {options[i]}" for i in range(num_options)])
    valid = ", ".join(LETTERS[:num_options])
    return (
        f"{question}\n{opts}\n\n"
        f"You are provided with a question on symbolic music theory. "
        f"hink step-by-step and please choose the correct answer from the options provided. "
        f"**Respond only with the option letter ({valid})**"
        f"and nothing else.**"
    )

# ---------------------------------------------------------------------------
# 4.  MiniCPM inference helpers
# ---------------------------------------------------------------------------
@torch.inference_mode()
def get_minicpm_response(prompt: str, image_path: str | None) -> str:
    """
    Image + text → single-letter answer (A-F). Falls back gracefully if image missing.
    """
    try:
        if image_path and os.path.exists(image_path):
            img = Image.open(image_path).convert("RGB")
            msgs = [{"role": "user", "content": [img, prompt]}]
        else:
            # No image found – still run multimodal wrapper with text only
            msgs = [{"role": "user", "content": prompt}]
        # image=None is required; MiniCPM pulls the image from msgs
        answer = model.chat(image=None, msgs=msgs, tokenizer=tokenizer)
        print(answer)
        return answer.strip()
    except Exception as e:
        return f"Error: {e}"

@torch.inference_mode()
def get_minicpm_response_without_image(prompt: str) -> str:
    """
    Text-only pass (controls for image contribution).
    """
    try:
        msgs = [{"role": "user", "content": prompt}]
        answer = model.chat(image=None, msgs=msgs, tokenizer=tokenizer)
        print(answer)
        return answer.strip()
    except Exception as e:
        return f"Error: {e}"

# ---------------------------------------------------------------------------
# 5.  Batch processing
# ---------------------------------------------------------------------------
# Load your dataset
df = pd.read_csv(MINICPM_CSV_PATH)
df["final_options"] = df["final_options"].apply(eval)
df["truth_letter"] = df["truth_letter"].str.upper().str.strip()
# Enable nice progress bars
tqdm.pandas()

def process_row(row):
    opts = row['final_options']
    prompt = format_prompt(row['question'], opts)
    img_path = os.path.join(IMAGE_FOLDER, f"{row['id']}.jpg")
    return get_minicpm_response(prompt, img_path)

def process_row_without_image(row):
    opts = row['final_options']
    prompt = format_prompt_without_image(row['question'], opts)
    return get_minicpm_response_without_image(prompt)

# Process all rows
pred_with, pred_without = [], []
for _, row in tqdm(df.iterrows(), total=len(df), desc="MiniCPM inference"):
    pred_with.append(process_row(row))
    pred_without.append(process_row_without_image(row))

# Add predictions to dataframe
df["pred_with_image"] = pred_with
df["pred_without_image"] = pred_without

# Save results
df.to_csv(MINICPM_OUTPUT_CSV, index=False)
print(f"✅ Saved predictions to {MINICPM_OUTPUT_CSV}")

# Compute accuracy
acc_with = (df["pred_with_image"] == df["truth_letter"]).mean()
acc_without = (df["pred_without_image"] == df["truth_letter"]).mean()
print(f"Accuracy WITH images: {acc_with*100:.2f}%")
print(f"Accuracy WITHOUT images: {acc_without*100:.2f}%")
