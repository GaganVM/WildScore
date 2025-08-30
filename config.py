#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration file for music theory evaluation project.
All paths, model names, and settings are centralized here.
"""

import os

# Base paths - can be overridden by environment variables
BASE_DIR = os.getenv("MUSIC_THEORY_BASE_DIR", "/home/gagan/musictheory")
ANNOTATED_DATA_DIR = os.path.join(BASE_DIR, "annotated_data")

# Data paths - can be overridden for specific models
CSV_PATH = os.getenv("CSV_PATH", os.path.join(ANNOTATED_DATA_DIR, "textonly", "gpt41mini_sample50.csv"))
IMAGE_FOLDER = os.getenv("IMAGE_FOLDER", os.path.join(ANNOTATED_DATA_DIR, "combined_images"))

# Model-specific configurations
# GPT
GPT_CSV_PATH = os.getenv("GPT_CSV_PATH", os.path.join(ANNOTATED_DATA_DIR, "textonly", "gpt41mini_sample50.csv"))
GPT_OUTPUT_CSV = os.getenv("GPT_OUTPUT_CSV", "gpt41mini_sample50_accuracy.csv")
GPT_MODEL_NAME = os.getenv("GPT_MODEL_NAME", "gpt-4.1-mini")

# Phi
PHI_CSV_PATH = os.getenv("PHI_CSV_PATH", os.path.join(ANNOTATED_DATA_DIR, "symbolic_music_hard_questions.csv"))
PHI_OUTPUT_CSV = os.getenv("PHI_OUTPUT_CSV", "phi3_predictions.csv")
PHI_MODEL_ID = os.getenv("PHI_MODEL_ID", "microsoft/Phi-3-vision-128k-instruct")

# Qwen
QWEN_CSV_PATH = os.getenv("QWEN_CSV_PATH", os.path.join(ANNOTATED_DATA_DIR, "symbolic_music_final_data.csv"))
QWEN_OUTPUT_CSV = os.getenv("QWEN_OUTPUT_CSV", "Qwendata-with-predictions4.csv")
QWEN_MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "Qwen/Qwen2.5-VL-7B-Instruct")

# InternVLM
INTERNVLM_CSV_PATH = os.getenv("INTERNVLM_CSV_PATH", os.path.join(ANNOTATED_DATA_DIR, "symbolic_music_final_data.csv"))
INTERNVLM_OUTPUT_CSV = os.getenv("INTERNVLM_OUTPUT_CSV", "Interndata-with-predictions5.csv")
INTERNVLM_MODEL_NAME = os.getenv("INTERNVLM_MODEL_NAME", "OpenGVLab/InternVL3-9B")

# LLaVA
LLAVA_CSV_PATH = os.getenv("LLAVA_CSV_PATH", os.path.join(ANNOTATED_DATA_DIR, "symbolic_music_hard_questions.csv"))
LLAVA_OUTPUT_CSV = os.getenv("LLAVA_OUTPUT_CSV", "llava_predictions.csv")
LLAVA_MODEL_ID = os.getenv("LLAVA_MODEL_ID", "llava-hf/llava-1.5-7b-hf")

# MiniCPM
MINICPM_CSV_PATH = os.getenv("MINICPM_CSV_PATH", os.path.join(ANNOTATED_DATA_DIR, "symbolic_music_hard_questions.csv"))
MINICPM_OUTPUT_CSV = os.getenv("MINICPM_OUTPUT_CSV", "minicpm_predictions.csv")
MINICPM_MODEL_ID = os.getenv("MINICPM_MODEL_ID", "openbmb/MiniCPM-V-2")

# Legacy support (keeping original names for backward compatibility)
MODEL_NAME = GPT_MODEL_NAME
MODEL_ID = PHI_MODEL_ID
OUTPUT_CSV = GPT_OUTPUT_CSV

# API pricing (per 1K tokens)
PRICE_PER_1K_PROMPT = float(os.getenv("PRICE_PER_1K_PROMPT", "0.002"))
PRICE_PER_1K_COMPLETION = float(os.getenv("PRICE_PER_1K_COMPLETION", "0.008"))

# API Keys and Tokens (MUST be set via environment variables for security)
HF_TOKEN = os.getenv("HF_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Validate required API keys
if not HF_TOKEN:
    print("WARNING: HF_TOKEN not set. Some models may fail to load.")
if not OPENAI_API_KEY:
    print("WARNING: OPENAI_API_KEY not set. GPT models will fail to run.")

# Device configuration
DEVICE = os.getenv("DEVICE", "cuda" if os.getenv("CUDA_AVAILABLE", "true").lower() == "true" else "cpu")

# vLLM configuration
GPU_MEMORY_UTILIZATION = float(os.getenv("GPU_MEMORY_UTILIZATION", "0.9"))

# Sampling parameters
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
TOP_P = float(os.getenv("TOP_P", "0.1"))

