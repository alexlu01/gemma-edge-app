"""
Run this notebook/script on a Databricks cluster to download
the Gemma 4 E4B GGUF directly into a UC Volume.

Usage (on a cluster):
  %pip install huggingface-hub
  %run ./scripts/download_model_to_volume

Or via databricks CLI:
  databricks workspace import scripts/download_model_to_volume.py \
    /Workspace/Users/<your-email>/gemma-edge/scripts/download_model_to_volume.py \
    --overwrite --language PYTHON

Then edit VOLUME_PATH below to match your catalog/schema/volume and run it
on a cluster. The GGUF is ~3 GB; download takes a few minutes.
"""

# Databricks notebook source
# MAGIC %pip install huggingface-hub -q

# COMMAND ----------

import shutil
from huggingface_hub import hf_hub_download

REPO_ID = "ggml-org/gemma-4-E4B-it-GGUF"
FILENAME = "gemma-4-e4b-it-Q4_K_M.gguf"
VOLUME_PATH = "/Volumes/<catalog>/<schema>/<volume>"  # edit to match your UC Volume

print(f"Downloading {FILENAME} from {REPO_ID}...")
local_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
print(f"Downloaded to cache: {local_path}")

dest = f"{VOLUME_PATH}/{FILENAME}"
print(f"Copying to UC Volume: {dest}")
shutil.copy2(local_path, dest)
print(f"Done! Model available at {dest}")

# COMMAND ----------

import os
size_gb = os.path.getsize(dest) / (1024**3)
print(f"Verified: {dest} ({size_gb:.2f} GB)")
