#!/usr/bin/env bash
# exit on error
set -o errexit

# Upgrade pip
python -m pip install --upgrade pip

# Install project dependencies
pip install -r requirements.txt

# Run document ingestion to build the Chroma vector database index
# This bakes the vector index and sentence-transformer model weights into the build image
python ingest.py
