#!/usr/bin/env bash
set -euo pipefail
# Run from the bundle directory. Use a fresh Python 3.12 environment.
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install 'vllm==0.17.0' 'openai>=1.100,<3' 'pandas>=2.2,<3' 'pyarrow>=17,<24' 'numpy>=1.26,<3' 'scikit-learn>=1.4,<2' 'sentence-transformers>=3,<6' tqdm matplotlib ipykernel nbformat nbconvert
.venv/bin/python -m ipykernel install --user --name hmda-local --display-name 'HMDA local GPT-OSS'
.venv/bin/python -m pip freeze > environment.lock.txt
printf '%s\n' 'Select the HMDA local GPT-OSS kernel. pdftotext (Poppler) must also be on PATH.'
