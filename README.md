# InvoiceLens
## Run on macOS
Extract this ZIP. Open Terminal in the InvoiceLens folder. Copy your extracted SROIE dataset (any nested folder layout) into `data/`. Do not put unrelated images there.

```bash
brew install tesseract
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter notebook
```
Open InvoiceLens.ipynb and Run All. Default sample cap is 300; change max_images in config.json to 60 for a quicker rehearsal. OCR is cached and progress printed every 10 images. Runtime depends on image sizes and machine. Keep the notebook in the project root.

In a second terminal in the same folder:
```bash
source .venv/bin/activate
python -m streamlit run app.py
```
The UI works in explicitly marked demo mode before training. After training restart/refresh it. Saved models and evaluation CSV/JSON are in artifacts/. No manual labels required: quality uses original vs controlled corruption, routing uses keyword-derived proxy labels. SROIE transcription is optional; without it, routing evaluation is circular and not evidence of real-world accuracy. If only one queue exists the notebook uses a clearly reported dummy fallback. Do not claim real bank validation. Canny slider is diagnostic; model features use fixed training thresholds.

Version control: `git init && git add . && git commit -m "InvoiceLens prototype"`. Dataset and OCR cache excluded for privacy and size. Never upload sensitive invoices. Use Python 3.11 or 3.12 if possible.
