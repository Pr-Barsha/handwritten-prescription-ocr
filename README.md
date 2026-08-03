# Handwritten Prescription OCR

Extracts text from handwritten medical prescription images using a free, open-source OCR model — no paid APIs required.

## Problem

Handwritten doctor prescriptions are one of the hardest OCR problems that exists — messy handwriting, non-standard drug names, and inconsistent layouts (forms, letterheads, tables). This project builds a simple, end-to-end pipeline to convert scanned/photographed prescriptions into machine-readable text, as a first-draft digitization step (intended to be reviewed by a human, not used for autonomous medical decisions).

## Dataset

129 real handwritten prescription images (`.jpg`), varying in resolution (304×351 up to 1200×1280) and source (hospital letterheads, prescription pads, discharge notes).

## Pipeline

**1. Preprocessing**
Each image is:
- Auto-oriented (using EXIF data, to fix sideways/upside-down photos)
- Resized (longest side capped at 1600px, aspect ratio preserved) for consistent, faster processing
- Enhanced for contrast and sharpness, to make handwriting stand out from the paper background

**2. OCR (text extraction)**
Uses [GOT-OCR 2.0](https://huggingface.co/stepfun-ai/GOT-OCR2_0) (stepfun-ai), an open-source, Apache-licensed vision-language model (~580M parameters) designed for full-document OCR rather than single text lines, run on a free Google Colab T4 GPU.

**3. Automatic quality filtering**
Not every image produces a clean result — some are blank, blurry, or cause the model to "hallucinate" repeated characters (a known failure mode of OCR models on tables/forms). A rule-based filter automatically flags and separates results that are:
- Too short / essentially blank
- Long runs of the same repeated character (e.g. `000000000000`)
- Mostly digits/symbols with very little real text
- The same word repeated abnormally often

This produces two output files instead of one noisy file — a clean set ready to use, and a removed set kept for reference (nothing is silently discarded).

## Tech Stack

- Python
- PyTorch + Hugging Face Transformers
- GOT-OCR 2.0 (open-source vision-language OCR model)
- Google Colab (free T4 GPU — no local GPU or installation needed)
- Pandas (for CSV output)

## How to Run

1. Open `prescription_ocr.ipynb` in [Google Colab](https://colab.research.google.com)
2. `Runtime → Change runtime type → T4 GPU`
3. `Runtime → Run all`
4. When prompted, upload your zipped folder of preprocessed prescription images
5. Two files download automatically when finished:
   - `ocr_results_clean.csv` — filename + extracted text, for all successfully read images
   - `ocr_results_removed.csv` — filename + text for images that were flagged as blank/unreadable

## Output Format

| filename | extracted_text |
|---|---|
| 10.jpg | Dr. Naveen Polavarapu, MRCP (UK)... |
| 105.jpg | Sir Ganga Ram Hospital, Dr. Raj Kamal Agarwal... |

## Results

Out of 129 images, roughly [X] produced clean, usable text and [Y] were automatically filtered out as unreadable (mostly low-quality scans, tables, or very faint handwriting). *(Fill in your actual numbers here after running.)*

## Limitations

- **Not a medical-grade tool.** Output must be reviewed by a human before being used for any real medication or clinical decision.
- Struggles with tables, structured forms, and very messy/rushed handwriting.
- General-purpose OCR model — not fine-tuned specifically on medical prescriptions or drug name vocabulary.
- Accuracy depends heavily on image quality (lighting, angle, resolution).

## Possible Future Improvements

- Fine-tune the model on a labeled prescription dataset for domain-specific accuracy
- Add a medical drug-name dictionary + fuzzy matching to auto-correct near-miss spellings (e.g. "Amoxcillin" → "Amoxicillin")
- Try larger/newer vision-language models (e.g. Qwen2.5-VL) for comparison
- Extract structured fields (patient name, medicine, dosage, frequency) instead of raw text
