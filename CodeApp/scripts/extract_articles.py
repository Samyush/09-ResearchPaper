import os
import fitz  # PyMuPDF
import re
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PDF_DIR = os.path.join(SCRIPT_DIR, "..", "data", "raw_pdfs")

PROCESSED_JSON_PATH = os.path.join(SCRIPT_DIR, "..", "data", "processed", "articles.json")

PROCESSED_LOG_PATH = os.path.join(SCRIPT_DIR, "..", "data", "processed","processed_files.txt")


os.makedirs(os.path.dirname(PROCESSED_JSON_PATH), exist_ok=True)

# Load already processed files
if os.path.exists(PROCESSED_LOG_PATH):
    with open(PROCESSED_LOG_PATH, 'r') as f:
        processed_files = set(f.read().splitlines())
else:
    processed_files = set()

# Regex patterns
date_pattern = re.compile(r"(January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}")
author_pattern = re.compile(r"^JJ\s+[A-Z]+(/[A-Z]+)?")
title_pattern = re.compile(r"^[A-Z][A-Z\s\-:,'0-9]+$")

all_articles = []

for filename in sorted(os.listdir(RAW_PDF_DIR)):
    if filename.endswith('.pdf') and filename not in processed_files:
        filepath = os.path.join(RAW_PDF_DIR, filename)
        doc = fitz.open(filepath)
        publisher = None
        for page_num, page in enumerate(doc):
            text = page.get_text().split('\n')
            current_article = {}
            buffer = []
            for i, line in enumerate(text):
                if date_pattern.search(line):
                    current_article["date"] = date_pattern.search(line).group()
                    publisher = publisher or "RepublicaManualEntry"  # Default publisher
                elif author_pattern.match(line):
                    current_article["author"] = line.strip()
                elif title_pattern.match(line) and len(line.strip()) > 10:
                    if buffer and current_article.get("title"):
                        current_article["text"] = "\n".join(buffer).strip()
                        current_article["filename"] = filename
                        current_article["page_number"] = page_num + 1
                        current_article["publisher"] = publisher or "Unknown"
                        current_article["article_id"] = f"{filename}_{page_num}_{i}"
                        all_articles.append(current_article)
                        buffer = []
                        current_article = {}
                    current_article["title"] = line.strip()
                else:
                    buffer.append(line)
            if buffer and current_article.get("title"):
                current_article["text"] = "\n".join(buffer).strip()
                current_article["filename"] = filename
                current_article["page_number"] = page_num + 1
                current_article["publisher"] = publisher or "Unknown"
                current_article["article_id"] = f"{filename}_{page_num}_{len(text)}"
                all_articles.append(current_article)
            else:
                current_article["text"] = "\n".join(buffer).strip()
                current_article["filename"] = filename
                current_article["page_number"] = page_num + 1
                current_article["publisher"] = publisher or "Unknown"
                current_article["article_id"] = f"{filename}_{page_num}_{len(text)}"
                all_articles.append(current_article)

        processed_files.add(filename)

existing = []

# Save articles
if os.path.exists(PROCESSED_JSON_PATH):
    try:
        with open(PROCESSED_JSON_PATH, 'r') as f:
            content = f.read().strip()
            if content:  # only try to parse if not empty
                existing = json.loads(content)
                if not isinstance(existing, list):
                    existing = [existing]
    except json.JSONDecodeError:
        print(f"Warning: {PROCESSED_JSON_PATH} is not valid JSON. Starting fresh.")
else:
    existing = []

existing.extend(all_articles)

with open(PROCESSED_JSON_PATH,  'w') as f:
    json.dump(existing, f, indent=2)

with open(PROCESSED_LOG_PATH, 'w') as f:
    f.write("\n".join(processed_files))

print(f"✅ Done. Extracted {len(all_articles)} new articles.")
