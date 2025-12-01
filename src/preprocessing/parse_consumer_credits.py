import re
import pdfplumber
import pandas as pd
from pathlib import Path

PDF_PATH = Path("../../dataset/consumer_credits.pdf")


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Concatenate text from all pages of the PDF."""
    all_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            all_text.append(page.extract_text() or "")
    return "\n".join(all_text)


def extract_series(text: str):
    """
    Extract the numeric series for consumer loans (1–2 years)
    from the full PDF text in a robust way.
    """
    text_lower = text.lower()

    start_phrase = "persoane fizice"
    end_phrase = "în raportul dat"

    start_idx = text_lower.find(start_phrase)
    end_idx = text_lower.find(end_phrase)

    if start_idx == -1:
        raise RuntimeError("Couldn't find the start phrase 'persoane fizice' in the PDF text.")
    if end_idx == -1:
        raise RuntimeError("Couldn't find the end phrase 'în raportul dat' in the PDF text.")
    if end_idx <= start_idx:
        raise RuntimeError("End phrase occurs before start phrase – text order unexpected.")

    series_chunk = text[start_idx:end_idx]

    series_chunk = " ".join(series_chunk.split())

    numbers = re.findall(r"\d+[.,]\d+", series_chunk)
    if not numbers:
        print(series_chunk)
        raise RuntimeError("No numbers found in the chunk between start and end phrases.")

    values = [float(x.replace(",", ".")) for x in numbers]
    return values


def build_dataframe(values):
    """
    Build a DataFrame with a monthly date index starting Jan 2013.
    """
    start_date = "2013-01-01"
    periods = len(values)

    dates = pd.date_range(start=start_date, periods=periods, freq="MS")
    df = pd.DataFrame(
        {
            "date": dates,
            "volume_mil_lei": values,
        }
    ).set_index("date")
    return df

def parse():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found at {PDF_PATH.resolve()}")

    print("Reading PDF...")
    text = extract_text_from_pdf(PDF_PATH)

    print("Extracting numeric series...")
    values = extract_series(text)
    print(f"Found {len(values)} monthly observations.")

    print("Building DataFrame...")
    df = build_dataframe(values)
    print(df.head())
    print(df.tail())

    return df

