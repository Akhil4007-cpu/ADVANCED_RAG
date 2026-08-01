"""Document Loader — load text from CSV, TXT, DOCX, XLSX, and markdown."""

import os
from pathlib import Path

import pandas as pd
from langchain_core.documents import Document


def _load_csv(path: str):
    try:
        df = pd.read_csv(
            path,
            encoding="utf-8",
            engine="python",
            sep=None,
            on_bad_lines="skip",
        )
    except Exception:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        return [Document(page_content=text, metadata={"source": Path(path).name, "type": "csv", "warning": "CSV parse fallback"})]

    documents = []
    for idx, row in df.iterrows():
        row_data = [str(v) for v in row.tolist() if pd.notna(v)]
        text = "\n".join(row_data).strip()
        metadata = {
            "id": str(idx),
            "source": Path(path).name,
            "type": "csv",
        }
        metadata.update({str(col): str(row[col]) for col in row.index if pd.notna(row[col])})
        documents.append(Document(page_content=text, metadata=metadata))
    return documents


def _load_txt(path: str):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return [Document(page_content=text, metadata={"source": Path(path).name, "type": "txt"})]


def _load_docx(path: str):
    try:
        import docx
    except ImportError as exc:
        raise RuntimeError("python-docx is required to load .docx files. Install it with `pip install python-docx`.") from exc

    doc = docx.Document(path)
    text = "\n\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    return [Document(page_content=text, metadata={"source": Path(path).name, "type": "docx"})]


def _load_xlsx(path: str):
    xls = pd.ExcelFile(path)
    documents = []
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet_name)
        if df.empty:
            continue
        rows = []
        for _, row in df.iterrows():
            row_text = " ".join([str(v) for v in row.tolist() if pd.notna(v)])
            if row_text:
                rows.append(row_text)
        text = "\n".join(rows).strip()
        documents.append(
            Document(
                page_content=text,
                metadata={"source": Path(path).name, "sheet": sheet_name, "type": "xlsx"},
            )
        )
    return documents


def _load_doc(path: str):
    try:
        import textract
    except ImportError as exc:
        raise RuntimeError(
            ".doc support requires textract. Install with `pip install textract` or upload .docx instead."
        ) from exc

    text = textract.process(path).decode("utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"source": Path(path).name, "type": "doc"})]


def load_documents(file_path: str):
    """Load documents from a supported file path."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return _load_csv(file_path)
    if suffix in {".txt", ".md"}:
        return _load_txt(file_path)
    if suffix == ".doc":
        return _load_doc(file_path)
    if suffix == ".docx":
        return _load_docx(file_path)
    if suffix in {".xls", ".xlsx"}:
        return _load_xlsx(file_path)

    raise ValueError(
        f"Unsupported file format: {suffix}. Supported formats: CSV, TXT, MD, DOC, DOCX, XLS, XLSX."
    )
