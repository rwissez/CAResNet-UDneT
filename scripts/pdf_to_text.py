"""把 PDF 文本抽取到 txt，供后续阅读/分析。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))

from pypdf import PdfReader  # noqa: E402

OUT = ROOT / "reports" / "_pdf_text"
OUT.mkdir(parents=True, exist_ok=True)

for pdf in sys.argv[1:]:
    p = Path(pdf)
    if not p.is_absolute():
        p = ROOT / p
    reader = PdfReader(str(p))
    chunks = []
    for i, page in enumerate(reader.pages):
        try:
            t = page.extract_text() or ""
        except Exception as exc:
            t = f"[extract error: {exc}]"
        chunks.append(f"\n===== page {i + 1} =====\n{t}")
    text = "".join(chunks)
    dst = OUT / (p.stem + ".txt")
    dst.write_text(text, encoding="utf-8")
    print(f"{p.name}: {len(reader.pages)} pages, {len(text)} chars -> {dst}")
