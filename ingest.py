"""Paper ingestion script.

Usage:
    # Ingest a single PDF
    python ingest.py papers/paper1.pdf

    # Ingest all PDFs in a directory
    python ingest.py papers/

    # List already-indexed sources
    python ingest.py --list
"""

import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from rag import QdrantRAG


async def main():
    rag = QdrantRAG()

    args = sys.argv[1:]
    if not args or args[0] == "--list":
        sources = rag.list_sources()
        if sources:
            print(f"Indexed {len(sources)} paper(s):")
            for s in sources:
                print(f"  • {s}")
        else:
            print("Vector store is empty. Run: ingest.py <pdf>")
        return

    pdfs: list[Path] = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            pdfs.extend(sorted(p.glob("*.pdf")))
        elif p.suffix.lower() == ".pdf":
            pdfs.append(p)
        else:
            print(f"Skipping (not a PDF): {p}")

    if not pdfs:
        print("No PDF files found.")
        return

    total = 0
    for pdf in pdfs:
        print(f"Ingesting: {pdf.name} ... ", end="", flush=True)
        n = await rag.ingest_pdf(str(pdf))
        print(f"{n} chunks")
        total += n

    print(f"\nDone: {total} chunks ingested from {len(pdfs)} paper(s).")


if __name__ == "__main__":
    asyncio.run(main())
