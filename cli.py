"""CLI: python cli.py file.pdf [more.pdf ...] --ask "your question" """
import argparse
import pathlib
import sys

from rag import PDFChatbot


def main() -> int:
    ap = argparse.ArgumentParser(description="Ask questions over PDF(s) with citations.")
    ap.add_argument("pdfs", nargs="+", help="PDF file(s) to index")
    ap.add_argument("--ask", required=True, help="Question to answer")
    args = ap.parse_args()

    bot = PDFChatbot()
    for path in args.pdfs:
        data = pathlib.Path(path).read_bytes()
        n = bot.add_pdf(data, pathlib.Path(path).name)
        print(f"Indexed {path}: {n} chunks", file=sys.stderr)
    ans = bot.ask(args.ask)
    print(ans.text)
    if ans.sources:
        print("\nSources:", ", ".join(sorted({c.citation for c in ans.sources})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
