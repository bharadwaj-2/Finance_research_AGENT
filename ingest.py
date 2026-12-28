"""python ingest.py data/file.pdf --company Infosys --year 2025"""
import argparse

from src.rag_pipeline import FinancialRAGPipeline

p = argparse.ArgumentParser()
p.add_argument("file")
p.add_argument("--company", required=True)
p.add_argument("--year", required=True)
p.add_argument("--type", default="Annual Report")
a = p.parse_args()

rag = FinancialRAGPipeline()
docs = rag.load_pdf(a.file)
rag.ingest(rag.add_metadata(docs, a.type, a.company, a.year))
