"""
    https://docs.langchain.com/oss/python/integrations/document_loaders

    https://docs.langchain.com/oss/python/integrations/document_loaders/pdfplumber
"""

import pprint
from langchain_community.document_loaders import PDFPlumberLoader

# init
loader = PDFPlumberLoader("D:/_Develop/BackEnd/Pyhon/AI Agent Study/langchain_study_05/src/ARK_INNOVATION_ETF_ARKK_HOLDINGS.pdf")

# load
docs = loader.load()
print(docs)
print()
print(len(docs))

print()

pprint.pp(docs[0].metadata)

print()

print(docs[0].page_content[:100])
print()
print(docs[1].page_content[:500])