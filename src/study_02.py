"""
    https://docs.langchain.com/oss/python/integrations/document_loaders

    https://docs.langchain.com/oss/python/integrations/document_loaders/pymupdf
"""

import pprint
from langchain_community.document_loaders import PyMuPDFLoader

file_path = "D:/_Develop/BackEnd/Pyhon/AI Agent Study/langchain_study_05/src/ARK_INNOVATION_ETF_ARKK_HOLDINGS.pdf"
loader = PyMuPDFLoader(file_path)

docs = loader.load()
print(docs[0])
print()
print(len(docs))

print()

pprint.pp(docs[0].metadata)

print()

print(docs[0].page_content[:100])