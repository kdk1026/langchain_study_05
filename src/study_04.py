from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

file_path = "D:/_Develop/BackEnd/Pyhon/AI Agent Study/langchain_study_05/src/ARK_INNOVATION_ETF_ARKK_HOLDINGS.pdf"
loader = PDFPlumberLoader(file_path)

docs = loader.load()

"""
    최적 chunk_size, chunk_overlap는 문서의 성격에 따라 다르지만 작게 설정하는게 좋으며,
    테스트 하면서 최적을 찾아야 함
"""
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=0
)

recursive_docs = text_splitter.split_documents(docs)

print(recursive_docs)
print()
print(len(recursive_docs))

print()

print(recursive_docs[0].page_content)
print()
print(len(recursive_docs[0].page_content))