"""
    https://docs.langchain.com/oss/python/integrations/vectorstores

    https://docs.langchain.com/oss/python/integrations/vectorstores#chroma
"""

"""
    chroma의 경우, 파이썬 최신 버전보다는 2~3 이전 버전 설치 필요

    2026년 기준
    3.10 / 3.11 이 AI, 딥러닝, LangChain 개발 시 가장 안전함.
"""

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma


load_dotenv()
openai_api_key = os.getenv('OPENAI_API_KEY')

# 1. 실제 계산을 담당할 핵심 임베딩 모델
underlying_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=openai_api_key)

# 2. 캐시 데이터를 저장할 물리적 위치
store = LocalFileStore("./cache/")

# 3. 캐시 지원 임베딩 래퍼(Wrapper) 생성
cached_embedder = CacheBackedEmbeddings.from_bytes_store(
    underlying_embeddings,
    store,  # 결과를 저장하고 불러올 저장소 객체
    namespace=underlying_embeddings.model   # 충돌 방지용 이름표
)

file_path = "D:/_Develop/BackEnd/Pyhon/AI Agent Study/langchain_study_05/src/ARK_INNOVATION_ETF_ARKK_HOLDINGS.pdf"
loader = PDFPlumberLoader(file_path)

docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=0
)

recursive_docs = text_splitter.split_documents(docs)

# 1. DB 경로 설정
CHROMA_PATH = "./chroma_db"

# 2. Store 생성
db = Chroma.from_documents(
    documents=recursive_docs,
    embedding=cached_embedder,
    persist_directory=CHROMA_PATH,
    collection_name="rag_collection"
)

query = "Tesla 투자 비중이 얼마나 되나요?"
results = db.similarity_search(query, k=1)

print(results)
print()
print(len(results))
print()
print(f"검색된 문서 내용:\n{results[0].page_content}")