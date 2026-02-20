"""
    Hybrid는 LangGraph 필요하므로
    라이브러리 사용법만 확인

    https://bab2min.github.io/kiwipiepy/v0.22.2/kr/
"""

from kiwipiepy import Kiwi
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

# 1. Kiwi 형태소 분석기 준비
kiwi = Kiwi()

# 전처리 함수 정의 (명사, 동사, 형용사 등 의미 있는 품사만 추출하거나 전체를 추출)
def korean_tokenizer(text):
    # kiwi.tokenize()는 토큰 정보를 반환하므로, 거기서 단어 형태(form)만 추출
    return [token.form for token in kiwi.tokenize(text)]

# 2. 문서 데이터
docs = [
    Document(page_content="RAG 시스템을 구축할 때는 검색기의 성능이 매우 중요합니다."),
    Document(page_content="한국어는 교착어이므로 형태소 분석이 필수적입니다."),
    Document(page_content="BM25는 키워드 기반의 희소 검색(Sparse Retrieval) 알고리즘입니다."),
    Document(page_content="벡터 검색은 문맥을 잘 파악하지만 고유명사 검색에 약할 수 있습니다."),
]

# 3. BM25 검색기 생성 (preprocess_func에 한국어 토크나이저 주입)
retriever = BM25Retriever.from_documents(
    docs,
    preprocess_func=korean_tokenizer
)

result = retriever.invoke("형태소 분석은 왜 해야하나요?")

print(f"검색 결과: {result[0].page_content}")