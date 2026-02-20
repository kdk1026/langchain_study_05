"""
    Hybrid는 LangGraph 필요하므로
    라이브러리 사용법만 확인

    https://docs.langchain.com/oss/javascript/integrations/retrievers/bm25
"""

from langchain_community.retrievers import BM25Retriever

# 텍스트 리스트 준비
retriever = BM25Retriever.from_texts(["foo", "bar", "world", "hello", "foo bar"])

# 'foo'와 가장 연관성 높은 문서 검색
result = retriever.invoke("foo")

print(result)