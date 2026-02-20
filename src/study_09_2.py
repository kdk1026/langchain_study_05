"""
    Hybrid는 LangGraph 필요하므로
    라이브러리 사용법만 확인

    https://docs.langchain.com/oss/javascript/integrations/retrievers/bm25
"""

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

retriever = BM25Retriever.from_documents([
    Document(page_content="사과는"),
    Document(page_content="사과합니다."),
    Document(page_content="사과 팝니다."),
])

result = retriever.invoke("사과드립니다.")

print(result)