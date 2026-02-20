import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain.agents import create_agent

load_dotenv()
openai_api_key = os.getenv('OPENAI_API_KEY')

model = init_chat_model("gpt-5", api_key=openai_api_key)

# response = model.invoke("ARKK 펀드의 Tesla 투자 비중이 어떻게 돼?")
# print(response)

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
db = Chroma(
    collection_name="rag_collection",
    embedding_function=cached_embedder,
    persist_directory=CHROMA_PATH,
    collection_metadata={"hnsw:space": "cosine"}  # 옵션: "cosine", "l2" (유클리드), "ip" (내적)
)

retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3
    }
)

@tool
def search_portfolio(query: str):
    """
    ARKK ETF의 포트폴리오 정보를 검색할 때 사용합니다.
    특정 기업의 보유 비중, 주식 수, 가치 등을 찾을 때 이 도구를 호출하세요.
    """
    docs = retriever.invoke(query)
    return "\n".join([doc.page_content for doc in docs])

tools = [search_portfolio]

agent = create_agent(
    model=model,
    tools=tools,
)

response = agent.invoke(
    {"messages": [{"role": "user", "content": "ARKK 펀드의 Tesla 투자 비중이 어떻게 돼?"}]},
)

print(response['messages'][-1].content)
print()
print(response)