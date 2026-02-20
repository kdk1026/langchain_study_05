"""
    Hybrid는 LangGraph 필요하므로
    라이브러리 사용법만 확인

    https://bab2min.github.io/kiwipiepy/v0.22.2/kr/
"""

from kiwipiepy import Kiwi

# 1. Kiwi 형태소 분석기 준비
kiwi = Kiwi()

# 전처리 함수 정의 (명사, 동사, 형용사 등 의미 있는 품사만 추출하거나 전체를 추출)
def korean_tokenizer(text):
    # kiwi.tokenize()는 토큰 정보를 반환하므로, 거기서 단어 형태(form)만 추출
    return [token.form for token in kiwi.tokenize(text)]

result = korean_tokenizer("사과드립니다.")

print(result)