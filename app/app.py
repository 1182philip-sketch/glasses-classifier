"""
안경 착용 분류 웹앱 (로컬 실행)

실행:  프로젝트 폴더(glasses-classifier)에서
    streamlit run app/app.py

- 맥북 카메라로 찍거나 사진을 올리면 얼굴을 찾아 자르고,
  안경 착용 여부 · 확률 · Grad-CAM(모델이 본 곳)을 보여준다
- data 폴더가 있으면 예시 사진(Kaggle 의 AI 생성 얼굴)으로 바로 해 볼 수 있다

화면 구성은 비슷한 AI 사진 서비스(remove.bg, Photoroom, Hugging Face 분류 데모 등)를 참고했다:
  제목 → 왼쪽 입력 카드 · 오른쪽 결과 카드(판정 + 클래스별 확률 막대 + 사진 비교) → 예시 사진
"""
import sys
import unicodedata
from pathlib import Path

import streamlit as st
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 같은 폴더의 core.py 불러오기
import core  # noqa: E402

st.set_page_config(page_title='안경 판별기', page_icon='👓', layout='wide')

# ---------------- 디자인 ----------------
# 파란 포인트 하나, 둥근 카드, Pretendard 글꼴 (인터넷이 없으면 Mac 기본 글꼴)
# 라이트 / 다크 모드에 따라 색을 바꾼다 (Mac 설정이나 Streamlit 메뉴의 테마를 따름)
try:
    DARK = st.context.theme.type == 'dark'
except Exception:          # 아주 오래된 Streamlit 이면 라이트로
    DARK = False
if DARK:
    BG, CARD, INK, MUTED, LINE, SOFT = '#0F1115', '#171A21', '#F3F4F6', '#A1A8B3', '#2C313B', '#1F232B'
    BLUE, OTHER, SHADOW = '#4F8DF7', '#5B6372', '0 12px 32px rgba(0, 0, 0, 0.45)'
else:
    BG, CARD, INK, MUTED, LINE, SOFT = '#FFFFFF', '#FFFFFF', '#111827', '#6B7280', '#E5E7EB', '#F5F6F8'
    BLUE, OTHER, SHADOW = '#2563EB', '#9CA3AF', '0 12px 32px rgba(17, 24, 39, 0.07)'
st.markdown(f"""
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');
html, body, .stApp, .stMarkdown, p, label, button, input {{
  font-family: 'Pretendard', 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif !important;
}}
.stApp {{ background: {BG}; color: {INK}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; max-width: 1160px; }}

.nav {{ display: flex; align-items: center; justify-content: space-between; padding: 4px 0 26px; }}
.brand {{ font-weight: 800; font-size: 20px; color: {INK}; letter-spacing: -0.02em; }}
.nav-meta {{ color: {MUTED}; font-size: 14px; }}

.hero-title {{ color: {INK}; font-size: 38px; font-weight: 800; line-height: 1.25; letter-spacing: -0.03em; margin: 6px 0 10px; }}
.hero-sub {{ font-size: 17px; color: {MUTED}; line-height: 1.6; margin-bottom: 14px; }}
.chips {{ display: flex; gap: 8px; flex-wrap: wrap; }}
.chip {{ background: {SOFT}; border: 1px solid {LINE}; border-radius: 999px; padding: 6px 12px;
         font-size: 13px; color: {INK}; }}
.chip b {{ color: {BLUE}; }}

/* 입력 카드 · 결과 카드: 둥근 흰 카드 + 은은한 그림자 */
.st-key-input_card, .st-key-result_card {{
  border-radius: 20px; border: 1px solid {LINE}; background: {CARD};
  box-shadow: {SHADOW}; padding: 22px 22px 18px;
}}
.card-title {{ font-weight: 800; font-size: 18px; margin-bottom: 2px; letter-spacing: -0.01em; }}
.card-sub {{ color: {MUTED}; font-size: 14px; margin-bottom: 8px; }}

.section-title {{ font-size: 22px; font-weight: 800; letter-spacing: -0.02em; margin: 34px 0 4px; }}
.section-sub {{ color: {MUTED}; font-size: 14px; margin-bottom: 14px; }}

.verdict {{ color: {INK}; font-size: 30px; font-weight: 800; letter-spacing: -0.02em; margin: 2px 0 14px; }}
.bar-row {{ margin-bottom: 14px; }}
.bar-head {{ display: flex; justify-content: space-between; font-size: 15px; margin-bottom: 6px; }}
.bar-head b {{ font-variant-numeric: tabular-nums; }}
.bar {{ height: 10px; background: {LINE}; border-radius: 999px; overflow: hidden; }}
.bar > div {{ height: 100%; border-radius: 999px; }}
.hint {{ color: {MUTED}; font-size: 13px; line-height: 1.6; margin-top: 8px; }}
.empty {{ border: 2px dashed {LINE}; border-radius: 16px; padding: 70px 20px; text-align: center; color: {MUTED}; line-height: 1.7; }}

.stButton > button {{ border-radius: 10px; }}
[data-testid="stImageCaption"], [data-testid="caption"] {{ color: {MUTED} !important; }}
.section-title, .card-title {{ color: {INK}; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource   # 모델은 처음 한 번만 불러오고 재사용
def get_model():
    path = core.find_model_path()
    if not path.exists():
        return None, None, path
    net, img_size = core.load_model(path)
    return net, img_size, path


def example_photos():
    """
    data 폴더에 있는 Kaggle 사진(AI 가 만든 가상 얼굴) 중 예시 4장.
    data 폴더가 없으면(예: GitHub 에서 받은 경우) 빈 목록 → 예시 칸을 숨긴다.
    """
    root = None
    for d in core.ROOT.iterdir():
        if unicodedata.normalize('NFC', d.name) == 'data':
            root = d / 'raw' / 'glasses-or-no-glasses' / 'faces-spring-2020' / 'faces-spring-2020'
    if root is None or not root.exists():
        return []
    picks = [('face-2.png', '안경 쓴 얼굴'), ('face-3.png', '안경 쓴 얼굴'),
             ('face-1.png', '안경 벗은 얼굴'), ('face-4.png', '안경 벗은 얼굴')]
    return [(root / f, cap) for f, cap in picks if (root / f).exists()]


# ---------------- 상단 ----------------
st.markdown('<div class="nav"><div class="brand">👓 안경 판별기</div>'
            '<div class="nav-meta">2026 컴퓨터비전응용 팀 프로젝트</div></div>', unsafe_allow_html=True)

net, img_size, model_path = get_model()
if net is None:
    st.error(f'모델 파일을 찾지 못했어요: `{model_path}`\n\n'
             f'`{core.MODEL_FILE}` 파일을 `2차학습/models/` 또는 `app/` 폴더에 넣고 다시 실행하세요.')
    st.stop()

st.markdown("""
<div class="hero-title">사진 한 장으로 안경 착용을 판별해요</div>
<div class="hero-sub">카메라로 찍거나 사진을 올리면 얼굴을 찾아 판별하고, 모델이 얼굴의 어디를 보고 판단했는지도 보여 드려요.</div>
<div class="chips">
  <span class="chip">테스트 정확도 <b>99.12%</b></span>
  <span class="chip">ResNet18 파인튜닝</span>
  <span class="chip">인터넷 없이 내 컴퓨터에서 실행</span>
</div>
""", unsafe_allow_html=True)
st.write('')

left, right = st.columns([1, 1.15], gap='large')

# ---------------- 왼쪽: 사진 넣기 ----------------
with left:
    with st.container(key='input_card'):
        st.markdown('<div class="card-title">사진 넣기</div>'
                    '<div class="card-sub">얼굴이 화면 가운데에 크게 나오면 더 정확해요.</div>',
                    unsafe_allow_html=True)
        mode = st.segmented_control('입력 방법', ['카메라로 찍기', '사진 올리기'], default='카메라로 찍기',
                                    label_visibility='collapsed') or '카메라로 찍기'
        if mode == '카메라로 찍기':
            # 브라우저가 카메라 사용을 물으면 '허용'을 누른다 (Mac 의 localhost 에서만 동작)
            file = st.camera_input('사진 찍기', label_visibility='collapsed')
        else:
            types = ['jpg', 'jpeg', 'png', 'webp'] + (['heic', 'heif'] if core.HEIC_OK else [])
            file = st.file_uploader('사진 올리기 (아이폰 HEIC 사진도 돼요)', type=types)

# ---------------- 아래: 예시 사진 (data 폴더가 있을 때만) ----------------
examples = example_photos()
if examples:
    st.markdown('<div class="section-title">사진이 없나요? 예시로 해 보세요</div>'
                '<div class="section-sub">학습에 쓴 Kaggle 데이터의 AI 생성 얼굴이에요 (실제 인물 아님).</div>',
                unsafe_allow_html=True)
    cols = st.columns([1, 1, 1, 1, 2.2])           # 썸네일은 작게, 오른쪽은 비움
    for i, (col, (path, cap)) in enumerate(zip(cols, examples)):
        col.image(str(path), caption=cap, width='stretch')
        if col.button('판별하기', key=f'ex{i}', width='stretch'):
            st.session_state['example'] = str(path)

# 새로 찍거나 올린 사진이 있으면 그 사진, 없으면 고른 예시 사진
source = file if file is not None else st.session_state.get('example')

# ---------------- 오른쪽: 판별 결과 ----------------
with right:
    with st.container(key='result_card'):
        st.markdown('<div class="card-title">판별 결과</div>', unsafe_allow_html=True)
        if source is None:
            st.markdown('<div class="empty">사진을 찍거나 올리면<br>여기에 결과가 나와요.</div>',
                        unsafe_allow_html=True)
            st.stop()

        try:
            img = core.open_image(source)
        except Exception as e:   # 열 수 없는 파일 (HEIC 인데 pillow-heif 가 없는 경우 등)
            st.error(f'사진을 열지 못했어요: {e}\n\nJPG 나 PNG 로 다시 올려 주세요.')
            st.stop()

        with st.spinner('판별하는 중...'):
            r = core.predict(net, img_size, img)

        p = r['prob_glasses']
        verdict = '안경을 썼어요' if r['pred'] == 0 else '안경을 안 썼어요'
        rows = [('안경 착용', p, BLUE), ('안경 미착용', 1 - p, OTHER)]
        rows.sort(key=lambda t: -t[1])                 # 확률이 높은 쪽을 위에
        bars = ''.join(
            f'<div class="bar-row"><div class="bar-head"><span>{name}</span><b>{v * 100:.1f}%</b></div>'
            f'<div class="bar"><div style="width:{max(v * 100, 1):.1f}%; background:{c};"></div></div></div>'
            for name, v, c in rows)
        st.markdown(f'<div class="verdict">{verdict}</div>{bars}', unsafe_allow_html=True)

        if r.get('error'):
            st.warning(r['error'])
        elif not r['found']:
            st.warning('얼굴을 찾지 못해 사진 가운데를 잘라서 판단했어요. '
                       '얼굴이 화면의 1/4 이상 되게, 정면으로 다시 찍어 보세요.')

        a, b = st.columns(2)
        a.image(r['face'], caption='모델에 넣은 얼굴', width='stretch')
        b.image(r['cam_image'], caption='모델이 주목한 곳 (빨간색일수록 크게 반영)', width='stretch')
        st.markdown('<p class="hint">주목한 곳은 ResNet18 마지막 층(7×7 칸) 기준이라 위치가 대략적으로 표시돼요.</p>',
                    unsafe_allow_html=True)

        with st.expander('넣은 사진 전체 보기'):
            # 원본 사진에 모델에 넣은 부분을 상자로 표시
            x1, y1, side = r['box']
            shown = img.copy()
            ImageDraw.Draw(shown).rectangle([x1, y1, x1 + side, y1 + side], outline=(37, 99, 235),
                                            width=max(4, img.width // 150))
            st.image(shown, caption='파란 상자 = 모델에 넣은 부분', width='stretch')
