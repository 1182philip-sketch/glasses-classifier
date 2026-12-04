# 웹앱 데모 — 안경 썼을까?

**맥북 카메라로 바로 찍거나** 사진을 올리면 얼굴을 찾아 자르고, **안경 착용 여부 · 확률 · Grad-CAM(모델이 본 곳)** 을 보여준다.
인터넷 서버 없이 내 컴퓨터에서만 돈다.

## 준비
1. 패키지 설치 (프로젝트 폴더에서)
   ```bash
   pip install -r app/requirements.txt
   ```
   - `opencv-python` 은 **5 미만(4.x)** 이어야 한다. 5.x 에는 얼굴 검출기가 빠져 있다.
2. 최종 모델 파일 `resnet18-finetune-lr0.001-sgd-224-aug0-all-e10-b32-s43805.pth` 를
   `2차학습/models/` 또는 `app/` 폴더에 둔다. (용량 때문에 GitHub 에는 올리지 않음)

## 실행
```bash
streamlit run app/app.py
```
- Mac 브라우저: 터미널에 나오는 `Local URL` (http://localhost:8501)
  → `📷 카메라로 찍기` 에서 카메라 사용을 허용하고 버튼을 누르면 바로 판단한다
- **아이폰**: Mac 과 같은 Wi-Fi 에서 `Network URL` (http://192.168.x.x:8501) 을 Safari 로 열고,
  사진 올리기 → `사진 찍기` 로 그 자리에서 찍어 올린다.

## 파일
| 파일 | 내용 |
|---|---|
| `app.py` | 화면 (Streamlit) |
| `core.py` | 모델 불러오기 · 얼굴 자르기 · 예측 · Grad-CAM |
| `haarcascade_frontalface_default.xml` | OpenCV 얼굴 검출기 (인터넷 없이 쓰려고 함께 둠) |
| `requirements.txt` | 필요한 패키지 |

## 잘 찍는 요령
- 얼굴이 화면의 1/4 이상 크게, 정면으로
- 얼굴을 못 찾으면 사진 가운데를 잘라서 판단하고 경고를 띄운다
