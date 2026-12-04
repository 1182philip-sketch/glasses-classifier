"""
안경 착용 분류 웹앱의 핵심 기능.

- 최종 모델 불러오기 (2차학습: ResNet18 파인튜닝 · SGD lr 0.001 · 입력 224 · 증강 X · 랜덤 시드 43805)
- 사진에서 얼굴 찾아 자르기 (학습 데이터처럼 얼굴이 화면을 가득 채우게)
- 예측 (안경 착용 확률)
- Grad-CAM (모델이 어디를 보고 판단했는지 빨간색으로 표시)

전처리 · 클래스 순서 · Grad-CAM 계산은 2차학습/00_공통함수.ipynb 와 같게 맞췄다.
"""
import os
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

# 아이폰 사진(HEIC)도 열 수 있게 한다. 패키지가 없으면 JPG/PNG 만 지원
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False

# ImageFolder 는 폴더 이름을 알파벳 순으로 정렬하므로 0 = glasses, 1 = no_glasses
CLASSES_KR = ('안경 착용', '안경 미착용')

# 사전학습 모델(ImageNet)과 같은 정규화 값 (학습 때와 같아야 한다)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent                          # 프로젝트 폴더 (glasses-classifier)
MODEL_FILE = 'resnet18-finetune-lr0.001-sgd-224-aug0-all-e10-b32-s43805.pth'   # 07 에서 랜덤 시드로 학습한 최종 모델
HAAR_FILE = APP_DIR / 'haarcascade_frontalface_default.xml'   # OpenCV 얼굴 검출기 (인터넷 없이 쓰려고 함께 둠)


# ---------------------------------------------------------------------------
# 1. 모델
# ---------------------------------------------------------------------------
def find_model_path():
    """
    최종 모델 파일 위치를 찾는다.
    1) 환경 변수 GLASSES_MODEL 에 경로가 있으면 그 파일
    2) 프로젝트의 2차학습/models/ 안의 최종 모델
    3) app 폴더에 직접 넣어 둔 모델 파일
    """
    env = os.environ.get('GLASSES_MODEL')
    if env:
        return Path(env)
    # Mac 은 한글 폴더 이름을 자모 분리(NFD)로 저장할 수 있어서 NFC 로 맞춰 비교한다
    for d in ROOT.iterdir():
        if d.is_dir() and unicodedata.normalize('NFC', d.name) == '2차학습':
            p = d / 'models' / MODEL_FILE
            if p.exists():
                return p
    return APP_DIR / MODEL_FILE


def load_model(path):
    """00_공통함수의 save_model 로 저장한 파일을 불러와 (모델, 입력 크기) 를 반환한다."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    net = models.resnet18(weights=None)                         # 구조만 만들고 (사전학습 가중치 다운로드 안 함)
    net.fc = nn.Linear(net.fc.in_features, len(ckpt['classes']))  # 마지막 층을 2개 클래스로 교체
    net.load_state_dict(ckpt['state_dict'])                     # 학습한 가중치 넣기
    net.eval()
    return net, int(ckpt.get('img_size', 224))


# ---------------------------------------------------------------------------
# 2. 사진 열기 · 얼굴 자르기
# ---------------------------------------------------------------------------
def open_image(file):
    """업로드한 사진을 연다. 아이폰 사진의 회전 정보(EXIF)를 반영해 똑바로 세운다."""
    img = Image.open(file)
    img = ImageOps.exif_transpose(img)
    return img.convert('RGB')


_detector = None


def _face_detector():
    import cv2
    global _detector
    if _detector is None:
        if not hasattr(cv2, 'CascadeClassifier'):   # OpenCV 5 부터는 이 얼굴 검출기가 빠졌다
            raise RuntimeError("설치된 OpenCV(5.x)에는 얼굴 검출기가 없습니다. pip install 'opencv-python<5' 로 4.x 를 설치하세요.")
        path = str(HAAR_FILE)
        if not HAAR_FILE.exists():   # 혹시 파일이 없으면 OpenCV 설치 폴더에서 찾는다
            path = os.path.join(getattr(getattr(cv2, 'data', None), 'haarcascades', ''),
                                'haarcascade_frontalface_default.xml')
        _detector = cv2.CascadeClassifier(path)
        if _detector.empty():
            raise RuntimeError('얼굴 검출기 파일(haarcascade_frontalface_default.xml)을 읽지 못했습니다.')
    return _detector


def find_face_box(img, margin=0.35):
    """
    가장 큰 얼굴을 찾아, 여유(margin)를 둔 정사각형 상자 (왼쪽 x, 위 y, 한 변) 를 반환한다.
    학습 데이터(CelebA · Kaggle)는 얼굴이 화면 대부분을 차지하므로 같은 조건으로 자른다.
    얼굴을 못 찾으면 None.
    """
    import cv2
    W, H = img.size
    # 아이폰 사진은 커서(4032×3024) 줄여서 검출하고, 상자는 원래 크기로 되돌린다
    scale = min(1.0, 1024 / max(W, H))
    small = np.array(img.resize((int(W * scale), int(H * scale))))
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    min_size = max(40, min(gray.shape) // 8)
    faces = _face_detector().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                              minSize=(min_size, min_size))
    if len(faces) == 0:
        return None
    x, y, w, h = [v / scale for v in max(faces, key=lambda f: f[2] * f[3])]   # 가장 큰 얼굴
    side = min(max(w, h) * (1 + 2 * margin), W, H)
    # 중심은 얼굴 중심, 상자가 사진 밖으로 나가지 않게 안쪽으로 밀어 넣는다
    x1 = int(np.clip(x + w / 2 - side / 2, 0, W - side))
    y1 = int(np.clip(y + h / 2 - side / 2, 0, H - side))
    return x1, y1, int(side)


def center_box(img):
    """얼굴을 못 찾았을 때: 사진 가운데 정사각형."""
    W, H = img.size
    side = min(W, H)
    return (W - side) // 2, (H - side) // 2, side


# ---------------------------------------------------------------------------
# 3. 예측 · Grad-CAM
# ---------------------------------------------------------------------------
def _transform(img_size):
    # 검증/테스트 때와 같은 전처리: 크기 맞추기 → 텐서 → 정규화
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def grad_cam(net, x, class_idx):
    """
    Grad-CAM (Selvaraju et al., 2017). ResNet18 의 마지막 블록(layer4) 기준.
    반환: 0~1 히트맵 (입력 크기와 같은 H×W numpy)
    """
    store = {}

    def fwd_hook(module, inp, out):
        store['act'] = out
        out.register_hook(lambda g: store.__setitem__('grad', g))   # 이 층 출력의 기울기 저장

    h = net.layer4.register_forward_hook(fwd_hook)
    try:
        net.zero_grad()
        out = net(x)
        out[0, class_idx].backward()
    finally:
        h.remove()
    weights = store['grad'].mean(dim=(2, 3), keepdim=True)           # 채널별 중요도
    cam = torch.relu((weights * store['act']).sum(dim=1))[0]          # 가중합
    cam = torch.nn.functional.interpolate(cam[None, None], size=x.shape[2:],
                                          mode='bilinear', align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().numpy()


def overlay(face, cam, alpha=0.45):
    """얼굴 사진 위에 히트맵(빨강 = 많이 봄)을 겹친 그림."""
    import matplotlib.cm as cm
    heat = (cm.jet(cam)[:, :, :3] * 255).astype(np.uint8)
    heat = Image.fromarray(heat).resize(face.size)
    return Image.blend(face, heat, alpha)


def predict(net, img_size, img):
    """
    사진 한 장 → 얼굴 자르기 → 예측 → Grad-CAM.
    반환: dict(prob_glasses, pred, label, face, cam_image, box, found, error)
    """
    error = None
    try:
        box = find_face_box(img)
    except RuntimeError as e:      # 얼굴 검출기를 쓸 수 없으면 가운데를 잘라서라도 판단한다
        box, error = None, str(e)
    found = box is not None
    if not found:
        box = center_box(img)
    x1, y1, side = box
    face = img.crop((x1, y1, x1 + side, y1 + side)).resize((img_size, img_size), Image.BILINEAR)

    x = _transform(img_size)(face).unsqueeze(0)
    with torch.no_grad():
        prob = torch.softmax(net(x), dim=1)[0]
    pred = int(prob.argmax())
    cam = grad_cam(net, x.clone().requires_grad_(True), pred)
    return {
        'prob_glasses': float(prob[0]),    # 0번 클래스 = 안경 착용
        'pred': pred,
        'label': CLASSES_KR[pred],
        'face': face,
        'cam_image': overlay(face, cam),
        'box': box,
        'found': found,
        'error': error,
    }
