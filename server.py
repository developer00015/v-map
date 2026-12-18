import os, io, sys, base64, uuid, time, zipfile, json, logging, threading
import numpy as np
from flask import Flask, request, jsonify, send_from_directory, send_file, redirect
from flask_cors import CORS
from werkzeug.exceptions import HTTPException
from PIL import Image, UnidentifiedImageError
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import cv2

# ============================================================
# 설정
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 체크포인트 경로 (환경변수 VMAP_CHECKPOINT로 변경 가능)
CHECKPOINT_PATH = os.environ.get(
    "VMAP_CHECKPOINT",
    os.path.join(BASE_DIR, "checkpoints", "epoch_300_inference_fp16.pt"),
)
IMG_SIZE = 256

# 종양 강조 파라미터 (시각화용)
TUMOR_BOOST = 0.1
BACKGROUND_GRAY = 0.2

# 신뢰도/면적비율 임계값
MASK_THRESHOLD = 0.3          # sigmoid > 0.3 → 종양 픽셀 (낮춰서 가장자리도 포함)
BRAIN_THRESHOLD = 0.05        # 회색조 > 0.05 → 뇌 영역 (배경 제외)

# 뇌 영역 중앙 크롭 비율 (위아래 각 1/4, 좌우 각 1/8 제외)
CROP_TOP    = 0.25            # 위에서 25% 자름
CROP_BOTTOM = 0.25            # 아래에서 25% 자름
CROP_LEFT   = 0.125           # 왼쪽에서 12.5% 자름
CROP_RIGHT  = 0.125           # 오른쪽에서 12.5% 자름

# 업로드 / 세션 제한
MAX_FILES = 1000
MAX_UPLOAD_MB = 300
SESSION_TTL_SEC = 2 * 60 * 60   # 마지막 조회 후 2시간 지나면 삭제
MAX_SESSIONS = 10               # 초과 시 오래된 세션부터 삭제

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("vmap")
logger.info("서버 시작: device=%s", device)

# ============================================================
# 전처리 (학습/추론 코드와 동일)
# ============================================================
def apply_clahe(pil_img):
    """모델 입력용 CLAHE (시각화용 X)"""
    arr = np.array(pil_img)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    arr = clahe.apply(arr)
    return Image.fromarray(arr)

tf_model = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize((0.5,), (0.5,)),
])

tf_vis = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
])

def denorm(x):
    return (x * 0.5 + 0.5).clamp(0, 1)

# ============================================================
# 모델 정의 (학습 코드와 완전히 동일)
# ============================================================
def CBR(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, 1, 1),
        nn.BatchNorm2d(b),
        nn.ReLU(),
    )

class MaskUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1 = nn.Sequential(CBR(1, 64), CBR(64, 64))
        self.p1 = nn.MaxPool2d(2)
        self.d2 = nn.Sequential(CBR(64, 128), CBR(128, 128))
        self.p2 = nn.MaxPool2d(2)
        self.d3 = nn.Sequential(CBR(128, 256), CBR(256, 256))
        self.p3 = nn.MaxPool2d(2)
        self.b  = nn.Sequential(CBR(256, 512), CBR(512, 512), nn.Dropout2d(0.5))
        self.u3 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.c3 = nn.Sequential(CBR(512, 256), CBR(256, 256))
        self.u2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.c2 = nn.Sequential(CBR(256, 128), CBR(128, 128))
        self.u1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.c1 = nn.Sequential(CBR(128, 64), CBR(64, 64))
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(self.p1(d1))
        d3 = self.d3(self.p2(d2))
        b  = self.b(self.p3(d3))
        u3 = self.c3(torch.cat([self.u3(b),  d3], 1))
        u2 = self.c2(torch.cat([self.u2(u3), d2], 1))
        u1 = self.c1(torch.cat([self.u1(u2), d1], 1))
        return torch.sigmoid(self.out(u1))

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(2, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 1, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.model(x)

# ============================================================
# 종양 강조 (학습/추론 코드와 동일)
# ============================================================
def enhance_tumor_contrast(img, mask, tumor_boost=0.1, background_gray=0.2):
    mask = torch.clamp(mask, 0.0, 1.0)
    mask = mask ** 2
    bg = 1.0 - mask
    enhanced = img.clone()
    enhanced = enhanced * (1.0 - background_gray * bg) + 0.5 * background_gray * bg
    enhanced = enhanced + tumor_boost * mask
    enhanced = enhanced.clamp(0.0, 1.0)
    return enhanced

# ============================================================
# 모델 로드
# ============================================================
try:
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"체크포인트 없음: {CHECKPOINT_PATH}")

    mask_net  = MaskUNet().to(device)
    generator = Generator().to(device)

    # weights_only: 가중치만 로드
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    mask_net.load_state_dict(ckpt["mask_net"])
    generator.load_state_dict(ckpt["generator"])
    mask_net.eval()
    generator.eval()

    total = sum(p.numel() for p in mask_net.parameters()) + \
            sum(p.numel() for p in generator.parameters())
    logger.info("모델 로드 완료: %s (파라미터 %s개)", os.path.basename(CHECKPOINT_PATH), f"{total:,}")

except Exception:
    logger.exception("모델 로드 실패, 서버를 시작하지 않습니다")
    sys.exit(1)

# ============================================================
# 단일 이미지 추론 (배치 1장)
# ============================================================
def run_inference(pil_pre):
    """
    입력: PIL grayscale 이미지 (pre)
    출력: dict {
        'pre_b64', 'fake_b64', 'mask_b64',
        'area_ratio', 'confidence',
        'tumor_pixels', 'brain_pixels'
    }
    """
    # --- 텐서 변환 ---
    pre_clahe = apply_clahe(pil_pre)
    pre_tensor = tf_model(pre_clahe).unsqueeze(0).to(device)
    pre_vis_tensor = tf_vis(pil_pre).to(device)  # 시각화용 (CLAHE X)

    # --- 추론 ---
    with torch.no_grad():
        pred_mask = mask_net(pre_tensor)              # (1,1,H,W), sigmoid
        fake_post = generator(torch.cat([pre_tensor, pred_mask], dim=1))

    fake_denorm = denorm(fake_post)
    enhanced_fake = enhance_tumor_contrast(
        fake_denorm[0], pred_mask[0],
        tumor_boost=TUMOR_BOOST,
        background_gray=BACKGROUND_GRAY
    )

    # --- numpy 변환 ---
    pre_np  = pre_vis_tensor[0].cpu().numpy()              # (H,W) [0,1]
    fake_np = enhanced_fake[0].cpu().numpy()                    # (H,W) [0,1]
    mask_np = pred_mask[0, 0].cpu().numpy()                # (H,W) [0,1] sigmoid

    # --- 원본의 까만 배경을 AI 결과에도 적용 ---
    bg_mask = pre_np <= BRAIN_THRESHOLD
    fake_np = fake_np.copy()
    fake_np[bg_mask] = 0.0

    # --- 신뢰도: 마스크 영역(> MASK_THRESHOLD) 평균 sigmoid ---
    tumor_region = mask_np > MASK_THRESHOLD
    n_tumor = int(tumor_region.sum())
    if n_tumor > 0:
        confidence = float(mask_np[tumor_region].mean()) * 100.0
    else:
        confidence = 0.0

    # --- 면적 비율: (중앙 크롭 + 어두운 배경 제외) 영역 기준 ---
    H, W = pre_np.shape
    y0, y1 = int(H * CROP_TOP), int(H * (1 - CROP_BOTTOM))
    x0, x1 = int(W * CROP_LEFT), int(W * (1 - CROP_RIGHT))

    # 중앙 크롭 마스크 (해당 영역만 True)
    crop_mask = np.zeros_like(pre_np, dtype=bool)
    crop_mask[y0:y1, x0:x1] = True

    # 뇌 영역 = 중앙 크롭 ∩ 밝은 픽셀 (배경 제외)
    brain_region = crop_mask & (pre_np > BRAIN_THRESHOLD)
    n_brain = int(brain_region.sum())

    # 종양도 같은 영역 안에서만 세기 (공평한 비교)
    tumor_in_brain = tumor_region & brain_region
    n_tumor_in_brain = int(tumor_in_brain.sum())

    if n_brain > 0:
        area_ratio = (n_tumor_in_brain / n_brain) * 100.0
    else:
        area_ratio = 0.0

    # --- base64 인코딩 ---
    def to_b64(arr01):
        arr_u8 = (np.clip(arr01, 0, 1) * 255).astype(np.uint8)
        pil = Image.fromarray(arr_u8)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def to_b64_rgb(arr_rgb_u8):
        pil = Image.fromarray(arr_rgb_u8, mode="RGB")
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    # --- 마스크 오버레이: 원본 위에 빨간색 종양 영역 표시 ---
    pre_u8 = (np.clip(pre_np, 0, 1) * 255).astype(np.uint8)
    overlay = np.stack([pre_u8, pre_u8, pre_u8], axis=-1)  # (H,W,3) RGB
    # 종양 영역만 빨강 강조 (반투명 알파블렌딩)
    alpha = 0.5
    overlay[tumor_region, 0] = (overlay[tumor_region, 0] * (1 - alpha) + 255 * alpha).astype(np.uint8)
    overlay[tumor_region, 1] = (overlay[tumor_region, 1] * (1 - alpha)).astype(np.uint8)
    overlay[tumor_region, 2] = (overlay[tumor_region, 2] * (1 - alpha)).astype(np.uint8)

    return {
        "pre":     to_b64(pre_np),
        "fake":    to_b64(fake_np),
        "mask":    to_b64(mask_np),
        "overlay": to_b64_rgb(overlay),
        "area_ratio": round(area_ratio, 2),
        "confidence": round(confidence, 2),
        "tumor_pixels": n_tumor,
        "brain_pixels": n_brain,
    }

# ============================================================
# Flask
# ============================================================
app = Flask(__name__, static_folder=None)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["MAX_FORM_PARTS"] = MAX_FILES + 10   # 기본값 1000이면 999장부터 거부됨 → 장 수 한도에 맞춤

@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": f"Upload too large (max {MAX_UPLOAD_MB}MB, {MAX_FILES} files)"}), 413

# 세션별 결과 캐시 (간단한 메모리 저장)
SESSIONS = {}  # session_id -> {'patient_id', 'age', 'results': [...], 'last_access'}
SESSIONS_LOCK = threading.Lock()   # 동시 요청 시 SESSIONS 보호

def _purge_sessions():
    """만료 세션 삭제 + 개수 초과 시 오래된 것부터 삭제 (락 안에서 호출)"""
    now = time.time()
    for sid in [s for s, v in SESSIONS.items() if now - v["last_access"] > SESSION_TTL_SEC]:
        del SESSIONS[sid]
    while len(SESSIONS) >= MAX_SESSIONS:
        oldest = min(SESSIONS, key=lambda s: SESSIONS[s]["last_access"])
        del SESSIONS[oldest]

def _get_session(session_id):
    with SESSIONS_LOCK:
        sess = SESSIONS.get(session_id)
        if sess is None:
            return None
        if time.time() - sess["last_access"] > SESSION_TTL_SEC:
            del SESSIONS[session_id]
            return None
        sess["last_access"] = time.time()
        return sess

def _summary_rows(sess):
    """장별 요약 (원본 파일명 대신 순번, 결과 파일명 사용)"""
    digits = len(str(sess["n_images"]))  # 자릿수 (예: 1000장 → 4자리)
    rows = []
    for r in sess["results"]:
        idx_str = str(r["index"] + 1).zfill(digits)
        if "error" in r:
            rows.append({"index": r["index"], "error": r["error"]})
        else:
            rows.append({
                "index": r["index"],
                "result_file": f"{idx_str}_ai_result.png",
                "mask_file": f"{idx_str}_mask.png",
                "area_ratio": r["area_ratio"],
                "confidence": r["confidence"],
            })
    return rows

@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
    폴더 단위 업로드 → 전체 이미지 추론 후 세션에 캐시
    multipart/form-data:
      - files: 이미지들 (pre 이미지만, 같은 이름으로 여러 개)
      - patient_id: str
      - age: str
    """
    try:
        patient_id = request.form.get("patient_id", "unknown")
        age = request.form.get("age", "")
        files = request.files.getlist("files")

        if not files:
            return jsonify({"error": "No files uploaded"}), 400
        if len(files) > MAX_FILES:
            return jsonify({"error": f"Too many files (max {MAX_FILES})"}), 400

        # 로그에는 장 수만 기록 (환자 ID, 나이, 파일명 제외)
        logger.info("일괄 추론 시작: %d장", len(files))

        results = []
        t0 = time.time()

        for i, f in enumerate(files):
            try:
                img = Image.open(f).convert("L")
                res = run_inference(img)
                res["filename"] = f.filename
                res["index"] = i
                results.append(res)
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                # 이미지 아님 / 깨진 파일 → 이 장만 실패 처리
                logger.warning("%d번째 장: 이미지를 읽을 수 없음", i + 1)
                results.append({"filename": f.filename, "index": i, "error": "Invalid image file"})
            except Exception:
                logger.exception("%d번째 장 처리 실패", i + 1)
                results.append({"filename": f.filename, "index": i, "error": "Processing failed"})
            if (i+1) % 10 == 0 or i+1 == len(files):
                logger.info("진행 %d/%d", i + 1, len(files))

        elapsed = time.time() - t0
        n_failed = sum(1 for r in results if "error" in r)
        logger.info("추론 완료: %.1fs (%.2fs/장), 실패 %d장", elapsed, elapsed / len(files), n_failed)

        # 세션 저장
        session_id = str(uuid.uuid4())
        with SESSIONS_LOCK:
            _purge_sessions()
            SESSIONS[session_id] = {
                "patient_id": patient_id,
                "age": age,
                "n_images": len(results),
                "results": results,
                "created_at": time.time(),
                "last_access": time.time(),
            }

        # 응답: 메타 + 첫 장만 (나머지는 슬라이더에서 /result로)
        return jsonify({
            "session_id": session_id,
            "patient_id": patient_id,
            "age": age,
            "n_images": len(results),
            "first_result": results[0] if results else None,
        })

    except HTTPException:
        raise  # 413 등 요청 오류는 errorhandler로 넘김
    except Exception:
        # 상세 원인은 로그에만 (응답에 내부 정보 제외)
        logger.exception("일괄 추론 처리 중 오류")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/result/<session_id>/<int:index>", methods=["GET"])
def get_result(session_id, index):
    """슬라이더에서 N번 이미지 결과 가져오기"""
    sess = _get_session(session_id)
    if sess is None:
        return jsonify({"error": "Session not found"}), 404
    if index < 0 or index >= len(sess["results"]):
        return jsonify({"error": "Index out of range"}), 400

    return jsonify({
        "patient_id": sess["patient_id"],
        "age": sess["age"],
        "n_images": sess["n_images"],
        "index": index,
        "result": sess["results"][index],
    })

@app.route("/session/<session_id>/summary", methods=["GET"])
def session_summary(session_id):
    """다운로드/리포트용 - 모든 메타 정보 (이미지 제외)"""
    sess = _get_session(session_id)
    if sess is None:
        return jsonify({"error": "Session not found"}), 404

    return jsonify({
        "patient_id": sess["patient_id"],
        "age": sess["age"],
        "n_images": sess["n_images"],
        "summary": _summary_rows(sess),
    })

@app.route("/session/<session_id>/download_zip", methods=["GET"])
def download_zip(session_id):
    """모든 결과를 ZIP으로 다운로드"""
    sess = _get_session(session_id)
    if sess is None:
        return jsonify({"error": "Session not found"}), 404

    t0 = time.time()

    # 메모리 안에서 ZIP 생성
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        # 반출용 요약: 환자 ID, 나이, 원본 파일명 제외
        meta = {
            "n_images": sess["n_images"],
            "summary": _summary_rows(sess),
        }
        zf.writestr("summary.json", json.dumps(meta, indent=2, ensure_ascii=False))

        # 이미지 추가 (AI 결과 + 마스크)
        for row, r in zip(meta["summary"], sess["results"]):
            if "error" in r:
                continue
            zf.writestr(row["result_file"], base64.b64decode(r["fake"]))
            zf.writestr(row["mask_file"], base64.b64decode(r["mask"]))

    buf.seek(0)
    logger.info("ZIP 생성 완료: %d장, %.1fs, %.1fMB",
                sess["n_images"], time.time() - t0, len(buf.getvalue()) / 1024 / 1024)

    filename = "VMAP_results.zip"   # 파일명에 환자 ID 제외
    return send_file(
        buf,
        mimetype="application/zip",
        as_attachment=True,
        download_name=filename,
    )

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "device": str(device),
        "img_size": IMG_SIZE,
        "n_sessions": len(SESSIONS),
    })

# ============================================================
# 정적 UI 서빙 (선택: 같은 서버에서 UI도 같이)
# ============================================================
UI_DIR = os.path.join(BASE_DIR, "static", "ui")

@app.route("/")
def ui_index():
    # img/ 상대경로 때문에 /ui/ 주소로 리다이렉트
    return redirect("/ui/index.html")

@app.route("/ui/<path:filename>")
def ui_files(filename):
    return send_from_directory(UI_DIR, filename)

if __name__ == "__main__":
    logger.info("Flask 서버 시작: http://127.0.0.1:5000 (화면 /ui/index.html, "
                "API POST /predict_batch, GET /result/<id>/<index>, "
                "GET /session/<id>/summary, GET /session/<id>/download_zip, GET /health)")
    # 디버그 모드 기본 OFF (개발 시에만 FLASK_DEBUG=1)
    app.run(host="0.0.0.0", port=5000, debug=os.environ.get("FLASK_DEBUG") == "1")
