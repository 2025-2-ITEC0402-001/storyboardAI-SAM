from __future__ import annotations

import base64
import json
import os
from io import BytesIO
from typing import Tuple, List

from flask import Flask, request, jsonify, send_file, Response
from PIL import Image
from dotenv import load_dotenv

from sam_segmenter import SamSegmenter

# .env 파일 로드
load_dotenv()

SAM_CHECKPOINT = os.environ.get("SAM_CHECKPOINT", "./script/sam_vit_h_4b8939.pth")
SAM_MODEL_TYPE = os.environ.get("SAM_MODEL_TYPE", "vit_h")
DEVICE = os.environ.get("SAM_DEVICE") or None  # 빈 문자열이면 None으로 변환

segmenter = SamSegmenter(
    checkpoint_path=SAM_CHECKPOINT,
    model_type=SAM_MODEL_TYPE,
    device=DEVICE,
)

app = Flask(__name__)

def _read_image_from_form() -> Image.Image:
    """
    multipart/form-data의 'image' 필드에서 이미지를 읽어 PIL.Image로 반환
    """
    if "image" not in request.files:
        raise ValueError("form-data에 'image' 파일을 첨부하세요.")
    file = request.files["image"]
    if file.filename == "":
        raise ValueError("빈 파일명입니다.")
    return Image.open(file.stream).convert("RGB")


def _parse_points_from_form() -> List[Tuple[int, int]]:
    """
    좌표 파싱:
    1) 'points' JSON 문자열 (예: [{"x":100,"y":120,"label":1}, ...])
       - label은 별도 처리용, 여기서는 좌표만 추출
    2) 단일 좌표: 'x', 'y'
    """
    if "points" in request.form:
        try:
            pts_payload = json.loads(request.form["points"])
            pts = []
            for p in pts_payload:
                # 최소 (x,y)만 추출
                pts.append((int(p["x"]), int(p["y"])))
            if not pts:
                raise ValueError
            return pts
        except Exception:
            raise ValueError("'points'는 JSON 문자열이어야 하며 x,y를 포함해야 합니다.")

    # fallback: 단일 좌표
    try:
        x = int(float(request.form["x"]))
        y = int(float(request.form["y"]))
        return [(x, y)]
    except Exception:
        raise ValueError("좌표는 'points' JSON 또는 'x','y'로 전달하세요.")


def _parse_labels_from_form(points_len: int) -> List[int]:
    """
    레이블 파싱(옵션): 'labels' JSON 배열 or 단일 'label'
    없으면 모두 positive(1)
    """
    if "labels" in request.form:
        try:
            labels = json.loads(request.form["labels"])
            if not isinstance(labels, list) or len(labels) != points_len:
                raise ValueError
            return [1 if int(v) != 0 else 0 for v in labels]
        except Exception:
            raise ValueError("'labels'는 points 길이와 동일한 JSON 배열이어야 합니다.")
    if "label" in request.form:
        try:
            v = int(request.form["label"])
            return [1 if v != 0 else 0] * points_len
        except Exception:
            pass
    return [1] * points_len


@app.route("/mask", methods=["POST"])
def mask():
    """
    multipart/form-data
    - image: 파일 (필수)
    - 좌표는 아래 중 하나
        1) points: JSON 문자열 e.g. [{"x":120,"y":180,"label":1}, ...]
        2) x: int, y: int
    - 선택 파라미터:
        - labels: JSON 배열 (points 길이와 동일), 기본 전부 1(positive)
        - multimask: "true" | "false" (기본 true, SAM 후보 여러 개)
        - mask_index: 특정 후보 인덱스 선택(기본 최고 score)
        - return: "json" | "png" (기본 json)
        - mode: "L" | "RGBA"  (png일 때 마스크 출력 모드, 기본 L)
    반환:
    - return=json:
        {
          "width": W,
          "height": H,
          "score": float,
          "bbox": [x1,y1,x2,y2] or null,
          "mask_png": "data:image/png;base64,..."
        }
    - return=png:
        - Content-Type: image/png 로 마스크 이미지 바이트 직접 반환
    """
    try:
        image = _read_image_from_form()
        points = _parse_points_from_form()
        labels = _parse_labels_from_form(len(points))

        multimask = request.form.get("multimask", "true").lower() != "false"
        mask_index = request.form.get("mask_index")
        mask_index = int(mask_index) if mask_index is not None else None

        ret_type = request.form.get("return", "json").lower()
        png_mode = request.form.get("mode", "L")

        result = segmenter.segment_from_points(
            image=image,
            points=points,
            labels=labels,
            multimask_output=multimask,
            mask_index=mask_index,
        )
        mask = result["mask"]
        png_bytes = segmenter.mask_to_png_bytes(mask, mode=png_mode)

        if ret_type == "png":
            return send_file(
                BytesIO(png_bytes),
                mimetype="image/png",
                as_attachment=False,
                download_name="mask.png",
            )

        # JSON(base64 PNG)로 반환
        b64 = base64.b64encode(png_bytes).decode("utf-8")
        return jsonify({
            "width": result["width"],
            "height": result["height"],
            "score": result["score"],
            "bbox": result["bbox"],
            "mask_png": f"data:image/png;base64,{b64}",
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
