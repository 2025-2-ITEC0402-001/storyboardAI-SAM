# sam_segmenter.py
from __future__ import annotations

import io
import os
from typing import List, Tuple, Optional, Dict, Any
from threading import Lock

import numpy as np
from PIL import Image
import torch
from segment_anything import sam_model_registry, SamPredictor


class SamSegmenter:
    """
    단일 책임:
    - SAM 모델 로드
    - 좌표 기반 마스킹 수행
    - (옵션) 마스크 PNG 바이트 생성
    """
    def __init__(
        self,
        checkpoint_path: str,
        model_type: str = "vit_h",
        device: Optional[str] = None,
    ) -> None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"SAM checkpoint not found: {checkpoint_path}"
            )

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.sam.to(device=self.device)
        self.predictor = SamPredictor(self.sam)

        # 멀티스레드 환경(WSGI)에서 안전하게 사용하기 위한 간단한 락
        self._lock = Lock()

    @staticmethod
    def _to_rgb_np(image: Image.Image | np.ndarray) -> np.ndarray:
        img = image.convert("RGB")
        return np.array(img)

    @staticmethod
    def _mask_to_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """이진 마스크(0/255)에서 [x1,y1,x2,y2] bbox 계산"""
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return None
        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        return int(x1), int(y1), int(x2), int(y2)

    @staticmethod
    def mask_to_png_bytes(mask: np.ndarray, mode: str = "L") -> bytes:
        """
        이진 마스크를 PNG 바이트로 변환.
        - mode="L"  : 흑백(0~255)
        - mode="RGBA": 투명 배경 + 흰색 마스크
        """
        if mode == "L":
            img = Image.fromarray(mask.astype(np.uint8), mode="L")
        elif mode == "RGBA":
            # 하얀색(255,255,255) + 마스크를 알파채널로
            h, w = mask.shape
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[..., :3] = 255
            rgba[..., 3] = mask.astype(np.uint8)
            img = Image.fromarray(rgba, mode="RGBA")
        else:
            raise ValueError("mode must be 'L' or 'RGBA'.")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return buf.read()

    def segment_from_points(
        self,
        image: Image.Image | np.ndarray,
        points: List[Tuple[int, int]],
        labels: Optional[List[int]] = None,
        multimask_output: bool = True,
        mask_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        좌표 기반 세그멘트.
        - points: [(x,y), ...]  (픽셀 좌표, 업로드된 원본 이미지 기준)
        - labels: [1, 0, ...]   (1=positive, 0=negative). None이면 모두 1(positive)
        - multimask_output: True면 SAM이 여러 후보 마스크를 반환
        - mask_index: 특정 후보를 강제로 선택(없으면 score 최고값 사용)

        Returns:
            {
              "mask": np.ndarray (H, W) 0/255,
              "score": float,
              "bbox": [x1,y1,x2,y2] or None,
              "width": int,
              "height": int
            }
        """
        rgb = self._to_rgb_np(image)
        H, W = rgb.shape[:2]

        if labels is None:
            labels = [1] * len(points)

        point_coords = np.array(points, dtype=np.float32)
        point_labels = np.array(labels, dtype=np.int32)

        with self._lock:
            self.predictor.set_image(rgb)
            masks, scores, logits = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=multimask_output,
            )

        # 후보 중 선택
        if mask_index is not None:
            idx = int(mask_index)
        else:
            idx = int(np.argmax(scores))

        mask_bool = masks[idx].astype(np.uint8)  # {0,1}
        mask = (mask_bool * 255).astype(np.uint8)

        return {
            "mask": mask,
            "score": float(scores[idx]),
            "bbox": self._mask_to_bbox(mask),
            "width": int(W),
            "height": int(H),
        }
