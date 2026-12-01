
"""Trailer Lab - MP4 video visual feature extraction."""

from pathlib import Path

import cv2
import numpy as np


def analyze_trailer(
    path,
    progress=None,
    use_ocr=False,
    sample_fps=4,
    ocr_interval=1.0,
    cut_threshold=0.48,
    dark_threshold=65,
):
    """
    MP4에서 영상 특징을 추출한다.

    반환 특징:
    - cuts_per_minute
    - dark_frame_ratio_pct
    - mean_text_area_ratio_pct

    OCR을 사용하지 않으면 텍스트 면적은 NaN으로 반환한다.
    """

    video = Path(path)
    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        raise ValueError(
            "MP4를 읽을 수 없습니다. "
            "H.264 인코딩 MP4를 권장합니다."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0 or frame_count <= 0:
        cap.release()
        raise ValueError(
            "영상 길이 또는 FPS 정보를 읽을 수 없습니다."
        )

    duration = frame_count / fps
    stride = max(
        1,
        round(fps / sample_fps),
    )

    reader = None

    if use_ocr:
        if progress:
            progress(
                0.04,
                "OCR 한국어/영어 모델 불러오는 중",
            )

        try:
            import easyocr
        except ImportError as exc:
            cap.release()
            raise RuntimeError(
                "OCR 분석에는 easyocr 패키지가 필요합니다."
            ) from exc

        try:
            reader = easyocr.Reader(
                ["ko", "en"],
                gpu=False,
            )
        except Exception as exc:
            cap.release()
            raise RuntimeError(
                "OCR 모델 초기화 실패. "
                "모델 다운로드 또는 메모리를 확인하세요."
            ) from exc

    prev_hist = None
    prev_gray = None
    last_cut = -100.0

    dark_count = 0
    samples = 0
    cut_count = 0

    text_events = []
    last_ocr = -100.0
    last_notice = -1
    frame_no = 0

    try:
        while cap.grab():

            if frame_no % stride:
                frame_no += 1
                continue

            ok, frame = cap.retrieve()

            if not ok:
                break

            t = frame_no / fps
            h, w = frame.shape[:2]

            if w > 640:
                frame_small = cv2.resize(
                    frame,
                    (
                        640,
                        max(
                            1,
                            round(h * 640 / w),
                        ),
                    ),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                frame_small = frame

            hsv = cv2.cvtColor(
                frame_small,
                cv2.COLOR_BGR2HSV,
            )

            gray = cv2.cvtColor(
                frame_small,
                cv2.COLOR_BGR2GRAY,
            )

            hist = cv2.calcHist(
                [hsv],
                [0, 1],
                None,
                [30, 32],
                [0, 180, 0, 256],
            )

            cv2.normalize(hist, hist)

            brightness = float(
                hsv[..., 2].mean()
            )

            dark_count += int(
                brightness < dark_threshold
            )

            samples += 1

            if prev_hist is not None:

                hist_dist = cv2.compareHist(
                    prev_hist,
                    hist,
                    cv2.HISTCMP_BHATTACHARYYA,
                )

                diff = cv2.absdiff(
                    gray,
                    prev_gray,
                ).mean()

                if (
                    hist_dist >= cut_threshold
                    and diff >= 20
                    and t - last_cut >= 0.5
                ):
                    cut_count += 1
                    last_cut = t

            prev_hist = hist
            prev_gray = gray

            if (
                reader is not None
                and t - last_ocr >= ocr_interval
            ):
                last_ocr = t
                ocr_frame = frame

                if w > 1280:
                    ocr_frame = cv2.resize(
                        frame,
                        (
                            1280,
                            max(
                                1,
                                round(h * 1280 / w),
                            ),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )

                hh, ww = ocr_frame.shape[:2]

                detections = reader.readtext(
                    ocr_frame,
                    detail=1,
                    paragraph=False,
                    contrast_ths=0.15,
                    adjust_contrast=0.6,
                    min_size=15,
                )

                for corners, text, confidence in detections:

                    p = np.asarray(
                        corners,
                        dtype=float,
                    )

                    area = (
                        (
                            p[:, 0].max()
                            - p[:, 0].min()
                        )
                        / ww
                        * (
                            p[:, 1].max()
                            - p[:, 1].min()
                        )
                        / hh
                    )

                    if (
                        confidence < 0.55
                        or area < 0.00012
                        or len(str(text).strip()) < 2
                    ):
                        continue

                    matching = next(
                        (
                            event
                            for event in reversed(text_events)
                            if (
                                event["text"]
                                == str(text).strip()
                                and t - event["last"]
                                <= 1.6 * ocr_interval
                            )
                        ),
                        None,
                    )

                    if matching is None:
                        text_events.append({
                            "text": str(text).strip(),
                            "last": t,
                            "area": area,
                        })
                    else:
                        matching["last"] = t
                        matching["area"] = max(
                            matching["area"],
                            area,
                        )

            notice = int(
                100
                * (frame_no + 1)
                / frame_count
            )

            if (
                progress is not None
                and notice >= last_notice + 2
            ):
                progress(
                    min(
                        0.99,
                        (frame_no + 1) / frame_count,
                    ),
                    (
                        f"영상 분석 {notice}% · "
                        f"{t:.1f}/{duration:.1f}초 · "
                        f"{samples}프레임"
                    ),
                )
                last_notice = notice

            frame_no += 1

    finally:
        cap.release()

    if not samples:
        raise RuntimeError(
            "분석 가능한 영상 프레임이 없습니다."
        )

    if reader is None:
        text_area = np.nan

    elif text_events:
        text_area = round(
            float(
                np.mean([
                    event["area"]
                    for event in text_events
                ])
            )
            * 100,
            4,
        )

    else:
        text_area = 0.0

    result = {
        "cuts_per_minute": round(
            cut_count / duration * 60,
            3,
        ),
        "dark_frame_ratio_pct": round(
            dark_count / samples * 100,
            3,
        ),
        "mean_text_area_ratio_pct": text_area,
        "duration_sec": round(duration, 2),
        "sampled_frames": samples,
        "cut_count": cut_count,
        "ocr_text_events": (
            len(text_events)
            if reader is not None
            else None
        ),
    }

    if progress:
        progress(
            1.0,
            "영상 특징 추출 완료",
        )

    return result
