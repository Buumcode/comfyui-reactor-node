import os
import shutil
from typing import List, Union

import cv2
import numpy as np
from PIL import Image

import onnxruntime as ort

import insightface
from insightface.app.common import Face
import torch

import folder_paths
import comfy.model_management as model_management
from modules.shared import state

from scripts.reactor_logger import logger
from reactor_utils import (
    move_path,
    get_image_md5hash,
    progress_bar,
    progress_bar_reset
)
from scripts.r_faceboost import swapper, restorer

import warnings

import logging
from scripts.reactor_logger import logger

np.warnings = warnings
np.warnings.filterwarnings('ignore')
DIAG_PREVIOUS_TARGET_EMBEDDING = None

# PROVIDERS
try:
    if torch.cuda.is_available():
        providers = ["CUDAExecutionProvider"]
    elif torch.backends.mps.is_available():
        providers = ["CoreMLExecutionProvider"]
    elif hasattr(torch,'dml') or hasattr(torch,'privateuseone'):
        providers = ["ROCMExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
except Exception as e:
    logger.debug(f"ExecutionProviderError: {e}.\nEP is set to CPU.")
    providers = ["CPUExecutionProvider"]

models_path_old = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
insightface_path_old = os.path.join(models_path_old, "insightface")
insightface_models_path_old = os.path.join(insightface_path_old, "models")

models_path = folder_paths.models_dir
insightface_path = os.path.join(models_path, "insightface")
insightface_models_path = os.path.join(insightface_path, "models")
reswapper_path = os.path.join(models_path, "reswapper")
hyperswap_path = os.path.join(models_path, "hyperswap")
alphaface_path = os.path.join(models_path, "alphaface")

if os.path.exists(models_path_old):
    move_path(insightface_models_path_old, insightface_models_path)
    move_path(insightface_path_old, insightface_path)
    move_path(models_path_old, models_path)
if os.path.exists(insightface_path) and os.path.exists(insightface_path_old):
    shutil.rmtree(insightface_path_old)
    shutil.rmtree(models_path_old)


FS_MODEL = None
CURRENT_FS_MODEL_PATH = None

ANALYSIS_MODELS = {
    "640": None,
    "320": None,
}

SOURCE_FACES = None
SOURCE_IMAGE_HASH = None
TARGET_FACES = None
TARGET_IMAGE_HASH = None
TARGET_FACES_LIST = []
TARGET_IMAGE_LIST_HASH = []

def unload_model(model):
    if model is not None:
        # check if model has unload method
        # if "unload" in model:
        #     model.unload()
        # if "model_unload" in model:
        #     model.model_unload()
        del model
    return None

def unload_all_models():
    global FS_MODEL, CURRENT_FS_MODEL_PATH
    FS_MODEL = unload_model(FS_MODEL)
    ANALYSIS_MODELS["320"] = unload_model(ANALYSIS_MODELS["320"])
    ANALYSIS_MODELS["640"] = unload_model(ANALYSIS_MODELS["640"])

def get_current_faces_model():
    global SOURCE_FACES
    return SOURCE_FACES

def getAnalysisModel(det_size = (640, 640)):
    global ANALYSIS_MODELS
    ANALYSIS_MODEL = ANALYSIS_MODELS[str(det_size[0])]
    if ANALYSIS_MODEL is None:
        ANALYSIS_MODEL = insightface.app.FaceAnalysis(
            name="buffalo_l", providers=providers, root=insightface_path
        )
    ANALYSIS_MODEL.prepare(ctx_id=0, det_size=det_size)
    ANALYSIS_MODELS[str(det_size[0])] = ANALYSIS_MODEL
    return ANALYSIS_MODEL

def getFaceSwapModel(model_path: str):
    global FS_MODEL, CURRENT_FS_MODEL_PATH
    if FS_MODEL is None or CURRENT_FS_MODEL_PATH is None or CURRENT_FS_MODEL_PATH != model_path:
        CURRENT_FS_MODEL_PATH = model_path
        FS_MODEL = unload_model(FS_MODEL)

        model_filename = os.path.basename(model_path)
        if "hyperswap" in model_filename.lower():
            model_path = os.path.join(folder_paths.models_dir, "hyperswap", model_filename)
            FS_MODEL = ort.InferenceSession(model_path, providers=providers)

        elif "alphaface" in model_filename.lower():
            model_path = os.path.join(
                folder_paths.models_dir,
                "alphaface",
                "alphaface_256_balanced.onnx"
            )
            FS_MODEL = ort.InferenceSession(model_path, providers=providers)

        elif "reswapper" in model_filename.lower():
            model_path = os.path.join(folder_paths.models_dir, "reswapper", model_filename)
            FS_MODEL = insightface.model_zoo.get_model(model_path, providers=providers)

        else:
            FS_MODEL = insightface.model_zoo.get_model(model_path, providers=providers)

    return FS_MODEL


# Функция для получения 5 ключевых точек из объекта Face
def get_landmarks_5(face):
    if hasattr(face, 'landmark_5') and face.landmark_5 is not None:
        return face.landmark_5
    elif hasattr(face, 'kps') and face.kps is not None:
        return face.kps
    elif hasattr(face, 'landmark') and face.landmark is not None:
        if face.landmark.shape[0] >= 68:
            idxs = [36, 45, 30, 48, 54]  # левый глаз, правый глаз, кончик носа, левый угол рта, правый угол рта
            return face.landmark[idxs]

    return None


# Функция для вычисления аффинного преобразования
def get_affine_transform(src_pts, dst_pts):
    M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts)
    return M


def balance_source_embedding(
    source_embedding,
    target_embedding,
    face_swapper_weight
):
    face_swapper_weight = np.interp(
        face_swapper_weight,
        [0.0, 1.0],
        [0.35, -0.35]
    ).astype(np.float32)

    target_embedding = target_embedding / np.linalg.norm(target_embedding)

    source_embedding = source_embedding.reshape(1, -1)
    target_embedding = target_embedding.reshape(1, -1)

    return (
        source_embedding * (1.0 - face_swapper_weight)
        + target_embedding * face_swapper_weight
    )
    
    
# Вместо искусственного овала используем морфологическую эрозию анатомической маски из модели Hyperswap
def erode_hyperswap_mask(raw_mask, erode_px=9):
    mask = np.nan_to_num(
        raw_mask.astype(np.float32),
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )
    mask = np.clip(mask, 0.0, 1.0)

    if erode_px <= 0: # При mask_erode=0 erosion отключается
        return mask.copy()

    kernel_size = erode_px * 2 + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    return cv2.erode(mask, kernel, iterations=1)


# Добавляем функцию гибридной маски
def blend_hyperswap_masks(
    raw_mask,
    eroded_mask,
    transition_top=130,
    transition_bottom=160,
    erode_px=9
):
    h, w = raw_mask.shape

    if not (0 <= transition_top < transition_bottom <= h):
        raise ValueError(
            "Mask transition boundaries must satisfy "
            "0 <= top < bottom <= mask height"
        )

    if erode_px <= 0:
        return raw_mask.copy()

    # -------------------------------------------------
    # 1. Создаём последовательность масок:
    #    erosion = 0, 1, 2 ... erode_px
    # -------------------------------------------------

    erosion_levels = [raw_mask.copy()]

    for radius in range(1, erode_px + 1):

        if radius == erode_px:
            # Последний уровень — именно переданная
            # конечная маска OpenCV erosion.
            erosion_levels.append(eroded_mask.copy())
        else:
            erosion_levels.append(
                erode_hyperswap_mask(raw_mask, radius)
            )

    # -------------------------------------------------
    # 2. Подготавливаем итоговую маску
    # -------------------------------------------------

    final_mask = np.empty_like(raw_mask, dtype=np.float32)

    y = np.arange(h, dtype=np.float32)

    # -------------------------------------------------
    # 3. Верхняя зона: исходная raw_mask
    # -------------------------------------------------

    final_mask[y <= transition_top] = (
        raw_mask[y <= transition_top]
    )

    # -------------------------------------------------
    # 4. Нижняя зона: конечная eroded_mask
    # -------------------------------------------------

    final_mask[y >= transition_bottom] = (
        eroded_mask[y >= transition_bottom]
    )

    # -------------------------------------------------
    # 5. Переходная зона
    # -------------------------------------------------

    for row in range(transition_top + 1, transition_bottom):

        # Нормализованная координата перехода
        t = (
            (row - transition_top) /
            (transition_bottom - transition_top)
        )

        # Smoothstep
        t = t * t * (3.0 - 2.0 * t)

        # Текущая сила erosion
        erosion = t * erode_px

        # Два соседних целочисленных уровня
        lower = int(np.floor(erosion))
        upper = min(lower + 1, erode_px)

        # Доля интерполяции
        alpha = erosion - lower

        # Интерполяция соседних erosion-масок
        final_mask[row] = (
            erosion_levels[lower][row] * (1.0 - alpha) +
            erosion_levels[upper][row] * alpha
        )

    return np.clip(final_mask, 0.0, 1.0)


def create_alphaface_box_mask(crop_size=256, face_mask_blur=0.3):

    blur_amount = int(crop_size * 0.5 * face_mask_blur)
    blur_area = max(blur_amount // 2, 1)

    mask = np.ones((crop_size, crop_size), dtype=np.float32)

    mask[:blur_area, :] = 0
    mask[-blur_area:, :] = 0
    mask[:, :blur_area] = 0
    mask[:, -blur_area:] = 0

    if blur_amount > 0:
        mask = cv2.GaussianBlur(
            mask,
            (0, 0),
            blur_amount * 0.25
        )

    return mask


def paste_back_alphaface(target_img, swapped_face, M, crop_size=256):

    h, w = target_img.shape[:2]

    # 1. Квадратная Box маска покрытия всего кропа
    mask = create_alphaface_box_mask(crop_size)

    # 2. Трёхканальная маска
    mask_3c = np.stack([mask] * 3, axis=2)

    # 3. Нормализация
    swapped_face_norm = swapped_face.astype(np.float32) / 255.0

    # 4. Обратное преобразование лица и маски
    inv_face = cv2.warpAffine(
        swapped_face_norm,
        M,
        (w, h),
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.5
    )

    inv_mask = cv2.warpAffine(
        mask_3c,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0
    )

    # 5. Clip и NaN fix
    inv_face = np.clip(inv_face, 0.0, 1.0)
    inv_face = np.nan_to_num(inv_face, nan=0.5)

    inv_mask = np.clip(inv_mask, 0.0, 1.0)
    inv_mask = np.nan_to_num(inv_mask, nan=0.0)

    # 6. Сглаживание границы
    inv_mask = cv2.GaussianBlur(inv_mask, (3, 3), 0)

    # 7. Blending
    target_float = target_img.astype(np.float32) / 255.0

    result_float = (
        target_float * (1.0 - inv_mask)
        + inv_face * inv_mask
    )

    return (result_float * 255.0).clip(0, 255).astype(np.uint8)
    

def paste_back(
    target_img,
    swapped_face,
    M,
    raw_mask,
    crop_size=256,
    mask_transition_top=130,
    mask_transition_bottom=160,
    mask_erode=9
):

    # 1. Подготовка исходной анатомической маски HyperSwap
    original_mask = np.nan_to_num(
        raw_mask.astype(np.float32),
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )
    original_mask = np.clip(original_mask, 0.0, 1.0)

    # Сохраняем визуализацию исходной маски
#   cv2.imwrite(
#       "debug_mask_original.png",
#       (original_mask * 255).astype(np.uint8)
#   )

    # 2. Эрозия с пользовательским значением
    eroded_mask = erode_hyperswap_mask(
        original_mask,
        erode_px=mask_erode
    )

    # Сохраняем визуализацию маски после erosion
#   cv2.imwrite(
#       "debug_mask_eroded.png",
#       (eroded_mask * 255).astype(np.uint8)
#   )

#   logger.info(
#       f"HyperSwap mask parameters: "
#       f"top={mask_transition_top}, "
#       f"bottom={mask_transition_bottom}, "
#       f"erode={mask_erode}"
#   )

    # 3. Создание гибридной маски
    mask = blend_hyperswap_masks(
        original_mask,
        eroded_mask,
        transition_top=mask_transition_top,
        transition_bottom=mask_transition_bottom,
        erode_px=mask_erode
    )

    # Убираем остаточную альфу по внешнему периметру
    mask[0, :] = 0.0
    mask[-1, :] = 0.0
    mask[:, 0] = 0.0
    mask[:, -1] = 0.0

#   for name, debug_mask in [
#       ("Raw", original_mask),
#       ("Eroded", eroded_mask),
#       ("Hybrid", mask)
#   ]:
#       logger.info(
#           f"{name} mask perimeter: "
#           f"top={debug_mask[0, :].min():.4f}..{debug_mask[0, :].max():.4f}, "
#           f"bottom={debug_mask[-1, :].min():.4f}..{debug_mask[-1, :].max():.4f}, "
#           f"left={debug_mask[:, 0].min():.4f}..{debug_mask[:, 0].max():.4f}, "
#           f"right={debug_mask[:, -1].min():.4f}..{debug_mask[:, -1].max():.4f}"
#       )

    # Диагностика значений маски по периметру
#   logger.info(
#       f"Hybrid mask: "
#       f"top={mask[0, :].min():.4f}..{mask[0, :].max():.4f}, "
#       f"bottom={mask[-1, :].min():.4f}..{mask[-1, :].max():.4f}, "
#       f"left={mask[:, 0].min():.4f}..{mask[:, 0].max():.4f}, "
#       f"right={mask[:, -1].min():.4f}..{mask[:, -1].max():.4f}"
#   )

    # 4. Преобразуем маску в трехканальную
    mask_3c = np.stack([mask] * 3, axis=2)

    # 5. Получаем размеры целевого изображения
    h, w = target_img.shape[:2]

    # 6. Нормализация swapped_face к float32 [0,1]
    swapped_face_norm = swapped_face.astype(np.float32) / 255.0
    mask_norm = mask_3c.astype(np.float32)

    # 7. Обратное преобразование (WARP_INVERSE_MAP)
    inv_face = cv2.warpAffine(
        swapped_face_norm,
        M,
        (w, h),
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.5
    )

    inv_mask = cv2.warpAffine(
        mask_norm,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0
    )

    # 8. Обработка после warp: Clip, NaN fix
    inv_face = np.clip(inv_face, 0, 1)
    inv_face = np.nan_to_num(inv_face, nan=0.5)

    inv_mask = np.clip(inv_mask, 0, 1)
    inv_mask = np.nan_to_num(inv_mask, nan=0.0)

    # 9. Финальное размытие маски GaussianBlur 3x3
    inv_mask = cv2.GaussianBlur(inv_mask, (3, 3), 0)

    # Сохраняем финальную маску после warp и GaussianBlur
#   cv2.imwrite(
#       "debug_mask_eroded_blurred.png",
#       (np.clip(inv_mask, 0.0, 1.0) * 255).astype(np.uint8)
#   )

    # 10. Плавное наложение в float32
    target_float = target_img.astype(np.float32) / 255.0
    result_float = target_float * (1.0 - inv_mask) + inv_face * inv_mask

    # 11. Обратная нормализация к uint8
    result = (result_float * 255).clip(0, 255).astype(np.uint8)

    return result


#--------------------------------------------------------------------
#                  AlphaFace
#--------------------------------------------------------------------

def run_alphaface(session, source_face, target_face, target_img, mouth_offset=0, face_swapper_weight=0.5):
    # 1. Подготовка исходного эмбеддинга
    source_embedding = source_face.embedding.reshape(1, -1).astype(np.float32)

    if source_embedding.shape[1] != 512:
        logger.error(f"AlphaFace: Invalid source embedding shape: {source_embedding.shape}")
        return None, None

    # Подготовка эмбеддинга целевого лица
    target_embedding = target_face.embedding.reshape(1, -1).astype(np.float32)

    if target_embedding.shape[1] != 512:
        logger.error(f"AlphaFace: Invalid target embedding shape: {target_embedding.shape}")
        return None, None

    # 2. Получаем 5 ключевых точек целевого лица
    target_landmarks_5 = get_landmarks_5(target_face)

    if target_landmarks_5 is None:
        logger.warning("AlphaFace: No target landmarks found!")
        return None, None

    target_landmarks_5 = target_landmarks_5.astype(np.float32)

    # 3. Template FaceFusion arcface_128 for 256x256
    std_landmarks_256 = np.array([
        [0.36167656, 0.40387734],
        [0.63696719, 0.40235469],
        [0.50019687, 0.56044219],
        [0.38710391, 0.72160547],
        [0.61507734, 0.72034453]
    ], dtype=np.float32) * 256.0

    # Смещение уголков рта по вертикали
    # На уровне целевого шаблона отрицательное значение опускает уголки, а положительное поднимает.
    std_landmarks_256[3, 1] -= mouth_offset
    std_landmarks_256[4, 1] -= mouth_offset

    # 4. Вычисляем аффинную матрицу
    M, _ = cv2.estimateAffinePartial2D(
        target_landmarks_5,
        std_landmarks_256,
        method=cv2.RANSAC,
        ransacReprojThreshold=100
    )

    if M is None:
        logger.warning("AlphaFace: Failed to estimate affine transformation!")
        return None, None

    # 5. Выравниваем целевое лицо
    crop = cv2.warpAffine(
        target_img,
        M,
        (256, 256),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_LINEAR
    )

    # 6. Подготавливаем вход target: BGR -> RGB, [0,1], HWC -> NCHW
    crop_input = crop[:, :, ::-1].astype(np.float32) / 255.0
    crop_input = crop_input.transpose(2, 0, 1)[np.newaxis, ...]

    # 7. Подготовка веса и инференс Balanced AlphaFace
    try:
        weight = np.interp(
            face_swapper_weight,
            [0, 1],
            [0.35, -0.35]
        ).astype(np.float32)

#       logger.warning(
#           f"AlphaFace DEBUG: "
#           f"slider={face_swapper_weight}, "
#           f"ONNX weight={weight}"
#       )

        output = session.run(
            None,
            {
                "source_embedding": source_embedding,
                "target_embedding": target_embedding,
                "target": crop_input,
                "weight": np.asarray(weight, dtype=np.float32)
            }
        )[0][0]

    except Exception as e:
        logger.error(f"AlphaFace inference failed: {str(e)}")
        return None, None

    # 8. Подготовка результата: NCHW -> HWC, RGB -> BGR
    output = output.transpose(1, 2, 0)
    output = np.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0)
    output = np.clip(output, 0.0, 1.0)
    output = (output[:, :, ::-1] * 255.0).astype(np.uint8)

#   logger.debug(
#       f"AlphaFace output: shape={output.shape}, dtype={output.dtype}"
#   )

    return output, M


#--------------------------------------------------------------------
#                        HyperSwap
#--------------------------------------------------------------------

def run_hyperswap(session, source_face, target_face, target_img, mouth_offset=0, face_swapper_weight=0.5):
    # Логирование переданного mouth_offset
#   logger.debug(f"RUN_HYPERSWAP CALLED WITH MOUTH_OFFSET: {mouth_offset}")

    # 1. Подготовка эмбеддинга
    source_embedding = source_face.normed_embedding.reshape(1, -1).astype(np.float32)
    target_embedding = target_face.normed_embedding.reshape(1, -1).astype(np.float32)

    # Проверяем размерность эмбеддингов
    if source_embedding.shape[1] != 512 or target_embedding.shape[1] != 512:
        logger.error(
            f"HyperSwap: Invalid embedding shapes: "
            f"Source={source_embedding.shape}, Target={target_embedding.shape}"
        )
        return None, None, None

    # Балансировка Source / Target embedding
    weight = np.interp(
        face_swapper_weight,
        [0, 1],
        [0.35, -0.35]
    ).astype(np.float32)

    source_embedding = (
        source_embedding * (1.0 - weight)
        + target_embedding * weight
    ).astype(np.float32)

    logger.debug(
        f"HyperSwap embedding balance: "
        f"slider={face_swapper_weight:.2f}, "
        f"ONNX weight={weight:.4f}"
    )

    # 2. Получаем 5 ключевых точек target
    target_landmarks_5 = get_landmarks_5(target_face)

    # 3. Official FaceFusion arcface_128 template (256x256)
    std_landmarks_256 = np.array([
        [92.58920, 103.39260],  # Left eye (0)
        [163.06360, 102.99960], # Right eye (1)
        [128.05040, 143.47320], # Nose (2)
        [99.09860, 184.73100],  # Left mouth (3)
        [157.45980, 184.40820]  # Right mouth (4)
    ], dtype=np.float32)

    # Preserve custom mouth offset
    # На уровне целевого шаблона отрицательное значение опускает уголки, а положительное поднимает.
    std_landmarks_256[3, 1] -= mouth_offset
    std_landmarks_256[4, 1] -= mouth_offset

    if target_landmarks_5 is None:
        logger.warning("HyperSwap: No target landmarks found!")
        return None, None, None

    # Вычисляем аффинную матрицу
    M = get_affine_transform(target_landmarks_5.astype(np.float32), std_landmarks_256)
#   logger.debug(f"Affine transformation matrix:\n{M}")

    if M is None:
        logger.warning("HyperSwap: Failed to estimate affine transformation!")
        return None, None, None

    # Применяем аффинное преобразование с новой матрицей M
    crop = cv2.warpAffine(target_img, M, (256, 256), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    # 4. Преобразуем crop для модели
    crop_input = crop[:, :, ::-1].astype(np.float32) / 255.0  # RGB -> [0,1]
    crop_input = (crop_input - 0.5) / 0.5  # Нормализация
    crop_input = crop_input.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)

    # 5. Инференс
    try:
        outputs = session.run(
            None,
            {'source': source_embedding, 'target': crop_input}
        )

        # Первый выход модели — изображение после внутреннего blending
        output = outputs[0][0]

        # Второй выход модели — анатомическая маска HyperSwap
        raw_mask = outputs[1][0, 0].copy()

#       logger.debug(
#           f"HyperSwap raw_mask: "
#           f"shape={raw_mask.shape}, "
#           f"dtype={raw_mask.dtype}, "
#           f"min={raw_mask.min():.6f}, "
#           f"max={raw_mask.max():.6f}, "
#           f"mean={raw_mask.mean():.6f}"
#       )

        if raw_mask.shape != (256, 256):
            raise ValueError(
                f"Unexpected HyperSwap mask shape: {raw_mask.shape}"
            )

#       logger.debug("Session run completed successfully")

    except Exception as e:
        logger.error(f"Session run failed: {str(e)}")
        return None, None, None

    # --- CPU FLOAT NORMALIZATION FIX ---
    # предотвращает появление "синей кожи" и "шума" при работе на CPU
    if isinstance(output, np.ndarray):
        # Логируем статистику выхода модели
#       logger.debug(f"Raw output stats - min: {output.min():.4f}, max: {output.max():.4f}, mean: {output.mean():.4f}")

        # устранение NaN и бесконечностей
        output = np.nan_to_num(output, nan=0.0, posinf=255.0, neginf=0.0)

        # Нормализация выхода ONNX
        # если диапазон похож на [-1,1] → нормализуем в [0,255]
        if output.min() < 0.0 or output.max() <= 1.5:
#           logger.debug("Applying min/max normalization [-1,1] -> [0,255]")
            output = ((output + 1.0) / 2.0 * 255.0)

        # жёсткое ограничение диапазона и тип для OpenCV
        output = np.clip(output, 0, 255).astype(np.uint8).copy()

        # Логируем финальные статистики
#       logger.debug(f"Final output stats - min: {output.min()}, max: {output.max()}, dtype: {output.dtype}")
        
        # защита от повторного использования буфера (inplace CPU bug)
        try:
            output.setflags(write=True)
        except Exception:
            pass

    # 6. Обратная нормализация (теперь output уже uint8, просто transpose и BGR)
    output = output.transpose(1, 2, 0)  # CHW -> HWC
    output = output[:, :, ::-1]  # RGB -> BGR (Убедитесь, что это BGR, если вход был BGR)

#   logger.debug(f"Final output shape: {output.shape}, dtype: {output.dtype}")

    return output, M, raw_mask # Возвращаем лицо (256x256), матрицу M и анатомическую маску Hyperswap


def sort_by_order(face, order: str):
    if order == "left-right":
        return sorted(face, key=lambda x: x.bbox[0])
    if order == "right-left":
        return sorted(face, key=lambda x: x.bbox[0], reverse = True)
    if order == "top-bottom":
        return sorted(face, key=lambda x: x.bbox[1])
    if order == "bottom-top":
        return sorted(face, key=lambda x: x.bbox[1], reverse = True)
    if order == "small-large":
        return sorted(face, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    # by default "large-small":
    return sorted(face, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]), reverse = True)

def get_face_gender(
    face,
    face_index,
    gender_condition,
    operated: str,
    order: str,
):
    if len(face) == 0:
        return None, 0, None

    filtered_faces = [
        f for f in face
        if (gender_condition == 0) or
        (gender_condition == 1 and f.sex == "F") or
        (gender_condition == 2 and f.sex == "M")
    ]

    gender = "Female" if gender_condition == 1 else "Male" if gender_condition == 2 else ""

    if len(filtered_faces) == 0:
        if gender_condition != 0:
            logger.status(f"No faces found for -{gender}-")
            return None, 1, None

        return None, 0, None

    faces_sorted = sort_by_order(filtered_faces, order)

    if face_index >= len(faces_sorted):
        logger.info("Requested face index (%s) is out of bounds (max available index is %s)", face_index, len(faces_sorted))
        return None, 0, None

    face_selected = faces_sorted[face_index]

    logger.info("%s Face %s: Detected Gender -%s-", operated, face_index, face_selected.sex)

    expected_gender = "F" if gender_condition == 1 else "M"
    if gender_condition != 0 and face_selected.sex != expected_gender:
        logger.info(f"{operated} Face {face_index}: WRONG gender ({face_selected.sex})")
        return face_selected, 1, face_index  # <-- есть, но не тот пол

    return face_selected, 0, face_index

def half_det_size(det_size):
    logger.status("Trying to halve 'det_size' parameter")
    return (det_size[0] // 2, det_size[1] // 2)

def analyze_faces(img_data: np.ndarray, det_size=(640, 640)):
    face_analyser = getAnalysisModel(det_size)

    faces = []
    try:
        faces = face_analyser.get(img_data)
    except:
        logger.error("No faces found")

    # Try halving det_size if no faces are found
    if len(faces) == 0 and det_size[0] > 320 and det_size[1] > 320:
        det_size_half = half_det_size(det_size)
        return analyze_faces(img_data, det_size_half)

    return faces

def get_face_single(img_data: np.ndarray, face, face_index=0, det_size=(640, 640), gender_source=0, gender_target=0, order="large-small"):

    buffalo_path = os.path.join(insightface_models_path, "buffalo_l.zip")
    if os.path.exists(buffalo_path):
        os.remove(buffalo_path)

    if gender_source != 0:
        if len(face) == 0 and det_size[0] > 320 and det_size[1] > 320:
            det_size_half = half_det_size(det_size)
            return get_face_single(img_data, analyze_faces(img_data, det_size_half), face_index, det_size_half, gender_source, gender_target, order)
        return get_face_gender(face,face_index,gender_source,"Source", order)

    if gender_target != 0:
        if len(face) == 0 and det_size[0] > 320 and det_size[1] > 320:
            det_size_half = half_det_size(det_size)
            return get_face_single(img_data, analyze_faces(img_data, det_size_half), face_index, det_size_half, gender_source, gender_target, order)
        return get_face_gender(face,face_index,gender_target,"Target", order)

    if len(face) == 0 and det_size[0] > 320 and det_size[1] > 320:
        det_size_half = half_det_size(det_size)
        return get_face_single(img_data, analyze_faces(img_data, det_size_half), face_index, det_size_half, gender_source, gender_target, order)

    try:
        faces_sorted = sort_by_order(face, order)
        return faces_sorted[face_index], 0, face_index
        # return sorted(face, key=lambda x: x.bbox[0])[face_index], 0
    except IndexError:
        return None, 0, None


def swap_face(
    source_img: Union[Image.Image, None],
    target_img: Image.Image,
    model: Union[str, None] = None,
    source_faces_index: List[int] = [0],
    faces_index: List[int] = [0],
    gender_source: int = 0,
    gender_target: int = 0,
    face_model: Union[Face, None] = None,
    faces_order: List = ["large-small", "large-small"],
    face_boost_enabled: bool = False,
    face_restore_model = None,
    face_restore_visibility: int = 1,
    codeformer_weight: float = 0.5,
    interpolation: str = "Bicubic",
    mouth_offset: float = 0.0,
    mask_transition_top: int = 130,
    mask_transition_bottom: int = 160,
    mask_erode: int = 9,
    face_swapper_weight: float = 0.5,
):
    # >>>>> FORCE DEBUG ENABLE: Forcing the DEBUG level <<<<<
#   if logger.getEffectiveLevel() != logging.DEBUG:
#       print("\n--- [ReActor Debug] Forced setting of the logging level to DEBUG (10) in swap_face ---")
#       logger.setLevel(logging.DEBUG)

    # Testing message
#   logger.debug("--- TEST: swap_face has been launched, logging level DEBUG is active. ---")
    # >>>>> END OF SOLUTION <<<<<

#   logger.warning(
#       f"AlphaFace DEBUG swap_face: face_swapper_weight={face_swapper_weight}"
#   )

    global SOURCE_FACES, SOURCE_IMAGE_HASH, TARGET_FACES, TARGET_IMAGE_HASH
    result_image = target_img
    bbox = []
    swapped_indexes = []

    if not source_faces_index:
        source_faces_index = [0]

    if model is not None:

        if isinstance(source_img, str):  # source_img is a base64 string
            import base64, io
            if 'base64,' in source_img:  # check if the base64 string has a data URL scheme
                # split the base64 string to get the actual base64 encoded image data
                base64_data = source_img.split('base64,')[-1]
                # decode base64 string to bytes
                img_bytes = base64.b64decode(base64_data)
            else:
                # if no data URL scheme, just decode
                img_bytes = base64.b64decode(source_img)

            source_img = Image.open(io.BytesIO(img_bytes))

        target_img = cv2.cvtColor(np.array(target_img), cv2.COLOR_RGB2BGR)

        source_faces = None

        if source_img is not None:

            source_img = cv2.cvtColor(np.array(source_img), cv2.COLOR_RGB2BGR)

            source_image_md5hash = get_image_md5hash(source_img)

            if SOURCE_IMAGE_HASH is None:
                SOURCE_IMAGE_HASH = source_image_md5hash
                source_image_same = False
            else:
                source_image_same = True if SOURCE_IMAGE_HASH == source_image_md5hash else False
                if not source_image_same:
                    SOURCE_IMAGE_HASH = source_image_md5hash

            logger.info("Source Image MD5 Hash = %s", SOURCE_IMAGE_HASH)
            logger.info("Source Image the Same? %s", source_image_same)

            if SOURCE_FACES is None or not source_image_same:
                logger.status("Analyzing Source Image...")
                source_faces = analyze_faces(source_img)
                SOURCE_FACES = source_faces
            elif source_image_same:
                logger.status("Using Hashed Source Face(s) Model...")
                source_faces = SOURCE_FACES

        elif face_model is not None:

            source_faces_index = [0]
            logger.status("Using Loaded Source Face Model...")
            source_face_model = [face_model]
            source_faces = source_face_model

        else:
            logger.error("Cannot detect any Source")

        if source_faces is not None:

            target_image_md5hash = get_image_md5hash(target_img)

            if TARGET_IMAGE_HASH is None:
                TARGET_IMAGE_HASH = target_image_md5hash
                target_image_same = False
            else:
                target_image_same = True if TARGET_IMAGE_HASH == target_image_md5hash else False
                if not target_image_same:
                    TARGET_IMAGE_HASH = target_image_md5hash

            logger.info("Target Image MD5 Hash = %s", TARGET_IMAGE_HASH)
            logger.info("Target Image the Same? %s", target_image_same)
            
            if TARGET_FACES is None or not target_image_same:
                logger.status("Analyzing Target Image...")
                target_faces = analyze_faces(target_img)
                TARGET_FACES = target_faces
            elif target_image_same:
                logger.status("Using Hashed Target Face(s) Model...")
                target_faces = TARGET_FACES

            # No use in trying to swap faces if no faces are found, enhancement
            if len(target_faces) == 0:
                logger.status("Cannot detect any Target, skipping swapping...")
                return result_image, bbox, swapped_indexes

            if source_img is not None:
                # separated management of wrong_gender between source and target, enhancement
                source_face, src_wrong_gender, source_face_index = get_face_single(source_img, source_faces, face_index=source_faces_index[0], gender_source=gender_source, order=faces_order[1])
            else:
                # source_face = sorted(source_faces, key=lambda x: x.bbox[0])[source_faces_index[0]]
                source_face = sorted(source_faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]), reverse = True)[source_faces_index[0]]
                src_wrong_gender = 0

            if len(source_faces_index) != 0 and len(source_faces_index) != 1 and len(source_faces_index) != len(faces_index):
                logger.status(f'Source Faces must have no entries (default=0), one entry, or same number of entries as target faces.')

            elif source_face is not None or len(source_faces_index) > 1:
                result = target_img
                if "inswapper" in model:
                    model_path = os.path.join(insightface_path, model)
                elif "reswapper" in model:
                    model_path = os.path.join(reswapper_path, model)
                elif "hyperswap" in model:
                    model_path = os.path.join(hyperswap_path, model)
                elif "alphaface" in model:
                    model_path = os.path.join(alphaface_path, model)
                
                face_swapper = getFaceSwapModel(model_path)

                source_face_idx = 0

                for face_num in faces_index:
                    # No use in trying to swap faces if no further faces are found, enhancement
                    if face_num >= len(target_faces):
                        logger.status("Checked all existing target faces, skipping swapping...")
                        break

                    if source_img is not None and len(source_faces_index) > 1 and source_face_idx > 0:
                        source_face, src_wrong_gender, source_face_index = get_face_single(
                            source_img,
                            source_faces,
                            face_index=source_faces_index[source_face_idx],
                            gender_source=gender_source,
                            order=faces_order[1]
                        )

                    source_face_idx += 1

                    if source_face is not None and src_wrong_gender == 0:
                        target_face, wrong_gender, target_face_index = get_face_single(target_img, target_faces, face_index=face_num, gender_target=gender_target, order=faces_order[0])
                        if target_face is not None and wrong_gender == 0:
                            logger.status(f"Swapping...")

                            swap_success = False

                            if "alphaface" in model:
                                swapped_face_256, M = run_alphaface(
                                    face_swapper, source_face, target_face, result,
                                    mouth_offset=mouth_offset,
                                    face_swapper_weight=face_swapper_weight
                                )

                                if swapped_face_256 is not None:
                                    result = paste_back_alphaface(
                                        result, swapped_face_256, M, crop_size=256
                                    )
                                    swap_success = True

                            elif "hyperswap" in model:
                                swapped_face_256, M, raw_mask = run_hyperswap(
                                    face_swapper,
                                    source_face,
                                    target_face,
                                    result,
                                    mouth_offset,
                                    face_swapper_weight=face_swapper_weight
                                )

                                if swapped_face_256 is not None:
                                    result = paste_back(
                                        result,
                                        swapped_face_256,
                                        M,
                                        raw_mask,
                                        crop_size=256,
                                        mask_transition_top=mask_transition_top,
                                        mask_transition_bottom=mask_transition_bottom,
                                        mask_erode=mask_erode
                                    )
                                    swap_success = True

                            elif face_boost_enabled:
                                logger.status("Face Boost is enabled (inswapper/reswapper only)")
                                bgr_fake, M = face_swapper.get(
                                    result, target_face, source_face, paste_back=False
                                )
                                bgr_fake, scale = restorer.get_restored_face(
                                    bgr_fake, face_restore_model,
                                    face_restore_visibility, codeformer_weight, interpolation
                                )
                                M *= scale
                                result = swapper.in_swap(result, bgr_fake, M)
                                swap_success = True

                            else:
                                result = face_swapper.get(result, target_face, source_face)
                                swap_success = True

                            if swap_success:
                                bbox.append(tuple(map(float, target_face.bbox)))
                                swapped_indexes.append(target_face_index)

                        elif wrong_gender == 1:
                            wrong_gender = 0
                            logger.status("Wrong target gender detected")
                            continue
                        else:
                            logger.info(f"No target face found for {face_num}")
                    elif src_wrong_gender == 1:
                        src_wrong_gender = 0
                        logger.status("Wrong source gender detected")
                        continue
                    else:
                        logger.status(f"No source face found for face number {source_face_idx}.")

                result_image = Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))

            else:
                logger.status("No source face(s) in the provided Index")
        else:
            logger.status("No source face(s) found")
    return result_image, bbox, swapped_indexes

def swap_face_many(
    source_img: Union[Image.Image, None],
    target_imgs: List[Image.Image],
    model: Union[str, None] = None,
    source_faces_index: List[int] = [0],
    faces_index: List[int] = [0],
    gender_source: int = 0,
    gender_target: int = 0,
    face_model: Union[Face, None] = None,
    faces_order: List = ["large-small", "large-small"],
    face_boost_enabled: bool = False,
    face_restore_model = None,
    face_restore_visibility: int = 1,
    codeformer_weight: float = 0.5,
    interpolation: str = "Bicubic",
    mouth_offset: float = 0.0,
    mask_transition_top: int = 130,
    mask_transition_bottom: int = 160,
    mask_erode: int = 9,
    face_swapper_weight: float = 0.5,
):
    global SOURCE_FACES, SOURCE_IMAGE_HASH, TARGET_FACES, TARGET_IMAGE_HASH, TARGET_FACES_LIST, TARGET_IMAGE_LIST_HASH
    result_images = target_imgs
    bbox = []
    swapped_indexes = []
    bboxes_by_image = [[] for _ in target_imgs]

    if not faces_index:
        logger.status("No target face indexes specified. Skipping swapping...")
        return result_images, bbox, swapped_indexes, bboxes_by_image

    # Use the first source face when no source index is specified
    if not source_faces_index:
        source_faces_index = [0]

    if model is not None:

        if isinstance(source_img, str):  # source_img is a base64 string
            import base64, io
            if 'base64,' in source_img:  # check if the base64 string has a data URL scheme
                # split the base64 string to get the actual base64 encoded image data
                base64_data = source_img.split('base64,')[-1]
                # decode base64 string to bytes
                img_bytes = base64.b64decode(base64_data)
            else:
                # if no data URL scheme, just decode
                img_bytes = base64.b64decode(source_img)

            source_img = Image.open(io.BytesIO(img_bytes))

        target_imgs = [cv2.cvtColor(np.array(target_img), cv2.COLOR_RGB2BGR) for target_img in target_imgs]

        source_faces = None

        if source_img is not None:

            source_img = cv2.cvtColor(np.array(source_img), cv2.COLOR_RGB2BGR)

            source_image_md5hash = get_image_md5hash(source_img)

            if SOURCE_IMAGE_HASH is None:
                SOURCE_IMAGE_HASH = source_image_md5hash
                source_image_same = False
            else:
                source_image_same = True if SOURCE_IMAGE_HASH == source_image_md5hash else False
                if not source_image_same:
                    SOURCE_IMAGE_HASH = source_image_md5hash

            logger.info("Source Image MD5 Hash = %s", SOURCE_IMAGE_HASH)
            logger.info("Source Image the Same? %s", source_image_same)

            if SOURCE_FACES is None or not source_image_same:
                logger.status("Analyzing Source Image...")
                source_faces = analyze_faces(source_img)
                SOURCE_FACES = source_faces
            elif source_image_same:
                logger.status("Using Hashed Source Face(s) Model...")
                source_faces = SOURCE_FACES

        elif face_model is not None:

            source_faces_index = [0]
            logger.status("Using Loaded Source Face Model...")
            source_face_model = [face_model]
            source_faces = source_face_model

        else:
            logger.error("Cannot detect any Source")

        if source_faces is not None:

            if len(source_faces_index) != 1 and len(source_faces_index) != len(faces_index):
                logger.status(
                    "Source Faces must have one entry or the same number of entries as target faces."
                )
                return result_images, bbox, swapped_indexes, bboxes_by_image

            target_faces = []

            # Keep target image hashes and face cache synchronized
            if len(TARGET_IMAGE_LIST_HASH) != len(TARGET_FACES_LIST):
                logger.info("Target face cache is out of sync. Resetting cache...")
                TARGET_IMAGE_LIST_HASH = []
                TARGET_FACES_LIST = []

            # Remove cached entries for frames no longer present
            elif len(TARGET_IMAGE_LIST_HASH) > len(target_imgs):
                del TARGET_IMAGE_LIST_HASH[len(target_imgs):]
                del TARGET_FACES_LIST[len(target_imgs):]

            pbar = progress_bar(len(target_imgs))

            if len(TARGET_IMAGE_LIST_HASH) > 0:
                logger.status(f"Using Hashed Target Face(s) Model...")
            else:
                logger.status(f"Analyzing Target Image...")

            analysis_interrupted = False

            for i, target_img in enumerate(target_imgs):
                if state.interrupted or model_management.processing_interrupted():
                    logger.status("Interrupted by User")
                    analysis_interrupted = True
                    break

                target_image_md5hash = get_image_md5hash(target_img)
                if len(TARGET_IMAGE_LIST_HASH) == 0:
                    TARGET_IMAGE_LIST_HASH = [target_image_md5hash]
                    target_image_same = False
                elif len(TARGET_IMAGE_LIST_HASH) == i:
                    TARGET_IMAGE_LIST_HASH.append(target_image_md5hash)
                    target_image_same = False
                else:
                    target_image_same = True if TARGET_IMAGE_LIST_HASH[i] == target_image_md5hash else False
                    if not target_image_same:
                        TARGET_IMAGE_LIST_HASH[i] = target_image_md5hash

                logger.info("(Image %s) Target Image MD5 Hash = %s", i, TARGET_IMAGE_LIST_HASH[i])
                logger.info("(Image %s) Target Image the Same? %s", i, target_image_same)

                if len(TARGET_FACES_LIST) == 0:
                    # logger.status(f"Analyzing Target Image {i}...")
                    target_face = analyze_faces(target_img)
                    TARGET_FACES_LIST = [target_face]
                elif len(TARGET_FACES_LIST) == i and not target_image_same:
                    # logger.status(f"Analyzing Target Image {i}...")
                    target_face = analyze_faces(target_img)
                    TARGET_FACES_LIST.append(target_face)
                elif len(TARGET_FACES_LIST) != i and not target_image_same:
                    # logger.status(f"Analyzing Target Image {i}...")
                    target_face = analyze_faces(target_img)
                    TARGET_FACES_LIST[i] = target_face
                elif target_image_same:
                    # logger.status("(Image %s) Using Hashed Target Face(s) Model...", i)
                    target_face = TARGET_FACES_LIST[i]


                # logger.status(f"Analyzing Target Image {i}...")
                # target_face = analyze_faces(target_img)
                target_faces.append(target_face)

                pbar.update(1)

            # No use in trying to swap faces if no faces are found, enhancement
            progress_bar_reset(pbar)

            if analysis_interrupted:
                return result_images, bbox, swapped_indexes, bboxes_by_image

            # Проверяем, найдено ли хотя бы одно лицо во всех кадрах
            if not any(target_face for target_face in target_faces):
                logger.status("Cannot detect any Target, skipping swapping...")
                return result_images, bbox, swapped_indexes, bboxes_by_image

            if source_img is not None:
                source_face, src_wrong_gender, source_face_index = get_face_single(
                    source_img,
                    source_faces,
                    face_index=source_faces_index[0],
                    gender_source=gender_source,
                    order=faces_order[1]
                )
            else:
                source_face, src_wrong_gender, source_face_index = get_face_gender(
                    source_faces,
                    source_faces_index[0],
                    gender_source,
                    "Source",
                    faces_order[1]
                )

            if source_face is not None or len(source_faces_index) > 1:
                results = target_imgs
                if "inswapper" in model:
                    model_path = os.path.join(insightface_path, model)
                elif "reswapper" in model:
                    model_path = os.path.join(reswapper_path, model)
                elif "hyperswap" in model:
                    model_path = os.path.join(hyperswap_path, model)
                elif "alphaface" in model:
                    model_path = os.path.join(alphaface_path, model)

                face_swapper = getFaceSwapModel(model_path)

                source_face_idx = 0

                total_operations = len(target_imgs) * len(faces_index)
                pbar = progress_bar(total_operations)

                logger.status("Swapping...")

                for face_num in faces_index:

                    if state.interrupted or model_management.processing_interrupted():
                        logger.status("Interrupted by User")
                        break

                    if len(source_faces_index) > 1 and source_face_idx > 0:
                        if source_img is not None:
                            source_face, src_wrong_gender, source_face_index = get_face_single(
                                source_img,
                                source_faces,
                                face_index=source_faces_index[source_face_idx],
                                gender_source=gender_source,
                                order=faces_order[1]
                            )
                        else:
                            source_face, src_wrong_gender, source_face_index = get_face_gender(
                                source_faces,
                                source_faces_index[source_face_idx],
                                gender_source,
                                "Source",
                                faces_order[1]
                            )

                    source_face_idx += 1

                    if source_face is not None and src_wrong_gender == 0:
                        for i, (target_img, target_face) in enumerate(zip(results, target_faces)):
                            if state.interrupted or model_management.processing_interrupted():
                                logger.status("Interrupted by User")
                                break

                            # Пропускаем кадры, в которых лица не обнаружены
                            if not target_face:
                                pbar.update(1)
                                continue

                            target_face_single, wrong_gender, target_face_index = get_face_single(
                                target_img,
                                target_face,
                                face_index=face_num,
                                gender_target=gender_target,
                                order=faces_order[0]
                            )

                            if target_face_single is not None and wrong_gender == 0:
                                result = target_img

                                swap_success = False

                                if "alphaface" in model:
                                    swapped_face_256, M = run_alphaface(
                                        face_swapper,
                                        source_face,
                                        target_face_single,
                                        result,
                                        mouth_offset=mouth_offset,
                                        face_swapper_weight=face_swapper_weight
                                    )

                                    if swapped_face_256 is not None:
                                        result = paste_back_alphaface(
                                            result, swapped_face_256, M, crop_size=256
                                        )
                                        swap_success = True

                                elif "hyperswap" in model:
                                    swapped_face_256, M, raw_mask = run_hyperswap(
                                        face_swapper,
                                        source_face,
                                        target_face_single,
                                        result,
                                        mouth_offset=mouth_offset,
                                        face_swapper_weight=face_swapper_weight
                                    )

                                    if swapped_face_256 is not None:
                                        result = paste_back(
                                            result,
                                            swapped_face_256,
                                            M,
                                            raw_mask,
                                            crop_size=256,
                                            mask_transition_top=mask_transition_top,
                                            mask_transition_bottom=mask_transition_bottom,
                                            mask_erode=mask_erode
                                        )
                                        swap_success = True

                                elif face_boost_enabled:
                                    logger.status("Face Boost is enabled (inswapper/reswapper only)")
                                    bgr_fake, M = face_swapper.get(
                                        result, target_face_single, source_face, paste_back=False
                                    )
                                    bgr_fake, scale = restorer.get_restored_face(
                                        bgr_fake, face_restore_model,
                                        face_restore_visibility, codeformer_weight, interpolation
                                    )
                                    M *= scale
                                    result = swapper.in_swap(result, bgr_fake, M)
                                    swap_success = True

                                else:
                                    result = face_swapper.get(result, target_face_single, source_face)
                                    swap_success = True

                                if swap_success:
                                    results[i] = result
                                    face_bbox = tuple(map(float, target_face_single.bbox))

                                    bbox.append(face_bbox)
                                    bboxes_by_image[i].append(face_bbox)

                                    swapped_indexes.append(target_face_index)

                            elif wrong_gender == 1:
                                wrong_gender = 0
                                logger.status("Wrong target gender detected")

                            else:
                                logger.info(f"{i}: No target face found for {face_num}")

                            pbar.update(1)

                        if state.interrupted or model_management.processing_interrupted():
                            break

                    elif src_wrong_gender == 1:
                        logger.status("Wrong source gender detected")
                        pbar.update(len(target_imgs))
                        continue
                    else:
                        logger.status(f"No source face found for face number {source_face_idx}.")
                        pbar.update(len(target_imgs))

                progress_bar_reset(pbar)

                result_images = [Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB)) for result in results]

            else:
                logger.status("No source face(s) in the provided Index")
        else:
            logger.status("No source face(s) found")
    return result_images, bbox, swapped_indexes, bboxes_by_image
