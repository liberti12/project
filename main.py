import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# --- НАСТРОЙКИ ---
INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")
YOLO_MODEL_PATH = Path("models/best.pt")
# Имена файлов должны в точности совпадать с теми, что лежат в папке
SAM2_CHECKPOINT = "sam2.1_hiera_large.pt" 
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"

OUTPUT_DIR.mkdir(exist_ok=True)

print("Загрузка YOLOv8...")
yolo_model = YOLO(YOLO_MODEL_PATH)

print("Загрузка SAM 2 (это может занять пару секунд)...")
# Если у вас нет GPU, замените device="cuda" на device="cpu"
sam2_model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device="cuda")
sam2_predictor = SAM2ImagePredictor(sam2_model)

print("Начинаю обработку...")

for img_name in os.listdir(INPUT_DIR):
    if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        img_path = INPUT_DIR / img_name
        print(f"Обработка: {img_name}")
        
        # 1. YOLO ищет рамки
        # Порог 0.10, чтобы находил больше
        yolo_results = yolo_model.predict(source=str(img_path), conf=0.10, save=False, verbose=False, device=0)
        
        # Загружаем оригинал
        image = cv2.imread(str(img_path))
        
        if len(yolo_results[0].boxes) == 0:
            print("  -> YOLO ничего не нашел.")
            cv2.imwrite(str(OUTPUT_DIR / img_name), image)
            continue

        bboxes = yolo_results[0].boxes.xyxy.cpu().numpy()
        
        # 2. SAM 2 уточняет маски
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        sam2_predictor.set_image(image_rgb)
        
        final_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        
        for box in bboxes:
            # Расширяем рамку на 10% для лучшего захвата краев
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            expand_ratio = 0.10
            x1_exp = max(0, x1 - w * expand_ratio)
            y1_exp = max(0, y1 - h * expand_ratio)
            x2_exp = min(image.shape[1], x2 + w * expand_ratio)
            y2_exp = min(image.shape[0], y2 + h * expand_ratio)
            
            input_box = np.array([x1_exp, y1_exp, x2_exp, y2_exp])
            
            masks, scores, _ = sam2_predictor.predict(
                box=input_box[None, :],
                multimask_output=False,
            )
            
            best_mask = masks[np.argmax(scores)]
            final_mask = np.maximum(final_mask, (best_mask * 255).astype(np.uint8))

        # 3. Рисуем результат
        color_mask = np.zeros_like(image)
        color_mask[final_mask > 0] = [0, 0, 255] # Красный цвет (BGR)
        
        alpha = 0.5
        result_img = cv2.addWeighted(image, 1 - alpha, color_mask, alpha, 0)
        
        # Также можно добавить контур для четкости
        contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result_img, contours, -1, (0, 0, 255), 2)

        cv2.imwrite(str(OUTPUT_DIR / img_name), result_img)

print("Готово! Все результаты в папке output.")