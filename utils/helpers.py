import numpy as np
import os
from utils.config import TARGET_CLASS, CONFIDENCE_THRESHOLD

def create_crop_dir(path):
    """Kırpılmış görüntüler için klasörü oluşturur"""
    os.makedirs(path, exist_ok=True)

def get_person_detections(results):
    """Sadece 'person' sınıfına ait tespitleri döner"""
    detections = []
    for box in results[0].boxes:
        if int(box.cls[0]) == TARGET_CLASS and float(box.conf[0]) >= CONFIDENCE_THRESHOLD:
            detections.append(box)
    return detections

def calculate_center(box):
        """Kutunun merkez koordinatını hesaplar"""
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    
def calculate_distance(center1, center2):
    """İki nokta arasındaki mesafeyi hesaplar"""
    return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)