from utils.config import MODEL_PATH, CROP_DIR, CONFIDENCE_THRESHOLD, ANALYSIS_OUTPUT_DIR
from ultralytics import YOLO
from utils.helpers import create_crop_dir, get_person_detections
from tracker.person_tracker import PersonTracker
import cv2
import os
from analyzer.clothing_analyzer import ClothingAnalyzer
import json

def init_model():
    """YOLOv8 modelini yükler"""
    return YOLO(MODEL_PATH)

def main():
    model = init_model()
    create_crop_dir(CROP_DIR)
    tracker = PersonTracker()
    clothing_analyzer = ClothingAnalyzer()  # Kıyafet analizörünü ekle

    # Analiz sonuçları klasörünü oluştur
    os.makedirs(ANALYSIS_OUTPUT_DIR, exist_ok=True)
    
    # Webcam'i başlat
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("🚫 Kamera açılamadı.")
        return
    
    print("📷 Gelişmiş Kişi Takip Sistemi başlatıldı.")
    print("   - Hareket etseniz bile aynı kişi olarak tanınacaksınız")
    print("   - Görüntüden çıkıp girdiğinizde tekrar kaydedileceksiniz")
    print("   - ESC tuşu ile çıkabilirsiniz")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # YOLO ile nesne tespiti
        results = model.predict(frame, conf=CONFIDENCE_THRESHOLD)
        annotated = results[0].plot()
        
        # Kişi tespitlerini al
        detections = get_person_detections(results)
        
        # Kişi takibini güncelle
        current_persons = tracker.update_tracking(detections, frame)
        
        # Yeni kişileri kaydet
        tracker.save_new_persons(CROP_DIR, clothing_analyzer)
        
        # İstatistikleri al
        stats = tracker.get_stats()
        
        # Ekrana bilgi yaz
        info_lines = [
            f"Active: {stats['active']} | Missing: {stats['disappeared']} | Total: {stats['total']}",
            f"Frame: {tracker.frame_counter}"
        ]
        
        for i, line in enumerate(info_lines):
            cv2.putText(annotated, line, (10, 30 + i*25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Ekranda göster
        cv2.imshow("Object Detection", annotated)
        
        # ESC tuşu ile çık
        if cv2.waitKey(1) & 0xFF == 27:
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    final_stats = tracker.get_stats()
    clothing_stats = clothing_analyzer.get_statistics()
    print(f"\n📈 Final İstatistikler:")
    print(f"   - Toplam tespit edilen benzersiz kişi: {final_stats['total']}")
    print(f"   - Kaydedilen görüntü sayısı: {len(os.listdir(CROP_DIR))}")

    # Kıyafet istatistiklerini yazdır
    clothing_analyzer.print_statistics()

    # Sonuçları JSON olarak kaydet
    analysis_results = {
        'tracking_stats': final_stats,
        'clothing_stats': clothing_stats,
        'detailed_analysis': clothing_analyzer.get_detailed_analysis()
    }
    
    with open(os.path.join(ANALYSIS_OUTPUT_DIR, 'analysis_results.json'), 'w', encoding='utf-8') as f:
        json.dump(analysis_results, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Analiz sonuçları '{ANALYSIS_OUTPUT_DIR}/analysis_results.json' dosyasına kaydedildi")

if __name__ == "__main__":
    main()