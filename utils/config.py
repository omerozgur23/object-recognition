# ============ Config ============
MODEL_PATH = "yolov8n.pt"
TARGET_CLASS = 0  # 'person' sınıfı
CROP_DIR = "crops"
CONFIDENCE_THRESHOLD = 0.5
SIMILARITY_THRESHOLD = 0.75  # Daha esnek benzerlik eşiği
DISTANCE_THRESHOLD = 300     # Daha büyük mesafe eşiği
DISAPPEAR_FRAMES = 15        # Kişinin kaybolduğu kabul edilecek frame sayısı
# ================================

# Kıyafet analizi konfigürasyonu
COLOR_CLUSTERS = 3              # Renk kümeleme sayısı
MIN_AREA_RATIO = 0.01          # Minimum bölge alanı oranı
SAVE_ANALYSIS_RESULTS = True    # Analiz sonuçlarını kaydet
ANALYSIS_OUTPUT_DIR = "analysis_results"  # Analiz sonuçları klasörü
