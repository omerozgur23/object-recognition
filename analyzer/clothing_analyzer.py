import cv2
import numpy as np
from collections import defaultdict
from sklearn.cluster import KMeans
from utils.config import COLOR_CLUSTERS, MIN_AREA_RATIO

class ClothingAnalyzer:
    def __init__(self):
        self.color_stats = defaultdict(int)
        self.clothing_stats = defaultdict(int)
        self.person_clothing_history = {}

    def detect_dominant_colors(self, image, k=3):
        """Görüntüdeki renkleri tespit eder"""
        try:
            # Görüntüyü RGB formatına çevir
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Görüntüyü reshape et (piksel başına RGB değerleri)
            pixels = image_rgb.reshape(-1, 3)

            # K-means clustering ile baskın renkleri bul
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(pixels)

            # Küme merkezlerini al (baskın renkler)
            colors = kmeans.cluster_centers_.astype(int)

            # Her kümenin yüzdesini hesapla
            labels = kmeans.labels_
            percentages = np.bincount(labels) / len(labels)

            # Renkleri ve yüzdelerini birleştir
            color_info = list(zip(colors, percentages))

            # Yüzdeye göre sırala (en büyükten küçüğe)
            color_info.sort(key=lambda x: x[1], reverse=True)

            return color_info
        except Exception as e:
            print(f"⚠️ Renk analizi hatası: {e}")
            return []

    def classify_color(self, rgb_color):
        """RGB rengi insan okunabilir renk kategorisine çevirir"""
        r, g, b = rgb_color

        # HSV'ye çevir daha doğru renk sınıflandırması için
        hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = hsv

        # Siyah-beyaz kontrolü
        if v < 50:
            return "Siyah"
        elif v > 200 and s < 50:
            return "Beyaz"
        elif s < 50:
            return "Gri"
        
        # Renk tonuna göre sınıflandır
        if h < 10 or h > 170:
            return "Kırmızı"
        elif 10 <= h < 25:
            return "Turuncu"
        elif 25 <= h < 35:
            return "Sarı"
        elif 35 <= h < 85:
            return "Yeşil"
        elif 85 <= h < 125:
            return "Mavi"
        elif 125 <= h < 155:
            return "Mor"
        else:
            return "Pembe"
        
    def segment_clothing_regions(self, person_crop):
        """Kişi görüntüsünde kıyafet bölgelerini segmente eder"""
        try:
            height, width = person_crop.shape[:2]

            # Basit kıyafet bölgesi segmentasyonu
            regions = {
                'ust_govde': person_crop[int(height*0.15):int(height*0.6), :],  # Üst gövde
                'alt_govde': person_crop[int(height*0.5):int(height*0.9), :],   # Alt gövde
                'ayak': person_crop[int(height*0.85):, :]                        # Ayak
            }

            # Çok küçük bölgeleri filtrele
            valid_regions = {}
            min_area = width * height * MIN_AREA_RATIO

            for region_name, region_img in regions.items():
                if region_img.size > min_area:
                    valid_regions[region_name] = region_img
            
            return valid_regions
        except Exception as e:
            print(f"⚠️ Bölge segmentasyon hatası: {e}")
            return {}
        
    def classify_clothing_type(self, region_name, colors, region_img):
        """Bölge ve renk bilgisine göre kıyafet tipini sınıflandırır"""
        height, width = region_img.shape[:2]
        aspect_ratio = height / width if width > 0 else 0
        
        if region_name == 'ust_govde':
            # Üst gövde kıyafetleri
            dominant_color_name = self.classify_color(colors[0][0]) if colors else "Bilinmeyen"
            
            # Basit kural tabanlı sınıflandırma
            if aspect_ratio > 1.2:
                return f"{dominant_color_name} Gömlek/Bluz"
            else:
                return f"{dominant_color_name} T-shirt/Kazak"
                
        elif region_name == 'alt_govde':
            # Alt gövde kıyafetleri
            dominant_color_name = self.classify_color(colors[0][0]) if colors else "Bilinmeyen"
            
            if aspect_ratio > 0.8:
                return f"{dominant_color_name} Pantolon"
            else:
                return f"{dominant_color_name} Şort/Etek"
                
        elif region_name == 'ayak':
            # Ayakkabı
            dominant_color_name = self.classify_color(colors[0][0]) if colors else "Bilinmeyen"
            return f"{dominant_color_name} Ayakkabı"
        
        return "Bilinmeyen Kıyafet"
    
    def analyze_person_clothing(self, person_id, person_crop):
        """Kişinin kıyafetlerini analiz eder"""
        try:
            # Kıyafet bölgelerini segmente et
            regions = self.segment_clothing_regions(person_crop)
            
            clothing_analysis = {
                'person_id': person_id,
                'clothing_items': [],
                'dominant_colors': [],
                'color_distribution': {}
            }
            
            # Her bölge için analiz yap
            for region_name, region_img in regions.items():
                # Baskın renkleri tespit et
                colors = self.detect_dominant_colors(region_img, k=2)
                
                if colors:
                    # Kıyafet tipini sınıflandır
                    clothing_type = self.classify_clothing_type(region_name, colors, region_img)
                    
                    clothing_analysis['clothing_items'].append({
                        'region': region_name,
                        'type': clothing_type,
                        'colors': [(self.classify_color(color), percentage) 
                                 for color, percentage in colors]
                    })
                    
                    # Renk istatistiklerini güncelle
                    for color, percentage in colors:
                        color_name = self.classify_color(color)
                        self.color_stats[color_name] += percentage
                        
                        if color_name in clothing_analysis['color_distribution']:
                            clothing_analysis['color_distribution'][color_name] += percentage
                        else:
                            clothing_analysis['color_distribution'][color_name] = percentage
                    
                    # Kıyafet istatistiklerini güncelle
                    self.clothing_stats[clothing_type] += 1
            
            # Kişi geçmişini güncelle
            self.person_clothing_history[person_id] = clothing_analysis
            
            return clothing_analysis
            
        except Exception as e:
            print(f"⚠️ Kıyafet analizi hatası: {e}")
            return None
    
    def get_statistics(self):
        """Toplam istatistikleri döner"""
        return {
            'color_stats': dict(self.color_stats),
            'clothing_stats': dict(self.clothing_stats),
            'total_analyzed_persons': len(self.person_clothing_history)
        }
    
    def get_detailed_analysis(self):
        """Detaylı analiz sonuçlarını döner"""
        return dict(self.person_clothing_history)
    
    def print_statistics(self):
        """İstatistikleri konsola yazdırır"""
        print("\n" + "="*50)
        print("📊 KIYAFET ANALİZİ İSTATİSTİKLERİ")
        print("="*50)
        
        print(f"\n👥 Analiz Edilen Kişi Sayısı: {len(self.person_clothing_history)}")
        
        print("\n🎨 RENK İSTATİSTİKLERİ:")
        if self.color_stats:
            sorted_colors = sorted(self.color_stats.items(), key=lambda x: x[1], reverse=True)
            for color, count in sorted_colors:
                percentage = (count / sum(self.color_stats.values())) * 100
                print(f"   • {color}: {percentage:.1f}% ({count:.2f})")
        
        print("\n👕 KIYAFET TİPİ İSTATİSTİKLERİ:")
        if self.clothing_stats:
            sorted_clothing = sorted(self.clothing_stats.items(), key=lambda x: x[1], reverse=True)
            for clothing, count in sorted_clothing:
                percentage = (count / sum(self.clothing_stats.values())) * 100
                print(f"   • {clothing}: {percentage:.1f}% ({count})")