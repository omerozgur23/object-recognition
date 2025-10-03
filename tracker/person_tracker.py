import cv2
import os
import numpy as np
from skimage.metrics import structural_similarity as ssim
from utils.helpers import calculate_center, calculate_distance
from utils.config import SIMILARITY_THRESHOLD, DISTANCE_THRESHOLD,DISAPPEAR_FRAMES

class PersonTracker:
    def __init__(self):
        self.active_persons = {}      # Aktif kişiler {id: person_data}
        self.disappeared_persons = {} # Kaybolmuş ama henüz silinmemiş kişiler
        self.person_counter = 0
        self.frame_counter = 0

    def extract_features(self, crop):
        """Kişiden özellik çıkarır (renk histogramı + SIFT benzeri)"""
        try:
            # Boyut kontrolü
            if crop.shape[0] < 64 or crop.shape[1] < 32:
                return None
            
            # Standart boyuta getir
            resized = cv2.resize(crop, (64, 128))

            # HSV renk histogramı
            hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
            hist_h = cv2.calcHist([hsv], [0], None, [50], [0, 180])
            hist_s = cv2.calcHist([hsv], [1], None, [60], [0, 256])
            hist_v = cv2.calcHist([hsv], [2], None, [60], [0, 256])

            # Histogramı normalize et
            hist_h = cv2.normalize(hist_h, hist_h).flatten()
            hist_s = cv2.normalize(hist_s, hist_s).flatten()
            hist_v = cv2.normalize(hist_v, hist_v).flatten()

            # Edge detection
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_ratio = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
            
            return {
                'hist_h': hist_h,
                'hist_s': hist_s,
                'hist_v': hist_v,
                'edge_ratio': edge_ratio,
                'crop_small': cv2.resize(crop, (32, 64)) # Küçük referans crop
            }
        except:
            return None
        
    def calculate_similarity(self, features1, features2):
        """İki özellik seti arasındaki benzerliği hesaplar"""
        if not features1 or not features2:
            return 0.0
        
        try:
            # Renk histogramı benzerliği
            sim_h = cv2.compareHist(features1['hist_h'], features2['hist_h'], cv2.HISTCMP_CORREL)
            sim_s = cv2.compareHist(features1['hist_s'], features2['hist_s'], cv2.HISTCMP_CORREL)
            sim_v = cv2.compareHist(features1['hist_v'], features2['hist_v'], cv2.HISTCMP_CORREL)

            # Edge benzerliği
            edge_diff = abs(features1['edge_ratio']- features2['edge_ratio'])
            edge_sim = max(0, 1 - edge_diff * 5) # Edge farkını benzerliğe çevir

            # SSIM karşılaştırması
            gray1 = cv2.cvtColor(features1['crop_small'], cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(features2['crop_small'], cv2.COLOR_BGR2GRAY)
            ssim_score = ssim(gray1, gray2)

            # Ağırlık ortalama
            total_sim = (sim_h * 0.3 + sim_s * 0.3 + sim_v * 0.2 + edge_sim * 0.1 + ssim_score * 0.1)

            return max(0, total_sim) # Negatif değerleri 0 yap
        
        except Exception as e:
            print(f"⚠️ Benzerlik hesaplama hatası: {e}")
            return 0.0
        
    def update_tracking(self, detections, frame):
        """Kişi takibini günceller"""
        self.frame_counter += 1
        current_frame_persons = []

        # Mevcut frame'deki tespitleri işle
        for box in detections:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cropped = frame[y1:y2, x1:x2]
            center = calculate_center(box)
            features = self.extract_features(cropped)

            if features is None:
                continue

            best_match_id = None
            best_score = 0
            # best_distance = float('inf')

            # Önce aktif kişilerle karşılaştır
            for person_id, person_data in self.active_persons.items():
                distance = calculate_distance(center, person_data['last_center'])
                similarity = self.calculate_similarity(features, person_data['features'])
                
                # Mesafe ve benzerlik kontrolü
                if distance < DISTANCE_THRESHOLD and similarity > SIMILARITY_THRESHOLD:
                    # Skorla en iyi eşleşmeyi bul
                    combined_score = similarity * (1 - distance / DISTANCE_THRESHOLD)
                    if combined_score > best_score:
                        best_score = combined_score
                        best_match_id = person_id
                        best_distance = distance
            
            # Aktif kişilerde eşleşme bulunamadıysa, kaybolmuş kişilere bak
            if best_match_id is None:
                for person_id, person_data in self.disappeared_persons.items():
                    distance = calculate_distance(center, person_data['last_center'])
                    similarity = self.calculate_similarity(features, person_data['features'])
                    
                    if distance < DISTANCE_THRESHOLD * 1.5 and similarity > SIMILARITY_THRESHOLD * 0.9:
                        combined_score = similarity * (1 - distance / (DISTANCE_THRESHOLD * 1.5))
                        if combined_score > best_score:
                            best_score = combined_score
                            best_match_id = person_id
                            best_distance = distance
            
            # Eşleşme bulundu
            if best_match_id is not None:
                # Kaybolmuş listeden aktif listeye taşı
                if best_match_id in self.disappeared_persons:
                    self.active_persons[best_match_id] = self.disappeared_persons[best_match_id]
                    del self.disappeared_persons[best_match_id]
                    print(f"🔄 {best_match_id} geri döndü")
                
                # Bilgileri güncelle
                self.active_persons[best_match_id].update({
                    'last_seen': self.frame_counter,
                    'last_center': center,
                    'features': features,
                    'crop': cropped
                })
                current_frame_persons.append(best_match_id)
                
            else:
                # Yeni kişi
                self.person_counter += 1
                person_id = f"person_{self.person_counter:03d}"
                
                self.active_persons[person_id] = {
                    'features': features,
                    'crop': cropped,
                    'last_seen': self.frame_counter,
                    'last_center': center,
                    'saved': False,
                    'first_seen': self.frame_counter
                }
                current_frame_persons.append(person_id)
                print(f"🆕 Yeni kişi tespit edildi: {person_id}")
        
        # Görülmeyen kişileri kaybolmuş listesine taşı
        persons_to_disappear = []
        for person_id, person_data in self.active_persons.items():
            if person_id not in current_frame_persons:
                if self.frame_counter - person_data['last_seen'] >= 1:  # 1 frame görülmezse
                    persons_to_disappear.append(person_id)
        
        for person_id in persons_to_disappear:
            self.disappeared_persons[person_id] = self.active_persons[person_id]
            del self.active_persons[person_id]
            print(f"📤 {person_id} kayboldu (geçici)")
        
        # Çok uzun süredir kaybolmuş kişileri tamamen sil
        persons_to_remove = []
        for person_id, person_data in self.disappeared_persons.items():
            if self.frame_counter - person_data['last_seen'] > DISAPPEAR_FRAMES:
                persons_to_remove.append(person_id)
        
        for person_id in persons_to_remove:
            del self.disappeared_persons[person_id]
            print(f"🗑️ {person_id} sistemden silindi")
        
        return current_frame_persons

    def save_new_persons(self, base_path, clothing_analyzer=None):
        """Henüz kaydedilmemiş kişileri kaydet"""
        saved_count = 0
        for person_id, person_data in self.active_persons.items():
            # En az 3 frame boyunca görüldükten sonra kaydet
            if (not person_data['saved'] and 
                self.frame_counter - person_data['first_seen'] >= 3):
                
                filename = f"{person_id}.jpg"
                save_path = os.path.join(base_path, filename)
                cv2.imwrite(save_path, person_data['crop'])
                person_data['saved'] = True

                # Kıyafet analizini yap
                if clothing_analyzer:
                    analysis = clothing_analyzer.analyze_person_clothing(person_id, person_data['crop'])
                    if analysis:
                        print(f"✅ {person_id} kaydedildi ve analiz edildi")
                        # Kısa özet yazdır
                        clothing_items = [item['type'] for item in analysis['clothing_items']]
                        print(f"   🎽 Kıyafetler: {', '.join(clothing_items)}")
                    else:
                        print(f"✅ {person_id} kaydedildi")
                else:
                    print(f"✅ {person_id} kaydedildi")
                # print(f"✅ {person_id} kaydedildi")
                saved_count += 1
        return saved_count
    
    def get_stats(self):
        """İstatistikleri döner"""
        return {
            'active': len(self.active_persons),
            'disappeared': len(self.disappeared_persons),
            'total': self.person_counter
        }