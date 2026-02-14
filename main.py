import cv2
import numpy as np
import time
import os

class ColorDetector:
    
    def __init__(self):
        # kırmızı renk aralığı HSV renk skalasında 0-10 aralığı ve 160-180 aralığı olarak iki kısımda bu yüzden burda aralıkları tanımladım
        self.lower_red1 = np.array([0, 100, 100])
        self.upper_red1 = np.array([10, 255, 255])
        self.lower_red2 = np.array([160, 100, 100])
        self.upper_red2 = np.array([180, 255, 255])
        
        self.min_area = 500
        self.kernel = np.ones((5, 5), np.uint8) 
        
    def detect_red(self, frame):
        # Gaussian Blur ile gürültü azaltma tekniği kullanarak temiz bir maskelmeme yapıyorum
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        
        mask1 = cv2.inRange(hsv, self.lower_red1, self.upper_red1)
        mask2 = cv2.inRange(hsv, self.lower_red2, self.upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)
        
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        valid_contours = []
        centers = []
                
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_area:
                valid_contours.append(contour)
                M = cv2.moments(contour)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    centers.append((cx, cy, area))
        
        return mask, valid_contours, centers
    
    def draw_detection(self, frame, contours, centers, color=(0, 255, 0), label="KIRMIZI"):
        result = frame.copy()
        
        for i, contour in enumerate(contours):
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)
            cv2.putText(result, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            if i < len(centers):
                cx, cy, area = centers[i]
                cv2.circle(result, (cx, cy), 5, color, -1)
                cv2.putText(result, f"Alan: {int(area)}", (x, y + h + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return result


class UnderwaterRedPredictor:
  
    
    def __init__(self):
        self.min_area = 800
        self.kernel = np.ones((7, 7), np.uint8)  
        self.prev_centers = []  # Temporal smoothing için önceki tespitler
        self.smoothing_alpha = 0.6  # 0-1: 1=sadece yeni, 0=sadece eski
        
    def restore_colors(self, frame):
        
        # Hafif GaussianBlur kullanıyorum
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Kırmızı kanalı hafifçe güçlendir, maviyi hafifçe bastır
        b_ch, g_ch, r_ch = cv2.split(enhanced)
        # Kırmızı rengi güçlendirmek için 1.5 ile çarpıp maviyi de biraz baskılıyorum 0.85 ile çarpıyorum
        r_ch = cv2.multiply(r_ch, 1.5)
        r_ch = np.clip(r_ch, 0, 255).astype(np.uint8)
        
        b_ch = cv2.multiply(b_ch, 0.85)
        b_ch = np.clip(b_ch, 0, 255).astype(np.uint8)
        
        restored = cv2.merge([b_ch, g_ch, r_ch])
        
        return restored
    
    def detect_potential_red(self, frame):
        
        restored = self.restore_colors(frame)
        
        hsv_restored = cv2.cvtColor(restored, cv2.COLOR_BGR2HSV)
        # Yeni görünütüyü HSV'ye çevirip kırmızı aralığı genişletiyorum  restorasyon sonrası renkler bi tık kayar
        mask1 = cv2.inRange(hsv_restored, np.array([0, 50, 50]), np.array([15, 255, 255]))
        mask2 = cv2.inRange(hsv_restored, np.array([155, 50, 50]), np.array([180, 255, 255]))
        mask_restored = cv2.bitwise_or(mask1, mask2)
        
      
        hsv_orig = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        mask_brown = cv2.inRange(hsv_orig, np.array([10, 30, 30]), np.array([25, 200, 180]))
        
        mask_dark = cv2.inRange(hsv_orig, np.array([0, 20, 20]), np.array([20, 150, 150]))
        
        mask_combined = cv2.bitwise_or(mask_restored, mask_brown)
        mask_combined = cv2.bitwise_or(mask_combined, mask_dark)
        
        mask_combined = cv2.morphologyEx(mask_combined, cv2.MORPH_OPEN, self.kernel)
        mask_combined = cv2.morphologyEx(mask_combined, cv2.MORPH_CLOSE, self.kernel)
        
        contours, _ = cv2.findContours(mask_combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        valid_contours = []
        centers = []
        confidences = []
        
        # HSV'yi bir kez hesapla, tüm contour'lar için kullanıyorum
        hsv_restored = cv2.cvtColor(restored, cv2.COLOR_BGR2HSV)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_area:
              
                confidence = self.calculate_confidence(frame, restored, contour, hsv_restored)
                
                if confidence > 0.3:  
                    valid_contours.append(contour)
                    
                    M = cv2.moments(contour)
                    if M["m00"] > 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        centers.append((cx, cy, area))
                        confidences.append(confidence)
        
        # Temporal smoothing: önceki frame'le karsılastırarak titresimleri azalt
        centers = self.smooth_centers(centers)
        
        return mask_combined, valid_contours, centers, confidences, restored
    
    def smooth_centers(self, centers):
        #Onceki frame tespitleriyle karistirarak titresimi azalt
        if not self.prev_centers or not centers:
            self.prev_centers = centers
            return centers
        
        smoothed = []
        for cx, cy, area in centers:
            best_dist = float('inf')
            best_prev = None
            for px, py, pa in self.prev_centers:
                dist = np.sqrt((cx - px)**2 + (cy - py)**2)
                if dist < best_dist and dist < 100:  # max 100px mesafe
                    best_dist = dist
                    best_prev = (px, py, pa)
            
            if best_prev is not None:
                a = self.smoothing_alpha
                sx = int(a * cx + (1 - a) * best_prev[0])
                sy = int(a * cy + (1 - a) * best_prev[1])
                sa = a * area + (1 - a) * best_prev[2]
                smoothed.append((sx, sy, sa))
            else:
                smoothed.append((cx, cy, area))
        
        self.prev_centers = smoothed
        return smoothed
    
    def calculate_confidence(self, original, restored, contour, hsv_restored=None):
       # Puan sistemi burası, renk düzeltince kırmızı miktarı artmasına bağlı olarak puan veriyorum,
        mask = np.zeros(original.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        
        orig_red = cv2.mean(original[:, :, 2], mask=mask)[0]
        rest_red = cv2.mean(restored[:, :, 2], mask=mask)[0]
        
        orig_blue = cv2.mean(original[:, :, 0], mask=mask)[0]
        orig_green = cv2.mean(original[:, :, 1], mask=mask)[0]
        
        red_boost = (rest_red - orig_red) / (orig_red + 1)
        underwater_ratio = (orig_blue + orig_green) / (orig_red + 1)
        
        # Önceden hesaplanmış HSV'yi kullan 
        if hsv_restored is None:
            hsv_restored = cv2.cvtColor(restored, cv2.COLOR_BGR2HSV)
        saturation = cv2.mean(hsv_restored[:, :, 1], mask=mask)[0]
        
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter + 1)
        
        confidence = 0.0
        
        # Kırmızı kanalın restore sonrası artışı (max 0.25)
        if red_boost > 1.0:
            confidence += 0.25
        elif red_boost > 0.7:
            confidence += 0.18
        elif red_boost > 0.4:
            confidence += 0.10
        
        # Su altı renk oranı - mavi/yeşil baskınlığı (max 0.20)
        if underwater_ratio > 3.0:
            confidence += 0.20
        elif underwater_ratio > 2.5:
            confidence += 0.15
        elif underwater_ratio > 2.0:
            confidence += 0.08
        
        # Restore sonrası kırmızı yoğunluğu (max 0.25)
        if rest_red > 180:
            confidence += 0.25
        elif rest_red > 150:
            confidence += 0.18
        elif rest_red > 120:
            confidence += 0.10
        
        # Doygunluk (max 0.15)
        if saturation > 100:
            confidence += 0.15
        elif saturation > 70:
            confidence += 0.10
        else:
            confidence -= 0.05
        
        # Şekil düzgünlüğü (max 0.10)
        if circularity > 0.5:
            confidence += 0.10
        elif circularity > 0.3:
            confidence += 0.05
        
        if orig_red > 100:
            confidence -= 0.10
        
        # Su altı ortam göstergesi: mavi ve yeşil yakınsa (max 0.05)
        if abs(orig_blue - orig_green) < 20 and orig_blue > 80:
            confidence += 0.05
        
        return max(0.0, min(confidence, 1.0))
    # Tahmin sonuçlarının Video Üzerinde Gösterilmesi
    def draw_predictions(self, frame, contours, centers, confidences):
        
        result = frame.copy()
        
        for i, contour in enumerate(contours):
            x, y, w, h = cv2.boundingRect(contour)
            
            conf = confidences[i] if i < len(confidences) else 0.5
            
            if conf > 0.7:
                color = (0, 100, 255)  # Turuncu-kırmızı
                label = f"MUHTEMEL KIRMIZI ({conf*100:.0f}%)"
            elif conf > 0.5:
                color = (0, 165, 255)  # Turuncu
                label = f"OLASI KIRMIZI ({conf*100:.0f}%)"
            else:
                color = (0, 255, 255)  # Sarı
                label = f"BELIRSIZ ({conf*100:.0f}%)"
            
            self.draw_dashed_rect(result, (x, y), (x + w, y + h), color, 2)
            
            cv2.putText(result, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            if i < len(centers):
                cx, cy, area = centers[i]
                cv2.circle(result, (cx, cy), 5, color, -1)
        
        return result
    
    def draw_dashed_rect(self, img, pt1, pt2, color, thickness):
        
        x1, y1 = pt1
        x2, y2 = pt2
        
        dash_length = 10
        
        for i in range(x1, x2, dash_length * 2):
            cv2.line(img, (i, y1), (min(i + dash_length, x2), y1), color, thickness)
        
        for i in range(x1, x2, dash_length * 2):
            cv2.line(img, (i, y2), (min(i + dash_length, x2), y2), color, thickness)
       
        for i in range(y1, y2, dash_length * 2):
            cv2.line(img, (x1, i), (x1, min(i + dash_length, y2)), color, thickness)
        
        for i in range(y1, y2, dash_length * 2):
            cv2.line(img, (x2, i), (x2, min(i + dash_length, y2)), color, thickness)

# Ana program
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    video_path = os.path.join(script_dir, "underwater.mp4")
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Video acilamadi: {video_path}")
        print("Lutfen video dosyasinin adini kontrol edin!")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"=== SU ALTI KIRMIZI ALGILAMA + TAHMIN ===")
    print(f"Dosya: {video_path}")
    print(f"Boyut: {width}x{height}")
    print(f"FPS: {fps:.1f}")
    print("")
    print("Kontroller:")
    print("  Q - Cikis")
    print("  SPACE - Duraklat")
    print("  M - Maske goster/gizle")
    print("  R - Yeniden baslat")
    print("  T - Tahmin modu ac/kapa")
    print("  C - Restore edilmis goruntuyu goster")
    print("  A/D - 5 saniye geri/ileri")
    
    detector = ColorDetector()
    predictor = UnderwaterRedPredictor()
    
    paused = False
    show_mask = False
    show_prediction = True 
    show_restored = False
    prev_time = time.time()
    fps_display = 0.0
    
    while True:
        if not paused:
            ret, frame = cap.read()
            
            if not ret:
                print("Video bitti. R'ye bas yeniden baslatmak icin.")
                paused = True
                continue
        
        result = frame.copy()
        
        mask_visible, contours_visible, centers_visible = detector.detect_red(frame)
        
        mask_predicted, contours_predicted, centers_predicted, confidences, restored = None, [], [], [], None
        if show_prediction:
            mask_predicted, contours_predicted, centers_predicted, confidences, restored = predictor.detect_potential_red(frame)
        
        if show_prediction and len(contours_predicted) > 0:
            result = predictor.draw_predictions(result, contours_predicted, centers_predicted, confidences)
        
        if len(contours_visible) > 0:
            result = detector.draw_detection(result, contours_visible, centers_visible, 
                                            color=(0, 255, 0), label="KIRMIZI (KESIN)")
        
        current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        current_time = current_frame / fps if fps > 0 else 0
        
        # FPS hesapla
        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            fps_display = 0.9 * fps_display + 0.1 * (1.0 / dt)  # Smoothed FPS
        
        info = f"Frame: {current_frame}/{total_frames} | Kesin: {len(contours_visible)} | Tahmin: {len(contours_predicted)} | FPS: {fps_display:.0f}"
        if paused:
            info += " | DURAKLADI"
        
        cv2.putText(result, info, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(result, info, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        
        mode_info = "Mod: "
        mode_info += "[TAHMIN] " if show_prediction else ""
        mode_info += "[RESTORE] " if show_restored else ""
        cv2.putText(result, mode_info, (10, height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        if show_mask and mask_predicted is not None:
            mask_colored = cv2.cvtColor(mask_predicted, cv2.COLOR_GRAY2BGR)
            mask_small = cv2.resize(mask_colored, (width // 4, height // 4))
            result[10:10 + height // 4, width - width // 4 - 10:width - 10] = mask_small
            cv2.putText(result, "Tahmin Maskesi", (width - width // 4, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        
        if show_restored and restored is not None:
            half_w, half_h = width // 2, height // 2
            result_small = cv2.resize(result, (half_w, half_h))
            restored_small = cv2.resize(restored, (half_w, half_h))
            cv2.putText(result_small, "ALGILAMA", (5, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(restored_small, "RESTORE", (5, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            display = np.hstack([result_small, restored_small])
        else:
            display = result
        
        cv2.imshow("Su Alti Kirmizi Algilama", display)
        
        key = cv2.waitKey(30 if not paused else 0) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
        elif key == ord('m'):
            show_mask = not show_mask
        elif key == ord('r'):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            paused = False
        elif key == ord('t'):
            show_prediction = not show_prediction
            print(f"Tahmin modu: {'ACIK' if show_prediction else 'KAPALI'}")
        elif key == ord('c'):
            show_restored = not show_restored
            print(f"Restore goruntusu: {'ACIK' if show_restored else 'KAPALI'}")
        elif key == 81 or key == ord('a'):
            new_pos = max(0, current_frame - int(fps * 5))
            cap.set(cv2.CAP_PROP_POS_FRAMES, new_pos)
        elif key == 83 or key == ord('d'):
            new_pos = min(total_frames - 1, current_frame + int(fps * 5))
            cap.set(cv2.CAP_PROP_POS_FRAMES, new_pos)
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()



