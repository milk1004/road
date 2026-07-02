import cv2
import numpy as np
import os

# ==========================================
# 0. 輔助函式：自動化 Canny 邊緣偵測
# ==========================================
def auto_canny(image, sigma=0.33):
    v = np.median(image)
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(image, lower, upper)

# ==========================================
# 核心演算法 (已修正為解析度獨立版)
# ==========================================
def extract_road_original(img):
    original_h, original_w = img.shape[:2]
    
    # --- 關鍵修正：標準化解析度 ---
    # 設定一個處理基準高度，這樣參數 (5000, 5x5) 就不用變
    WORK_HEIGHT = 720 
    scale_factor = WORK_HEIGHT / original_h
    work_w = int(original_w * scale_factor)
    
    # 縮小圖片用於運算
    img_work = cv2.resize(img, (work_w, WORK_HEIGHT))
    
    # 1. HSV 顏色空間
    hsv = cv2.cvtColor(img_work, cv2.COLOR_BGR2HSV)
    lower_road = np.array([0, 0, 40], dtype=np.uint8)
    upper_road = np.array([180, 60, 220], dtype=np.uint8)
    color_mask = cv2.inRange(hsv, lower_road, upper_road)

    # 2. Canny 邊緣與防波堤
    gray = cv2.cvtColor(img_work, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = auto_canny(blur)
    kernel_wall = np.ones((5, 5), np.uint8)
    thick_edges = cv2.dilate(edges, kernel_wall, iterations=3)

    # 3. 物理切斷
    disconnected_mask = cv2.bitwise_and(color_mask, cv2.bitwise_not(thick_edges))

    # 4. 紮根檢驗
    contours, _ = cv2.findContours(disconnected_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_road_mask_work = np.zeros_like(disconnected_mask)
    
    for contour in contours:
        # 面積閥值現在只需固定為 5000，因為是針對 WORK_HEIGHT 的尺度
        if cv2.contourArea(contour) > 5000:
            x, y, w, h = cv2.boundingRect(contour)
            if (y + h) >= WORK_HEIGHT * 0.95:
                cv2.drawContours(final_road_mask_work, [contour], -1, 255, thickness=cv2.FILLED)

    # 膨脹補回
    final_road_mask_work = cv2.dilate(final_road_mask_work, kernel_wall, iterations=3)

    # --- 關鍵修正：將遮罩還原到原始大小 ---
    final_road_mask = cv2.resize(final_road_mask_work, (original_w, original_h))

    # 5. 上色疊加
    green_layer = np.zeros(img.shape, dtype=np.uint8)
    green_layer[:] = (0, 255, 0)
    green_road = cv2.bitwise_and(green_layer, green_layer, mask=final_road_mask)
    final_result = cv2.addWeighted(img, 1.0, green_road, 0.4, 0)

    # 6. 面板拼貼 (統一顯示大小)
    disp_h, disp_w = 400, 600
    def resize_for_disp(i): return cv2.resize(i, (disp_w, disp_h))
    
    # 為了顯示，將原圖與 mask 轉為 BGR 統一尺寸
    img_disp = resize_for_disp(img)
    edges_disp = resize_for_disp(cv2.cvtColor(cv2.resize(thick_edges, (original_w, original_h)), cv2.COLOR_GRAY2BGR))
    mask_disp = resize_for_disp(cv2.cvtColor(final_road_mask, cv2.COLOR_GRAY2BGR))
    result_disp = resize_for_disp(final_result)

    for d_img, text in zip([img_disp, edges_disp, mask_disp, result_disp], ["1. Input", "2. Thick Edges", "3. Mask", "4. Output"]):
        cv2.putText(d_img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    return np.vstack((np.hstack((img_disp, edges_disp)), np.hstack((mask_disp, result_disp))))

# ==========================================
# 主程式 (修改版)
# ==========================================
if __name__ == "__main__":
    folder_path = r"C:\Users\leoli\Desktop\road"
    # 設定輸出資料夾路徑
    output_folder = os.path.join(folder_path, "output")
    
    if not os.path.exists(folder_path):
        print(f"找不到資料夾: {folder_path}")
    else:
        # 如果輸出資料夾不存在，則建立它
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
            
        image_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not image_files:
            print("資料夾內找不到圖片")
        else:
            window_name = "Robust Road Detector"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            
            for file_path in image_files:
                print(f"正在處理: {os.path.basename(file_path)}")
                img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                
                if img is not None:
                    # 取得處理後的結果影像
                    result_img = extract_road_original(img)
                    
                    # 顯示結果
                    cv2.imshow(window_name, result_img)
                    
                    # --- 新增：儲存圖片 ---
                    save_path = os.path.join(output_folder, f"processed_{os.path.basename(file_path)}")
                    cv2.imwrite(save_path, result_img)
                    print(f"已儲存至: {save_path}")
                    # ---------------------
                    
                    if cv2.waitKey(0) == 27: break
            cv2.destroyAllWindows()