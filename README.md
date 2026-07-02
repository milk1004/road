# 道路區域自動提取系統 (Road Extraction System)

本專案是一個基於電腦視覺 (Computer Vision) 的自動化道路分割系統。透過 OpenCV 函式庫，實現從行車影像中自動偵測路面區域，並透過幾何與色彩特徵過濾，排除非道路雜訊。


## 1. 系統架構與技術原理 (Technical Implementation)

本系統的處理核心圍繞在「色彩分割」與「空間幾何限制」，具體技術細節如下：

### 1.1 解析度標準化 (Resolution Normalization)
* **目的**：解決不同解析度輸入影像導致參數（如輪廓面積閥值）失效的問題。
* **作法**：強制將輸入影像縮放至 `WORK_HEIGHT = 720` 的基準高度。此舉確保了後續的 `5000` 像素面積閥值具有跨圖片的一致性，不會因圖片解析度差異導致偵測精度波動。

### 1.2 HSV 色彩空間轉換 (Color Space Segmentation)
* **技術選擇**：選用 HSV (Hue, Saturation, Value) 而非 RGB。
* **理由**：RGB 在處理路面時，容易受到光影變化與天氣影響。HSV 將色調與強度分離，允許我們透過鎖定低飽和度 (Low Saturation) 與中低明度 (Value) 來更精準地捕捉柏油路面特徵。

### 1.3 自動化邊緣偵測 (Auto-Canny Edge Detection)
* **演算法**：使用 Median 值計算動態閥值。
* **作法**：不直接使用固定的 Canny 閾值，而是根據影像灰階的中位數 (Median) 動態計算 `lower` 與 `upper` 邊界。這使得程式在不同明暗環境下的邊緣檢測效果更具穩定性。

### 1.4 空間幾何過濾 (Geometric & Spatial Filtering)
* **核心邏輯**：
    1.  **面積過濾 (Area Thresholding)**：排除小於 5000 的碎片雜訊。
    2.  **紮根檢驗 (Bottom-Up Filtering)**：這是本系統的關鍵。透過 `y + h >= 0.95 * WORK_HEIGHT` 條件，強制篩選出底部與影像邊緣接觸的連通區域，確保被識別為「道路」的物件必須位於行車視角的前方。

## 2. 環境需求
* **Python 3.x**
* **OpenCV**: `pip install opencv-python` (執行影像處理核心)
* **NumPy**: `pip install numpy` (執行陣列計算)

## 3. 使用說明
1. **設定路徑**: 修改 `road_extractor.py` 中的 `folder_path` 變數。
2. **執行**: 直接執行 `python road_extractor.py`。
3. **輸出**: 程式將自動建立 `output/` 資料夾，並將處理後的圖片儲存為 `processed_原檔名.jpg`。
4. **互動**: 視窗出現後，按下 `ESC` 可跳出處理迴圈。

## 4. 系統限制與挑戰 (Limitations)
目前演算法雖能處理多數標準交通場景，但仍面臨以下挑戰：
* **極端天氣影響**: 強烈陽光倒影或大雨導致路面反光時，HSV 顏色過濾可能出現誤判。
* **複雜路況**: 標線模糊或道路顏色與周邊建築過於接近時，可能導致邊緣偵測失效。

## 5. 未來優化方向 (Future Work)
* **深度學習整合**: 未來可考慮引入 U-Net 等語意分割模型，將準確率從傳統影像處理提升至 AI 級別。
* **時間平滑化 (Temporal Smoothing)**: 若應用於影片流，可加入幀間 (Frame-to-Frame) 平滑演算法，消除閃爍雜訊。