# DM-Count 論文重現與跨資料集驗證 (Crowd Counting)

本專案為深度學習期末專題，主要重現 CVPR 2020 論文 **"Distribution Matching for Crowd Counting (DM-Count)"**。
本研究不僅成功在 Windows 環境下訓練並重現論文的優異結果，更進一步實作了獨立推論腳本，並進行了跨資料集 (Cross-Dataset) 驗證，探討資料分佈偏移 (Domain Shift) 對人群計數模型的影響。

## 🏆 實驗結果總覽

### 1. 訓練集重現結果 (ShanghaiTech Part B)
模型於 ShanghaiTech Part B 資料集進行 500 Epochs 訓練，取得極度逼近原論文的優異成績：
* **MAE:** 7.78 (原論文為 7.4)
* **MSE:** 12.76

### 2. 跨資料集零樣本測試 (Cross-Dataset Zero-shot Testing on Part A)
將上述訓練於 Part B（低密度、監視器側視角）的最佳模型，直接測試於 Part A（極高密度、隨機視角）的 182 張圖片：
* **MAE:** 150.16
* **RMSE:** 251.61
* **分析：** 此巨大誤差完美展示了「資料分佈偏移 (Domain Shift)」。當面對破千人的極端場景時，人頭特徵尺度縮小至微小像素，導致模型發生嚴重漏判。這證明了未來在邊緣運算設備部署時，攝影機視角與預期密度必須與訓練集高度一致。

---

## ⚙️ 環境安裝與設定

本專案於 **Windows 11 + PyTorch (CUDA 加速)** 環境下驗證通過。

1. **建立虛擬環境與安裝依賴套件：**
```bash
# 建議使用 Python 3.9 - 3.11
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install opencv-python numpy scipy pillow