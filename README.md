# 單一物體 3D 重建與檢視

用手機環繞錄影，透過 COLMAP 與 gsplat 重建單一物體。用滑鼠左鍵拖曳可以從不同角度觀察物體，滾輪可以縮放。「回到初始視角」可還原畫面。

## 從網頁上傳影片

上傳前可在「每秒抽幀」選擇 2 張或 4 張，預設為 2 張。選 4 張通常會增加 COLMAP 配對和去背所需的時間。

上傳前可選擇訓練步數。預設為 5,000 步，也可選擇耗時較長的 10,000 步來比較細節。

在 Windows 雙擊 `開啟3D檢視器.cmd` 啟動檢視器。程式會開啟預設瀏覽器並載入上次上傳完成的模型。保留啟動視窗，讓檢視器持續執行。首次使用會先顯示示意相機。

也可在 `Final Project` 目錄執行以下指令，再開啟 [本機檢視器](http://127.0.0.1:8080)。

```powershell
.\.venv\Scripts\python.exe viewer.py
```

點「影片重建」分頁的「上傳影片」選擇手機拍好的 MP4 或 MOV。「自動去除背景」預設勾選，並可切換去背模型（BiRefNet-lite / U²-Net）、每秒抽幀、訓練步數與球諧階數（SH=2 / SH=0）。COLMAP 會先用完整影格定位，接著在本機分割每張影格，gsplat 再用前景遮罩訓練。完成後會直接顯示新模型，在「模型檢視」分頁可以查看該模型的完整訓練參數與指標、直接修改模型名稱、開啟「自動旋轉展示」，或勾選「顯示拍攝相機軌跡」檢視 COLMAP 估計的環繞視角。若想重建整個場景，上傳前可取消勾選去背。

自動去背適合主體清楚、近畫面中央的單一物體。第一次使用會下載約 214 MB 的 BiRefNet-lite 預訓練模型到 `models/`，之後會重複使用（若需切換回舊版 U²-Net，CLI 可加 `--model u2net`）。[預訓練模型來源](https://github.com/danielgatis/rembg)

影片在這台電腦處理。成果存放於 `results/uploads/`，重新啟動會載入最後完成的上傳成果。用「已訓練模型」可以直接切換之前儲存的模型（會保留原始影片檔名與上傳時間）。新成果會在重建完成時加入選單。若重建失敗，可以依頁面提示重新選擇影片。

在 Windows 選好模型，點「刪除選取的模型」並確認，可以將 `.ply` 和對應的 `.view.json` 移到資源回收筒。

如果是第一次在另一台電腦執行，先用 Python 3.10 建立專用環境。影片重建還需要 NVIDIA GPU 和下方的 CUDA 版套件。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 用 PowerShell 重建

1. 將物體固定在桌上，用手機 1× 鏡頭從兩個高度各繞一圈。錄約 30～45 秒，讓相鄰影格有足夠重疊。影片放進本目錄，以下用 `camera.mp4` 作為檔名。
2. 每秒抽兩張，執行 COLMAP 的 SIFT 匹配與稀疏重建。完成後終端機會顯示成功定位的張數。重新試拍時，可用 `--out capture2` 指定另一個目錄。

   ```powershell
   .\.venv\Scripts\python.exe prepare.py camera.mp4
   ```

3. 在 Windows、Python 3.10 與 NVIDIA GPU 上第一次訓練時，安裝下列 CUDA 12.4 套件。已有相符的環境可以直接訓練。[gsplat Windows 安裝文件](https://github.com/nerfstudio-project/gsplat/blob/main/docs/INSTALL_WIN.md) · [預編譯套件索引](https://docs.gsplat.studio/whl/gsplat/)

   ```powershell
   .\.venv\Scripts\python.exe -m pip install torch==2.4.1+cu124 --index-url https://download.pytorch.org/whl/cu124
   .\.venv\Scripts\python.exe -m pip install ninja jaxtyping 'rich<15' onnxruntime-gpu==1.22.0
   .\.venv\Scripts\python.exe -m pip install --no-deps 'gsplat==1.5.3+pt24cu124' --index-url https://docs.gsplat.studio/whl
   .\.venv\Scripts\python.exe train.py capture --steps 5000
   ```

   訓練使用 COLMAP 彩色稀疏點初始化高斯，採用隨機背景合成、`0.8 L1 + 0.2 D-SSIM` 複合損失、2 階球諧函數（SH=2）與位置學習率指數衰減更新高斯。CLI 可加 `--eval-every 8` 保留未見視角計算 PSNR / SSIM / IoU。輸出 `results/camera.ply` 與初始視角／相機軌跡設定。

4. 載入訓練產生的 PLY 模型。若示意版還在執行，可先用 `Ctrl+C` 結束，再執行以下指令。

   ```powershell
   .\.venv\Scripts\python.exe viewer.py results/camera.ply
   ```

## 只重建前景物體

先用完整影片跑 `prepare.py`，讓 COLMAP 利用背景與物體上的特徵定位。接著為各張已定位影格準備同名的黑白 PNG 遮罩，例如 `00001.jpg` 對應 `00001.png`。白色是物體，黑色是背景。遮罩座標要對齊去畸變、長邊最多 960 像素的訓練影格。

```powershell
.\.venv\Scripts\python.exe auto_masks.py capture --out masks
.\.venv\Scripts\python.exe train.py capture --masks masks --out results/object.ply
.\.venv\Scripts\python.exe viewer.py results/object.ply --port 8081
```

有遮罩時，程式以多個角度都落在前景內的 COLMAP 點初始化，並用輪廓限制模型的透明度。保溫瓶的範例遮罩與成品放在 `results/bottle-masks/` 和 `results/bottle-only.ply`。

