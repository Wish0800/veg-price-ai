# 蔬果價格預測與 AI 划算料理推薦系統

預測 43 種蔬果未來 7 天的批發價、預警大漲(>40%)、用營養分群找更便宜的替代品,並用 Gemini 推薦料理。

## 在自己電腦執行
```
pip install -r requirements.txt
streamlit run app.py
```
Windows 若有多個 Python,用:`C:\Users\wishc\miniconda3\python.exe -m pip install -r requirements.txt` 再 `...python.exe -m streamlit run app.py`。

## Gemini 金鑰
- 到 https://aistudio.google.com/app/apikey 申請免費金鑰。
- 本機:在網頁左側欄貼上,或設環境變數 `GEMINI_API_KEY`。
- 部署:在 Streamlit Cloud 的 App settings → Secrets 加一行 `GEMINI_API_KEY = "你的金鑰"`。
- 沒有金鑰也能用,料理推薦會改成規則式備援(畫面會標示不是 AI 生成)。
- 模型名稱預設 `gemini-2.5-flash`,若該名稱失效,設環境變數 `GEMINI_MODEL` 換成可用的型號。

## 部署到 Streamlit Community Cloud(免費)
1. 把整個資料夾上傳到一個 GitHub repo(`data/features.csv` 約 12MB,沒問題)。
2. 到 https://share.streamlit.io 用 GitHub 登入 → New app → 選 repo、分支、Main file path 填 `app.py`。
3. Advanced settings → Secrets 貼上 Gemini 金鑰,按 Deploy。
4. 若 scikit-learn 版本和訓練時不同,app 會自動用資料重新訓練模型(多等十幾秒),不會壞掉。

## 檔案說明
| 檔案 | 用途 |
|---|---|
| `app.py` / `core.py` | 網頁介面 / 預測、替代品、Gemini 邏輯 |
| `build_features.py` | 產生 `features.csv`(加 `--latest-out` 可輸出最新一天特徵) |
| `train_models.py` | 訓練並評估模型、和 baseline 比較,輸出 `models/`、`out/` |
| `cluster_items.py` | 營養 K-means 分群,輸出 `out/clusters.csv` |
| `make_figures.py` | 報告用圖,輸出 `figures/` |
| `data/` | `features.csv`、`daily_prices.csv`、`item_map.csv` |

## 更新到最新資料(讓 app 預測「未來一週」)
資料和天氣要抓到**同一天**,建議用「今天往前 7 天」(天氣來源最近幾天會有空值):
```
python fetch_api.py 2026-11-01 <結束日> raw
python build_dataset.py raw daily_prices.csv
python fetch_weather.py 2024-11-01 <結束日> weather.csv
python build_features.py daily_prices.csv features.csv --up=0.4 --latest-out=features_latest.csv
```
把 `features.csv`、`features_latest.csv`、`daily_prices.csv` 放進 `data/`,再執行:
```
python train_models.py data/features.csv
python make_figures.py
```
重新整理網頁即可。(`cluster_items.py` 只和營養資料有關,不用重跑。)
