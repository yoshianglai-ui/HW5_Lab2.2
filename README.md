# 夜市頭家：七夜創業記 🍗

**NLP Lab 2.2：一款由大型語言模型驅動的夜市經營與經濟模擬遊戲**

你是冬天夜市裡的新手攤販，帶著 20,000 元開店，要在七個晚上跟隔壁的對手搶客人。
每晚用一句話寫下經營策略，LLM 把它轉成經濟模型的參數，Python 模擬整晚每一位路人的選擇，
再由 LLM 寫顧客評論、扮演對手、幫你看帳，最後寫一篇美食部落客專欄回顧你的七夜創業。

![盈利曲線](night_market_game/lab2_2_output/profit_curve_1.svg)

---

## 📦 繳交內容

| 作業要求 | 位置 |
|---|---|
| Program | [`night_market_game/lab2_2_night_market.py`](night_market_game/lab2_2_night_market.py) |
| Data | [`night_market_game/corpora/night_market/`](night_market_game/corpora/night_market/)（經濟參數、prompt、開場文字） |
| Manual | [`night_market_game/MANUAL.md`](night_market_game/MANUAL.md) |
| Runs（完整一局的最終狀態與輸出） | [`night_market_game/lab2_2_output/`](night_market_game/lab2_2_output/) |
| Report | [`report/report.md`](report/report.md) |

### 這一局的輸出資料
| 檔案 | 內容 |
|---|---|
| `summary_1.txt` | 部落客專欄、結局、每晚雙方決策、淨利與現金曲線、LLM 使用統計 |
| `daily_log_1.csv` | 每晚的玩家與對手決策、客人數、市占率、營收、支出、淨利 |
| `profit_curve_1.svg` | 盈利曲線圖（每晚淨利、現金累積、市占率） |
| `state/save_1.json` | 最終遊戲狀態 |
| `llm_trace_1.jsonl` | 每次呼叫 LLM 的 prompt 與原始輸出 |

---

## 🚀 快速開始

```bash
conda create -n nlp_lab python=3.11
conda activate nlp_lab
cd night_market_game
pip install -r requirements.txt
python lab2_2_night_market.py
```

啟動後輸入 OpenAI API Key 即可開始。詳細操作請見 [遊戲手冊](night_market_game/MANUAL.md)。

---

## ✨ 遊戲特色

- **LLM 提議、Python 裁決**：LLM 負責理解自然語言和扮演角色，所有數字都由 Python 驗證和計算，遊戲經濟不會因為 LLM 的錯誤而崩壞。
- **11 種 LLM 任務**：策略解讀、市場事件、對手角色扮演、顧客評論、情緒分析、經濟顧問、付費顧問、回顧專欄等，其中多項任務會消化 LLM 自己先前的輸出。
- **經濟模型**：巢狀 logit 需求模型、價格彈性、廣告反應函數、成本函數、利潤最大化，並用蒙地卡羅法模擬每一位路人。
- **兩位幫手**：免費的經濟顧問「阿財」每晚幫你看帳並給方向；付費顧問給具體的操作選項，但不保證有用。
- **兩種難度**：基礎級要達成現金與口碑目標；挑戰級還要在市占率和口碑上打敗會模仿你的強勁對手。

---

## 📊 我的成績

| 項目 | 結果 |
|---|---|
| 難度 | 【待填】 |
| 結局 | 【待填】 |
| 最終現金 | 【待填】 |
| 口碑 | 【待填】 |
| 累計市占率 | 【待填】 |
| 部落客給的稱號 | 【待填】 |

---

## 👤 作者

- 【姓名】（【學號】）
- 課程：Introduction to AI（1151iai），NLP First-experience Lab，Homework 5 Lab 2.2

本專案以課程提供的 [nlp_lab](https://github.com/antunghsu/nlp_lab) 為基礎開發，原專案由 Li Peng-Hsuan 與 Lai Hong-Sheng 設計，採用 GNU GPL-3.0 授權。
