# 夜市頭家：七夜創業記

**NLP Lab 2.2：一款由大型語言模型驅動的夜市經營與經濟模擬遊戲**

玩家在冬天的夜市開攤，每晚用一句話寫下經營策略。LLM 負責解讀策略、扮演對手和顧問、寫顧客評論；Python 用經濟模型模擬整晚的生意。七晚結束後，LLM 會寫一篇美食部落客專欄回顧這次創業。

![盈利曲線](lab2_2_output/profit_curve_1.svg)

## 繳交內容

| 項目 | 位置 |
|---|---|
| Program | [`night_market_game/lab2_2_night_market.py`](night_market_game/lab2_2_night_market.py) |
| Data | [`night_market_game/corpora/night_market/`](night_market_game/corpora/night_market/) |
| Manual | [`night_market_game/MANUAL.md`](night_market_game/MANUAL.md) |
| Runs（完整一局，挑戰級） | [`lab2_2_output/`](lab2_2_output/) |
| Report | [`report/report.md`](report/report.md) |

## 執行方式

```bash
conda activate nlp_lab
cd night_market_game
pip install -r requirements.txt
python lab2_2_night_market.py
```

啟動後輸入 OpenAI API Key 即可開始。遊戲的輸出會存到最外層的 `lab2_2_output/`。詳細說明請見 [遊戲手冊](night_market_game/MANUAL.md)。
