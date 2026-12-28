# TAIC 文本健康與 OCR 異常訊號稽核報告（TAI-732）

- **Snapshot:** `20261224`（`zip SHA-256`: `461a82684c73febd474e8f94846337574e9063313cfd7d5cc2d5530b31d0bea2`）
- **Method version:** `content_audit_v2`
- **Generated at:** `2026-12-27T13:27:33Z`
- **分母（單一來源閉合）：** `57,744` 檔 （可分析 `56,886` 檔、空白／無文字層 `858` 檔；`6,142,933,813` chars、`5,975,307` chunks、`6,415,405,272` official tokens across `57,739` 檔）
- **目錄落後參考（非稽核分母）：** 目錄 `58,566` 檔、缺 `822` 檔（`1.40%`）

> **重要聲明（無參照代理訊號，非 CER）：** 本報告所有指標皆為無原始 PDF 對照之確定性代理訊號；不做「OCR 品質總分」、不稱「錯誤率」或 `CER`，亦排除單字 `AA` 疊字作為獨立指標。本報告與 `content_audit.json` 不含任何受限內文、摘錄、個資或本機路徑。

## 1. 格式路由分布（單來源閉合分母）

| `format_route` | 檔數 | 檔數占比 | 字元數 | 字元占比 | Official tokens | Token 占比 | Chunks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `plain_text` | 40,547 | 70.219% | 2,052,352,995 | 33.410% | 2,179,072,083 | 33.966% | 2,299,773 |
| `ocr_wrapped` | 13,811 | 23.918% | 3,145,763,446 | 51.209% | 3,494,841,918 | 54.476% | 2,834,542 |
| `pseudo_json` | 1,312 | 2.272% | 562,898,295 | 9.163% | 414,874,729 | 6.467% | 502,878 |
| `csv_table` | 1,216 | 2.106% | 381,824,683 | 6.216% | 326,390,374 | 5.088% | 338,114 |
| `empty` | 858 | 1.486% | 94,394 | 0.002% | 226,168 | 0.004% | 0 |

## 2. 主要對照：`ocr_wrapped` vs 開放資料 `plain_text` 對照組

| 指標（並列、不加總） | `ocr_wrapped`（環境部 JSON） | `plain_text` 開放對照組 (`allow_public=true`) | `plain_text` 受限參考 (`allow_public=false`) |
| --- | ---: | ---: | ---: |
| 檔數 / 可分析檔數 | 13,811 / 13,811 | 13,687 / 13,687 | 26,860 / 26,860 |
| 換行遺失占比（文件層） | 100.000% | 0.088% | 0.555% |
| 換行遺失占比（段落層） | 100.000% | 0.273% | 2.056% |
| 外殼殘留占比（`{text:` 開頭） | 100.000% | 0.000% | 0.000% |
| 相鄰雙字重複命中率（段落層 `ABAB`, `A≠B`） | 4.734% | 0.878% | 1.693% |
| 相鄰雙字重複命中率（`chunk_index=0`） | 20.781% | 0.577% | 1.541% |
| 相鄰雙字重複命中率（`chunk_index=5`, ≥100 漢字） | 9.642% | 1.050% | 1.438% |
| 相鄰雙字重複密度（每千漢字） | 0.1050 | 0.0288 | 0.0466 |
| 詞元碎片比（pooled `official_tok / char`） | 1.1112 | 0.9677 | 1.0992 |
| 詞元碎片比（per-doc p50） | 1.1740 | 1.0992 | 1.2651 |
| 異常字元占比（`U+FFFD` + PUA） | 0.112% | 0.059% | 0.059% |
| `U+FFFD` 文件涵蓋率 | 0.101% | 1.520% | 1.243% |
| PUA 文件涵蓋率 | 1.759% | 11.624% | 22.089% |
| 空白或無文字層占比（全檔） | 0.000% | 0.000% | 0.000% |

- `ocr_wrapped` 目錄 `size / json_size` 中位數：**1.0173**（p10 `0.9716`、p90 `1.0407`），證實上傳至 TAIC 前已為 OCR JSON 格式。

## 3. 空白或無文字層明細

- `empty` 總檔數：`858`（全庫占比 `1.486%`）
- 嚴格零字元（`char_count=0`）：`97` 檔
- 僅含空白／換頁符：`761` 檔
- `empty` 但 `official_token_count > 0`：`386` 檔（合計 `226,168` tokens）

## 4. `ABAB`（`A≠B`）分層樣本與模型估計

- **審查狀態：** `pending_model`
- **抽樣種子：** `20261226`，合計抽樣 `100` 段

| 分層 | 母體命中段落數 | 抽樣目標 | 實際抽樣數 |
| --- | ---: | ---: | ---: |
| `ocr_wrapped_cover` | 2,870 | 30 | 30 |
| `ocr_wrapped_body` | 130,241 | 40 | 40 |
| `plain_text_open_cover` | 79 | 10 | 10 |
| `plain_text_open_body` | 5,470 | 20 | 20 |

不提供模型估計：試跑時，開放對照組也有近半數段落被標記，結果不可靠。文字損壞的估計改見 `text_damage_report.md`（TAI-759）。

## 5. 盲點與限制

- All signals are reference-free proxies without original PDFs; they are NOT CER, NOT an error rate, and must NOT be combined into a single OCR quality score.
- Original PDFs for ocr_wrapped MOENV reports are unavailable from TAIC (catalog file_format='JSON', median size/json_size ~1.017, and /download returns HTTP 404 without login).
- Blind spots: cannot detect omitted paragraphs/lines, misread numbers/units, or fluent proper-noun substitutions.
- ABAB (A≠B) triggers false positives on legitimate Chinese lexical reduplication, cover/header/TOC/template repeats, and adjacent table fields; interpret alongside calibration_sample.
- Single-char AA reduplication is excluded as a standalone metric (lack of discriminative separation in preliminary check).
- Doc-level newline-missing checks whether all chunks lack '\n'; a document with exactly one blank line falling on a chunk boundary would appear newline-free in chunks.
- official_token_count comes from TAIC API metadata with an undisclosed tokenizer; ocr_wrapped char_count includes the leading '{text:' wrapper characters.
- Domain mismatch: ocr_wrapped is 100% MOENV environmental reports, while plain_text open data is dominated by defense, agriculture, and policy documents.
- Zero corpus text, zero restricted excerpts, zero before/after sentences, zero PII, and zero local paths are included.
