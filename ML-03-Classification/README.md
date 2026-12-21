# ML-03: การจำแนกการใช้ไฟฟ้าด้วย Decision Tree

โครงงานนี้ใช้ข้อมูลมิเตอร์ไฟฟ้าของครัวเรือนหนึ่งหลัง เพื่อจำแนกการใช้ไฟฟ้าเฉลี่ยรายชั่วโมงเป็น 3 ระดับ **Low, Medium และ High** ด้วย Decision Tree มีขั้นตอนสำรวจข้อมูล เตรียมชุดข้อมูล ฝึกโมเดลพื้นฐาน ปรับพารามิเตอร์ และประเมินผลบนชุดทดสอบ

## ชุดข้อมูลและการตั้งค่าการทดลอง

| รายการ | ค่าที่ใช้ |
| --- | --- |
| ชุดข้อมูล | [Individual household electric power consumption (Kaggle)](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) |
| ข้อมูลต้นฉบับ | 2,075,259 แถว วัดทุก 1 นาที ระหว่าง ธ.ค. 2006–พ.ย. 2010 |
| ค่าที่ขาด | แทนด้วย `?`; ตัดแถวที่มีค่ามิเตอร์ขาดก่อนเฉลี่ยรายชั่วโมง |
| การเตรียม | รวมค่าเป็นค่าเฉลี่ยรายชั่วโมง ได้ 34,168 แถว |
| คุณลักษณะ | 9 ตัว: reactive power, Voltage, sub-metering 1–3 และ Hour, DayOfWeek, Month, IsWeekend |
| ไม่ใช้เป็นคุณลักษณะ | `Global_active_power` ใช้สร้างคลาสคำตอบ; `Global_intensity` ใกล้เคียงกับ active power มาก |
| คลาสเป้าหมาย | แบ่ง `Global_active_power` เป็น tertile: Low 0.124–0.406 kW, Medium 0.406–1.385 kW, High 1.385–6.561 kW |
| Train / Test | 80/20 แบบ stratified, `random_state=42` (27,334 / 6,834 แถว) |
| โมเดล | Decision Tree พื้นฐาน และ Decision Tree ที่ปรับค่าด้วย GridSearchCV |
| การค้นหาค่า | 36 ชุดพารามิเตอร์, Stratified 3-fold CV, เลือกด้วย accuracy |
| ตัวชี้วัด | Accuracy, Precision, Recall, Macro F1 และ Confusion Matrix |

คลาสที่สร้างด้วย tertile เป็นระดับเปรียบเทียบในชุดข้อมูลนี้ ไม่ใช่เกณฑ์ค่าไฟมาตรฐาน

## ผังงาน

```mermaid
flowchart TD
 A[อ่านข้อมูลรายนาที] --> B[จัดการค่าว่างและสำรวจข้อมูล]
 B --> C[เฉลี่ยเป็นรายชั่วโมง]
 C --> D[สร้างคุณลักษณะเวลาและคลาสเป้าหมาย]
 D --> E[แบ่ง train/test 80/20]
 E --> F[ฝึก Decision Tree พื้นฐาน]
 E --> G[GridSearchCV ปรับพารามิเตอร์]
 F --> H[ประเมินด้วยข้อมูล test]
 G --> H
 H --> I[บันทึกตารางและกราฟผลลัพธ์]
```

## โครงสร้างโปรเจกต์

```text
ML-03-Classification/
├── run_project.py                 # เรียก workflow ทุกขั้น
├── load_data.py                   # โหลดไฟล์และสรุปข้อมูล
├── plot_data.py                   # สร้างภาพ EDA
├── preprocess.py                  # ทำความสะอาด สร้างคลาส และแบ่งชุดข้อมูล
├── train_model.py                 # ฝึก baseline และค้นหาพารามิเตอร์
├── evaluate_model.py              # ประเมินผลและบันทึกรายงาน
├── decision_tree_electricity.py   # เวอร์ชันสคริปต์เดี่ยว
├── requirements.txt               # ไลบรารีที่ต้องติดตั้ง
├── data/                          # วาง household_power_consumption.txt
├── result_csv/                    # ตาราง ข้อมูลทดสอบ และรายงาน
├── result_plot/                   # ภาพ EDA และผลโมเดล
└── model/                         # โมเดล .joblib ที่บันทึกหลังฝึก
```

## ผลการจำแนก

ผลต่อไปนี้ได้จากชุดทดสอบ 6,834 แถว ซึ่งโมเดลไม่ได้ใช้ฝึก:

| โมเดล | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Depth | Leaves |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree พื้นฐาน | 0.762 | 0.762 | 0.762 | 0.762 | 31 | 4,640 |
| Decision Tree ปรับแต่ง | **0.794** | **0.794** | **0.794** | **0.792** | **12** | **455** |

ตารางรายคลาสของโมเดลปรับแต่ง:

| คลาส | Precision | Recall | F1 |
|---|---:|---:|---:|
| Low | 0.782 | 0.883 | 0.829 |
| Medium | 0.721 | 0.660 | 0.689 |
| High | 0.879 | 0.840 | 0.859 |

โมเดลปรับแต่งเพิ่ม Accuracy จาก 76.16% เป็น 79.41% และลดจำนวนใบจาก 4,640 เป็น 455 ใบ คลาส Medium ยังสับสนกับคลาสใกล้เคียงได้มากกว่า Low และ High

### เปรียบเทียบคะแนนโมเดล

![เปรียบเทียบ Accuracy และ Macro F1 ของโมเดลพื้นฐานกับโมเดลปรับแต่ง](result_plot/07_model_metrics_comparison.png)

### Confusion matrix แบบสัดส่วน

![สัดส่วนการทำนายถูกและการสับสนระหว่างคลาสของโมเดลปรับแต่ง](result_plot/07_confusion_normalized.png)

### คุณลักษณะที่โมเดลใช้แบ่งคลาส

![Feature importance ของ Decision Tree ที่ปรับแต่ง](result_plot/05_feature_importance.png)

### ค่าเฉลี่ยกำลังไฟตามช่วงเวลา

![ค่าเฉลี่ยกำลังไฟฟ้าตามชั่วโมง แยกตามคลาส](result_plot/07_class_profile_by_hour.png)

ภาพเพิ่ม: [กราฟ EDA](result_plot/02_eda.png) · [ต้นไม้สามระดับแรก](result_plot/05_tree_top_levels.png) · [Confusion matrix baseline](result_plot/06_confusion_baseline.png) · [Confusion matrix tuned](result_plot/06_confusion_tuned.png)

## การปรับพารามิเตอร์

| พารามิเตอร์ | ค่าที่ทดลอง | สิ่งที่สังเกตได้จาก CV |
|---|---|---|
| `criterion` | `gini`, `entropy` | ค่าที่ดีที่สุดอยู่กลุ่ม entropy และ gini ให้คะแนนใกล้เคียงกัน |
| `max_depth` | 8, 12, 15 | depth 12 ให้ CV accuracy สูงสุดในชุดค่าที่ทดลอง |
| `min_samples_leaf` | 5, 20 | ค่า 20 ให้ผล CV ดีกว่าในชุดค่าที่ชนะ |
| `min_samples_split` | 2, 10 | คะแนนของค่าที่ชนะเท่ากัน |

**ค่าที่เลือก:** `criterion=entropy`, `max_depth=12`, `min_samples_leaf=20`, `min_samples_split=2` (CV accuracy = 0.7869)

การจำกัดความลึกและกำหนดจำนวนตัวอย่างขั้นต่ำใน leaf ทำให้โมเดลกระชับลงเมื่อเทียบกับ baseline และคะแนนบน test สูงขึ้น การค้นหาพารามิเตอร์เป็นการทดลองกับช่วงค่าที่กำหนดในโค้ด ไม่ได้ยืนยันว่าเป็นค่าที่ดีที่สุดในทุกสถานการณ์

## ติดตั้งและใช้งานบน Windows

เปิด PowerShell ที่โฟลเดอร์โปรเจกต์ ใช้ Python 3.10 ขึ้นไป:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

ดาวน์โหลดข้อมูลจาก Kaggle แตกไฟล์ และวางไว้ที่:

```text
data/household_power_consumption.txt
```

จากนั้นรันทุกขั้นตอน:

```powershell
.\.venv\Scripts\python.exe run_project.py
```

หรือเรียกไฟล์แยกตามลำดับ `load_data.py`, `plot_data.py`, `preprocess.py`, `train_model.py`, `evaluate_model.py` ผลจะถูกบันทึกไว้ใน `result_csv/`, `result_plot/` และ `model/`

## สรุปและข้อจำกัด

Decision Tree ปรับแต่งจำแนกระดับการใช้ไฟรายชั่วโมงได้ Accuracy 79.41% บน test set และทำงานได้ดีกว่า baseline ในการทดลองนี้ `Sub_metering_3` และชั่วโมงของวันเป็นตัวแปรสำคัญตาม feature importance ขณะที่คลาส Medium เป็นคลาสที่แยกยากที่สุด

การแบ่ง train/test แบบสุ่มใช้วัดการจำแนกชั่วโมงที่มีคุณลักษณะของชั่วโมงนั้นแล้ว ไม่ใช่การพยากรณ์ชั่วโมงอนาคตโดยตรง การประเมินเพื่อใช้งานอนาคตควรแบ่งข้อมูลตามเวลาเพิ่มเติม และ feature importance ไม่ได้บอกความสัมพันธ์เชิงเหตุและผล

## ที่มาข้อมูล

Hebrail, G. & Berard, A. (2006). *Individual Household Electric Power Consumption*. UCI Machine Learning Repository. [Dataset page](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set).
