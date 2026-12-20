# การจำแนกจังหวะหัวใจจากสัญญาณ ECG ด้วย Decision Tree

โครงงานนี้ทดลองจำแนกสัญญาณ ECG ที่ตัดแบ่งเป็นช่วงการเต้นของหัวใจ โดยใช้ Decision Tree แบบหลายคลาส รายงานผลเป็น Accuracy, Precision, Recall, F1-score และ confusion matrix

> งานนี้จัดทำเพื่อการศึกษาเท่านั้น ผลทำนายไม่ใช่การวินิจฉัยหรือคำแนะนำทางการแพทย์

## ชุดข้อมูล

ไฟล์หลักคือ `ecg_decision_tree.py`; `run_proj.py` เป็นตัวเรียกสคริปต์หลัก ไฟล์ CSV ดิบไม่รวมใน repository เพราะมีขนาดใหญ่ ให้ดาวน์โหลดจากแหล่งข้อมูลและวางไว้ใน `data_ecg/` ตามขั้นตอนด้านล่าง

เลือกใช้ [ECG Heartbeat Categorization Dataset บน Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) เพราะมีสัญญาณ ECG ที่ตัดและปรับให้อยู่ในความยาวคงที่ 187 จุดต่อหนึ่ง heartbeat พร้อมป้ายกำกับ 5 คลาส แถวละ 188 ค่า: สัญญาณ 187 ค่าและคลาส 1 ค่า ใช้ไฟล์ `mitbih_train.csv` และ `mitbih_test.csv` ตามชุดแบ่งที่ให้มา

| รหัส | คลาส | จำนวนใน train | จำนวนใน test |
|---:|---|---:|---:|
| 0 | N: Normal | 72,471 | 18,118 |
| 1 | S: Supraventricular ectopic | 2,223 | 556 |
| 2 | V: Ventricular ectopic | 5,788 | 1,448 |
| 3 | F: Fusion | 641 | 162 |
| 4 | Q: Unknown | 6,431 | 1,608 |

อีกแหล่งที่โจทย์แนะนำคือ [ECG of Cardiac Ailments](https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset) ซึ่งมี 1,200 ตัวอย่างและคุณลักษณะที่สกัดไว้ 54 ค่า โครงงานนี้ยังไม่รวมชุดนั้น เพราะเลือกชุดแรกที่มีช่วงสัญญาณ ECG 187 จุดให้ใช้เป็นคุณลักษณะโดยตรง

### ข้อมูลนำเข้าและการเตรียมข้อมูล

- **ข้อมูลนำเข้า:** ค่าตัวอย่างสัญญาณ `sample_001` ถึง `sample_187`; คอลัมน์สุดท้ายคือป้ายกำกับคลาส 0–4
- **การทำความสะอาด:** แปลงคอลัมน์เป็นตัวเลขและตัดแถวที่ไม่มีป้ายกำกับ
- **ค่าว่างในสัญญาณ:** ใช้ median imputation ใน Pipeline โดยเรียนรู้ค่าทดแทนจาก train เท่านั้น
- **การแบ่งข้อมูล:** ใช้ไฟล์ train/test ที่ผู้จัดชุดข้อมูลแบ่งไว้แล้ว ไม่สุ่มรวมก่อนแยกชุด
- **การปรับมาตราส่วน:** ไม่ทำเพิ่ม เพราะข้อมูล ECG ในชุดนี้ถูกเตรียมไว้แล้ว และการแบ่งด้วย threshold ของ Decision Tree ไม่ไวต่อการเปลี่ยนหน่วยแบบสเกลเชิงเส้น

## หลักการจำแนก

Decision Tree แบ่งตัวอย่างตามค่าในจุดสัญญาณ เช่น `sample_004 <= threshold` ข้อมูลที่มีรูปแบบใกล้กันจึงมักตกไปยังใบเดียวกันและได้รับคลาสเดียวกัน ต้นไม้เลือกการแบ่งเพื่อลดความไม่บริสุทธิ์ของคลาส โดยใช้ `criterion="entropy"` ในการทดลองนี้ ปัจจัยที่มีผล ได้แก่ จุดสัญญาณที่เลือก ความลึกของต้นไม้ จำนวนตัวอย่างขั้นต่ำต่อใบ และความไม่สมดุลของจำนวนแต่ละคลาส

## ผังงาน

```mermaid
flowchart TD
    A[อ่าน mitbih_train.csv และ mitbih_test.csv] --> B[ตรวจจำนวนคอลัมน์และแปลงค่าเป็นตัวเลข]
    B --> C[แยก 187 จุดสัญญาณออกจากป้ายกำกับ]
    C --> D[ตัดแถวที่ไม่มีป้ายกำกับ]
    D --> E[เติมค่าสัญญาณที่หายด้วย median จาก train]
    E --> F[ฝึก Decision Tree: entropy, depth 18, leaf 10]
    F --> G[ทำนายชุด test ที่กันไว้]
    G --> H[คำนวณ Accuracy, Macro Precision, Recall, F1]
    H --> I[บันทึก confusion matrix, classification report และภาพ]
```

## วิธีรัน

ต้องใช้ Python 3.10 ขึ้นไป

1. ดาวน์โหลดชุดข้อมูลจาก [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แล้วแตก ZIP
2. คัดลอก `mitbih_train.csv` และ `mitbih_test.csv` ไปไว้ใน `data_ecg/`
3. ติดตั้งไลบรารีและรันจากโฟลเดอร์โครงงาน:

```powershell
python -m pip install -r requirements.txt
python ecg_decision_tree.py
```

หรือใช้ตัวเรียกหลัก `python run_proj.py` สามารถระบุตำแหน่งข้อมูลและโฟลเดอร์ผลลัพธ์ได้ด้วย `--data-dir` และ `--output-dir`

## โมเดลและการประเมินผล

ใช้ `DecisionTreeClassifier` โดยกำหนด `criterion="entropy"`, `max_depth=18`, `min_samples_leaf=10`, `class_weight="balanced"` และ `random_state=42` ใช้ median imputer ใน Pipeline เพื่อไม่ให้ข้อมูลจาก test มีผลต่อการเตรียม train

### ผลการทดลอง

| ตัวชี้วัด | ผล |
|---|---:|
| Accuracy บน train | 0.9501 |
| Accuracy | 0.9220 |
| Precision (macro) | 0.6783 |
| Recall (macro) | 0.8582 |
| F1-score (macro) | 0.7439 |
| ความลึกที่ได้ของต้นไม้ | 18 |
| จำนวนใบ | 1,205 |

| คลาส | Precision | Recall | F1-score | จำนวน test |
|---|---:|---:|---:|---:|
| N: Normal | 0.986 | 0.928 | 0.956 | 18,118 |
| S: Supraventricular ectopic | 0.435 | 0.755 | 0.552 | 556 |
| V: Ventricular ectopic | 0.725 | 0.887 | 0.798 | 1,448 |
| F: Fusion | 0.371 | 0.765 | 0.500 | 162 |
| Q: Unknown | 0.874 | 0.955 | 0.913 | 1,608 |

Accuracy สูง แต่ Macro F1 ต่ำกว่า เพราะข้อมูลแต่ละคลาสไม่สมดุลมาก คลาส N มีตัวอย่างมากกว่าคลาส F หลายสิบเท่า การตั้ง `class_weight="balanced"` ช่วยให้ Recall ของคลาสเล็กสูงขึ้น แต่แลกกับ Precision ที่ต่ำ โดยเฉพาะ S และ F ทำให้เกิดการทำนายคลาสเหล่านี้เกินจริงได้

![Confusion matrix](ecg_results/confusion_matrix.png)

![ตัวอย่างสัญญาณ ECG](ecg_results/example_heartbeats.png)

![Decision Tree บางระดับแรก](ecg_results/decision_tree_top_levels.png)

### ข้อจำกัด

- ตัวอย่างเป็น heartbeat segments ที่ผ่านการตัดและเตรียมข้อมูลมาแล้ว ผลจึงไม่ครอบคลุมขั้นตอนอ่าน ECG ดิบจากอุปกรณ์จริง
- การประเมินใช้การแบ่งระดับแถวตามไฟล์ที่ให้มา ไม่ได้กันข้อมูลตามผู้ป่วย จึงอาจประเมินผลสูงกว่าการนำไปใช้กับผู้ป่วยรายใหม่
- Decision Tree ต้นเดียวมีข้อจำกัดในการแทนรูปแบบสัญญาณที่ซับซ้อน และผลไวต่อพารามิเตอร์
- ไม่ควรใช้ผลนี้เพื่อวินิจฉัยผู้ป่วย

ไฟล์ผลลัพธ์เพิ่มเติมอยู่ใน `ecg_results/`: `metrics.csv`, `classification_report.csv`, `confusion_matrix.csv`, confusion matrix, ตัวอย่าง ECG, ภาพต้นไม้ และ feature importance โมเดล `model/ecg_decision_tree.joblib` ถูกสร้างในเครื่องเมื่อรันและไม่รวมใน repository

## แหล่งข้อมูลและอ้างอิง

- Shayan Fazeli, [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
- Alekhya Lanka, [ECG of Cardiac Ailments Dataset](https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset)
- Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). [ECG Heartbeat Classification: A Deep Transferable Representation](https://arxiv.org/abs/1805.00794)
