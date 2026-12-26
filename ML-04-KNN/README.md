# ML-04-KNN : จำแนกระดับการใช้ไฟฟ้าชั่วโมงถัดไปด้วย KNN

โปรเจกต์นี้ใช้ข้อมูลการใช้ไฟฟ้ารายครัวเรือนจาก UCI/Kaggle เพื่อจำแนกชั่วโมงถัดไปเป็นระดับ Low, Medium หรือ High และประเมินว่า KNN ใช้ข้อมูลก่อนหน้าเพื่อบอกระดับการใช้ไฟฟ้าได้ดีเพียงใด

งานนี้ปรับโจทย์จากตัวอย่างโดยเปลี่ยนเป็นการจำแนก **ชั่วโมงถัดไป** ด้วยคุณลักษณะย้อนหลังเท่านั้น แบ่งข้อมูลตามเวลาเป็น train/validation/test 60/20/20 และค้นหาทั้งค่า K วิธีโหวต และระยะทาง ผลที่อยู่ในโฟลเดอร์เป็นผลจากการรันโค้ดเวอร์ชันนี้

## โครงสร้าง

```text
ML-04-KNN/
├── KNN_main.py                 # จุดเริ่มรัน
├── run_windows.bat             # ติดตั้ง dependencies และรันบน Windows
├── requirements.txt
├── README.md
├── .gitignore
├── _code/
│   ├── main.py                 # ประสานขั้นตอน
│   ├── prepare_data.py         # ทำความสะอาด รวมรายชั่วโมงและสร้าง lag features
│   ├── train_knn.py            # สร้างคลาส ปรับพารามิเตอร์และประเมิน
│   └── plot_results.py         # สร้างกราฟและผังงาน
├── _data/                      # ข้อมูลดิบและคำแนะนำการดาวน์โหลด
├── _evaluation/                # ตารางคะแนนและรายละเอียดการประเมิน
├── _plot_result/               # กราฟและผังงาน
└── _result/                    # ข้อมูลรายชั่วโมงและผลทำนาย
```

## ข้อมูลและการเตรียม

ชุดข้อมูล [Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) มีข้อมูลบ้านหนึ่งหลังในฝรั่งเศส วัดทุกนาทีตั้งแต่ ธ.ค. 2006 ถึง พ.ย. 2010 อ่านรายละเอียดที่ [`_data/README.md`](_data/README.md)

โปรแกรมอ่านไฟล์ `;`-separated, แปลง `?` เป็น missing, ทำความสะอาดวันเวลาและรายการซ้ำ แล้วหาค่าเฉลี่ยรายชั่วโมง เก็บชั่วโมงที่มีข้อมูล Global_active_power อย่างน้อย 45 นาที จากนั้นสร้างอินพุตสำหรับชั่วโมง t จากข้อมูลก่อนหน้า ได้แก่ กำลังไฟฟ้าจริงชั่วโมงก่อนหน้า ค่าเฉลี่ยกำลังไฟฟ้า 3 ชั่วโมงก่อนหน้า ค่าชั่วโมงก่อนหน้าในวันเดียวกันของสัปดาห์ กำลังไฟฟ้ารีแอกทีฟ มิเตอร์ย่อยรวม และแรงดันของชั่วโมงก่อนหน้า พร้อมเวลาแบบ sine/cosine

ไม่มีการใช้ Global_active_power ของชั่วโมงเป้าหมายเป็นอินพุต ป้ายกำกับ Low/Medium/High สร้างจาก quantile 1/3 และ 2/3 ของช่วง train เท่านั้น ค่า missing ที่เหลือเติมด้วยมัธยฐานจาก train และปรับสเกลด้วย StandardScaler ภายใน pipeline

## วิธีเรียนรู้และประเมิน

แบ่งข้อมูลตามลำดับเวลาเป็น 60% train, 20% validation และ 20% test โมเดล KNN ฝึกจาก train และเลือกพารามิเตอร์จาก validation ด้วย macro F1 โดยค้นหา K = 3, 5, 7, 11, 15, 21, วิธีโหวต `uniform`/`distance` และระยะทาง `euclidean`/`manhattan` จากนั้นทดสอบชุด test เพียงครั้งเดียว เทียบกับ baseline ที่ทายคลาส train ซึ่งพบบ่อยที่สุด

รายงาน accuracy, macro/weighted F1, precision/recall รายคลาส และ confusion matrix ชุดข้อมูลมีความต่อเนื่องตามเวลาและมาจากบ้านหลังเดียว ผลนี้จึงไม่รับรองการใช้กับบ้านอื่น

## ผังงาน

```mermaid
flowchart TD
    A[อ่านข้อมูลรายนาที] --> B[ทำความสะอาด missing และเวลา]
    B --> C[รวมเป็นรายชั่วโมงและกรองชั่วโมงข้อมูลไม่พอ]
    C --> D[สร้างคุณลักษณะจากชั่วโมงก่อนหน้า]
    D --> E[แบ่งตามเวลา 60 / 20 / 20]
    E --> F[สร้างคลาสจาก quantile ของ train]
    F --> G[เติม missing และปรับสเกล]
    G --> H[ค้นหา K วิธีโหวตและระยะทาง]
    H --> I[เลือกด้วย validation macro F1]
    I --> J[ประเมิน test เทียบ baseline]
    J --> L[บันทึกตาราง ผลทำนาย และกราฟ]
```

ภาพผังงาน: [`_plot_result/workflow.png`](_plot_result/workflow.png)

## ติดตั้งและรันบน Windows

ดาวน์โหลดข้อมูลจาก Kaggle แล้ววาง `household_power_consumption.txt` ที่ `_data/household_power_consumption.txt` จากนั้นเปิด `run_windows.bat` หรือใช้ PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe KNN_main.py
```

การรันเขียนผลใหม่ใน `_evaluation`, `_result` และ `_plot_result`

## ผลการทดลอง

| โมเดล | K | น้ำหนักโหวต | ระยะทาง | Accuracy test | Macro F1 test | Baseline macro F1 |
|---|---:|---|---|---:|---:|---:|
| 3 ระดับการใช้ไฟชั่วโมงถัดไป | 21 | distance | manhattan | 0.6147 | 0.6218 | 0.1555 |

มีชั่วโมงข้อมูลหลังเตรียม 33,969 ชั่วโมง แบ่ง train 20,381, validation 6,794 และ test 6,794 ผลลัพธ์อยู่ใน [`_evaluation/experiment_summary.csv`](_evaluation/experiment_summary.csv) และพารามิเตอร์ที่ลองทั้งหมดอยู่ใน [`_evaluation/k_comparison.csv`](_evaluation/k_comparison.csv) ผลจากโจทย์ชั่วโมงถัดไปจึงไม่ใช่ผลเดิมจากการจำแนกชั่วโมงเดียวกันในตัวอย่าง

### กราฟผลการทดลอง

![Confusion matrix ของการจำแนกระดับการใช้ไฟชั่วโมงถัดไป](_plot_result/confusion_matrices.png)

![เปรียบเทียบ macro F1 บน validation ระหว่างค่า K วิธีโหวต และระยะทาง](_plot_result/k_comparison.png)

ไฟล์ผลสำคัญ: [`_result/test_predictions.csv`](_result/test_predictions.csv), [`_evaluation/three_quantiles_report.csv`](_evaluation/three_quantiles_report.csv), [`_plot_result/confusion_matrices.png`](_plot_result/confusion_matrices.png), [`_plot_result/k_comparison.png`](_plot_result/k_comparison.png)

## สรุปและข้อจำกัด

การทดลองนี้ศึกษาว่าแนวโน้มการใช้ไฟในชั่วโมงก่อนหน้าและเวลาในวันช่วยจำแนกระดับการใช้ไฟชั่วโมงถัดไปอย่างไร ตัวเลขเป็นผลของบ้านเดียวที่แบ่งตามเวลา ป้ายกำกับเป็นระดับกำลังไฟที่คำนวณขึ้น ไม่ได้บอกว่าใครอยู่บ้านหรือกำลังใช้เครื่องใช้ไฟฟ้าชนิดใด

## แหล่งข้อมูล

- [Kaggle: Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set)
- Hebrail, G. and Berard, A. (2006), [UCI Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54), CC BY 4.0
