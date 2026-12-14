# ML-02-Clustering: การจัดกลุ่มสัญญาณ EEG ด้วย K-Means

โปรเจกต์ Python สำหรับจัดกลุ่มสัญญาณคลื่นไฟฟ้าสมอง (EEG) ด้วย K-Means ครอบคลุมการโหลดข้อมูล กรองสัญญาณ สกัดคุณลักษณะ จัดกลุ่ม ประเมินผล และปรับพารามิเตอร์ ผลลัพธ์บันทึกเป็นไฟล์ `.csv` และแสดงเป็นกราฟ

คำถามหลักคือ **ถ้าไม่บอกคำตอบให้คอมพิวเตอร์ มันจะแยกสัญญาณ EEG ที่มีลักษณะต่างกันออกเป็นกลุ่มได้ดีแค่ไหน** K-Means เป็นการเรียนรู้แบบไม่มีผู้สอน (unsupervised learning) ป้ายกำกับ (label) จึงใช้ตรวจผลภายหลังเท่านั้น ไม่ได้ใช้ฝึกโมเดล

## ชุดข้อมูลและการตั้งค่าการทดลอง

| รายการ | ค่า |
|---|---|
| ชุดข้อมูล | [Bonn EEG Dataset (Kaggle)](https://www.kaggle.com/datasets/quands/eeg-dataset) |
| จำนวน | สัญญาณช่องเดียว 500 ช่วง ชุดละ 100 |
| ความยาวต่อช่วง | 23.6 วินาที (4,097 จุด) ที่ 173.61 Hz |
| การกรองสัญญาณ | Butterworth low-pass filter 40 Hz |
| คุณลักษณะ | 18 ค่า: std, min, max, range, skewness, kurtosis, line length, zero crossing และ log กับ relative band power ของย่าน delta, theta, alpha, beta, gamma (Welch PSD) |
| การปรับสเกล | StandardScaler (ค่าเฉลี่ย 0, ส่วนเบี่ยงเบนมาตรฐาน 1) |
| อัลกอริทึม | K-Means, `n_init=10`, `random_state=42` |
| โมเดล | k = 5 (Set A–E) และ k = 2 (ชักกับไม่ชัก) |
| การเลือก k | Elbow method (inertia) และ silhouette score ที่ k = 2–10 |
| การแสดงผล | PCA 2 มิติ (PC1 + PC2 อธิบายความแปรปรวนได้ 70.0%) |

| Set | โฟลเดอร์ | ลักษณะ |
|---|---|---|
| A | `Z` | คนปกติ ลืมตา |
| B | `O` | คนปกติ หลับตา |
| C | `N` | ช่วงระหว่างชัก (interictal) บริเวณจุดกำเนิดอาการชัก |
| D | `F` | ช่วงระหว่างชัก (interictal) สมองซีกตรงข้าม |
| E | `S` | ขณะชัก (ictal) |

## โครงสร้างโปรเจกต์

```text
clustering/
├── k_cluster_run.py      # รันทั้งโปรเจกต์
├── load_data.py          # ขั้นที่ 1: ไฟล์ txt -> results/eeg_raw.csv
├── preprocess.py         # ขั้นที่ 2: กรอง + สกัดคุณลักษณะ -> results/eeg_features.csv
├── k_mean.py             # ขั้นที่ 3: elbow + K-Means + PCA -> results/cluster_result.csv
├── evaluation.py         # ขั้นที่ 4: ประเมินผล -> results/evaluation.csv
├── tune_kmean.py         # ขั้นที่ 5: ปรับพารามิเตอร์ -> results/tuning_*.csv
├── plot_result.py        # ขั้นที่ 6: อ่าน csv -> figures/*.png
├── requirements.txt      # ไลบรารีที่จำเป็น
├── Overview_data.txt     # คำอธิบายชุดข้อมูล
├── EEG-Dataset/          # ข้อมูลดิบ: โฟลเดอร์ Z, O, N, F, S
├── results/              # ผลลัพธ์ .csv
└── figures/              # กราฟ .png
```

**เครื่องมือที่ใช้:** Python, NumPy, pandas, SciPy, scikit-learn, Matplotlib

## การติดตั้งและใช้งาน

ใช้ **Python 3.10 แบบ 64-bit** และรันคำสั่งจากโฟลเดอร์หลักของโปรเจกต์

**1. สร้าง virtual environment และติดตั้งไลบรารี**

Windows (PowerShell):

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS หรือ Linux:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. เตรียมชุดข้อมูล**

ดาวน์โหลดจาก [Kaggle](https://www.kaggle.com/datasets/quands/eeg-dataset) (อาจต้องมีบัญชี) แล้ววางโฟลเดอร์ทั้งห้าดังนี้

```text
EEG-Dataset/F, EEG-Dataset/N, EEG-Dataset/O, EEG-Dataset/S, EEG-Dataset/Z
```

**3. รันโปรแกรม**

Windows:

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

macOS หรือ Linux:

```bash
python k_cluster_run.py
```

หากต้องการตรวจผลระหว่างทาง ให้รันทีละสคริปต์ตามลำดับขั้นที่ 1–6

## ผลการทดลอง

| โมเดล | เทียบกับ | Silhouette | Davies-Bouldin | ARI | NMI | Purity |
|---|---|---:|---:|---:|---:|---:|
| K-Means, k = 5 | Set A–E | 0.358 | 1.033 | 0.425 | 0.559 | 0.586 |
| K-Means, k = 2 | ชักกับไม่ชัก | **0.510** | **0.931** | **0.744** | **0.618** | **0.944** |

k = 2 แยกสัญญาณชักกับไม่ชักได้ด้วย purity 94.4% ทั้งนี้ข้อมูลไม่ชักมีถึง 80% ค่า purity ขั้นต่ำจึงอยู่ที่ 80% อยู่แล้ว ควรดู ARI และ NMI ประกอบ

![PCA เทียบ label จริงกับ K-Means (k = 5)](figures/4_cluster_pca_k5.png)

กลุ่มคนปกติ ช่วงระหว่างชัก และขณะชัก แยกกันค่อนข้างชัด ส่วน A/B และ C/D ซ้อนทับกัน

![ตัวอย่างสัญญาณ EEG ดิบ](figures/1_raw_signal.png)

![การกระจายของคุณลักษณะ](figures/2_feature_boxplot.png)

![Elbow method และ Silhouette score](figures/3_elbow.png)

**การปรับพารามิเตอร์**

| พารามิเตอร์ | ค่าที่ทดลอง | ผล |
|---|---|---|
| `scaler` | standard, minmax, robust | standard ตรงกับ label จริงมากที่สุด |
| `n_clusters` | 2, 3, 4, 5, 6 | k = 2 ดีที่สุดสำหรับตรวจจับการชัก, k = 4–5 ดีที่สุดสำหรับแยกชุดข้อมูลทั้งห้า |
| `n_init` | 1, 10, 20 | ค่าสูงให้ผลเสถียรกว่า |
| `init` | k-means++, random | k-means++ ลู่เข้าเร็วกว่า |
| `max_iter` | 10, 100, 300 | 100 รอบเพียงพอต่อการลู่เข้า |
| `algorithm` | lloyd, elkan | ให้ผลเหมือนกัน |

การปรับพารามิเตอร์ให้ผลการจัดกลุ่มเหมือนโมเดลพื้นฐาน การปรับปรุงการสกัดคุณลักษณะจึงน่าจะได้ผลมากกว่า

![ผลของ scaler และ k](figures/9_tuning_scaler_k.png)

ค่า silhouette ที่สูง (กรณี robust) ไม่ได้หมายความว่ากลุ่มจะตรงกับ label เสมอไป

## ข้อจำกัด

- **Sampling rate:** ตั้งไว้ที่ 173.61 Hz หากเปลี่ยนชุดข้อมูลต้องแก้ให้ตรง มิฉะนั้นค่าพลังงานในย่านความถี่จะผิด
- **ย่าน gamma:** มีการกรอง low-pass ที่ 40 Hz พลังงาน gamma ที่เหลือจึงอยู่ในช่วงแคบ
- **K-Means:** ต้องกำหนด `k` เอง ไวต่อค่าผิดปกติ และเหมาะกับกลุ่มที่มีรูปร่างค่อนข้างกลม
- **การใช้งาน:** ใช้เพื่อการศึกษา ไม่ใช่เครื่องมือวินิจฉัยทางการแพทย์
