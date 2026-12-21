# สรุปผลการทดลอง

รันกับข้อมูล 2,075,259 แถวรายนาที หลังตัด missing และเฉลี่ยรายชั่วโมงเหลือ 34,168 ชั่วโมง แบ่ง train 27,334 และ test 6,834 แถว (ชุดทดสอบมี 2,278 ตัวอย่างต่อคลาส)

| โมเดล | Accuracy (test) | Macro F1 | ความลึก | ใบไม้ |
|---|---:|---:|---:|---:|
| Decision Tree พื้นฐาน | 0.7616 | 0.7618 | 31 | 4,640 |
| Decision Tree ปรับแต่ง | **0.7941** | **0.7924** | 12 | 455 |

GridSearchCV เลือก `criterion=entropy`, `max_depth=12`, `min_samples_leaf=20`, `min_samples_split=2` โดย CV accuracy = 0.7869 โมเดลปรับแต่งมี test accuracy เพิ่มประมาณ 3.25 จุดเปอร์เซ็นต์ และมีโครงสร้างเล็กลง

รายงานแยกคลาสของโมเดลปรับแต่ง: Low F1 = 0.8294, Medium F1 = 0.6888, High F1 = 0.8588 คลาส Medium แยกยากที่สุดในผลรอบนี้

ไฟล์รายละเอียดอยู่ใน `05_model_comparison.csv`, `05_best_parameters.json`, `06_report_tuned.csv` และภาพ `result_plot/06_confusion_tuned.png` ผลนี้มาจาก random stratified split ตามที่โค้ดกำหนด จึงควรทดลองแบ่งตามเวลาเพิ่มเติมก่อนสรุปการใช้งานกับข้อมูลอนาคต
