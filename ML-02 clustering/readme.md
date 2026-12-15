# Household Electric Power Consumption Clustering (ML02)

โครงการจัดกลุ่มพฤติกรรมการใช้ไฟฟ้าในครัวเรือนรายวันด้วยอัลกอริทึม **K-Means Clustering** เพื่อวิเคราะห์รูปแบบการใช้พลังงานไฟฟ้าในแต่ละวัน (เช่น วันใช้ไฟน้อย วันใช้ไฟปานกลาง และวันใช้ไฟสูง/วันหยุด) จากชุดข้อมูลบันทึกการใช้ไฟฟ้าทุก 1 นาที

---

## 📁 โครงสร้างโปรเจกต์ (Project Structure)

```text
ML02/
├── ML-02 clustering/
│   ├── Step1.py          # โหลดข้อมูลดิบจาก household_power_consumption.txt -> results/power_raw.csv
│   ├── Step2.py          # ทำความสะอาดข้อมูล รวมเป็นรายวัน สกัดฟีเจอร์และทำ StandardScaler -> results/power_features.csv
│   ├── Step3.py          # หาค่า k ที่เหมาะสม (Elbow & Silhouette), เทรน K-Means (k=3, k=4) และทำ PCA 2D
│   ├── Step4.py          # ประเมินผลการจัดกลุ่ม (Silhouette, Davies-Bouldin, Calinski-Harabasz) และสรุปพฤติกรรมแต่ละกลุ่ม
│   ├── Step5.py          # ปรับจูนพารามิเตอร์ของ K-Means (k, n_init, init) -> results/tuning_kmeans.csv
│   ├── Step6.py          # สร้างกราฟสรุปผลทั้งหมดจากไฟล์ CSV -> figures/*.png
│   ├── results/          # โฟลเดอร์เก็บไฟล์ตารางผลลัพธ์ (.csv)
│   └── figures/          # โฟลเดอร์เก็บไฟล์กราฟภาพ (.png)
└── README.md

