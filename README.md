# DS Mini Project (FastAPI + ML) — Run & Deploy (Render)

เว็บแอปสำหรับทำนายผล/จัดหมวดหมู่ด้วยโมเดล Machine Learning พร้อมหน้าเว็บ (Jinja + static JS/CSS) และบันทึกประวัติลง SQLite

## 1) โครงสร้างโปรเจกต์ (โดยย่อ)

DS_MINI_PROJECT-2/
├─ app/
│  ├─ main.py                 # FastAPI entrypoint
│  ├─ db.py                   # SQLite helpers
│  ├─ ml_components.py        # load model / predict
│  ├─ app.db                  # SQLite database (local)
│  ├─ model_artifacts/
│  │  ├─ model-v1.0/
│  │  └─ model-v2.0/
│  ├─ templates/
│  │  ├─ base.html
│  │  ├─ index.html
│  │  ├─ history.html
│  │  ├─ metrics.html
│  │  └─ errors.html
│  └─ static/
│     ├─ app.js
│     └─ style.css
├─ train/
│  ├─ train-1.py              # train โมเดล v1.0
│  └─ train-2.py              # train โมเดล v2.0
├─ requirements.txt
└─ README.md

> แนะนำให้มี `app/model_artifacts/model-v1.0` และ `app/model_artifacts/model-v2.0` อยู่ใน repo แล้ว (train แล้ว commit artifacts) เพื่อให้ Deploy ง่ายและเร็ว

## 2) การรันบนเครื่อง (Local)

### 2.1 สร้าง venv และติดตั้ง dependencies
**Windows (PowerShell)**
    bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt


**macOS/Linux**
    bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

### 2.2 (ถ้าต้องการ) Train โมเดลใหม่
    ถ้ามี model artifacts อยู่แล้ว ข้ามได้

    bash
python train/train-1.py
python train/train-2.py

ตรวจว่าได้โฟลเดอร์ประมาณนี้:
- `app/model_artifacts/model-v1.0/`
- `app/model_artifacts/model-v2.0/`

### 2.3 รันเว็บ
    bash
python -m uvicorn app.main:app --reload


เปิด:
- http://127.0.0.1:8000/  (หน้าทำนาย)
- http://127.0.0.1:8000/history  (ประวัติ)
- http://127.0.0.1:8000/metrics  (สรุป metrics/ผลประเมิน)

## 3) Deploy บน Render (แนะนำแบบ “Web Service”)

### 3.1 เตรียมก่อน Deploy
1) Push โปรเจกต์ขึ้น GitHub (public หรือ private ก็ได้)
2) ตรวจ `requirements.txt` ควรมีอย่างน้อย:
- `fastapi`
- `uvicorn`
- `jinja2`
- (ถ้าอัปโหลดไฟล์) `python-multipart`
- (งาน ML) `scikit-learn`, `pandas`, `numpy`, `joblib`

3) แนะนำ: ให้มี `app/model_artifacts/...` อยู่ใน repo แล้ว (ไม่ต้องไป train บน Render)

### 3.2 สร้างบริการบน Render
1) เข้า Render → **New** → **Web Service**
2) เลือก repo ของคุณ
3) ตั้งค่า:
- **Runtime**: Python
- **Build Command**:
    bash
  pip install -r requirements.txt

- **Start Command**:
    bash
  uvicorn app.main:app --host 0.0.0.0 --port $PORT

> Render จะกำหนด `$PORT` ให้อัตโนมัติ ห้าม fix port เป็น 8000 ตอน deploy

4) กด Deploy

## 4) เรื่อง SQLite บน Render (สำคัญ)
Render “ไฟล์ระบบ” เป็นแบบชั่วคราว (ephemeral) ถ้า redeploy/restart ข้อมูลใน `app/app.db` อาจหายได้

### ทางเลือก A (ง่ายสุด): ยอมให้ history หายได้
ใช้แบบเดิมได้เลย เหมาะกับ demo

### ทางเลือก B (แนะนำ): ใช้ Render Disk เพื่อเก็บ `app.db` ถาวร
1) Render → Web Service → **Disks** → Add Disk  
2) Mount path เช่น:
- `/var/data`

3) แนะนำให้โค้ดรองรับการตั้งค่า path ผ่าน env เช่น `DB_PATH=/var/data/app.db`

> ถ้าโค้ดคุณ fix path เป็น `app/app.db` แบบตายตัว: ให้แก้เล็กน้อยให้รับจาก env แล้วค่อย deploy ใหม่

## 5) Troubleshooting (อาการพบบ่อย)
- **Static ไม่ขึ้น**: ตรวจว่า `app/static` และใน `base.html` อ้าง `/static/...` ถูกต้อง
- **Model not found**: ตรวจว่า `app/model_artifacts/model-v1.0` และ `model-v2.0` ถูก push ไปด้วย
- **Render deploy แล้ว error**: ดู Logs บน Render แล้วเช็คว่าขาด dependency ใด ๆ ใน `requirements.txt`
- **/metrics 500**: มักเกิดจากโหลดไฟล์ metrics ไม่เจอ หรือโครงสร้างข้อมูลไม่ตรง ให้เช็คเส้นทางไฟล์ที่หน้า metrics ใช้อ่าน

## 6) Example Render Settings (สรุปสั้น)
- Build: `pip install -r requirements.txt`
- Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

เสร็จแล้วจะได้ลิงก์ประมาณ:
`https://<your-service>.onrender.com`

## 7) (Optional) Render Blueprint (render.yaml)
ถ้าอยาก Deploy แบบคลิกครั้งเดียว สามารถเพิ่มไฟล์ `render.yaml` ที่ root ของ repo:

    yaml
services:
  - type: web
    name: ds-mini-project
    env: python
    plan: free
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn app.main:app --host 0.0.0.0 --port $PORT

