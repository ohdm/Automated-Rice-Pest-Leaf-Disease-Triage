# AniScan PH — Two-Tier Rice Leaf Disease Triage System

**AniScan PH** is a zero-hardware, offline-first **Multi-Tier Machine Learning System** built for rural Philippine rice farming communities where field cellular data is intermittent and agricultural extension officers are scarce.

- **Tier 1 (Smartphone Browser PWA — `/mobile/`):** Runs a lightweight **MobileNetV3-Small (`.onnx`)** model directly on the farmer's smartphone via **ONNX Runtime Web (WASM)** cached in **IndexedDB**. Performs offline leaf triage, outputs localized **Tagalog agronomic advice** + on-device latency (ms), and queues compressed `224x224` JPEG scans (~10–15 KB) with provincial coordinates in `localStorage`.
- **Tier 2 (Cloud FastAPI + PyTorch Server — `/dashboard`):** Ingests synced field scans into **SQLite**, plots disease alerts on a **Philippine Regional Outbreak Map (Leaflet.js)**, lets agricultural officers verify/correct diagnoses (**Active Learning**), retrains **ResNet18** (Cloud) + **MobileNetV3-Small** (Mobile ONNX), versions models (`v1.0` -> `v1.1`) in a **Model Registry**, and serves Over-The-Air (**OTA**) model updates back to Tier 1 phones.

---

## Fixed 4 Rice Leaf Classes (Alphabetical)
1. `Bacterial_Leaf_Blight`
2. `Brown_Spot`
3. `Healthy`
4. `Rice_Blast`

---

## Repository Structure

```text
├── .gitignore                        # Excludes data/, models/, *.pt, *.onnx, *.db, venv/
├── IMPLEMENTATION_PLAN.md            # System architecture & phased engineering specification
├── README.md                         # Setup, dataset prep, live demo & Git guide
├── requirements.txt                  # Python dependencies (FastAPI, PyTorch, ONNX)
├── scripts/
│   ├── create_sample_dataset.py      # Generates 60 synthetic rice leaf images for smoke testing
│   └── prepare_kaggle_dataset.py     # Organizes downloaded Kaggle dataset into the 4 classes
├── tier1_mobile/
│   ├── index.html                    # Offline-first Mobile PWA (ONNX Runtime Web + IndexedDB + Queue)
│   ├── manifest.json                 # Web App Manifest
│   └── sw.js                         # Service Worker caching UI + WASM runtime
└── tier2_cloud/
    ├── database.py                   # SQLite schema & CRUD (`scans`, `model_registry`)
    ├── ml_pipeline.py                # PyTorch ResNet18 + MobileNetV3-Small training & ONNX export
    ├── server.py                     # FastAPI REST API + mounts `/mobile` and `/dashboard`
    ├── dashboard.html                # Leaflet.js Philippine Outbreak Map + Active Learning UI
    └── benchmark.py                  # Captures accuracy, MB size, CPU latency & payload KB for ACM report
```

---

## Quick Start (Smoke Test in 3 Commands)

### 1. Activate Virtual Environment & Install Dependencies
```powershell
# Create venv using official Windows CPython 3.11-3.13
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Generate Smoke-Test Dataset & Train Initial `v1.0` Models
```powershell
python scripts/create_sample_dataset.py
python tier2_cloud/ml_pipeline.py --epochs 2
```

### 3. Start the Unified Server
```powershell
uvicorn server:app --app-dir tier2_cloud --host 0.0.0.0 --port 8000
```
Open in browser:
- **Landing Page:** http://localhost:8000/
- **Tier 1 Mobile PWA:** http://localhost:8000/mobile/
- **Tier 2 Cloud Outbreak Dashboard:** http://localhost:8000/dashboard
- **OpenAPI Docs:** http://localhost:8000/docs

*(To open `/mobile/` on a real smartphone over Wi-Fi, connect phone & laptop to the same hotspot/Wi-Fi, find your laptop IP via `ipconfig`, and open `http://<LAPTOP_IP>:8000/mobile/`, or expose via `ngrok http 8000` for HTTPS camera access.)*

---

## Switching to the Real Kaggle Rice Leaf Dataset (Phase 5)

1. Download **Paddy Doctor: Paddy Disease Classification** from Kaggle:
   - https://www.kaggle.com/competitions/paddy-disease-classification/data *(or search Kaggle for `imbikramsaha/paddy-doctor` — no competition sign-up required)*
2. Unzip the downloaded archive (which contains `train_images/` with subfolders `bacterial_leaf_blight`, `brown_spot`, `normal`, `blast`, etc.).
3. Run the automated organizer script to map and sample 250 clean RGB images per class into `data/dataset/`:
   ```powershell
   python scripts/prepare_kaggle_dataset.py --source "C:/path/to/train_images" --max-per-class 250
   ```
4. Reset old smoke-test models if desired (`Remove-Item data/rice_triage.db, models/* -Force -ErrorAction SilentlyContinue`), then train the real `v1.0` baseline:
   ```powershell
   python tier2_cloud/ml_pipeline.py --epochs 5
   ```
5. Generate the ACM report metrics table:
   ```powershell
   python tier2_cloud/benchmark.py
   ```

---

## 15-Minute Live Defense Demo Script

1. **Offline Triage on Tier 1 (`/mobile/`):**
   - Show `v1.0` cached in `IndexedDB`.
   - Click **Simulate Offline** (or switch phone to Airplane Mode).
   - Select a province (e.g., *Nueva Ecija* or *Isabela*) and scan 2–3 rice leaf photos.
   - Point out instant **on-device WASM latency (ms)**, **Tagalog agronomic advice**, and **Pending Queue** count increasing while offline.
2. **Batch Cloud Sync & Outbreak Mapping (`/dashboard`):**
   - Click **Exit Offline Demo** (reconnect) and tap **Sync Pending Scans**.
   - Switch to `/dashboard` and show color-coded markers appearing across Philippine provinces on the Leaflet map.
3. **Closed-Loop Active Learning & OTA Update (`v1.0` -> `v1.1`):**
   - In the **Officer Verification** table on `/dashboard`, select the ground-truth class for synced scans.
   - Click **Retrain Cloud + Mobile Models** (2 epochs for fast live demo) -> watch `v1.1` appear as `ACTIVE OTA`.
   - Return to `/mobile/` and tap **Pull Latest Model (OTA)** -> badge updates live from `v1.0` to `v1.1`!

---

## Team Git Contribution Guidelines
- Verify `.gitignore` keeps `data/`, `models/`, `*.pt`, `*.onnx`, and `*.db` out of Git (`git status`).
- Ensure every team member makes individual commits for their owned modules, and include co-author attribution on collaborative commits:
  ```text
  Co-authored-by: [Member 1 Name] and [Member 2 Name]
  ```
