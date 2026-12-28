# AI Campus Lost-and-Found

A privacy-first college project built with **Python**, **Streamlit**, **SQLite**, optional **local pretrained SigLIP 2 multimodal matching** (no paid API key required), optional **OpenAI Responses API** vision matching, and a transparent **offline heuristic fallback**.

Students and staff share the same core actions (**I lost an item**, **I found an item**, and **Search Found Items by description or photo**), can view ranked matches with confidence labels (or **“No likely matches.”**), submit pending claims, and message the finder or admin privately. A single **Admin Dashboard** handles all claim approvals, rejections, private pickup instructions, return confirmations, and audit logging.

> **Important Safeguard:** Similarity scores are **suggestions only — NOT proof of ownership**. The AI **never** approves a claim automatically. Private identifying details, finder notes, messages, emails, and contact information are excluded from search results and AI requests.

> **Reference Credit:** The SigLIP 2 shared image-text embedding approach and multimodal search workflow were inspired by the public repository summary of [`shivam-de-bug/campus-lost-found`](https://github.com/shivam-de-bug/campus-lost-found). No source code was copied; all code in this project was implemented independently on top of our existing Streamlit + SQLite + RBAC architecture.

---

## Features

- **Student & Staff Portal**
  - **I lost an item:** name, public description, last-seen location, date, and a private identifying detail visible only to the reporter and admin.
  - **I found an item:** validated photo upload (JPEG/PNG/WEBP, max 5 MB, EXIF/GPS stripped, random UUID filename), name, description, general location, date, and optional note.
  - **Search Found Items (Text or Photo):** search available unclaimed items using a natural-language description, an uploaded photo (validated in memory, EXIF-stripped), or both. Results contain **only public item details** (no finder email, name, or notes) and clearly display whether they came from **Local SigLIP 2 AI**, **Live OpenAI**, or the **Offline Heuristic Fallback**.
  - **AI-Suggested Matches:** ranked matches for your lost reports with similarity score, confidence tier, engine badge, fallback reason (if applicable), and ownership disclaimer — or **“No likely matches.”**
  - **Claims & Tracking:** submit pending claims with private ownership proof; track report status, admin decision, reason, admin name, timestamp, and private pickup instructions once approved.
  - **Private Messaging:** scoped threads to the **item finder** (inquirer + finder + admin only) or **admin** (participant + admin only).
- **Admin Dashboard (admin role only)**
  - Review all lost reports, found reports, and pending claims side-by-side with photos and private proof details.
  - Approve or reject claims with mandatory decision reason, admin attribution, and UTC timestamp.
  - Send and update **private pickup instructions** visible only to the approved claimant and admin.
  - Mark approved items as **returned**, with database-level duplicate-approval and duplicate-return prevention.
  - Inspect the immutable **Audit Log** of all actions, searches, matching runs, and decisions.

---

## Three-Tier Matching Architecture (Transparent Provenance)

Every search and match run stores and displays its exact engine mode — **fallback results are never silently disguised as AI output**:

| Mode | Badge | API Key / Cost | Modality | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`local_siglip2`** | `LOCAL AI • google/siglip2-base-patch16-224` | None (100% free, local) | Text, Photo, Text+Photo | Default when `requirements-local-ai.txt` is installed. Caches L2-normalized embeddings in SQLite (`item_embeddings`). |
| **`openai_live`** | `LIVE OPENAI • gpt-4o-mini` | Optional `OPENAI_API_KEY` | Lost text + Found photos | Optional Responses API vision + strict JSON Schema Structured Outputs. |
| **`offline_demo`** | `OFFLINE FALLBACK • offline-heuristic-v1` | None (always available) | Text only | Deterministic keyword/color/location/date overlap. Photo-only search refuses to fake visual matching in fallback mode. |

---

## Machine Compatibility & Local AI Model Requirements

Tested on the current workspace machine:
- **OS:** Windows 11 (AMD64)
- **Python:** 3.14.10 (64-bit, standard GIL)
- **CPU:** 8 logical cores
- **RAM:** 17.0 GB total (~5.1 GB available)
- **Free Disk (C:):** ~172 GB free

### Installed & Verified Local Model: Quantized SigLIP 2 ONNX
- **Repository:** `onnx-community/siglip2-base-patch16-224-ONNX` (`onnx/vision_model_quantized.onnx` + `onnx/text_model_quantized.onnx` + `tokenizer.json`)
- **Runtime:** **Microsoft-signed ONNX Runtime `1.32.0`** (`CPUExecutionProvider`) + `tokenizers` + `huggingface_hub`
- **Total download size:** **~412 MB** (vision 94.6 MB, text 283.4 MB, tokenizer 34.4 MB) — **4× smaller** than PyTorch FP32 (~1.5 GB)!
- **GPU / CUDA:** **Not required** (runs locally on CPU in under 1 second per query once cached)
- **Paid API key / billing:** **Not required**

> **Windows 11 Application Control Note:** On this machine, Windows Application Control blocked PyTorch's native `_C.pyd` DLL (`DLL load failed while importing _C: An Application Control policy has blocked this file`). Rather than disabling Windows security policies, `src/local_ai.py` uses **Microsoft-signed ONNX Runtime** as the preferred backend — it loads cleanly, uses 4× less disk space, and runs fast on CPU.

### Measured Zero-Shot Accuracy on Original Sample Photos
Real local SigLIP 2 ONNX inference achieved **6/6 (100%) Top-1 accuracy** across all 6 sample campus photos:
- `"navy blue water bottle"` → `water_bottle.png` (cos `0.1311`, 2nd `0.0651`)
- `"black canvas backpack"` → `black_backpack.png` (cos `0.1008`, 2nd `0.0385`)
- `"white wireless earbuds case"` → `earbuds_case.png` (cos `0.0836`, 2nd `0.0736`)
- `"silver eyeglasses brown case"` → `glasses_case.png` (cos `0.1071`, 2nd `0.0628`)
- `"teal spiral notebook"` → `notebook_pen.png` (cos `0.1457`, 2nd `0.0546`)
- `"maroon lanyard keys"` → `keys_lanyard.png` (cos `0.0972`, 2nd `0.0405`)
- `"purple violin case"` (unrelated no-match test) → highest only `0.0487`

---

## Demo Accounts

The SQLite database (`data/lost_and_found.db`) is automatically initialized and seeded with these accounts, **6 fictional found items** with original sample photos (`assets/sample_photos/`), and **2 sample lost-item reports** (one strong match and one no-match demo):

| Role | Name | Email | Password |
| :--- | :--- | :--- | :--- |
| **Student** | Alex Rivera | `student@campus.edu` | `StudentPass123!` |
| **Student 2** | Maya Patel | `maya@campus.edu` | `MayaPass123!` |
| **Staff** | Prof. Jordan Lee | `staff@campus.edu` | `StaffPass123!` |
| **Admin** | Casey Morgan (Admin) | `admin@campus.edu` | `AdminPass123!` |

---

## Setup & Run Commands

### Windows (PowerShell)

```powershell
# 1. Go to project folder
cd C:\Users\USER\Desktop\ai_project1\campus-lost-and-found1

# 2. (If needed) create virtual environment and install core dependencies
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. (Optional — enables FREE real local SigLIP 2 ONNX AI matching, ~412 MB model weights)
.venv\Scripts\python.exe -m pip install -r requirements-local-ai.txt

# 4. Run the repeatable end-to-end demo script (uses an isolated temp DB)
.venv\Scripts\python.exe scripts\demo_walkthrough.py

# 5. Run the automated test suite (mocked unit tests + optional real inference test)
.venv\Scripts\python.exe -m pytest -v

# 6. Run ONLY the real local SigLIP 2 inference test (skips if model deps not installed)
.venv\Scripts\python.exe -m pytest tests/test_local_ai_real_inference.py -v

# 7. Launch the Streamlit app
.venv\Scripts\python.exe -m streamlit run app.py
```

Open **http://localhost:8501** in your browser. Press **Ctrl + C** in PowerShell to stop the server.

### Repeatable In-App Demo Flow
1. Sign in as **Student** (`student@campus.edu` / `StudentPass123!`) and submit a **Lost report** (or use *Navy Blue Water Bottle*).
2. Sign in as **Staff** (`staff@campus.edu` / `StaffPass123!`) and submit a **Found report** with a photo.
3. Back as **Student**, open **AI Matches & Claims**, run **Search Found Items (Text or Photo)** and **Run Matching**, verify the engine badge and disclaimer, and submit a **Pending Claim** with private proof.
4. Sign in as **Admin** (`admin@campus.edu` / `AdminPass123!`), open **Pending Claims**, review private proof side-by-side with the photo, and **Approve** (with pickup instructions) or **Reject** (with reason). Inspect the **Audit Log**.

---

## Optional OpenAI API Key (Not Required)

Only needed if you explicitly want to test OpenAI Responses API vision matching (`gpt-4o-mini`):
- Set `$env:OPENAI_API_KEY = "sk-your-key-here"`, **or**
- Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in your key.

**Never commit your API key.** Both `.env` and `.streamlit/secrets.toml` are in `.gitignore`.

---

## Troubleshooting

- **`.venv\Scripts\python.exe` not recognized:** You are likely in `C:\Users\USER` instead of the project folder. Run `cd C:\Users\USER\Desktop\ai_project1\campus-lost-and-found1` first.
- **`OFFLINE FALLBACK MODE` banner appears:** This is normal until you install `requirements-local-ai.txt` (or set an optional `OPENAI_API_KEY`). All reports, claims, messaging, RBAC, and heuristic text matching still work normally.
- **PyTorch / Python 3.14 wheel issues:** Official Windows `cp314` CPU wheels are recommended (`--index-url https://download.pytorch.org/whl/cpu`). If a CUDA/GPU wheel is missing on Python 3.14, stick to CPU mode or use a Python 3.12 venv.
- **First SigLIP 2 match feels slow:** The very first run downloads ~1.5 GB of weights and caches embeddings in SQLite (`item_embeddings`). Subsequent queries reuse cached embeddings and complete in under a second on CPU.
- **Hugging Face download blocked / offline campus Wi-Fi:** The app automatically detects the load error and falls back cleanly to `offline_demo` with an explicit amber warning.
- **Database backups:** Before schema changes, backups are stored in `data/backups/` (created before adding `item_embeddings` and fallback columns to `match_runs`).

---

## Project Structure

```text
campus-lost-and-found1/
├── app.py                              # Redesigned Streamlit UI (Auth, Member Portal, Admin Dashboard)
├── requirements.txt                    # Core dependencies (lightweight)
├── requirements-local-ai.txt           # Optional FREE local SigLIP 2 AI dependencies
├── data/
│   ├── lost_and_found.db               # SQLite database (users, items, claims, embeddings, audit)
│   └── backups/                        # Timestamped DB backups created before schema migrations
├── src/
│   ├── config.py                       # Paths, limits, disclaimers, model resolution
│   ├── db.py                           # SQLite schema, safe migrations, item_embeddings cache
│   ├── security.py                     # PBKDF2 hashing, upload & query photo validation, EXIF strip
│   ├── local_ai.py                     # Optional SigLIP 2 encoder, cosine similarity, SQLite cache
│   ├── matching.py                     # Local AI, optional OpenAI Responses API, explicit fallback
│   ├── services.py                     # Auth, reports, search, claims, RBAC, audit, messaging
│   └── seed.py                         # Idempotent demo seeding (4 users, 6 found, 2 lost)
├── scripts/
│   ├── demo_walkthrough.py             # Repeatable end-to-end demo script (isolated temp DB)
│   ├── generate_assets.py              # Regenerates sample photos & architecture diagram
│   └── generate_report.py              # Generates Campus_Lost_and_Found_Report.docx
├── tests/
│   ├── test_app_smoke.py               # Streamlit AppTest smoke checks (all roles)
│   ├── test_auth_and_uploads.py        # PBKDF2 & photo validation/EXIF tests
│   ├── test_matching.py                # OpenAI contract, privacy redaction, offline fallback tests
│   ├── test_local_ai_and_search.py     # MOCKED encoder, photo/text search, fallback, RBAC tests
│   ├── test_local_ai_real_inference.py # REAL SigLIP 2 inference test (skips if deps missing)
│   └── test_workflows_and_rbac.py      # End-to-end claims, duplicates, privacy, SQLi tests
├── Campus_Lost_and_Found_Report.docx   # Updated college submission report
└── README.md
```
