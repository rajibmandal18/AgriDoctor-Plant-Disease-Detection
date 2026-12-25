# AgriDoctor Streamlit application

## Files required
Keep these three files in the same folder:
- `app.py`
- `agri_doctor_model.keras` (downloaded from Colab)
- `class_names.json` (downloaded from Colab)

## Local setup on Windows

1. Install Python 3.11 (recommended for compatibility).
2. Open PowerShell in this folder.
3. Create a virtual environment:

```powershell
py -3.11 -m venv .venv
```

4. Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

5. Install packages:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

6. Start the app:

```powershell
python -m streamlit run app.py
```

Streamlit will show a local URL, usually http://localhost:8501.

## Deployment

For Streamlit Community Cloud:
- Upload this folder's files to a GitHub repository.
- Include `app.py`, `requirements.txt`, and `class_names.json`.
- Include `agri_doctor_model.keras` only if the repository can safely accommodate its file size. GitHub rejects regular files over 100 MB. For larger models, use an appropriate model-hosting service or Git LFS and update the app's model-loading path.
- Deploy the repository's `app.py` through Streamlit Community Cloud.

## Notes
- The app uses MobileNetV2 preprocessing: RGB, resize to 224x224, then `preprocess_input`.
- The class names must remain in exactly the same order used during model training.
- Softmax scores are not calibrated probabilities or guarantees of correctness.
- This is an educational prototype, not a substitute for local agricultural diagnosis.
