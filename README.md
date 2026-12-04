# LeafCheck

Plant-disease image classifier.

Status: in progress

## Local API Server

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e . --no-deps
uvicorn --factory leafcheck.api:create_app --port 8000
```

