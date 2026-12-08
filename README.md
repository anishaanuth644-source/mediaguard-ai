# MediaGuard AI – Intelligent Digital Media Manipulation Detection Portal

A Python Flask + OpenCV + Pillow web portal for detecting digital image manipulation using multi-signal forensics:
- **Error Level Analysis (ELA)** (`Q=90` re-compression residual & block dispersion)
- **Spatial Noise Consistency** (edge-suppressed Gaussian noise patch variance)
- **Edge & 2D-FFT Frequency Analysis** (Laplacian gradient spikes & high-frequency energy ratio)
- **EXIF Metadata Forensics** (editing software signatures & stripped header checks)

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Deploy Publicly from Git (Render / PaaS)

1. Push this repository to GitHub (`main` branch).
2. Create a free **Web Service** on [Render](https://render.com) connected to your GitHub repository (or use the included `render.yaml` Blueprint).
3. Render automatically builds using `requirements.txt` and starts the server with `gunicorn` via `Procfile` / `render.yaml`, giving you a public HTTPS URL anyone can open.
