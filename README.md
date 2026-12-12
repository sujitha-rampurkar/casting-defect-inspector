# Casting Defect Inspector

A Streamlit web app that classifies a photo of a metal casting as **Defective** or **OK** using the trained MobileNet model.

## Folder contents
- `app.py`: the application
- `model_mobilenet.keras`: the trained MobileNet model
- `requirements.txt`: Python packages
- `run_app.bat`: double-click launcher for Windows
- `.streamlit/config.toml`: theme and settings

## Run it
**Windows (easiest):** double-click `run_app.bat`.

**Or from a terminal inside this folder:**
```
pip install -r requirements.txt
streamlit run app.py
```
The app opens in your browser at http://localhost:8501. Upload one or more JPG/PNG casting images.

## Using the app
- **One image:** a large Defective / OK result card, a probability bar, the confidence and the inference time.
- **Several images:** summary counts, a gallery with a badge on each image, and a results table you can download as CSV.
- **Decision threshold (sidebar):** default 0.50, the setting the model was evaluated with. Lower values catch more defects but raise more false alarms.

## Notes
- The model was saved with Keras 3, so TensorFlow 2.16 or newer is required.
- If `model_mobilenet.keras` is missing, the app lets you upload it from the page.
- Images are resized with TensorFlow (the same way as in training), because the model is sensitive to how an image is resampled.
- The model was trained on top-view photos of submersible pump impellers. It is a research prototype and may not work on other kinds of parts.
