# Face Mask Detection

A deep learning project for detecting whether a person is wearing a face mask in an image. The project includes a CNN model trained on the [Face Mask 12K Images Dataset](https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset) and multiple interfaces for inference: Gradio, Streamlit, and FastAPI.

## Features

- **CNN-based classification** - Classifies images as `Mask` / `No Mask` (or `WithMask` / `WithoutMask` depending on the app).
- **Multiple app interfaces**:
  - **Gradio** (`app.py`) - Simple web UI for uploading an image and getting a prediction.
  - **Streamlit** (`app_streamlit.py`) - Streamlit UI for local image upload and prediction.
  - **Streamlit + FastAPI client** (`stream.py`) - Streamlit frontend that sends images to a FastAPI backend.
  - **FastAPI API** (`api.py`, `app_fastapi.py`) - REST endpoints for programmatic predictions.
- **Training notebooks** - `lab.ipynb` and `grad.ipynb` contain dataset preparation, augmentation, model training, and evaluation.

## Project Structure

```text
.
├── app.py                  # Gradio app
├── api.py                  # FastAPI API (richer response with scores)
├── app_fastapi.py          # FastAPI API (simple response)
├── app_streamlit.py        # Streamlit app (direct model inference)
├── stream.py               # Streamlit client for FastAPI backend
├── lab.ipynb               # Training/experimentation notebook
├── grad.ipynb              # Training/experimentation notebook
├── requirements.txt        # Python dependencies
├── face_detect_model.h5    # Trained Keras model (used by app.py/api.py)
├── face_mask_model.h5      # Trained Keras model (used by Streamlit/FastAPI variants)
└── best_mask_model.h5      # Trained Keras model checkpoint/best model
```

## Model

- **Framework**: TensorFlow / Keras
- **Input size**: 128x128 RGB images
- **Task**: Binary face mask classification
- **Output**: Mask / No Mask prediction with confidence score

The notebooks include image preprocessing, data augmentation, CNN training, and evaluation. The evaluation reported in the training notebook reached ~99% test accuracy on the dataset split used during experimentation.

> Note: Different app files load different model filenames and class-label mappings. Make sure the model file expected by the app you run is present in the project root.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/face-mask-detection.git
cd face-mask-detection
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Apps

### Gradio

```bash
python app.py
```

Launches a Gradio interface for image upload and prediction.

### Streamlit (direct inference)

```bash
streamlit run app_streamlit.py
```

### FastAPI

```bash
uvicorn api:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

- `GET /` - Health/message endpoint
- `POST /predict` - Upload an image file and get a prediction

Example request using `curl`:

```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@path/to/image.jpg"
```

### Streamlit + FastAPI client

Start the FastAPI backend first:

```bash
uvicorn api:app --reload
```

Then in another terminal:

```bash
streamlit run stream.py
```

## Dataset

The training notebooks use the [Face Mask 12K Images Dataset](https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset). The dataset and generated local data folders are excluded from version control.

If you want to retrain, download the dataset from Kaggle and update the dataset paths in the notebooks as needed.

## Notes

- `kaggle*.json`, datasets, virtual environments, caches, and generated artifacts are ignored by `.gitignore`.
- Some scripts contain local Windows paths from the original training environment; update them to your local paths before running notebooks.
- The included apps use slightly different model/class conventions. Review the app you plan to run and confirm its expected model file and labels.

## License

This repository does not currently include a license file. Add one if you plan to distribute the project publicly.
