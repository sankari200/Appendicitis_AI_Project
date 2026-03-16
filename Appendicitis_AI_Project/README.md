# 🏥 Appendicitis AI Detection System

A comprehensive AI-powered system for detecting appendicitis from CT scan images using deep learning. This project includes a CNN classifier, GAN-based data augmentation, and a web-based deployment interface.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Training](#model-training)
- [Deployment](#deployment)
- [API Documentation](#api-documentation)
- [Contributing](#contributing)
- [License](#license)

## ✨ Features

- **Deep Learning Model**: CNN-based classifier for appendicitis detection
- **Data Augmentation**: GAN-based synthetic data generation
- **Web Interface**: User-friendly Flask web application
- **Medical Image Support**: DICOM, NIFTI, and standard image formats
- **Explainability**: Grad-CAM visualization for model interpretability
- **REST API**: Programmatic access to the detection system
- **Batch Processing**: Process multiple images simultaneously
- **User Authentication**: Secure user management system

## 📁 Project Structure

```
Appendicitis_AI_Project/
├── classifier/          # Model training and evaluation
│   ├── model.py         # CNN architecture
│   ├── train_classifier.py
│   ├── evaluate.py
│   └── loss_functions.py
├── gan/                 # GAN for data augmentation
│   ├── generator.py
│   ├── discriminator.py
│   └── train_gan.py
├── preprocessing/       # Medical image preprocessing
│   ├── dicom_to_nifti.py
│   ├── hu_windowing.py
│   └── roi_extraction.py
├── deployment/         # Web application
│   ├── app.py          # Flask application
│   ├── inference.py    # Model inference
│   ├── templates/      # HTML templates
│   └── static/         # CSS and static files
├── explainability/    # Model interpretability
│   └── grad_cam.py
├── utils/              # Utility functions
│   ├── config.py
│   ├── dataloader.py
│   └── logger.py
└── dataset/            # Training data
    └── processed/
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training)
- 8GB+ RAM

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd Appendicitis_AI_Project
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On Linux/Mac
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Setup Environment Variables

Create a `.env` file in the root directory:

```env
FLASK_SECRET_KEY=your-secret-key-here
DATABASE_URL=sqlite:///appendicitis_ai.db
MODEL_PATH=models/appendicitis_cnn.pth
DEBUG=True
```

## 📖 Usage

### Quick Start

1. **Train the Model** (if not already trained):
   ```bash
   python classifier/train_classifier.py
   ```

2. **Start the Web Application**:
   ```bash
   cd deployment
   python app.py
   ```

3. **Access the Application**:
   Open your browser and navigate to `http://localhost:5000`

### Using the Main Menu

Run the main script for an interactive menu:

```bash
python main.py
```

Options:
1. Train GAN
2. Generate GAN Samples
3. Train Classifier
4. Evaluate Classifier
5. Run Web App

## 🎯 Model Training

### Training the Classifier

```bash
cd classifier
python train_classifier.py
```

Configuration can be modified in `utils/config.py`:
- Batch size: 32
- Epochs: 20
- Learning rate: 1e-4
- Image size: 128x128

### Training the GAN

```bash
cd gan
python train_gan.py
```

GAN configuration is in `gan/gan_config.yaml`.

### Evaluating the Model

```bash
cd classifier
python evaluate.py
```

## 🌐 Deployment

### Local Deployment

1. **Using Flask Development Server**:
   ```bash
   cd deployment
   python app.py
   ```

2. **Using Docker** (recommended for production):
   ```bash
   docker build -t appendicitis-ai .
   docker run -p 5000:5000 appendicitis-ai
   ```

### Production Deployment

For production, use a WSGI server like Gunicorn:

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 deployment.app:app
```

## 🔌 API Documentation

### REST API Endpoints

#### 1. Predict Single Image

**POST** `/api/predict`

Request:
```json
{
  "image_path": "path/to/image.png"
}
```

Response:
```json
{
  "diagnosis": "APPENDICITIS DETECTED",
  "status": "Positive",
  "confidence": 94.5,
  "risk_score": 5,
  "features": ["Low intensity", "High texture response"]
}
```

#### 2. Batch Prediction

**POST** `/api/batch_predict`

Request:
```json
{
  "image_paths": ["path1.png", "path2.png", "path3.png"]
}
```

#### 3. Get Model Info

**GET** `/api/model/info`

Response:
```json
{
  "model_version": "1.0.0",
  "architecture": "ResNet18",
  "accuracy": 0.92,
  "trained_date": "2024-01-15"
}
```

## 🔒 Authentication

The application includes user authentication:

1. **Sign Up**: Create a new account at `/signup`
2. **Login**: Access the dashboard at `/`
3. **Dashboard**: Upload and analyze CT scans

## 📊 Model Performance

- **Accuracy**: ~92%
- **Sensitivity**: ~89%
- **Specificity**: ~94%
- **F1-Score**: ~0.91

*Note: Performance metrics may vary based on dataset and training configuration.*

## 🛠️ Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black .
flake8 .
```

## ⚠️ Disclaimer

**IMPORTANT**: This AI system is for research and educational purposes only. It should NOT be used as a substitute for professional medical diagnosis, treatment, or advice. Always consult qualified healthcare professionals for medical decisions.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or support, please open an issue on the repository.

---

**Built with ❤️ for medical AI research**
