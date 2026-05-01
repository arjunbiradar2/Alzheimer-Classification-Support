# Alzheimer Classification Support System

A Django-based web application that uses AI/ML to assist in the classification of brain scans for Alzheimer's disease detection. This system provides healthcare professionals with an easy-to-use interface for uploading brain scan images and receiving AI-powered predictions.

## Features

### 🧠 AI-Powered Classification
- Upload brain scan images (PNG, JPG, JPEG)
- Real-time classification using TensorFlow/Keras model
- Confidence scores and prediction results
- Support for multiple classification classes

### 💬 Medical Assistant Chat
- Integrated AI chat assistant for medical guidance
- Contextual responses based on classification results
- Quick response buttons for common questions
- Fallback responses when API is not configured

### 📊 Dashboard
- Professional dashboard interface
- System status monitoring
- Model performance metrics
- Real-time statistics display

### 🔧 System Monitoring
- Model status checks
- TensorFlow version monitoring
- File system validation
- Classification labels verification

## Technology Stack

- **Backend**: Django 6.0
- **AI/ML**: TensorFlow 2.x, Keras
- **Frontend**: HTML5, Tailwind CSS, JavaScript
- **Database**: SQLite (development)
- **Chat API**: Groq API (optional)

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Arshad-Aly/Alzheimer-Classification-Support.git
   cd Alzheimer-Classification-Support
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Activate virtual environment**
   - Windows:
     ```bash
     .\venv\Scripts\Activate.ps1
     ```
   - Linux/Mac:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Run migrations**
   ```bash
   python manage.py migrate
   ```

6. **Start the development server**
   ```bash
   python manage.py runserver
   ```

7. **Access the dashboard**
   - Open your browser and go to `http://127.0.0.1:8000/`

## Configuration

### Model Setup
- Place your trained TensorFlow SavedModel in the `Model/` directory
- Ensure the model file is named `model.savedmodel`
- Update `Model/labels.txt` with your classification labels (one per line)

### Chat API Configuration (Optional)
- Set the `GROQ_API_KEY` environment variable for AI chat functionality
- If not configured, the system will use fallback responses

### Environment Variables
```bash
# For chat functionality
GROQ_API_KEY=your_groq_api_key_here

# Django settings
DJANGO_SETTINGS_MODULE=alzheimerPrediction.settings
```

## Usage

### Dashboard Overview
The main dashboard provides:
- **Statistics Cards**: Model status, accuracy, class count, TensorFlow version
- **Image Analysis**: Upload and analyze brain scan images
- **Medical Chat**: Get guidance on results and medical questions
- **System Status**: Detailed information about model and system components

### Image Classification
1. Click "Upload Brain Scan" or drag and drop an image
2. Wait for the image to process
3. View prediction results with confidence scores
4. Use the medical chat for interpretation guidance

### Medical Chat
- Ask questions about your results
- Get guidance on next steps
- Learn about Alzheimer's disease and dementia
- Access quick response buttons for common queries

## API Endpoints

- `GET /` - Main dashboard
- `POST /predict-image/` - Image classification
- `GET /model-status/` - Model status information
- `POST /medical-chat/` - Medical assistant chat
- `GET /quick-responses/` - Quick response options

## Project Structure

```
Alzheimer-Classification-Support/
├── alzheimerPrediction/          # Main Django project
│   ├── settings.py              # Django settings
│   ├── urls.py                  # Main URL configuration
│   └── wsgi.py                  # WSGI configuration
├── base/                        # Main Django app
│   ├── models.py                # Database models
│   ├── views.py                 # View functions
│   ├── urls.py                  # App URL configuration
│   └── templates/base/          # HTML templates
│       ├── dashboard.html       # Main dashboard
│       └── simple_test.html     # Alternative interface
├── Model/                       # AI model files
│   ├── model.savedmodel/        # TensorFlow SavedModel
│   └── labels.txt               # Classification labels
├── temp/                        # Temporary file storage
├── static/                      # Static files (CSS, JS, images)
├── db.sqlite3                   # SQLite database
├── manage.py                    # Django management script
└── README.md                    # This file
```

## Medical Disclaimers

⚠️ **Important Medical Disclaimers**

- This system is **NOT** a substitute for professional medical diagnosis
- Results should always be reviewed by qualified healthcare professionals
- The AI model provides assistance only and may not be 100% accurate
- Regular medical check-ups and clinical evaluations are essential
- Early detection through proper medical channels is crucial for treatment

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is for educational and research purposes only. Please consult with medical professionals for any healthcare-related decisions.

## Support

For technical issues or questions:
- Check the system status in the dashboard
- Review Django logs for errors
- Ensure all dependencies are properly installed
- Verify model files are in the correct location

## Future Enhancements

- [ ] User authentication and patient management
- [ ] Prediction history and analytics
- [ ] Batch processing capabilities
- [ ] Integration with medical imaging systems
- [ ] Multi-language support
- [ ] Advanced reporting features</content>
<parameter name="filePath">c:\Users\BIRADAR ARJUN\Alzheimer-Classification-Support\README.md
