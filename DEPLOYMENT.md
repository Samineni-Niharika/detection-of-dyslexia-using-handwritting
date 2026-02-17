# 🚀 Deployment Guide for Dyslexia Detection System

This guide provides step-by-step instructions for deploying the dyslexia detection system in various environments.

---

## Table of Contents

1. [Pre-Deployment Checklist](#pre-deployment-checklist)
2. [Local Development Setup](#local-development-setup)
3. [Docker Containerization](#docker-containerization)
4. [Cloud Deployment](#cloud-deployment)
5. [API Server Setup](#api-server-setup)
6. [Production Best Practices](#production-best-practices)
7. [Monitoring & Logging](#monitoring--logging)
8. [Scaling & Performance](#scaling--performance)

---

## Pre-Deployment Checklist

Before deploying to production, ensure:

### Code Quality
- [ ] All code is well-documented and commented
- [ ] No hardcoded credentials or sensitive data
- [ ] All dependencies are listed in requirements.txt
- [ ] Code passes linting (PEP 8) and type checks
- [ ] Unit tests pass successfully
- [ ] Error handling is comprehensive

### Model Validation
- [ ] Model achieves target performance metrics
- [ ] Model is saved in standard format (.h5)
- [ ] Model performance is validated on held-out test set
- [ ] Cross-validation results are acceptable
- [ ] Model is robust to input variations

### Security
- [ ] Input validation is implemented
- [ ] File size limits are enforced
- [ ] CORS and CSRF protection configured
- [ ] API authentication is implemented
- [ ] Sensitive data is encrypted
- [ ] Regular security audits performed

### Documentation
- [ ] README.md is comprehensive
- [ ] API documentation is complete
- [ ] Configuration options are documented
- [ ] Troubleshooting guide is provided
- [ ] Deployment instructions are clear

### Data Handling
- [ ] Data privacy policy is in place
- [ ] User consent mechanism is implemented
- [ ] Data retention policy is established
- [ ] Data is securely stored and transmitted
- [ ] GDPR/HIPAA compliance verified

---

## Local Development Setup

### 1. Environment Preparation

```bash
# Clone repository
git clone <repository-url>
cd dyslexia_detection

# Create virtual environment
python -m venv venv

# Activate environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import tensorflow as tf; print(tf.__version__)"
```

### 2. Configuration Setup

```bash
# Create .env file for development
cat > .env << EOF
ENVIRONMENT=development
LOG_LEVEL=INFO
MODEL_PATH=models/best_dyslexia_model.h5
MAX_UPLOAD_SIZE_MB=10
DEBUG=True
EOF
```

### 3. Run Application Locally

```bash
# Test data generation
python src/generate_synthetic_data.py

# Run training pipeline
python main.py

# Launch web app
streamlit run app.py --logger.level=debug

# The app will be available at http://localhost:8501
```

### 4. Testing

```bash
# Run unit tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Test API endpoints
python -m pytest tests/test_api.py -v
```

---

## Docker Containerization

### 1. Create Dockerfile

```dockerfile
# Use official Python runtime
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    opencv-python-headless \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Expose port for Streamlit
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import streamlit.web.cli; print('healthy')" || exit 1

# Run Streamlit app
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--logger.level=info"]
```

### 2. Build Docker Image

```bash
# Build the image
docker build -t dyslexia-detection:latest .

# Tag for registry
docker tag dyslexia-detection:latest myregistry/dyslexia-detection:v1.0.0

# Verify image
docker images | grep dyslexia

# View image layers
docker history dyslexia-detection:latest
```

### 3. Run Docker Container Locally

```bash
# Run with port mapping
docker run -p 8501:8501 \
    -v $(pwd)/models:/app/models \
    -v $(pwd)/logs:/app/logs \
    dyslexia-detection:latest

# Run with environment variables
docker run -p 8501:8501 \
    -e ENVIRONMENT=production \
    -e LOG_LEVEL=WARNING \
    dyslexia-detection:latest

# Run in background
docker run -d -p 8501:8501 \
    --name dyslexia-app \
    dyslexia-detection:latest

# View logs
docker logs dyslexia-app
docker logs -f dyslexia-app  # Follow logs

# Stop container
docker stop dyslexia-app
docker rm dyslexia-app
```

### 4. Docker Compose (Multi-container Setup)

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  app:
    build: .
    container_name: dyslexia-app
    ports:
      - "8501:8501"
    environment:
      - ENVIRONMENT=production
      - LOG_LEVEL=INFO
    volumes:
      - ./models:/app/models:ro
      - ./logs:/app/logs
      - ./data:/app/data
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8501/_stcore/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  # Optional: Redis for caching
  redis:
    image: redis:7-alpine
    container_name: dyslexia-redis
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    restart: unless-stopped

volumes:
  redis_data:

networks:
  default:
    name: dyslexia-network
```

Run with Docker Compose:

```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f app

# Stop services
docker-compose down

# Remove volumes
docker-compose down -v
```

---

## Cloud Deployment

### 1. Azure Container Instances (ACI)

```bash
# Login to Azure
az login

# Create resource group
az group create --name dyslexia-rg --location eastus

# Create container image in registry
az acr build --registry <registry_name> \
    --image dyslexia:latest .

# Deploy to ACI
az container create \
    --resource-group dyslexia-rg \
    --name dyslexia-app \
    --image <registry_name>.azurecr.io/dyslexia:latest \
    --ports 8501 \
    --cpu 2 --memory 4 \
    --registry-login-server <registry_name>.azurecr.io \
    --registry-username <username> \
    --registry-password <password>

# Get container logs
az container logs --resource-group dyslexia-rg --name dyslexia-app

# View URL
az container show --resource-group dyslexia-rg --name dyslexia-app \
    --query ipAddress.fqdn
```

### 2. AWS (Elastic Container Service)

```bash
# Create ECR repository
aws ecr create-repository --repository-name dyslexia-detection

# Build and push image
docker build -t dyslexia-detection:latest .
docker tag dyslexia-detection:latest \
    <account_id>.dkr.ecr.<region>.amazonaws.com/dyslexia-detection:latest

aws ecr get-login-password --region <region> | \
    docker login --username AWS --password-stdin \
    <account_id>.dkr.ecr.<region>.amazonaws.com

docker push <account_id>.dkr.ecr.<region>.amazonaws.com/dyslexia-detection:latest

# Create ECS task definition
aws ecs register-task-definition \
    --cli-input-json file://task-definition.json

# Create ECS service
aws ecs create-service \
    --cluster dyslexia-cluster \
    --service-name dyslexia-service \
    --task-definition dyslexia:1 \
    --desired-count 1
```

### 3. Google Cloud (Cloud Run)

```bash
# Set project
gcloud config set project PROJECT_ID

# Build and push
gcloud builds submit --tag gcr.io/PROJECT_ID/dyslexia

# Deploy
gcloud run deploy dyslexia \
    --image gcr.io/PROJECT_ID/dyslexia \
    --platform managed \
    --region us-central1 \
    --memory 4Gi \
    --cpu 2 \
    --allow-unauthenticated

# View logs
gcloud run logs read dyslexia --limit 50
```

### 4. Heroku

```bash
# Login to Heroku
heroku login

# Create app
heroku create dyslexia-detection-app

# Create Procfile
echo "web: streamlit run app.py --server.port=\$PORT --server.address=0.0.0.0" > Procfile

# Deploy
git push heroku main

# View logs
heroku logs --tail

# Scale dynos
heroku ps:scale web=2
```

---

## API Server Setup

Create a FastAPI server for more advanced use cases:

```python
# api_server.py
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image
import logging
import os
import sys

sys.path.insert(0, './src')
from predict import DyslexiaPredictor
from data_preprocessing import ImagePreprocessor

app = FastAPI(title="Dyslexia Detection API", version="1.0.0")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor
predictor = DyslexiaPredictor(model_path='models/best_dyslexia_model.h5')
preprocessor = ImagePreprocessor()

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Dyslexia Detection API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "info": "/info"
        }
    }

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "model_loaded": predictor.model is not None}

@app.get("/info")
async def info():
    """Model information endpoint."""
    return {
        "model": "CNN for Dyslexia Detection",
        "input_shape": (224, 224, 3),
        "output": "Binary classification (Dyslexic/Non-Dyslexic)",
        "threshold": 0.5
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict dyslexia from uploaded image."""
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Convert to numpy array
        image_np = np.array(image)
        
        # Preprocess
        image_np = preprocessor.resize_image(image_np)
        image_np = preprocessor.normalize_image(image_np)
        
        # Predict
        result = predictor.predict_from_array(image_np)
        result['filename'] = file.filename
        
        return JSONResponse(content=result)
    
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": str(e)}
        )

@app.post("/predict-batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """Batch prediction endpoint."""
    results = []
    for file in files:
        try:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents))
            image_np = np.array(image)
            image_np = preprocessor.resize_image(image_np)
            image_np = preprocessor.normalize_image(image_np)
            result = predictor.predict_from_array(image_np)
            result['filename'] = file.filename
            results.append(result)
        except Exception as e:
            results.append({
                'filename': file.filename,
                'error': str(e)
            })
    
    return {"predictions": results, "count": len(results)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

Run API server:

```bash
# Install FastAPI and Uvicorn
pip install fastapi uvicorn python-multipart

# Run server
python api_server.py

# API will be available at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

---

## Production Best Practices

### 1. Environment Configuration

```python
# config_prod.py
import os
from dotenv import load_dotenv

load_dotenv()

ENVIRONMENT = os.getenv('ENVIRONMENT', 'production')
DEBUG = os.getenv('DEBUG', 'False') == 'True'
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
MODEL_PATH = os.getenv('MODEL_PATH', 'models/best_dyslexia_model.h5')
MAX_UPLOAD_SIZE = int(os.getenv('MAX_UPLOAD_SIZE_MB', 10)) * 1024 * 1024
```

### 2. Error Handling

```python
# error_handler.py
class DyslexiaDetectionError(Exception):
    """Base exception for dyslexia detection."""
    pass

class ModelError(DyslexiaDetectionError):
    """Model-related errors."""
    pass

class DataError(DyslexiaDetectionError):
    """Data-related errors."""
    pass

def handle_exception(exc_type, exc_value, exc_traceback):
    """Global exception handler."""
    logger.error(
        "Uncaught exception",
        exc_info=(exc_type, exc_value, exc_traceback)
    )
```

### 3. Logging Configuration

```python
# logging_config.py
import logging
import logging.handlers
from pythonjsonlogger import jsonlogger

def setup_logging(log_level=logging.INFO):
    """Configure logging for production."""
    
    # Create logger
    logger = logging.getLogger()
    logger.setLevel(log_level)
    
    # File handler with rotation
    file_handler = logging.handlers.RotatingFileHandler(
        'logs/app.log',
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=10
    )
    
    # JSON formatter for structured logging
    formatter = jsonlogger.JsonFormatter()
    file_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    ))
    logger.addHandler(console_handler)
    
    return logger
```

### 4. Performance Optimization

```python
# Model optimization techniques

# 1. Model Quantization
from tensorflow.lite.python import lite

def quantize_model(model_path):
    """Convert model to quantized format."""
    converter = lite.TFLiteConverter.from_saved_model(model_path)
    converter.optimizations = [lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    with open('model_quantized.tflite', 'wb') as f:
        f.write(tflite_model)

# 2. Model Caching
from functools import lru_cache

@lru_cache(maxsize=1)
def load_model():
    """Load and cache model."""
    return tf.keras.models.load_model('models/best_model.h5')

# 3. Batch Processing for throughput
async def process_batch(images_list):
    """Process multiple images in batch."""
    model = load_model()
    predictions = model.predict(np.array(images_list), batch_size=32)
    return predictions
```

---

## Monitoring & Logging

### 1. Application Performance Monitoring

```python
# monitoring.py
import time
from prometheus_client import Counter, Histogram, generate_latest

# Metrics
prediction_counter = Counter(
    'predictions_total',
    'Total predictions made',
    ['result']
)

prediction_duration = Histogram(
    'prediction_duration_seconds',
    'Prediction latency'
)

@prediction_duration.time()
def predict(image):
    """Predict with latency tracking."""
    result = predictor.predict_from_array(image)
    prediction_counter.labels(result['class_name']).inc()
    return result

@app.get('/metrics')
def metrics():
    """Export Prometheus metrics."""
    return Response(generate_latest(), media_type='text/plain')
```

### 2. Error Tracking

```bash
# Setup Sentry for error tracking
pip install sentry-sdk

# Initialize in app
import sentry_sdk

sentry_sdk.init(
    dsn="https://<key>@<organization>.ingest.sentry.io/<project>",
    traces_sample_rate=1.0,
    environment="production"
)
```

### 3. Log Aggregation

```bash
# Configure with Elasticsearch + Logstash + Kibana (ELK Stack)
# Or use cloud services: Datadog, New Relic, CloudWatch
```

---

## Scaling & Performance

### Load Testing

```bash
# Install locust
pip install locust

# Create locustfile.py and run
locust -f locustfile.py --host=http://localhost:8501 --users 100 --spawn-rate 10
```

### Caching Strategy

```python
# Implement caching for frequently accessed predictions
from redis import Redis

redis_client = Redis(host='localhost', port=6379, db=0)

def get_or_predict(image_hash):
    """Get cached prediction or compute new one."""
    cached = redis_client.get(image_hash)
    if cached:
        return json.loads(cached)
    
    result = predictor.predict_from_array(image)
    redis_client.setex(image_hash, 3600, json.dumps(result))
    return result
```

### Horizontal Scaling

```bash
# Using Kubernetes
kubectl create deployment dyslexia --image=dyslexia:latest
kubectl scale deployment dyslexia --replicas=3
kubectl autoscale deployment dyslexia --min=2 --max=10 --cpu-percent=80
```

---

## Troubleshooting Deployment

### Issue: Model file too large
```bash
# Solution: Quantize the model
python -c "from src.model import quantize_model; quantize_model('models/best_model.h5')"
```

### Issue: High memory usage
```bash
# Solution: Use model server with reduced precision
# Use ONNX Runtime or TensorFlow Serving
```

### Issue: Slow predictions
```bash
# Solution: Implement caching and batch processing
# Use GPU acceleration
# Optimize image preprocessing
```

---

## Security Hardening

1. **Input Validation**
   - Validate file types
   - Check file sizes
   - Scan for malware

2. **API Security**
   - Implement rate limiting
   - Use API keys/tokens
   - Enable HTTPS only
   - Implement API versioning

3. **Data Protection**
   - Encrypt data in transit (TLS)
   - Encrypt data at rest
   - Implement access controls
   - Regular backups

4. **Infrastructure Security**
   - Firewall configuration
   - Network segmentation
   - Regular security patches
   - Intrusion detection

---

## Conclusion

This deployment guide covers various deployment scenarios. Choose the approach that best fits your requirements and infrastructure.

For production systems, always perform:
- ✓ Security audits
- ✓ Performance testing
- ✓ Load testing
- ✓ Disaster recovery planning
- ✓ Compliance verification

Good luck with your deployment! 🚀
