"""
FastAPI Server for FloraScan AI
Provides REST API endpoints for plant health analysis
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import uvicorn
import shutil
from pathlib import Path
import tempfile
import json

from config import API_HOST, API_PORT
from inference import PlantAnalyzer


# Initialize FastAPI app
app = FastAPI(
    title="FloraScan AI API",
    description="Universal Plant Health Analysis API",
    version="1.0.0"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global analyzer instance
analyzer = None


class AnalysisResponse(BaseModel):
    """Response model for analysis endpoint"""
    success: bool
    plant_info: dict
    classification: dict
    detection: dict
    segmentation: dict
    severity: dict
    risk: dict
    visible_parts: list
    suitable_for_analysis: bool
    recommendations: list


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global analyzer
    print("Starting FloraScan AI API...")
    analyzer = PlantAnalyzer()
    print("API ready!")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "FloraScan AI API",
        "version": "1.0.0",
        "status": "ready",
        "endpoints": {
            "/health": "Check API health",
            "/analyze": "Upload and analyze plant image",
            "/analyze/batch": "Analyze multiple images"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": {
            "efficientnet": analyzer.efficientnet is not None if analyzer else False,
            "yolo": analyzer.yolo is not None if analyzer else False,
            "unet": analyzer.unet is not None if analyzer else False,
            "severity": analyzer.severity_model is not None if analyzer else False,
            "risk": analyzer.risk_model is not None if analyzer else False,
        }
    }


@app.post("/analyze")
async def analyze_plant(file: UploadFile = File(...)):
    """
    Analyze a plant image and return comprehensive health report

    Returns:
        - Plant species identification
        - Disease detection
        - Severity assessment
        - Risk prediction
        - Treatment recommendations
    """
    if not analyzer:
        raise HTTPException(status_code=503, detail="Models not loaded")

    # Save uploaded file temporarily
    temp_dir = Path(tempfile.gettempdir()) / "florasan_uploads"
    temp_dir.mkdir(exist_ok=True)

    temp_path = temp_dir / file.filename
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Run analysis
        result = analyzer.analyze(str(temp_path))

        return JSONResponse(content=result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    finally:
        # Clean up temp file
        if temp_path.exists():
            temp_path.unlink()


@app.post("/analyze/batch")
async def analyze_batch(files: list[UploadFile] = File(...)):
    """
    Analyze multiple plant images

    Returns an array of analysis results, one per image
    """
    if not analyzer:
        raise HTTPException(status_code=503, detail="Models not loaded")

    temp_dir = Path(tempfile.gettempdir()) / "florasan_uploads"
    temp_dir.mkdir(exist_ok=True)

    results = []
    temp_paths = []

    try:
        for file in files:
            temp_path = temp_dir / file.filename
            temp_paths.append(temp_path)

            with open(temp_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            result = analyzer.analyze(str(temp_path))
            results.append(result)

        return JSONResponse(content={"results": results})

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch analysis failed: {str(e)}")

    finally:
        # Clean up temp files
        for path in temp_paths:
            if path.exists():
                path.unlink()


@app.get("/plant-categories")
async def get_plant_categories():
    """Get list of supported plant categories"""
    from config import PLANT_CATEGORIES, PLANT_SPECIES
    return {
        "categories": list(set(PLANT_CATEGORIES.values())),
        "species": PLANT_SPECIES
    }


@app.get("/model-info")
async def get_model_info():
    """Get information about loaded models"""
    from config import (
        EfficientNetConfig, YOLOConfig, UNetConfig,
        RandomForestConfig, XGBoostConfig
    )

    return {
        "efficientnet": {
            "model": EfficientNetConfig.MODEL_NAME,
            "image_size": EfficientNetConfig.IMAGE_SIZE,
            "batch_size": EfficientNetConfig.BATCH_SIZE
        },
        "yolo": {
            "model": YOLOConfig.MODEL_NAME,
            "image_size": YOLOConfig.IMAGE_SIZE,
            "batch_size": YOLOConfig.BATCH_SIZE
        },
        "unet": {
            "encoder": UNetConfig.ENCODER,
            "image_size": UNetConfig.IMAGE_SIZE,
            "num_classes": UNetConfig.NUM_CLASSES
        },
        "random_forest": {
            "n_estimators": RandomForestConfig.N_ESTIMATORS,
            "max_depth": RandomForestConfig.MAX_DEPTH
        },
        "xgboost": {
            "n_estimators": XGBoostConfig.N_ESTIMATORS,
            "max_depth": XGBoostConfig.MAX_DEPTH,
            "learning_rate": XGBoostConfig.LEARNING_RATE
        }
    }


if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
        log_level="info"
    )
