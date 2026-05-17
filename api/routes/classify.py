"""
api/routes/classify.py
──────────────────────
Routes for document classification.

Endpoints:
  POST /classify/text   — classify raw text
  POST /classify/file   — classify an uploaded file (PDF or .txt)
"""

import logging
from fastapi import APIRouter, Request, HTTPException, UploadFile, File

from api.models import ClassificationResult, TextRequest
from ml.preprocessor import extract_text_from_pdf

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/text", response_model=ClassificationResult)
async def classify_text(body: TextRequest, request: Request):
    """
    Classify a text document.

    The classifier must be trained before this works.
    Run notebooks/02_training.ipynb to train and save the model.
    """
    classifier = request.app.state.classifier

    if not classifier.is_trained:
        raise HTTPException(
            status_code=503,
            detail="Classifier not trained yet. Run the training notebook first.",
        )

    result = classifier.predict(body.text)
    return ClassificationResult(
        **result,
        text_length=len(body.text),
    )


@router.post("/file", response_model=ClassificationResult)
async def classify_file(request: Request, file: UploadFile = File(...)):
    """
    Upload and classify a PDF or plain text file.

    Accepts: .pdf, .txt, .md files up to 10MB.
    """
    MAX_SIZE = 10 * 1024 * 1024  # 10MB
    content = await file.read()

    if len(content) > MAX_SIZE:
        raise HTTPException(status_code=413, detail="File too large. Max 10MB.")

    # Extract text based on file type
    filename = file.filename or ""
    if filename.endswith(".pdf"):
        try:
            text = extract_text_from_pdf(content)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    elif filename.endswith((".txt", ".md")):
        text = content.decode("utf-8", errors="replace")
    else:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Use .pdf, .txt, or .md",
        )

    if len(text.strip()) < 20:
        raise HTTPException(status_code=400, detail="Extracted text is too short to classify.")

    classifier = request.app.state.classifier
    if not classifier.is_trained:
        raise HTTPException(status_code=503, detail="Classifier not trained yet.")

    result = classifier.predict(text)
    return ClassificationResult(**result, text_length=len(text))
