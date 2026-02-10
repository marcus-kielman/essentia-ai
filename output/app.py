from flask import Flask, request, jsonify, Response, stream_with_context
import os
import uuid
import tempfile
from werkzeug.utils import secure_filename
from typing import Dict, List, Any
import logging
import zipfile
import shutil
from audio_analysis import generate_fingerprint
from validate_db import validate_database, ValidationResult
from comparison_module import find_top_five_matches
from llm_integration import generate_report
import json
import re
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024 * 1024 # 10GB limit
load_dotenv()

# Allowed audio formats
ALLOWED_EXTENSIONS = {'mp3', 'wav', 'aiff', 'flac'}
# In-memory storage
uploaded_fingerprints = {}  # {track_id: fingerprint}
reference_database = {}  # Loaded reference fingerprints

app_state = {
    'database': None,        # Reference database
    'llm_config': None       # LLM configuration
}

llm_config = {
    "provider": "gpt-4-turbo",
    "api_key": os.getenv("OPENAI_API_KEY")
}

def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def validate_openai_key(api_key):
    """
    Validate OpenAI API key format.
    
    OpenAI keys start with 'sk-' followed by alphanumeric characters.
    Basic format validation only - does not verify key is active.
    
    Args:
        api_key (str): API key to validate
        
    Returns:
        bool: True if format is valid
    """
    if not isinstance(api_key, str):
        return False
    
    # OpenAI keys: sk-... (legacy) or sk-proj-... (project keys)
    pattern = r'^sk-(proj-)?[A-Za-z0-9_-]{20,}$'
    return bool(re.match(pattern, api_key))

@app.route('/', methods=['GET'])
def api_docs():
    """API documentation and usage guide."""
    return jsonify({
        "name": "Audio Analysis API",
        "version": "1.0.0",
        "description": "Flask API for audio fingerprint extraction and analysis",
        "endpoints": {
            "GET /": {
                "description": "API documentation (this page)",
                "example": "curl http://localhost:5000/"
            },
            "GET /health": {
                "description": "Health check and system status",
                "example": "curl http://localhost:5000/health"
            },
            "GET /validate-database": {
                "description": "Validate fingerprint database",
                "example": "curl http://localhost:8086/validate-database"
            },
            "POST /upload": {
                "description": "Upload a single audio file for fingerprint extraction",
                "accepts": "multipart/form-data with 'file' field",
                "supported_formats": ["mp3", "wav", "aiff", "flac"],
                "max_file_size": "500MB",
                "example": "curl -X POST -F 'file=@track.mp3' http://localhost:5000/upload"
            },
            "POST /upload/batch": {
                "description": "Upload a ZIP file containing multiple audio tracks",
                "accepts": "multipart/form-data with 'file' field (.zip)",
                "supported_formats": "['mp3', 'wav', 'aiff', 'flac']" + " (inside ZIP)",
                "max_file_size": "10GB",
                "example": "curl -X POST -F 'file=@tracks.zip' http://localhost:5000/upload/batch"
            },
            "POST /set-database": {
                "description": "Load pre-computed fingerprints database from JSON file",
                "accepts": "application/json (optional body)",
                "request": {"source": "local (optional)", "path": "/workspace/fingerprints.json (optional)"},
                "defaults": {"source": "local", "path": "/workspace/fingerprints.json"},
                "examples": [
                    "curl -X POST http://localhost:5000/set-database",
                    "curl -X POST -H 'Content-Type: application/json' -d '{}' http://localhost:5000/set-database",
                    "curl -X POST -H 'Content-Type: application/json' -d '{\"path\": \"/workspace/custom.json\"}' http://localhost:5000/set-database"
                ]
            },
            "POST /set-llm": {
                "description": "Configure LLM provider (not yet implemented)",
                "accepts": {
                    "provider": "string (e.g. 'openai')",
                    "api_key": "string (your API key)"
                },
                "example": "curl -X POST -d '{\"provider\": \"openai\", \"api_key\": \"sk-test123456789012345678\"}' http://localhost:5000/set-llm"
            },
            "GET /get-llm-config": {
                "description": "Get current LLM configuration (not yet implemented)",
                "example": "curl http://localhost:5000/get-llm-config"
            },
        },
        "quick_start": {
            "step_1": "Upload a single track: curl -X POST -F 'file=@track.mp3' http://localhost:5000/upload",
            "step_2": "Or batch upload: zip -r tracks.zip /path/to/audio/ && curl -X POST -F 'file=@tracks.zip' http://localhost:5000/upload/batch",
            "step_3": "Check status: curl http://localhost:5000/health"
        }
    }), 200

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "uploaded_tracks": len(uploaded_fingerprints),
        "reference_tracks": len(reference_database),
        "llm_configured": bool(llm_config)
    }), 200

@app.route('/upload', methods=['POST'])
def upload_track():
    """
    Upload single audio track and extract fingerprint with streaming updates.
    
    Request:
        multipart/form-data with 'file' field
        
    Response:
        Streams JSON updates as processing progresses:
        {
            "stage": "uploading",
            "filename": "track.mp3",
            "message": "File received and validated"
        }
        {
            "stage": "fingerprinting",
            "message": "Extracting audio fingerprint..."
        }
        {
            "stage": "fingerprinting_complete",
            "fingerprint": [...],
            "message": "Fingerprint extracted successfully"
        }
        {
            "stage": "comparing",
            "message": "Comparing against reference database..."
        }
        {
            "stage": "comparing_complete",
            "reference_tracks": [...],
            "message": "Found top 5 matches"
        }
        {
            "stage": "llm_analysis",
            "message": "Generating report with LLM..."
        }
        {
            "stage": "complete",
            "status": 200,
            "filename": "track.mp3",
            "analysis": {...},
            "success": true
        }
    """
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Validate file extension
        if not allowed_file(file.filename):
            return jsonify({
                "error": f"Unsupported format. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            }), 400
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
            temp_path = temp_file.name
            file.save(temp_path)
        
        def process_upload():
            try:
                # Stage 1: Upload/validation complete
                yield json.dumps({
                    "stage": "uploading",
                    "filename": file.filename,
                    "message": "File received and validated"
                }) + '\n'
                
                # Stage 2: Fingerprinting
                yield json.dumps({
                    "stage": "fingerprinting",
                    "message": "Extracting audio fingerprint..."
                }) + '\n'
                
                logger.info(f"Extracting fingerprint for: {file.filename}")
                try:
                    fingerprint = generate_fingerprint(temp_path)
                except Exception as e:
                    logger.error(f"Fingerprint extraction failed: {str(e)}")
                    raise
                
                yield json.dumps({
                    "stage": "fingerprinting_complete",
                    "message": "Fingerprint extracted successfully"
                }) + '\n'
                
                # Stage 3: Comparing
                yield json.dumps({
                    "stage": "comparing",
                    "message": "Comparing against reference database..."
                }) + '\n'
                
                try:
                    reference_tracks = find_top_five_matches(fingerprint, "/workspace/fingerprints.json")
                except Exception as e:
                    logger.error(f"Database comparison failed: {str(e)}")
                    raise

                yield json.dumps({
                    "stage": "comparing_complete",
                    "message": "Found top 5 matches"
                }) + '\n'
                
                # Stage 4: LLM Analysis
                yield json.dumps({
                    "stage": "llm_analysis",
                    "message": "Generating report with LLM..."
                }) + '\n'
                
                try:
                    analysis = generate_report(fingerprint, reference_tracks, llm_config)
                except Exception as e:
                    logger.error(f"LLM report generation failed: {str(e)}")
                    raise
                
                # Stage 5: Complete
                results = {
                    "filename": file.filename,
                    "analysis": analysis,
                    "success": True
                }
                
                yield json.dumps({
                    "stage": "complete",
                    "status": 200,
                    "message": "Track uploaded and analyzed successfully",
                    "results": results
                }) + '\n'
                
            except Exception as e:
                logger.error(f"Error processing upload: {str(e)}")
                yield json.dumps({
                    "stage": "error",
                    "status": 500,
                    "error": f"Processing failed: {str(e)}",
                    "error_type": type(e).__name__
                }) + '\n'
            
            finally:
                # Clean up temporary file
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        
        # Return streaming response
        return Response(stream_with_context(process_upload()), mimetype='application/json')
        
                
    except Exception as e:
        logger.error(f"Error processing upload: {str(e)}")
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500

@app.route('/upload/batch', methods=['POST'])
def batch_upload():
    """
    Batch upload audio tracks from a ZIP file and extract fingerprints.
    
    Request:
        multipart/form-data with 'file' field containing .zip
        Optional query parameter: ?output=/path/to/output.json
        
    Response:
        {
            "status": 200,
            "processed": 5,
            "failed": 1,
            "output_file": "/path/to/fingerprints.json",
            "results": [
                {"filename": "track1.mp3", "success": true},
                {"filename": "track2.mp3", "error": "...", "success": false}
            ]
        }
    """
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Validate it's a ZIP file
        if not file.filename.lower().endswith('.zip'):
            return jsonify({"error": "File must be a .zip archive"}), 400
        
        # Get optional output path from query parameter
        output_path = request.args.get('output', '/workspace/fingerprints.json')
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as temp_zip:
            temp_zip_path = temp_zip.name
            file.save(temp_zip_path)
        
        # Create temporary directory for extraction
        extract_dir = tempfile.mkdtemp()
        
        # Extract ZIP
        logger.info(f"Extracting ZIP: {file.filename}")
        with zipfile.ZipFile(temp_zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        
        def process_batch():
            try:
                results = []
                processed = 0
                failed = 0
                fingerprints_data = []
                
                # Count total processable audio files
                total_files = 0
                for root, dirs, files in os.walk(extract_dir):
                    for filename in files:
                        if not filename.startswith('.') and allowed_file(filename):
                            total_files += 1
                
                logger.info(f"Total audio files to process: {total_files}")
                
                # Yield initial total count
                yield json.dumps({"progress": {"total": total_files, "processed": 0, "current_file": None}}) + '\n'
                
                # Process all audio files
                for root, dirs, files in os.walk(extract_dir):
                    for filename in files:
                        # Skip hidden files and non-audio files
                        if filename.startswith('.') or not allowed_file(filename):
                            continue
                        
                        file_path = os.path.join(root, filename)
                        
                        try:
                            logger.info(f"Processing: {filename}")
                            # Extract fingerprint
                            fingerprint = generate_fingerprint(file_path)
                            
                            # Create fingerprint entry
                            track_id = str(uuid.uuid4())
                            fingerprint_entry = {
                                "track_id": track_id,
                                "metadata": {
                                    "name": os.path.splitext(filename)[0],
                                    "artist": "Unknown",
                                    "filename": filename
                                },
                                "fingerprint": fingerprint
                            }
                            
                            fingerprints_data.append(fingerprint_entry)
                            
                            results.append({
                                "filename": filename,
                                "track_id": track_id,
                                "success": True
                            })
                            processed += 1
                            
                        except Exception as e:
                            logger.error(f"Error processing {filename}: {str(e)}")
                            results.append({
                                "filename": filename,
                                "error": str(e),
                                "success": False
                            })
                            failed += 1
                        
                        # Yield progress after each file
                        yield json.dumps({
                            "progress": {
                                "processed": processed + failed,
                                "total": total_files,
                                "current_file": filename
                            }
                        }) + '\n'
                
                # Write fingerprints to JSON file
                if fingerprints_data:
                    try:
                        # Ensure directory exists
                        os.makedirs(os.path.dirname(output_path), exist_ok=True)
                        
                        with open(output_path, 'w') as f:
                            json.dump(fingerprints_data, f, indent=2)
                        
                        logger.info(f"Wrote {len(fingerprints_data)} fingerprints to {output_path}")
                        
                    except Exception as e:
                        logger.error(f"Error writing fingerprints to file: {str(e)}")
                        yield json.dumps({"error": f"Failed to write fingerprints: {str(e)}"}) + '\n'
                        return
                
                app_state['database'] = output_path
                
                # Yield final results
                yield json.dumps({
                    "status": 200,
                    "processed": processed,
                    "failed": failed,
                    "total": processed + failed,
                    "output_file": output_path if fingerprints_data else None,
                    "fingerprints_written": len(fingerprints_data),
                    "results": results
                }) + '\n'
            
            finally:
                # Clean up temporary files (runs after generator is exhausted)
                logger.info("Cleaning up temporary files")
                if os.path.exists(temp_zip_path):
                    os.remove(temp_zip_path)
                if os.path.exists(extract_dir):
                    shutil.rmtree(extract_dir)
                
        
        # Return streaming response
        return Response(stream_with_context(process_batch()), mimetype='application/json')
        
    except Exception as e:
        logger.error(f"ZIP upload error: {str(e)}")
        return jsonify({"error": f"ZIP processing failed: {str(e)}"}), 500

@app.route('/set-database', methods=['POST'])
def set_database():
    """
    Configure reference database source by loading pre-computed fingerprints.
    
    Request:
        {}  // uses defaults
        or
        {"path": "/workspace/custom.json"}
        or
        {"source": "local", "path": "/workspace/fingerprints.json"}
        
    Response:
        {
            "status": 200,
            "database": "local",
            "path": "/workspace/fingerprints.json",
            "track_count": 150,
            "message": "Database loaded successfully"
        }
    """
    global reference_database
    
    try:
        data = request.get_json(silent=True) or {}  # Allow empty body
        
        source = data.get('source', 'local')  # Default source
        path = data.get('path', '/workspace/fingerprints.json')  # Default path
        
        # Currently only support "local" source
        if source != "local":
            return jsonify({"error": f"Unsupported source: {source}. Only 'local' is supported."}), 400
        
        # Validate path is a JSON file
        if not path.endswith('.json'):
            return jsonify({"error": "Path must be a .json file"}), 400
        
        # Check if path exists
        if not os.path.exists(path):
            return jsonify({"error": f"Path does not exist: {path}"}), 404
        
        try:
            logger.info(f"Loading pre-computed fingerprints from: {path}")
            with open(path, 'r') as f:
                fingerprints_list = json.load(f)
            
            # Validate it's a list
            if not isinstance(fingerprints_list, list):
                return jsonify({"error": "JSON file must contain an array of fingerprints"}), 400
            
            # Convert list to dict with track_id as key for faster lookups
            reference_database = {
                item['track_id']: item 
                for item in fingerprints_list 
                if 'track_id' in item
            }
            
            app_state['database'] = path
            logger.info(f"Loaded {len(reference_database)} fingerprints into memory")
            
            return jsonify({
                "status": 200,
                "database": source,
                "path": path,
                "track_count": len(reference_database),
                "message": "Database loaded successfully"
            }), 200
            
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON file: {str(e)}")
            return jsonify({"error": f"Invalid JSON file: {str(e)}"}), 400
        except Exception as e:
            logger.error(f"Error loading fingerprints: {str(e)}")
            return jsonify({"error": f"Failed to load database: {str(e)}"}), 500
        
    except Exception as e:
        logger.error(f"Set-database error: {str(e)}")
        return jsonify({"error": f"Failed to set database: {str(e)}"}), 500

@app.route('/validate-database', methods=['GET'])
def validate_db():
    """
    Validate the currently loaded fingerprint database
    
    This endpoint validates the database that was loaded via POST /set-database.
    Commonly run after batch upload to verify database integrity.
    
    Calls validate_database() from validate_db.py with genre checking enabled.
    
    Returns validation results with errors, warnings, and summary statistics
    """

    try:        
        # Run validation from validate_database.py
        # Pass check_genre=True to enable genre distribution checks
        result = validate_database("fingerprints.json", True)
        
        # Check if validation returned an error result
        if not isinstance(result, ValidationResult):
            return jsonify({
                'status': 500,
                'error': 'Validation function returned unexpected result'
            }), 500
        
        # Build response based on ValidationResult
        response = {
            'status': 200 if result.passed else 400,
            'validation_passed': result.passed.to_dict(),
            'summary': {
                'errors_count': len(result.errors),
                'warnings_count': len(result.warnings)
            },
            'errors': result.errors if result.errors else [],
            'warnings': result.warnings if result.warnings else []
        }
        
        return jsonify(response), response['status']
    
    except Exception as e:
        return jsonify({
            'status': 500,
            'error': f'Internal server error: {str(e)}'
        }), 500

@app.route('/set-llm', methods=['POST'])
def set_llm():
    """
    Configure LLM provider and API credentials.
    
    Request Body (JSON):
        {
            "provider": "openai",
            "api_key": "sk-..."
        }
    
    Returns:
        JSON response with status, provider, and message
        
    Status Codes:
        200: Successfully configured
        400: Invalid request (missing fields, invalid format, unsupported provider)
        500: Internal server error
    """
    try:
        # Parse request body
        data = request.get_json()
        
        if not data:
            return jsonify({
                "status": 400,
                "error": "Request body must be JSON"
            }), 400
        
        # Validate required fields
        if "provider" not in data:
            return jsonify({
                "status": 400,
                "error": "Missing required field: provider"
            }), 400
        
        if "api_key" not in data:
            return jsonify({
                "status": 400,
                "error": "Missing required field: api_key"
            }), 400
        
        provider = data["provider"]
        api_key = data["api_key"]
        
        # Validate provider (only OpenAI supported for now)
        if provider != "openai":
            return jsonify({
                "status": 400,
                "error": f"Unsupported provider: {provider}. Currently only 'openai' is supported."
            }), 400
        
        # Validate API key format
        if not validate_openai_key(api_key):
            return jsonify({
                "status": 400,
                "error": "Invalid API key format. OpenAI keys should start with 'sk-' or 'sk-proj-'"
            }), 400
        
        # Store configuration in memory
        llm_config["provider"] = provider
        llm_config["api_key"] = api_key
        app_state['llm_config'] = llm_config

        # Return success response
        return jsonify({
            "status": 200,
            "provider": provider,
            "message": "LLM configured successfully"
        }), 200
        
    except Exception as e:
        # Log the error in production
        print(f"Error in /set-llm endpoint: {str(e)}")
        
        return jsonify({
            "status": 500,
            "error": "Internal server error"
        }), 500
    
@app.route('/get-llm-config', methods=['GET'])
def get_llm_config():
    """
    Get current LLM configuration status (for debugging/testing).
    Does not expose the API key, only shows if it's configured.
    
    Returns:
        JSON response with configuration status
    """
    is_configured = llm_config["provider"] is not None and llm_config["api_key"] is not None
    
    return jsonify({
        "status": 200,
        "configured": is_configured,
        "provider": llm_config["provider"],
        "api_key_set": llm_config["api_key"] is not None
    }), 200

def get_llm_config():
    """
    Helper function to retrieve current LLM configuration.
    Used by other modules that need to access the LLM.
    
    Returns:
        dict: Configuration with provider and api_key, or None if not configured
    """
    if llm_config["provider"] and llm_config["api_key"]:
        return llm_config.copy()
    return None
   
@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error."""
    return jsonify({"error": "File too large. Maximum size is 500MB"}), 413


@app.errorhandler(500)
def internal_error(error):
    """Handle internal server errors."""
    logger.error(f"Internal error: {str(error)}")
    return jsonify({"error": "Internal server error"}), 500


if __name__ == '__main__':
    logger.info("Starting Flask Audio Analysis API")
    logger.info(f"Allowed formats: {ALLOWED_EXTENSIONS}")
    logger.info(f"Max file size for batch uploads: 10GB")
    app.run(host='0.0.0.0', port=8086, debug=True)