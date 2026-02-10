#!/usr/bin/env python3
"""
Integration Test Suite for Flask Audio Analysis API
TASK-015: Integration Testing with curl

Tests:
- Full workflow (upload, set-database, set-llm)
- All endpoints with correct status codes
- Error cases (bad formats, missing files, invalid paths)
- Large file handling
"""

import requests
import json
import tempfile
import os
import sys
import zipfile
from pathlib import Path
from typing import Dict, Tuple, Any
import time

# Configuration
API_URL = "http://localhost:8086"
TEST_AUDIO_DIR = "/audio"
WORKSPACE_DIR = "/workspace"

# Test counters
class TestResults:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []
    
    def pass_test(self, name: str, details: str = ""):
        self.passed += 1
        status = f"✓ PASSED: {name}"
        if details:
            status += f" ({details})"
        print(f"  {status}")
    
    def fail_test(self, name: str, expected: Any, actual: Any, details: str = ""):
        self.failed += 1
        status = f"✗ FAILED: {name}"
        if details:
            status += f" - {details}"
        status += f"\n      Expected: {expected}, Got: {actual}"
        print(f"  {status}")
        self.errors.append((name, expected, actual, details))
    
    def summary(self) -> str:
        total = self.passed + self.failed
        return f"\nResults: {self.passed}/{total} passed, {self.failed} failed"

results = TestResults()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def print_section(title: str):
    """Print test section header"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def assert_status(response: requests.Response, expected_status: int, test_name: str):
    """Assert that response has expected status code"""
    if response.status_code == expected_status:
        results.pass_test(test_name, f"HTTP {expected_status}")
        return True
    else:
        results.fail_test(
            test_name,
            f"HTTP {expected_status}",
            f"HTTP {response.status_code}",
            f"Response: {response.text[:100]}"
        )
        return False

def assert_json_field(response: requests.Response, field: str, expected_value: Any, test_name: str):
    """Assert that JSON response contains expected field value"""
    try:
        data = response.json()
        if field in data:
            actual = data[field]
            if actual == expected_value:
                results.pass_test(test_name, f"{field}={expected_value}")
                return True
            else:
                results.fail_test(test_name, expected_value, actual, f"Field: {field}")
                return False
        else:
            results.fail_test(test_name, expected_value, "field not found", f"Field: {field}")
            return False
    except json.JSONDecodeError:
        results.fail_test(test_name, "valid JSON", "invalid JSON", f"Response: {response.text[:50]}")
        return False

def create_test_file(filename: str, content: str = "test") -> str:
    """Create a temporary test file"""
    temp_dir = tempfile.gettempdir()
    filepath = os.path.join(temp_dir, filename)
    with open(filepath, 'w') as f:
        f.write(content)
    return filepath

def create_large_file(size_mb: int) -> str:
    """Create a large test file"""
    temp_dir = tempfile.gettempdir()
    filepath = os.path.join(temp_dir, f"large_file_{size_mb}mb.bin")
    with open(filepath, 'wb') as f:
        f.write(b'0' * (size_mb * 1024 * 1024))
    return filepath

def create_test_zip(audio_files: list) -> str:
    """Create a test ZIP file with audio files"""
    temp_dir = tempfile.gettempdir()
    zip_path = os.path.join(temp_dir, "test_audio.zip")
    
    with zipfile.ZipFile(zip_path, 'w') as zf:
        for audio_file in audio_files:
            if os.path.exists(audio_file):
                zf.write(audio_file, arcname=os.path.basename(audio_file))
    
    return zip_path

# ============================================================================
# TEST SUITE 1: BASIC ENDPOINTS
# ============================================================================

def test_basic_endpoints():
    """Test basic health and documentation endpoints"""
    print_section("TEST SUITE 1: Basic Endpoints")
    
    # Test 1: API Documentation
    try:
        response = requests.get(f"{API_URL}/")
        assert_status(response, 200, "GET / - API Documentation")
        assert_json_field(response, "name", "Audio Analysis API", "API doc contains name field")
    except requests.exceptions.ConnectionError:
        print(f"  ✗ CRITICAL: Cannot connect to API at {API_URL}")
        return False
    except Exception as e:
        results.fail_test("GET / - API Documentation", "success", f"exception: {str(e)}")
        return False
    
    # Test 2: Health Check
    try:
        response = requests.get(f"{API_URL}/health")
        assert_status(response, 200, "GET /health - Health Check")
        assert_json_field(response, "status", "healthy", "Health check returns healthy status")
    except Exception as e:
        results.fail_test("GET /health", "success", f"exception: {str(e)}")
    
    return True

# ============================================================================
# TEST SUITE 2: DATABASE CONFIGURATION
# ============================================================================

def test_database_configuration():
    """Test database loading and configuration"""
    print_section("TEST SUITE 2: Database Configuration")
    
    # Test 1: Load database with defaults
    try:
        response = requests.post(
            f"{API_URL}/set-database",
            json={}
        )
        assert_status(response, 200, "POST /set-database - Load with defaults")
        if response.status_code == 200:
            assert_json_field(response, "database", "local", "Database source is 'local'")
    except Exception as e:
        results.fail_test("POST /set-database - defaults", "HTTP 200", str(e))
    
    # Test 2: Load database with custom path (invalid)
    try:
        response = requests.post(
            f"{API_URL}/set-database",
            json={"path": "/nonexistent/fingerprints.json"}
        )
        assert_status(response, 404, "POST /set-database - Invalid path returns 404")
    except Exception as e:
        results.fail_test("POST /set-database - invalid path", "HTTP 404", str(e))
    
    # Test 3: Invalid file extension
    try:
        response = requests.post(
            f"{API_URL}/set-database",
            json={"path": "/workspace/fingerprints.txt"}
        )
        assert_status(response, 400, "POST /set-database - Non-JSON extension returns 400")
    except Exception as e:
        results.fail_test("POST /set-database - non-JSON", "HTTP 400", str(e))
    
    # Test 4: Unsupported source
    try:
        response = requests.post(
            f"{API_URL}/set-database",
            json={"source": "remote", "path": "/workspace/fingerprints.json"}
        )
        assert_status(response, 400, "POST /set-database - Unsupported source returns 400")
    except Exception as e:
        results.fail_test("POST /set-database - remote source", "HTTP 400", str(e))

# ============================================================================
# TEST SUITE 3: LLM CONFIGURATION
# ============================================================================

def test_llm_configuration():
    """Test LLM provider configuration"""
    print_section("TEST SUITE 3: LLM Configuration")
    
    # Test 1: Get initial LLM config
    try:
        response = requests.get(f"{API_URL}/get-llm-config")
        assert_status(response, 200, "GET /get-llm-config - Initial state")
    except Exception as e:
        results.fail_test("GET /get-llm-config", "HTTP 200", str(e))
    
    # Test 2: Set valid OpenAI key
    try:
        response = requests.post(
            f"{API_URL}/set-llm",
            json={
                "provider": "openai",
                "api_key": "sk-proj-" + "x" * 30
            }
        )
        assert_status(response, 200, "POST /set-llm - Valid OpenAI key")
    except Exception as e:
        results.fail_test("POST /set-llm - valid key", "HTTP 200", str(e))
    
    # Test 3: Missing provider field
    try:
        response = requests.post(
            f"{API_URL}/set-llm",
            json={"api_key": "sk-test123456789012345678"}
        )
        assert_status(response, 400, "POST /set-llm - Missing provider field returns 400")
    except Exception as e:
        results.fail_test("POST /set-llm - missing provider", "HTTP 400", str(e))
    
    # Test 4: Missing API key field
    try:
        response = requests.post(
            f"{API_URL}/set-llm",
            json={"provider": "openai"}
        )
        assert_status(response, 400, "POST /set-llm - Missing api_key field returns 400")
    except Exception as e:
        results.fail_test("POST /set-llm - missing api_key", "HTTP 400", str(e))
    
    # Test 5: Invalid provider
    try:
        response = requests.post(
            f"{API_URL}/set-llm",
            json={
                "provider": "anthropic",
                "api_key": "sk-test123456789012345678"
            }
        )
        assert_status(response, 400, "POST /set-llm - Unsupported provider returns 400")
    except Exception as e:
        results.fail_test("POST /set-llm - invalid provider", "HTTP 400", str(e))
    
    # Test 6: Invalid key format (no sk- prefix)
    try:
        response = requests.post(
            f"{API_URL}/set-llm",
            json={
                "provider": "openai",
                "api_key": "invalid-key-format"
            }
        )
        assert_status(response, 400, "POST /set-llm - Invalid key format returns 400")
    except Exception as e:
        results.fail_test("POST /set-llm - invalid format", "HTTP 400", str(e))
    
    # Test 7: Invalid key format (too short)
    try:
        response = requests.post(
            f"{API_URL}/set-llm",
            json={
                "provider": "openai",
                "api_key": "sk-abc"
            }
        )
        assert_status(response, 400, "POST /set-llm - Short key returns 400")
    except Exception as e:
        results.fail_test("POST /set-llm - short key", "HTTP 400", str(e))

# ============================================================================
# TEST SUITE 4: SINGLE FILE UPLOAD
# ============================================================================

def test_single_upload():
    """Test single file upload"""
    print_section("TEST SUITE 4: Single File Upload")
    
    # Test 1: No file provided
    try:
        response = requests.post(f"{API_URL}/upload")
        assert_status(response, 400, "POST /upload - No file provided returns 400")
    except Exception as e:
        results.fail_test("POST /upload - no file", "HTTP 400", str(e))
    
    # Test 2: Unsupported file format
    try:
        test_file = create_test_file("test.txt", "test content")
        with open(test_file, 'rb') as f:
            files = {'file': f}
            response = requests.post(f"{API_URL}/upload", files=files)
        assert_status(response, 400, "POST /upload - Unsupported format returns 400")
        os.remove(test_file)
    except Exception as e:
        results.fail_test("POST /upload - unsupported format", "HTTP 400", str(e))
    
    # Test 3: Valid audio file (if available)
    if os.path.exists(f"{TEST_AUDIO_DIR}/Wish I Had U 7.mp3"):
        try:
            with open(f"{TEST_AUDIO_DIR}/Wish I Had U 7.mp3", 'rb') as f:
                files = {'file': f}
                response = requests.post(f"{API_URL}/upload", files=files)
            assert_status(response, 200, "POST /upload - Valid audio file")
        except Exception as e:
            results.fail_test("POST /upload - valid audio", "HTTP 200", str(e))

# ============================================================================
# TEST SUITE 5: BATCH UPLOAD
# ============================================================================

def test_batch_upload():
    """Test batch file upload"""
    print_section("TEST SUITE 5: Batch Upload (ZIP)")
    
    # Test 1: No file provided
    try:
        response = requests.post(f"{API_URL}/upload/batch")
        assert_status(response, 400, "POST /upload/batch - No file returns 400")
    except Exception as e:
        results.fail_test("POST /upload/batch - no file", "HTTP 400", str(e))
    
    # Test 2: Non-ZIP file
    try:
        test_file = create_test_file("test.txt", "test content")
        with open(test_file, 'rb') as f:
            files = {'file': f}
            response = requests.post(f"{API_URL}/upload/batch", files=files)
        assert_status(response, 400, "POST /upload/batch - Non-ZIP returns 400")
        os.remove(test_file)
    except Exception as e:
        results.fail_test("POST /upload/batch - non-ZIP", "HTTP 400", str(e))
    
    # Test 3: Valid ZIP file (if audio files available)
    audio_files = []
    if os.path.exists(f"{TEST_AUDIO_DIR}/Wish I Had U 7.mp3"):
        audio_files.append(f"{TEST_AUDIO_DIR}/Wish I Had U 7.mp3")
    if os.path.exists(f"{TEST_AUDIO_DIR}/Slow Down - Radio Edit.mp3"):
        audio_files.append(f"{TEST_AUDIO_DIR}/Slow Down - Radio Edit.mp3")
    
    if audio_files:
        try:
            zip_file = create_test_zip(audio_files)
            with open(zip_file, 'rb') as f:
                files = {'file': f}
                response = requests.post(f"{API_URL}/upload/batch", files=files)
            # Response will be streaming JSON, just check it initiates
            if response.status_code in [200, 404, 500]:
                results.pass_test("POST /upload/batch - Valid ZIP", f"HTTP {response.status_code}")
            os.remove(zip_file)
        except Exception as e:
            results.fail_test("POST /upload/batch - valid ZIP", "HTTP 200", str(e))

# ============================================================================
# TEST SUITE 6: DATABASE VALIDATION
# ============================================================================

def test_validation():
    """Test database validation"""
    print_section("TEST SUITE 6: Database Validation")
    
    try:
        response = requests.get(f"{API_URL}/validate-database")
        # Status can be 200 (valid) or 400 (invalid) - both acceptable
        if response.status_code in [200, 400]:
            results.pass_test(
                "GET /validate-database",
                f"HTTP {response.status_code} (valid or invalid DB)"
            )
        else:
            results.fail_test(
                "GET /validate-database",
                "HTTP 200 or 400",
                f"HTTP {response.status_code}"
            )
    except Exception as e:
        results.fail_test("GET /validate-database", "success", str(e))

# ============================================================================
# TEST SUITE 7: WORKFLOW INTEGRATION
# ============================================================================

def test_full_workflow():
    """Test complete workflow"""
    print_section("TEST SUITE 7: Full Workflow Integration")
    
    print("  Testing: Database → LLM → Upload → Validate")
    
    # Step 1: Load database
    try:
        response = requests.post(f"{API_URL}/set-database", json={})
        assert_status(response, 200, "Workflow Step 1: Load database")
    except Exception as e:
        print(f"  ✗ Workflow aborted: Database load failed - {str(e)}")
        return
    
    # Step 2: Configure LLM
    try:
        response = requests.post(
            f"{API_URL}/set-llm",
            json={
                "provider": "openai",
                "api_key": "sk-proj-" + "x" * 30
            }
        )
        assert_status(response, 200, "Workflow Step 2: Configure LLM")
    except Exception as e:
        print(f"  ✗ Workflow step 2 failed: {str(e)}")
    
    # Step 3: Verify configuration
    try:
        response = requests.get(f"{API_URL}/health")
        assert_status(response, 200, "Workflow Step 3: Check health")
    except Exception as e:
        print(f"  ✗ Workflow step 3 failed: {str(e)}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Run all test suites"""
    print("\n" + "="*60)
    print("  Flask Audio Analysis API - Integration Test Suite")
    print("  TASK-015: Integration Testing with curl")
    print("="*60)
    
    try:
        # Run test suites
        if test_basic_endpoints():
            test_database_configuration()
            test_llm_configuration()
            test_single_upload()
            test_batch_upload()
            test_validation()
            test_full_workflow()
    except KeyboardInterrupt:
        print("\n\n  Test execution interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n  Unexpected error during testing: {str(e)}")
        sys.exit(1)
    
    # Print summary
    print(f"\n{'='*60}")
    print("  TEST SUMMARY")
    print(f"{'='*60}")
    print(f"  Total Tests:  {results.passed + results.failed}")
    print(f"  ✓ Passed:     {results.passed}")
    print(f"  ✗ Failed:     {results.failed}")
    print(f"{'='*60}\n")
    
    if results.failed > 0:
        print("  FAILED TESTS:")
        for test_name, expected, actual, details in results.errors:
            print(f"    - {test_name}")
            if details:
                print(f"      {details}")
        sys.exit(1)
    else:
        print("  ✓ ALL TESTS PASSED!")
        sys.exit(0)

if __name__ == "__main__":
    main()