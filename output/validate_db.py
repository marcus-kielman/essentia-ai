#!/usr/bin/env python3
"""
Database Validation Script for Audio Fingerprint Database

Validates fingerprints.json for:
- Data integrity (no NaN, inf, or invalid values)
- Required field presence
- Genre distribution requirements
- Feature value ranges

Usage:
    python validate_database.py fingerprints.json
    python validate_database.py fingerprints.json --genre-check
"""

import json
import sys
import math
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import Counter


class Colors:
    """ANSI color codes for terminal output"""
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'


class ValidationResult:
    """Store validation results"""
    def __init__(self):
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.passed = ValidationSuccess()
    
    def add_error(self, msg: str):
        self.errors.append(msg)
        self.passed = ValidationSuccess(False, "")
    
    def add_warning(self, msg: str):
        self.warnings.append(msg)

class ValidationSuccess:
    """Indicate successful validation"""
    def __init__(self):
        self.passed = False
        self.summary = ""

    def to_dict(self):
        """Convert to a dict for JSON serialization"""
        return {
            "passed": self.passed,
            "summary": self.summary
        }

def validate_numeric_value(value: Any, field_name: str, track_id: str) -> Tuple[bool, str]:
    """
    Validate that a numeric value is valid (not NaN, not inf, is numeric)
    
    Returns:
        (is_valid, error_message)
    """
    if value is None:
        return False, f"Track {track_id}: {field_name} is None"
    
    if not isinstance(value, (int, float)):
        return False, f"Track {track_id}: {field_name} is not numeric (type: {type(value).__name__})"
    
    if math.isnan(value):
        return False, f"Track {track_id}: {field_name} is NaN"
    
    if math.isinf(value):
        return False, f"Track {track_id}: {field_name} is infinite"
    
    return True, ""


def validate_embedding_summary(embedding_summary: Any, track_id: str) -> Tuple[bool, str]:
    """
    Validate embedding_summary structure
    
    Expected structure:
    {
        "mean": float,
        "std": float,
        "sample": [[float, float, ...], [float, float, ...], ...]  # 2D list of embeddings
    }
    
    Returns:
        (is_valid, error_message)
    """
    if not isinstance(embedding_summary, dict):
        return False, f"Track {track_id}: embedding_summary is not a dict"
    
    # Check required fields
    required_fields = ['mean', 'std', 'sample']
    for field in required_fields:
        if field not in embedding_summary:
            return False, f"Track {track_id}: embedding_summary missing '{field}' field"
    
    # Validate mean
    is_valid, err_msg = validate_numeric_value(
        embedding_summary['mean'], 
        'embedding_summary.mean', 
        track_id
    )
    if not is_valid:
        return False, err_msg
    
    # Validate std
    is_valid, err_msg = validate_numeric_value(
        embedding_summary['std'], 
        'embedding_summary.std', 
        track_id
    )
    if not is_valid:
        return False, err_msg
    
    # Validate sample (2D list)
    sample = embedding_summary['sample']
    if not isinstance(sample, list):
        return False, f"Track {track_id}: embedding_summary.sample is not a list"
    
    if len(sample) == 0:
        return False, f"Track {track_id}: embedding_summary.sample is empty"
    
    # Validate each embedding vector in the sample
    for i, embedding_vector in enumerate(sample):
        if not isinstance(embedding_vector, list):
            return False, f"Track {track_id}: embedding_summary.sample[{i}] is not a list (expected list of floats)"
        
        if len(embedding_vector) == 0:
            return False, f"Track {track_id}: embedding_summary.sample[{i}] is empty"
        
        # Validate each value in the embedding vector
        for j, val in enumerate(embedding_vector):
            is_valid, err_msg = validate_numeric_value(
                val, 
                f'embedding_summary.sample[{i}][{j}]', 
                track_id
            )
            if not is_valid:
                return False, err_msg
    
    return True, ""


def validate_fingerprint(fingerprint: Dict, track_id: str, result: ValidationResult):
    """Validate a single fingerprint structure"""
    required_fields = {
        'embedding_summary': dict,
        'bpm': (int, float),
        'spectral_centroid_mean': (int, float),
        'spectral_centroid_std': (int, float),
        'loudness': (int, float),
        'dynamic_complexity': (int, float)
    }
    
    # Check required fields exist
    for field, expected_type in required_fields.items():
        if field not in fingerprint:
            result.add_error(f"Track {track_id}: Missing required field '{field}'")
            continue
        
        value = fingerprint[field]
        
        # Special handling for embedding_summary
        if field == 'embedding_summary':
            is_valid, err_msg = validate_embedding_summary(value, track_id)
            if not is_valid:
                result.add_error(err_msg)
        else:
            # Validate numeric fields
            is_valid, err_msg = validate_numeric_value(value, field, track_id)
            if not is_valid:
                result.add_error(err_msg)


def validate_metadata(metadata: Dict, track_id: str, result: ValidationResult):
    """Validate metadata structure"""
    required_fields = ['name', 'artist']
    
    for field in required_fields:
        if field not in metadata:
            result.add_error(f"Track {track_id}: Missing metadata field '{field}'")
        elif not isinstance(metadata[field], str):
            result.add_error(f"Track {track_id}: metadata.{field} is not a string")
        elif not metadata[field].strip():
            result.add_warning(f"Track {track_id}: metadata.{field} is empty")


def calculate_feature_ranges(tracks: List[Dict]) -> Dict[str, Tuple[float, float]]:
    """Calculate min/max ranges for each feature"""
    ranges = {
        'bpm': (float('inf'), float('-inf')),
        'spectral_centroid_mean': (float('inf'), float('-inf')),
        'spectral_centroid_std': (float('inf'), float('-inf')),
        'loudness': (float('inf'), float('-inf')),
        'dynamic_complexity': (float('inf'), float('-inf')),
        'embedding_mean': (float('inf'), float('-inf')),
        'embedding_std': (float('inf'), float('-inf'))
    }
    
    for track in tracks:
        if 'fingerprint' not in track:
            continue
        
        fp = track['fingerprint']
        
        # Standard features
        for feature in ['bpm', 'spectral_centroid_mean', 'spectral_centroid_std', 
                       'loudness', 'dynamic_complexity']:
            if feature in fp:
                value = fp[feature]
                if isinstance(value, (int, float)) and not (math.isnan(value) or math.isinf(value)):
                    current_min, current_max = ranges[feature]
                    ranges[feature] = (min(current_min, value), max(current_max, value))
        
        # Embedding summary features
        if 'embedding_summary' in fp and isinstance(fp['embedding_summary'], dict):
            emb_sum = fp['embedding_summary']
            
            if 'mean' in emb_sum:
                value = emb_sum['mean']
                if isinstance(value, (int, float)) and not (math.isnan(value) or math.isinf(value)):
                    current_min, current_max = ranges['embedding_mean']
                    ranges['embedding_mean'] = (min(current_min, value), max(current_max, value))
            
            if 'std' in emb_sum:
                value = emb_sum['std']
                if isinstance(value, (int, float)) and not (math.isnan(value) or math.isinf(value)):
                    current_min, current_max = ranges['embedding_std']
                    ranges['embedding_std'] = (min(current_min, value), max(current_max, value))
    
    return ranges


def check_genre_distribution(tracks: List[Dict], result: ValidationResult) -> Dict[str, int]:
    """
    Check genre distribution (if genre metadata is available)
    
    Expected distribution:
    - Electronic: 25
    - Hip-Hop: 25
    - Rock: 20
    - Pop: 20
    - Jazz: 10
    - Other: 10
    """
    expected_distribution = {
        'Electronic': 25,
        'Hip-Hop': 25,
        'Rock': 20,
        'Pop': 20,
        'Jazz': 10,
        'Other': 10
    }
    
    # Count genres if available in metadata
    genre_counts = Counter()
    tracks_with_genre = 0
    
    for track in tracks:
        if 'metadata' in track and 'genre' in track['metadata']:
            genre = track['metadata']['genre']
            genre_counts[genre] += 1
            tracks_with_genre += 1
    
    if tracks_with_genre == 0:
        result.add_warning("No genre metadata found in tracks (genre distribution check skipped)")
        return {}
    
    # Check distribution
    for genre, expected_count in expected_distribution.items():
        actual_count = genre_counts.get(genre, 0)
        if actual_count < expected_count:
            result.add_warning(
                f"Genre '{genre}': {actual_count} tracks (expected {expected_count})"
            )
    
    return dict(genre_counts)


def generate_summary_report(tracks: List[Dict], genre_counts: Dict[str, int]) -> str:
    """Generate a summary report"""
    report_lines = []
    
    # Header
    report_lines.append(f"\n{Colors.BOLD}{'='*60}{Colors.END}")
    report_lines.append(f"{Colors.BOLD}{'FINGERPRINT DATABASE SUMMARY REPORT':^60}{Colors.END}")
    report_lines.append(f"{Colors.BOLD}{'='*60}{Colors.END}\n")
    
    # Track count
    report_lines.append(f"{Colors.BOLD}Total Tracks:{Colors.END} {len(tracks)}")
    
    # Genre distribution (if available)
    if genre_counts:
        report_lines.append(f"\n{Colors.BOLD}Genre Distribution:{Colors.END}")
        for genre, count in sorted(genre_counts.items(), key=lambda x: x[1], reverse=True):
            report_lines.append(f"  {genre:20s}: {count:3d} tracks")
    
    # Feature ranges
    ranges = calculate_feature_ranges(tracks)
    report_lines.append(f"\n{Colors.BOLD}Feature Ranges:{Colors.END}")
    
    feature_labels = {
        'bpm': 'BPM',
        'spectral_centroid_mean': 'Spectral Centroid Mean (Hz)',
        'spectral_centroid_std': 'Spectral Centroid Std (Hz)',
        'loudness': 'Loudness (LUFS)',
        'dynamic_complexity': 'Dynamic Complexity',
        'embedding_mean': 'Embedding Mean',
        'embedding_std': 'Embedding Std Dev'
    }
    
    for feature, label in feature_labels.items():
        min_val, max_val = ranges[feature]
        if min_val != float('inf'):
            report_lines.append(f"  {label:30s}: {min_val:10.4f} - {max_val:10.4f}")
    
    # Embedding statistics
    report_lines.append(f"\n{Colors.BOLD}Embedding Summary Statistics:{Colors.END}")
    
    # Calculate embedding sample statistics
    all_sample_values = []
    sample_counts = []  # number of embedding vectors per track
    vector_lengths = []  # length of each embedding vector
    
    for track in tracks:
        if 'fingerprint' in track and 'embedding_summary' in track['fingerprint']:
            emb_sum = track['fingerprint']['embedding_summary']
            if isinstance(emb_sum, dict) and 'sample' in emb_sum:
                sample = emb_sum['sample']
                if isinstance(sample, list):
                    sample_counts.append(len(sample))
                    
                    # Process each embedding vector in the sample
                    for embedding_vector in sample:
                        if isinstance(embedding_vector, list):
                            vector_lengths.append(len(embedding_vector))
                            # Collect all values from all vectors
                            all_sample_values.extend([
                                v for v in embedding_vector 
                                if isinstance(v, (int, float)) and not (math.isnan(v) or math.isinf(v))
                            ])
    
    if sample_counts:
        avg_sample_count = sum(sample_counts) / len(sample_counts)
        min_sample_count = min(sample_counts)
        max_sample_count = max(sample_counts)
        report_lines.append(f"  Vectors per Track: {min_sample_count} - {max_sample_count} (avg: {avg_sample_count:.1f})")
    
    if vector_lengths:
        avg_vector_len = sum(vector_lengths) / len(vector_lengths)
        min_vector_len = min(vector_lengths)
        max_vector_len = max(vector_lengths)
        report_lines.append(f"  Vector Dimensions: {min_vector_len} - {max_vector_len} (avg: {avg_vector_len:.1f})")
    
    if all_sample_values:
        avg_val = sum(all_sample_values) / len(all_sample_values)
        min_val = min(all_sample_values)
        max_val = max(all_sample_values)
        report_lines.append(f"  Value Range: {min_val:.4f} - {max_val:.4f}")
        report_lines.append(f"  Mean Value: {avg_val:.4f}")
    
    report_lines.append(f"\n{Colors.BOLD}{'='*60}{Colors.END}\n")
    
    return '\n'.join(report_lines)


def validate_database(file_path: str, check_genre: bool = False) -> ValidationResult:
    """
    Validate the fingerprint database
    
    Args:
        file_path: Path to fingerprints.json
        check_genre: Whether to check genre distribution
    
    Returns:
        ValidationResult object
    """
    result = ValidationResult()
    
    # Check file exists
    if not Path(file_path).exists():
        result.add_error(f"File not found: {file_path}")
        return result
    
    # Load JSON
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        result.add_error(f"Invalid JSON format: {e}")
        return result
    except Exception as e:
        result.add_error(f"Error reading file: {e}")
        return result
    
    # Validate data structure
    if not isinstance(data, list):
        result.add_error("Database must be a list of tracks")
        return result
    
    if len(data) == 0:
        result.add_error("Database is empty")
        return result
    
    # Check minimum track count
    if len(data) < 100:
        result.add_warning(f"Database has {len(data)} tracks (recommended: 100+)")
    
    # Validate each track
    for i, track in enumerate(data):
        track_id = track.get('track_id', f'track_{i}')
        
        # Check top-level structure
        if 'track_id' not in track:
            result.add_error(f"Track {i}: Missing 'track_id' field")
        
        if 'metadata' not in track:
            result.add_error(f"Track {track_id}: Missing 'metadata' field")
        else:
            validate_metadata(track['metadata'], track_id, result)
        
        if 'fingerprint' not in track:
            result.add_error(f"Track {track_id}: Missing 'fingerprint' field")
        else:
            validate_fingerprint(track['fingerprint'], track_id, result)
    
    # Genre distribution check (optional)
    genre_counts = {}
    if check_genre:
        genre_counts = check_genre_distribution(data, result)
    
    # Generate summary report (printed to console)
    print(generate_summary_report(data, genre_counts))
    result.passed.passed = True
    result.passed.summary = generate_summary_report(data, genre_counts)
    return result


def print_results(result: ValidationResult):
    """Print validation results with colors"""
    print(f"\n{Colors.BOLD}VALIDATION RESULTS{Colors.END}")
    print("=" * 60)
    
    if result.passed and not result.warnings:
        print(f"{Colors.GREEN}✓ All checks passed!{Colors.END}")
    else:
        if result.errors:
            print(f"\n{Colors.RED}{Colors.BOLD}ERRORS ({len(result.errors)}):{Colors.END}")
            for error in result.errors:
                print(f"{Colors.RED}  ✗ {error}{Colors.END}")
        
        if result.warnings:
            print(f"\n{Colors.YELLOW}{Colors.BOLD}WARNINGS ({len(result.warnings)}):{Colors.END}")
            for warning in result.warnings:
                print(f"{Colors.YELLOW}  ⚠ {warning}{Colors.END}")
        
        if result.passed:
            print(f"\n{Colors.GREEN}✓ Validation passed with warnings{Colors.END}")
        else:
            print(f"\n{Colors.RED}✗ Validation failed{Colors.END}")
    
    print("=" * 60 + "\n")


def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <fingerprints.json> [--genre-check]")
        print("\nOptions:")
        print("  --genre-check    Check genre distribution requirements")
        sys.exit(1)
    
    file_path = sys.argv[1]
    check_genre = '--genre-check' in sys.argv
    
    print(f"\n{Colors.BOLD}Validating database: {file_path}{Colors.END}")
    
    result = validate_database(file_path, check_genre)
    print_results(result)
    
    # Exit with appropriate code
    sys.exit(0 if result.passed else 1)


if __name__ == '__main__':
    main()