# """
# Fingerprint Comparison Engine
# Calculates similarity between audio fingerprints using embedding and feature distance metrics.
# """

# import numpy as np
# from typing import Dict, Tuple
# import json

# def cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
#     """
#     Calculate cosine similarity between two embedding vectors or matrices.
    
#     Handles both:
#     - 1D vectors: shape (200,)
#     - 2D matrices: shape (time_segments, 200)
    
#     For 2D matrices, computes the mean embedding across time then compares.
    
#     Args:
#         embedding1: First embedding (numpy array, 1D or 2D)
#         embedding2: Second embedding (numpy array, 1D or 2D)
    
#     Returns:
#         Similarity score between 0.0 and 1.0 (1.0 = identical)
    
#     Raises:
#         ValueError: If embeddings have incompatible dimensions
#     """
#     # Convert to numpy arrays if needed
#     emb1 = np.array(embedding1)
#     emb2 = np.array(embedding2)
    
#     # Handle 2D embeddings (time_segments x features)
#     # Take mean across time dimension to get single representative vector
#     if len(emb1.shape) == 2:
#         emb1 = np.mean(emb1, axis=0)
    
#     if len(emb2.shape) == 2:
#         emb2 = np.mean(emb2, axis=0)
    
#     # Now both should be 1D
#     if len(emb1.shape) != 1 or len(emb2.shape) != 1:
#         raise ValueError(f"After processing, embeddings must be 1D. Got shapes: {emb1.shape}, {emb2.shape}")
    
#     # Validate feature dimensions match
#     if emb1.shape != emb2.shape:
#         raise ValueError(f"Embedding feature dimensions must match: {emb1.shape} vs {emb2.shape}")
    
#     # Calculate norms
#     norm1 = np.linalg.norm(emb1)
#     norm2 = np.linalg.norm(emb2)
    
#     # Handle zero vectors
#     if norm1 == 0 or norm2 == 0:
#         return 0.0
    
#     # Calculate cosine similarity
#     dot_product = np.dot(emb1, emb2)
#     similarity = dot_product / (norm1 * norm2)
    
#     # Clamp to [0, 1] range (cosine similarity is naturally in [-1, 1])
#     # We map [-1, 1] to [0, 1] where 1 = identical, 0 = opposite
#     similarity = (similarity + 1.0) / 2.0
    
#     return float(np.clip(similarity, 0.0, 1.0))


# def feature_distance(fp1: Dict, fp2: Dict) -> Tuple[float, Dict[str, float]]:
#     """
#     Calculate normalized distance between audio features.
#     Returns a similarity score (0.0-1.0) where 1.0 = identical.
    
#     Args:
#         fp1: First fingerprint dict with keys: bpm, spectral_centroid, loudness, dynamic_complexity
#         fp2: Second fingerprint dict with same structure
    
#     Returns:
#         Tuple of:
#         - overall_similarity: Combined similarity score (0.0-1.0)
#         - breakdown: Dict with individual feature differences and similarities
    
#     Feature Normalization Ranges (used to convert differences to 0-1 scale):
#     - BPM: 0-200 range (typical music BPM)
#     - Spectral Centroid: 0-10000 Hz range
#     - Loudness: -60 to 0 LUFS range
#     - Dynamic Complexity: 0-1 range (already normalized)
#     """
    
#     # Extract features
#     bpm1 = fp1.get('bpm', 0)
#     bpm2 = fp2.get('bpm', 0)
    
#     spectral1 = fp1.get('spectral_centroid', 0)
#     spectral2 = fp2.get('spectral_centroid', 0)
    
#     loudness1 = fp1.get('loudness', -60)
#     loudness2 = fp2.get('loudness', -60)
    
#     dynamic1 = fp1.get('dynamic_complexity', 0)
#     dynamic2 = fp2.get('dynamic_complexity', 0)
    
#     # Calculate absolute differences
#     bpm_diff = abs(bpm1 - bpm2)
#     spectral_diff = abs(spectral1 - spectral2)
#     loudness_diff = abs(loudness1 - loudness2)
#     dynamic_diff = abs(dynamic1 - dynamic2)
    
#     # Normalize differences to 0-1 scale, then convert to similarity (1 - normalized_diff)
#     # BPM: Normalize by 200 (max reasonable difference)
#     bpm_similarity = 1.0 - min(bpm_diff / 200.0, 1.0)
    
#     # Spectral Centroid: Normalize by 10000 Hz (full audible spectrum range for music)
#     spectral_similarity = 1.0 - min(spectral_diff / 10000.0, 1.0)
    
#     # Loudness: Normalize by 60 LUFS (typical range is -60 to 0)
#     loudness_similarity = 1.0 - min(loudness_diff / 60.0, 1.0)
    
#     # Dynamic Complexity: Already in 0-1 range
#     dynamic_similarity = 1.0 - dynamic_diff
    
#     # Calculate weighted overall similarity
#     # Equal weights for all features (can be adjusted based on importance)
#     weights = {
#         'bpm': 0.25,
#         'spectral': 0.25,
#         'loudness': 0.25,
#         'dynamic': 0.25
#     }
    
#     overall_similarity = (
#         weights['bpm'] * bpm_similarity +
#         weights['spectral'] * spectral_similarity +
#         weights['loudness'] * loudness_similarity +
#         weights['dynamic'] * dynamic_similarity
#     )
    
#     # Create breakdown dict
#     breakdown = {
#         'bpm_difference': round(bpm_diff, 2),
#         'bpm_similarity': round(bpm_similarity, 4),
#         'spectral_difference': round(spectral_diff, 2),
#         'spectral_similarity': round(spectral_similarity, 4),
#         'loudness_difference': round(loudness_diff, 2),
#         'loudness_similarity': round(loudness_similarity, 4),
#         'dynamic_difference': round(dynamic_diff, 4),
#         'dynamic_similarity': round(dynamic_similarity, 4),
#         'overall_feature_similarity': round(overall_similarity, 4)
#     }
    
#     return overall_similarity, breakdown


# def combined_similarity(fp1: Dict, fp2: Dict, 
#                        embedding_weight: float = 0.7,
#                        feature_weight: float = 0.3) -> Tuple[float, Dict]:
#     """
#     Calculate combined similarity score using both embeddings and audio features.
    
#     Supports multiple fingerprint formats:
#     - Direct format: fp['embeddings'] or fp['embedding_summary']['sample']
#     - Nested format: fp['fingerprint']['embeddings']
    
#     Args:
#         fp1: First fingerprint dict
#         fp2: Second fingerprint dict
#         embedding_weight: Weight for embedding similarity (default: 0.7)
#         feature_weight: Weight for feature similarity (default: 0.3)
    
#     Returns:
#         Tuple of:
#         - combined_score: Overall similarity (0.0-1.0)
#         - breakdown: Dict with detailed scoring breakdown
    
#     Raises:
#         ValueError: If weights don't sum to 1.0 or fingerprints are invalid
#     """
    
#     # Validate weights
#     if not np.isclose(embedding_weight + feature_weight, 1.0):
#         raise ValueError(f"Weights must sum to 1.0, got: {embedding_weight + feature_weight}")
    
#     if embedding_weight < 0 or feature_weight < 0:
#         raise ValueError("Weights must be non-negative")
    
#     # Extract embeddings (handle multiple formats)
#     def get_embeddings(fp):
#         # Try direct 'embeddings' key
#         if 'embeddings' in fp:
#             return fp['embeddings']
#         # Try 'embedding_summary' nested structure
#         elif 'embedding_summary' in fp and 'sample' in fp['embedding_summary']:
#             return fp['embedding_summary']['sample']
#         # Try nested 'fingerprint' structure
#         elif 'fingerprint' in fp:
#             if 'embeddings' in fp['fingerprint']:
#                 return fp['fingerprint']['embeddings']
#             elif 'embedding_summary' in fp['fingerprint']:
#                 return fp['fingerprint']['embedding_summary']['sample']
        
#         raise ValueError(f"Could not find embeddings in fingerprint. Available keys: {list(fp.keys())}")
    
#     emb1 = get_embeddings(fp1)
#     emb2 = get_embeddings(fp2)
    
#     # Calculate embedding similarity
#     emb_similarity = cosine_similarity(emb1, emb2)
    
#     # Calculate feature similarity
#     feature_similarity, feature_breakdown = feature_distance(fp1, fp2)
    
#     # Calculate weighted combined score
#     combined_score = (
#         embedding_weight * emb_similarity +
#         feature_weight * feature_similarity
#     )
    
#     # Create comprehensive breakdown
#     breakdown = {
#         'combined_similarity': round(combined_score, 4),
#         'embedding_similarity': round(emb_similarity, 4),
#         'feature_similarity': round(feature_similarity, 4),
#         'weights': {
#             'embedding_weight': embedding_weight,
#             'feature_weight': feature_weight
#         },
#         'feature_breakdown': feature_breakdown
#     }
    
#     return combined_score, breakdown


# # Testing utilities
# def test_similarity_functions():
#     """
#     Test similarity functions with sample data.
#     Run this to verify the module is working correctly.
#     """
#     print("Testing Similarity Functions\n" + "="*50)
    
#     # Test 1: Identical embeddings
#     print("\n1. Testing identical embeddings:")
#     emb1 = np.random.rand(200)
#     emb2 = emb1.copy()
#     similarity = cosine_similarity(emb1, emb2)
#     print(f"   Similarity: {similarity:.4f} (expected: ~1.0)")
#     assert similarity > 0.99, "Identical embeddings should have similarity ~1.0"
    
#     # Test 2: Opposite embeddings
#     print("\n2. Testing opposite embeddings:")
#     emb1 = np.ones(200)
#     emb2 = -np.ones(200)
#     similarity = cosine_similarity(emb1, emb2)
#     print(f"   Similarity: {similarity:.4f} (expected: ~0.0)")
#     assert similarity < 0.1, "Opposite embeddings should have similarity ~0.0"
    
#     # Test 3: Random embeddings
#     print("\n3. Testing random embeddings:")
#     emb1 = np.random.rand(200)
#     emb2 = np.random.rand(200)
#     similarity = cosine_similarity(emb1, emb2)
#     print(f"   Similarity: {similarity:.4f} (expected: 0.3-0.7)")
    
#     # Test 4: Identical features
#     print("\n4. Testing identical audio features:")
#     fp1 = {
#         'bpm': 128.0,
#         'spectral_centroid': 2800.0,
#         'loudness': -8.0,
#         'dynamic_complexity': 0.65
#     }
#     fp2 = fp1.copy()
#     similarity, breakdown = feature_distance(fp1, fp2)
#     print(f"   Similarity: {similarity:.4f} (expected: 1.0)")
#     print(f"   Breakdown: {breakdown}")
#     assert similarity == 1.0, "Identical features should have similarity 1.0"
    
#     # Test 5: Very different features
#     print("\n5. Testing very different audio features:")
#     fp1 = {
#         'bpm': 60.0,
#         'spectral_centroid': 1000.0,
#         'loudness': -40.0,
#         'dynamic_complexity': 0.2
#     }
#     fp2 = {
#         'bpm': 180.0,
#         'spectral_centroid': 8000.0,
#         'loudness': -5.0,
#         'dynamic_complexity': 0.9
#     }
#     similarity, breakdown = feature_distance(fp1, fp2)
#     print(f"   Similarity: {similarity:.4f} (expected: <0.5)")
#     print(f"   Breakdown: {breakdown}")
    
#     # Test 6: Combined similarity
#     print("\n6. Testing combined similarity:")
#     fp1 = {
#         'embeddings': np.random.rand(200),
#         'bpm': 128.0,
#         'spectral_centroid': 2800.0,
#         'loudness': -8.0,
#         'dynamic_complexity': 0.65
#     }
#     fp2 = {
#         'embeddings': fp1['embeddings'].copy(),  # Same embeddings
#         'bpm': 130.0,  # Slightly different BPM
#         'spectral_centroid': 2900.0,
#         'loudness': -9.0,
#         'dynamic_complexity': 0.68
#     }
#     combined, breakdown = combined_similarity(fp1, fp2)
#     print(f"   Combined similarity: {combined:.4f}")
#     print(f"   Breakdown:")
#     for key, value in breakdown.items():
#         if key != 'feature_breakdown':
#             print(f"      {key}: {value}")
    
#     print("\n" + "="*50)
#     print("All tests passed! ✓")
# if __name__ == "__main__":
#     # Run tests when script is executed directly
#     #test_similarity_functions()
#     file_path = '/workspace/fingerprints.json'
#     second_path = '/workspace/slowdown.json'

#     # Decode the JSON file
#     with open(file_path, 'r') as f:
#         data = json.load(f)
#     with open(second_path, 'r') as f:
#         second_data = json.load(f)

#     # Retrieve the first instance (if it's a list)
#     if isinstance(data, list) and data:
#         first_instance = data[0]
#         print(combined_similarity(first_instance["fingerprint"], second_data))
        
#         #pretty_json = json.dumps(first_instance, indent=4)
#         #print(pretty_json)
#     else:
#         print("The JSON is not a list or is empty.")

#============ NEW VERSION
"""
Fingerprint Comparison Engine
Calculates similarity between audio fingerprints using embedding and feature distance metrics.
"""

import numpy as np
from typing import Dict, Tuple, List
import json
from pathlib import Path


def cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Calculate cosine similarity between two embedding vectors or matrices.
    
    Handles both:
    - 1D vectors: shape (200,)
    - 2D matrices: shape (time_segments, 200)
    
    For 2D matrices, computes the mean embedding across time then compares.
    
    Args:
        embedding1: First embedding (numpy array, 1D or 2D)
        embedding2: Second embedding (numpy array, 1D or 2D)
    
    Returns:
        Similarity score between 0.0 and 1.0 (1.0 = identical)
    
    Raises:
        ValueError: If embeddings have incompatible dimensions
    """
    # Convert to numpy arrays if needed
    emb1 = np.array(embedding1)
    emb2 = np.array(embedding2)
    
    # Handle 2D embeddings (time_segments x features)
    # Take mean across time dimension to get single representative vector
    if len(emb1.shape) == 2:
        emb1 = np.mean(emb1, axis=0)
    
    if len(emb2.shape) == 2:
        emb2 = np.mean(emb2, axis=0)
    
    # Now both should be 1D
    if len(emb1.shape) != 1 or len(emb2.shape) != 1:
        raise ValueError(f"After processing, embeddings must be 1D. Got shapes: {emb1.shape}, {emb2.shape}")
    
    # Validate feature dimensions match
    if emb1.shape != emb2.shape:
        raise ValueError(f"Embedding feature dimensions must match: {emb1.shape} vs {emb2.shape}")
    
    # Calculate norms
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)
    
    # Handle zero vectors
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    # Calculate cosine similarity
    dot_product = np.dot(emb1, emb2)
    similarity = dot_product / (norm1 * norm2)
    
    # Clamp to [0, 1] range (cosine similarity is naturally in [-1, 1])
    # We map [-1, 1] to [0, 1] where 1 = identical, 0 = opposite
    similarity = (similarity + 1.0) / 2.0
    
    return float(np.clip(similarity, 0.0, 1.0))

def feature_distance(fp1: Dict, fp2: Dict, use_nested: bool = True) -> Tuple[float, Dict[str, float]]:
    """
    Calculate normalized distance between audio features.
    Returns a similarity score (0.0-1.0) where 1.0 = identical.
    
    Supports both direct and nested fingerprint formats:
    - Direct: fp['bpm'], fp['spectral_centroid'], etc.
    - Nested: fp['fingerprint']['bpm'], fp['fingerprint']['spectral_centroid'], etc.
    
    Args:
        fp1: First fingerprint dict with keys: bpm, spectral_centroid, loudness, dynamic_complexity
        fp2: Second fingerprint dict with same structure
        use_nested: If True, looks for features in fp['fingerprint']. If False, looks at top level.
    
    Returns:
        Tuple of:
        - overall_similarity: Combined similarity score (0.0-1.0)
        - breakdown: Dict with individual feature differences and similarities
    
    Feature Normalization Ranges (used to convert differences to 0-1 scale):
    - BPM: 0-200 range (typical music BPM)
    - Spectral Centroid: 0-1.0 range (normalized by Essentia)
    - Loudness: 0-10000 range (Essentia loudness values)
    - Dynamic Complexity: -60 to 0 range (dB scale)
    """
    
    # Helper function to extract features with fallback
    def get_feature(fp, key, default):
        if use_nested and 'fingerprint' in fp:
            return fp['fingerprint'].get(key, default)
        return fp.get(key, default)
    
    # Extract features with proper defaults
    bpm1 = get_feature(fp1, 'bpm', 120.0)
    bpm2 = get_feature(fp2, 'bpm', 120.0)
    
    # Handle both spectral_centroid and spectral_centroid_mean
    spectral1 = get_feature(fp1, 'spectral_centroid_mean', get_feature(fp1, 'spectral_centroid', 0.5))
    spectral2 = get_feature(fp2, 'spectral_centroid_mean', get_feature(fp2, 'spectral_centroid', 0.5))
    
    loudness1 = get_feature(fp1, 'loudness', 3000.0)
    loudness2 = get_feature(fp2, 'loudness', 3000.0)
    
    dynamic1 = get_feature(fp1, 'dynamic_complexity', -20.0)
    dynamic2 = get_feature(fp2, 'dynamic_complexity', -20.0)
    
    # Calculate absolute differences
    bpm_diff = abs(bpm1 - bpm2)
    spectral_diff = abs(spectral1 - spectral2)
    loudness_diff = abs(loudness1 - loudness2)
    dynamic_diff = abs(dynamic1 - dynamic2)
    
    # Normalize differences to 0-1 scale, then convert to similarity (1 - normalized_diff)
    # BPM: Normalize by 200 (max reasonable difference)
    bpm_similarity = 1.0 - min(bpm_diff / 200.0, 1.0)
    
    # Spectral Centroid: Already normalized 0-1, so use directly
    spectral_similarity = 1.0 - min(spectral_diff / 1.0, 1.0)
    
    # Loudness: Normalize by 10000 (typical range in Essentia)
    loudness_similarity = 1.0 - min(loudness_diff / 10000.0, 1.0)
    
    # Dynamic Complexity: Normalize by 60 dB range (-60 to 0)
    dynamic_similarity = 1.0 - min(dynamic_diff / 60.0, 1.0)
    
    # Calculate weighted overall similarity
    # Equal weights for all features (can be adjusted based on importance)
    weights = {
        'bpm': 0.25,
        'spectral': 0.25,
        'loudness': 0.25,
        'dynamic': 0.25
    }
    
    overall_similarity = (
        weights['bpm'] * bpm_similarity +
        weights['spectral'] * spectral_similarity +
        weights['loudness'] * loudness_similarity +
        weights['dynamic'] * dynamic_similarity
    )
    
    # Create breakdown dict
    breakdown = {
        'bpm_difference': round(bpm_diff, 2),
        'bpm_similarity': round(bpm_similarity, 4),
        'spectral_difference': round(spectral_diff, 4),
        'spectral_similarity': round(spectral_similarity, 4),
        'loudness_difference': round(loudness_diff, 2),
        'loudness_similarity': round(loudness_similarity, 4),
        'dynamic_difference': round(dynamic_diff, 2),
        'dynamic_similarity': round(dynamic_similarity, 4),
        'overall_feature_similarity': round(overall_similarity, 4)
    }
    
    return overall_similarity, breakdown

def combined_similarity(fp1: Dict, fp2: Dict, 
                       embedding_weight: float = 0.7,
                       feature_weight: float = 0.3) -> Tuple[float, Dict]:
    """
    Calculate combined similarity score using both embeddings and audio features.
    
    Supports multiple fingerprint formats:
    - Direct format: fp['embeddings'] or fp['embedding_summary']['sample']
    - Nested format: fp['fingerprint']['embeddings']
    
    Args:
        fp1: First fingerprint dict
        fp2: Second fingerprint dict
        embedding_weight: Weight for embedding similarity (default: 0.7)
        feature_weight: Weight for feature similarity (default: 0.3)
    
    Returns:
        Tuple of:
        - combined_score: Overall similarity (0.0-1.0)
        - breakdown: Dict with detailed scoring breakdown
    
    Raises:
        ValueError: If weights don't sum to 1.0 or fingerprints are invalid
    """
    
    # Validate weights
    if not np.isclose(embedding_weight + feature_weight, 1.0):
        raise ValueError(f"Weights must sum to 1.0, got: {embedding_weight + feature_weight}")
    
    if embedding_weight < 0 or feature_weight < 0:
        raise ValueError("Weights must be non-negative")
    
    # Extract embeddings (handle multiple formats)
    def get_embeddings(fp):
        # Try direct 'embeddings' key
        if 'embeddings' in fp:
            return fp['embeddings']
        # Try 'embedding_summary' nested structure
        elif 'embedding_summary' in fp and 'sample' in fp['embedding_summary']:
            return fp['embedding_summary']['sample']
        # Try nested 'fingerprint' structure
        elif 'fingerprint' in fp:
            if 'embeddings' in fp['fingerprint']:
                return fp['fingerprint']['embeddings']
            elif 'embedding_summary' in fp['fingerprint']:
                return fp['fingerprint']['embedding_summary']['sample']
        
        raise ValueError(f"Could not find embeddings in fingerprint. Available keys: {list(fp.keys())}")
    
    emb1 = get_embeddings(fp1)
    emb2 = get_embeddings(fp2)
    
    # Calculate embedding similarity
    emb_similarity = cosine_similarity(emb1, emb2)
    
    # Calculate feature similarity
    feature_similarity, feature_breakdown = feature_distance(fp1, fp2)
    
    # Calculate weighted combined score
    combined_score = (
        embedding_weight * emb_similarity +
        feature_weight * feature_similarity
    )
    
    # Create comprehensive breakdown
    breakdown = {
        'combined_similarity': round(combined_score, 4),
        'embedding_similarity': round(emb_similarity, 4),
        'feature_similarity': round(feature_similarity, 4),
        'weights': {
            'embedding_weight': embedding_weight,
            'feature_weight': feature_weight
        },
        'feature_breakdown': feature_breakdown
    }
    
    return combined_score, breakdown

def find_top_five_matches(uploaded_fingerprint: Dict, 
                       database_path: str,
                       embedding_weight: float = 0.7,
                       feature_weight: float = 0.3) -> List[Dict]:
    """
    Find the top 5 most similar tracks from the database.
    
    Args:
        uploaded_fingerprint: Fingerprint dict of the uploaded track
        database_path: Path to JSON file containing reference track database
        embedding_weight: Weight for embedding similarity (default: 0.7)
        feature_weight: Weight for feature similarity (default: 0.3)
    
    Returns:
        List of 5 dicts, sorted by similarity (highest first), each containing:
        - track: Dict with metadata (track_id, name, artist)
        - similarity_score: Overall combined similarity (0.0-1.0)
        - matching_features: Detailed breakdown of similarity components
    
    Raises:
        FileNotFoundError: If database file doesn't exist
        ValueError: If database is empty or invalid format
    """
    
    # Load database
    db_path = Path(database_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {database_path}")
    
    with open(db_path, 'r') as f:
        database = json.load(f)
    
    # Validate database
    if not database:
        raise ValueError("Database is empty")
    
    if isinstance(database, list):
        # Convert list to dict using track_id as key
        database_dict = {}
        for item in database:
            track_id = item.get('track_id', f"track_{len(database_dict)}")
            database_dict[track_id] = item
        database = database_dict
    elif not isinstance(database, dict):
        raise ValueError(f"Database must be a list or dict, got {type(database)}")
    
    
    # Calculate similarity for all tracks
    results = []
    
    for track_id, track_data in database.items():
        try:
            # Get reference fingerprint
            # Handle both direct format and nested 'fingerprint' key
            if 'fingerprint' in track_data:
                ref_fingerprint = track_data['fingerprint']
            else:
                ref_fingerprint = track_data
            
            # Calculate combined similarity
            similarity, breakdown = combined_similarity(
                uploaded_fingerprint,
                ref_fingerprint,
                embedding_weight=embedding_weight,
                feature_weight=feature_weight
            )
            
            # Extract metadata
            metadata = track_data.get('metadata', {})
            track_name = metadata.get('name', metadata.get('track_name', 'Unknown Track'))
            artist_name = metadata.get('artist', metadata.get('artist_name', 'Unknown Artist'))
            
            # Build result entry
            result = {
                'track': {
                    'track_id': track_id,
                    'name': track_name,
                    'artist': artist_name
                },
                'track_data': track_data['fingerprint'],
                'similarity_score': breakdown['combined_similarity'],
                'matching_features': {
                    'embedding_similarity': breakdown['embedding_similarity'],
                    'feature_similarity': breakdown['feature_similarity'],
                    'bpm_difference': breakdown['feature_breakdown']['bpm_difference'],
                    'spectral_match': breakdown['feature_breakdown']['spectral_similarity'],
                    'loudness_difference': breakdown['feature_breakdown']['loudness_difference'],
                    'dynamic_match': breakdown['feature_breakdown']['dynamic_similarity']
                }
            }
            
            results.append(result)
            
        except Exception as e:
            # Log error but continue processing other tracks
            print(f"Warning: Failed to compare with track {track_id}: {str(e)}")
            continue
    
    # Check if we got any valid results
    if not results:
        raise ValueError("No valid comparisons could be made. Check database format and uploaded fingerprint.")
    
    # Sort by similarity score (highest first)
    results.sort(key=lambda x: x['similarity_score'], reverse=True)
    
    # Return top 5 (or fewer if database has < 5 tracks)
    top_5 = results[:5]
    
    return top_5

def format_match_results(matches: List[Dict]) -> str:
    """
    Format top-5 match results as a human-readable string.
    
    Args:
        matches: List of match dicts from find_top_five_matches()
    
    Returns:
        Formatted string suitable for printing
    """
    output = ["=" * 60]
    output.append("TOP 5 MATCHING TRACKS")
    output.append("=" * 60)
    
    for i, match in enumerate(matches, 1):
        track = match['track']
        score = match['similarity_score']
        features = match['matching_features']
        
        output.append(f"\n{i}. {track['name']} - {track['artist']}")
        output.append(f"   Track ID: {track['track_id']}")
        output.append(f"   Overall Similarity: {score:.1%}")
        output.append(f"   ")
        output.append(f"   Embedding Similarity: {features['embedding_similarity']:.1%}")
        output.append(f"   Feature Similarity:   {features['feature_similarity']:.1%}")
        output.append(f"   ")
        output.append(f"   BPM Difference:      {features['bpm_difference']:.1f}")
        output.append(f"   Spectral Match:      {features['spectral_match']:.1%}")
        output.append(f"   Loudness Difference: {features['loudness_difference']:.1f}")
        output.append(f"   Dynamic Match:       {features['dynamic_match']:.1%}")
        output.append(f" Track Fingerprint Data: {json.dumps(match['track_data'], indent=4)}")
    
    output.append("\n" + "=" * 60)
    
    return "\n".join(output)


# Testing utilities
def test_similarity_functions():
    """
    Test similarity functions with sample data.
    Run this to verify the module is working correctly.
    """
    print("Testing Similarity Functions\n" + "="*50)
    
    # Test 1: Identical embeddings
    print("\n1. Testing identical embeddings:")
    emb1 = np.random.rand(200)
    emb2 = emb1.copy()
    similarity = cosine_similarity(emb1, emb2)
    print(f"   Similarity: {similarity:.4f} (expected: ~1.0)")
    assert similarity > 0.99, "Identical embeddings should have similarity ~1.0"
    
    # Test 2: Opposite embeddings
    print("\n2. Testing opposite embeddings:")
    emb1 = np.ones(200)
    emb2 = -np.ones(200)
    similarity = cosine_similarity(emb1, emb2)
    print(f"   Similarity: {similarity:.4f} (expected: ~0.0)")
    assert similarity < 0.1, "Opposite embeddings should have similarity ~0.0"
    
    # Test 3: Random embeddings
    print("\n3. Testing random embeddings:")
    emb1 = np.random.rand(200)
    emb2 = np.random.rand(200)
    similarity = cosine_similarity(emb1, emb2)
    print(f"   Similarity: {similarity:.4f} (expected: 0.3-0.7)")
    
    # Test 4: 2D embeddings (time-series)
    print("\n4. Testing 2D embeddings (time-series):")
    emb1 = np.random.rand(126, 200)  # 126 time segments
    emb2 = np.random.rand(158, 200)  # 158 time segments
    similarity = cosine_similarity(emb1, emb2)
    print(f"   Similarity: {similarity:.4f} (should handle different time lengths)")
    
    # Test 5: Identical features
    print("\n5. Testing identical audio features:")
    fp1 = {
        'bpm': 128.0,
        'spectral_centroid_mean': 0.5,
        'loudness': 3000.0,
        'dynamic_complexity': -20.0
    }
    fp2 = fp1.copy()
    similarity, breakdown = feature_distance(fp1, fp2, use_nested=False)
    print(f"   Similarity: {similarity:.4f} (expected: 1.0)")
    assert similarity == 1.0, "Identical features should have similarity 1.0"
    
    # Test 6: Very different features
    print("\n6. Testing very different audio features:")
    fp1 = {
        'bpm': 60.0,
        'spectral_centroid_mean': 0.2,
        'loudness': 1000.0,
        'dynamic_complexity': -40.0
    }
    fp2 = {
        'bpm': 180.0,
        'spectral_centroid_mean': 0.9,
        'loudness': 8000.0,
        'dynamic_complexity': -5.0
    }
    similarity, breakdown = feature_distance(fp1, fp2, use_nested=False)
    print(f"   Similarity: {similarity:.4f} (expected: <0.5)")
    
    # Test 7: Combined similarity with real format
    print("\n7. Testing combined similarity (real fingerprint format):")
    fp1 = {
        'bpm': 128.0,
        'spectral_centroid_mean': 0.5,
        'loudness': 3000.0,
        'dynamic_complexity': -20.0,
        'embedding_summary': {
            'sample': np.random.rand(126, 200)
        }
    }
    fp2 = {
        'bpm': 130.0,
        'spectral_centroid_mean': 0.52,
        'loudness': 3100.0,
        'dynamic_complexity': -21.0,
        'embedding_summary': {
            'sample': np.random.rand(158, 200)
        }
    }
    combined, breakdown = combined_similarity(fp1, fp2)
    print(f"   Combined similarity: {combined:.4f}")
    print(f"   Embedding: {breakdown['embedding_similarity']:.4f}")
    print(f"   Features: {breakdown['feature_similarity']:.4f}")
    
    print("\n" + "="*50)
    print("All tests passed! ✓")

def test_find_top_five_matches():
    """
    Test the find_top_five_matches function with mock data.
    """
    print("\n\nTesting Top-5 Match Finder\n" + "="*50)
    
    # Create mock database
    print("\n1. Creating mock database with 10 tracks...")
    mock_db = {}
    
    for i in range(10):
        track_id = f"track_{i:03d}"
        mock_db[track_id] = {
            'metadata': {
                'name': f'Test Track {i}',
                'artist': f'Artist {i}'
            },
            'fingerprint': {
                'bpm': 120 + (i * 5),
                'spectral_centroid_mean': 0.4 + (i * 0.05),
                'loudness': 2500 + (i * 200),
                'dynamic_complexity': -25 + i,
                'embedding_summary': {
                    'sample': np.random.rand(100 + i*10, 200)
                }
            }
        }
    
    # Save mock database
    db_path = '/tmp/test_database.json'
    
    # Convert numpy arrays to lists for JSON serialization
    db_for_json = {}
    for track_id, data in mock_db.items():
        db_for_json[track_id] = {
            'metadata': data['metadata'],
            'fingerprint': {
                'bpm': data['fingerprint']['bpm'],
                'spectral_centroid_mean': data['fingerprint']['spectral_centroid_mean'],
                'loudness': data['fingerprint']['loudness'],
                'dynamic_complexity': data['fingerprint']['dynamic_complexity'],
                'embedding_summary': {
                    'sample': data['fingerprint']['embedding_summary']['sample'].tolist()
                }
            }
        }
    
    with open(db_path, 'w') as f:
        json.dump(db_for_json, f)
    
    print(f"   Created database at: {db_path}")
    
    # Create uploaded track (similar to track_003)
    print("\n2. Creating uploaded track fingerprint...")
    uploaded = {
        'bpm': 135.0,  # Close to track_003 (135 BPM)
        'spectral_centroid_mean': 0.55,
        'loudness': 3100.0,
        'dynamic_complexity': -22.0,
        'embedding_summary': {
            'sample': np.random.rand(120, 200)
        }
    }
    
    # Find matches
    print("\n3. Finding top 5 matches...")
    matches = find_top_five_matches(uploaded, db_path)
    
    print(f"\n   Found {len(matches)} matches")
    
    # Display results
    print(format_match_results(matches))
    
    # Cleanup
    import os
    os.remove(db_path)
    
    print("\n" + "="*50)
    print("Top-5 match finder test complete! ✓")

def test_similarity_functions():
    """
    Test similarity functions with sample data.
    Run this to verify the module is working correctly.
    """
    print("Testing Similarity Functions\n" + "="*50)
    
    # Test 1: Identical embeddings
    print("\n1. Testing identical embeddings:")
    emb1 = np.random.rand(200)
    emb2 = emb1.copy()
    similarity = cosine_similarity(emb1, emb2)
    print(f"   Similarity: {similarity:.4f} (expected: ~1.0)")
    assert similarity > 0.99, "Identical embeddings should have similarity ~1.0"
    print("   ✓ PASSED")
    
    # Test 2: Opposite embeddings
    print("\n2. Testing opposite embeddings:")
    emb1 = np.ones(200)
    emb2 = -np.ones(200)
    similarity = cosine_similarity(emb1, emb2)
    print(f"   Similarity: {similarity:.4f} (expected: ~0.0)")
    assert similarity < 0.1, "Opposite embeddings should have similarity ~0.0"
    print("   ✓ PASSED")
    
    # Test 3: Random embeddings
    print("\n3. Testing random embeddings:")
    emb1 = np.random.rand(200)
    emb2 = np.random.rand(200)
    similarity = cosine_similarity(emb1, emb2)
    print(f"   Similarity: {similarity:.4f} (expected: 0.3-0.7)")
    print("   ✓ PASSED")
    
    # Test 4: 2D embeddings (time-series)
    print("\n4. Testing 2D embeddings (time-series):")
    emb1 = np.random.rand(126, 200)  # 126 time segments
    emb2 = np.random.rand(158, 200)  # 158 time segments
    similarity = cosine_similarity(emb1, emb2)
    print(f"   Similarity: {similarity:.4f} (should handle different time lengths)")
    print("   ✓ PASSED")
    
    # Test 5: Identical features
    print("\n5. Testing identical audio features:")
    fp1 = {
        'bpm': 128.0,
        'spectral_centroid_mean': 0.5,
        'loudness': 3000.0,
        'dynamic_complexity': -20.0
    }
    fp2 = fp1.copy()
    similarity, breakdown = feature_distance(fp1, fp2, use_nested=False)
    print(f"   Similarity: {similarity:.4f} (expected: 1.0)")
    assert similarity == 1.0, "Identical features should have similarity 1.0"
    print("   ✓ PASSED")
    
    # Test 6: Very different features
    print("\n6. Testing very different audio features:")
    fp1 = {
        'bpm': 60.0,
        'spectral_centroid_mean': 0.2,
        'loudness': 1000.0,
        'dynamic_complexity': -40.0
    }
    fp2 = {
        'bpm': 180.0,
        'spectral_centroid_mean': 0.9,
        'loudness': 8000.0,
        'dynamic_complexity': -5.0
    }
    similarity, breakdown = feature_distance(fp1, fp2, use_nested=False)
    print(f"   Similarity: {similarity:.4f} (expected: <0.5)")
    print("   ✓ PASSED")
    
    # Test 7: Combined similarity with real format
    print("\n7. Testing combined similarity (real fingerprint format):")
    fp1 = {
        'bpm': 128.0,
        'spectral_centroid_mean': 0.5,
        'loudness': 3000.0,
        'dynamic_complexity': -20.0,
        'embedding_summary': {
            'sample': np.random.rand(126, 200)
        }
    }
    fp2 = {
        'bpm': 130.0,
        'spectral_centroid_mean': 0.52,
        'loudness': 3100.0,
        'dynamic_complexity': -21.0,
        'embedding_summary': {
            'sample': np.random.rand(158, 200)
        }
    }
    combined, breakdown = combined_similarity(fp1, fp2)
    print(f"   Combined similarity: {combined:.4f}")
    print(f"   Embedding: {breakdown['embedding_similarity']:.4f}")
    print(f"   Features: {breakdown['feature_similarity']:.4f}")
    print("   ✓ PASSED")
    
    print("\n" + "="*50)
    print("All basic similarity tests passed! ✓")

def test_identical_fingerprints():
    """
    Test: Identical fingerprints return ~1.0 similarity
    """
    print("\n\nTest: Identical Fingerprints Return ~1.0\n" + "="*50)
    
    # Create a fingerprint
    fp1 = {
        'bpm': 128.0,
        'spectral_centroid_mean': 0.5,
        'loudness': 3000.0,
        'dynamic_complexity': -20.0,
        'embedding_summary': {
            'sample': np.random.rand(120, 200)
        }
    }
    
    # Create identical copy
    fp2 = {
        'bpm': fp1['bpm'],
        'spectral_centroid_mean': fp1['spectral_centroid_mean'],
        'loudness': fp1['loudness'],
        'dynamic_complexity': fp1['dynamic_complexity'],
        'embedding_summary': {
            'sample': fp1['embedding_summary']['sample'].copy()
        }
    }
    
    # Calculate similarity
    similarity, breakdown = combined_similarity(fp1, fp2)
    
    print(f"Combined Similarity: {similarity:.4f}")
    print(f"Expected: ~1.0")
    
    # Assert
    assert similarity > 0.99, f"Identical fingerprints should return ~1.0, got {similarity}"
    
    print("✓ PASSED: Identical fingerprints return {:.4f}".format(similarity))

def test_very_different_genres():
    """
    Test: Very different genres return <0.3 similarity
    """
    print("\n\nTest: Very Different Genres Return <0.3\n" + "="*50)
    
    # Create "Electronic House" fingerprint
    # Characteristics: Fast BPM, bright (high spectral), loud, high energy
    house_track = {
        'bpm': 128.0,
        'spectral_centroid_mean': 0.75,  # Bright, lots of high frequencies
        'loudness': 5000.0,  # Loud
        'dynamic_complexity': -10.0,  # High energy
        'embedding_summary': {
            'sample': np.random.rand(120, 200) * 2.0  # High values = electronic
        }
    }
    
    # Create "Acoustic Jazz" fingerprint
    # Characteristics: Slow BPM, warm (low spectral), quiet, low energy
    jazz_track = {
        'bpm': 80.0,
        'spectral_centroid_mean': 0.25,  # Warm, natural instruments
        'loudness': 1500.0,  # Quieter
        'dynamic_complexity': -35.0,  # Lower energy
        'embedding_summary': {
            'sample': np.random.rand(120, 200) * -1.5  # Low/negative values = acoustic
        }
    }
    
    # Calculate similarity
    similarity, breakdown = combined_similarity(house_track, jazz_track)
    
    print(f"House Track: BPM={house_track['bpm']}, Spectral={house_track['spectral_centroid_mean']}")
    print(f"Jazz Track:  BPM={jazz_track['bpm']}, Spectral={jazz_track['spectral_centroid_mean']}")
    print(f"\nCombined Similarity: {similarity:.4f}")
    print(f"Expected: <0.3")
    print(f"\nBreakdown:")
    print(f"  Embedding Similarity: {breakdown['embedding_similarity']:.4f}")
    print(f"  Feature Similarity: {breakdown['feature_similarity']:.4f}")
    
    # Assert
    assert similarity < 0.3, f"Very different genres should return <0.3, got {similarity}"
    
    print("\n✓ PASSED: Very different genres return {:.4f}".format(similarity))

def test_top_5_properly_sorted():
    """
    Test: Top 5 matches are properly sorted by similarity (highest first)
    """
    print("\n\nTest: Top 5 Properly Sorted\n" + "="*50)
    
    # Create uploaded track
    uploaded = {
        'bpm': 120.0,
        'spectral_centroid_mean': 0.5,
        'loudness': 3000.0,
        'dynamic_complexity': -20.0,
        'embedding_summary': {
            'sample': np.random.rand(100, 200)
        }
    }
    
    # Create database with tracks of varying similarity
    database = []
    
    for i in range(10):
        # Create tracks with increasing differences from uploaded track
        # Track 0 = most similar, Track 9 = least similar
        track = {
            'track_id': f'track_{i:03d}',
            'metadata': {
                'name': f'Test Track {i}',
                'artist': f'Artist {i}'
            },
            'fingerprint': {
                'bpm': 120.0 + (i * 10),  # Increasing BPM difference
                'spectral_centroid_mean': 0.5 + (i * 0.05),  # Increasing spectral difference
                'loudness': 3000.0 + (i * 500),  # Increasing loudness difference
                'dynamic_complexity': -20.0 + (i * 2),  # Increasing dynamic difference
                'embedding_summary': {
                    'sample': (uploaded['embedding_summary']['sample'] + 
                              np.random.rand(100, 200) * i * 0.3).tolist()  # Increasing embedding difference
                }
            }
        }
        database.append(track)
    
    # Save to temp file
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(database, f)
        temp_path = f.name
    
    # Find top 5 matches
    matches = find_top_five_matches(uploaded, temp_path)
    
    print(f"Found {len(matches)} matches")
    print("\nSimilarity scores:")
    for i, match in enumerate(matches):
        print(f"  {i+1}. {match['track']['name']}: {match['similarity_score']:.4f}")
    
    # Verify sorting
    for i in range(len(matches) - 1):
        assert matches[i]['similarity_score'] >= matches[i+1]['similarity_score'], \
            f"Matches not properly sorted: {matches[i]['similarity_score']} < {matches[i+1]['similarity_score']}"
    
    # Verify we got 5 matches
    assert len(matches) == 5, f"Expected 5 matches, got {len(matches)}"
    
    # Verify most similar track is first
    assert matches[0]['track']['track_id'] == 'track_000', \
        f"Most similar track should be track_000, got {matches[0]['track']['track_id']}"
    
    # Cleanup
    import os
    os.remove(temp_path)
    
    print("\n✓ PASSED: Top 5 properly sorted in descending order")

def test_edge_cases():
    """
    Test: Edge cases (empty database, single track)
    """
    print("\n\nTest: Edge Cases\n" + "="*50)
    
    # Create uploaded track
    uploaded = {
        'bpm': 120.0,
        'spectral_centroid_mean': 0.5,
        'loudness': 3000.0,
        'dynamic_complexity': -20.0,
        'embedding_summary': {
            'sample': np.random.rand(100, 200)
        }
    }
    
    import tempfile
    import os
    
    # Test 1: Empty database
    print("\n1. Testing empty database:")
    empty_db = []
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(empty_db, f)
        temp_path = f.name
    
    try:
        matches = find_top_five_matches(uploaded, temp_path)
        print("   ✗ FAILED: Should have raised ValueError for empty database")
        assert False, "Empty database should raise ValueError"
    except ValueError as e:
        print(f"   ✓ PASSED: Correctly raised ValueError: {str(e)}")
    finally:
        os.remove(temp_path)
    
    # Test 2: Single track database
    print("\n2. Testing single track database:")
    single_db = [{
        'track_id': 'track_001',
        'metadata': {'name': 'Only Track', 'artist': 'Solo Artist'},
        'fingerprint': {
            'bpm': 125.0,
            'spectral_centroid_mean': 0.55,
            'loudness': 3200.0,
            'dynamic_complexity': -22.0,
            'embedding_summary': {
                'sample': np.random.rand(100, 200).tolist()
            }
        }
    }]
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(single_db, f)
        temp_path = f.name
    
    try:
        matches = find_top_five_matches(uploaded, temp_path)
        assert len(matches) == 1, f"Expected 1 match, got {len(matches)}"
        assert matches[0]['track']['track_id'] == 'track_001'
        print(f"   ✓ PASSED: Returned 1 match with similarity {matches[0]['similarity_score']:.4f}")
    finally:
        os.remove(temp_path)
    
    # Test 3: Database with 3 tracks (fewer than 5)
    print("\n3. Testing database with 3 tracks (fewer than 5):")
    small_db = []
    for i in range(3):
        track = {
            'track_id': f'track_{i:03d}',
            'metadata': {'name': f'Track {i}', 'artist': f'Artist {i}'},
            'fingerprint': {
                'bpm': 120.0 + (i * 5),
                'spectral_centroid_mean': 0.5 + (i * 0.02),
                'loudness': 3000.0 + (i * 100),
                'dynamic_complexity': -20.0 + i,
                'embedding_summary': {
                    'sample': np.random.rand(100, 200).tolist()
                }
            }
        }
        small_db.append(track)
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(small_db, f)
        temp_path = f.name
    
    try:
        matches = find_top_five_matches(uploaded, temp_path)
        assert len(matches) == 3, f"Expected 3 matches, got {len(matches)}"
        print(f"   ✓ PASSED: Returned 3 matches (all available tracks)")
    finally:
        os.remove(temp_path)
    
    # Test 4: Non-existent database file
    print("\n4. Testing non-existent database file:")
    try:
        matches = find_top_five_matches(uploaded, '/path/does/not/exist.json')
        print("   ✗ FAILED: Should have raised FileNotFoundError")
        assert False, "Non-existent file should raise FileNotFoundError"
    except FileNotFoundError as e:
        print(f"   ✓ PASSED: Correctly raised FileNotFoundError")
    
    print("\n✓ ALL EDGE CASES PASSED")

if __name__ == "__main__":
    # Run all tests when script is executed directly
    # test_find_top_five_matches()
    # test_similarity_functions()
    # test_identical_fingerprints()
    # test_very_different_genres()
    # test_top_5_properly_sorted()
    # test_edge_cases()
    
    # print("\n" + "="*60)
    # print("ALL TESTS PASSED! ✓✓✓")
    # print("="*60)

    file_path = '/workspace/fingerprints.json'
    second_path = '/workspace/wrong.json'

    # Decode the JSON file
    with open(file_path, 'r') as f:
         data = json.load(f)
    with open(second_path, 'r') as f:
        second_data = json.load(f)

    topFive = find_top_five_matches(second_data, '/workspace/fingerprints.json')
    print(json.dumps(topFive, indent=4))
    #==============
    #Retrieve the first instance (if it's a list)
    if isinstance(data, list) and data:
        first_instance = data[0]
        # print(combined_similarity(first_instance["fingerprint"], second_data))
        
        #pretty_json = json.dumps(first_instance, indent=4)
        #print(pretty_json)
    else:
        print("The JSON is not a list or is empty.")