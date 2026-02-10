import json
import requests
from typing import Optional, Dict, List, Any
from dotenv import load_dotenv
import logging
import os
import time
from datetime import datetime

OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_TIMEOUT = 60  # seconds
MAX_RETRIES = 3
BACKOFF_BASE = 2  # exponential factor

# --- Logging Setup ---
logger = logging.getLogger("openai_client")
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

class OpenAIAPIError(Exception):
    """Base exception for OpenAI API errors."""


class OpenAIAuthenticationError(OpenAIAPIError):
    """Raised when API key is invalid or missing."""

class OpenAIRateLimitError(OpenAIAPIError):
    pass

class OpenAIConnectionError(OpenAIAPIError):
    """Raised when network-related errors occur."""


def query_openai(
    prompt: str,
    api_key: str,
    model: str = "gpt-4-turbo",
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
    """
    Send a prompt to the OpenAI Chat Completion API and return the response text.

    Args:
        prompt (str): User prompt
        api_key (str): OpenAI API key
        model (str): OpenAI chat model
        timeout (int): Request timeout in seconds

    Returns:
        str: Model response text

    Raises:
        OpenAIAuthenticationError
        OpenAIConnectionError
        OpenAIAPIError
    """

    if not api_key:
        raise OpenAIAuthenticationError("OpenAI API key is missing.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(f"Sending OpenAI request (attempt {attempt})")

            response = requests.post(
                OPENAI_API_URL,
                headers=headers,
                json=payload,
                timeout=timeout,
            )

            logger.info(
                f"Response received (status {response.status_code})"
            )

            # --- Auth Errors (No Retry) ---
            if response.status_code in (400, 401):
                logger.error("Invalid API key or bad request")
                raise OpenAIAuthenticationError(
                    "Invalid OpenAI API key or malformed request."
                )

            # --- Rate Limit (Retry) ---
            if response.status_code == 429:
                raise OpenAIRateLimitError("Rate limit exceeded.")

            # --- Server Errors (Retry) ---
            if response.status_code >= 500:
                raise OpenAIAPIError(
                    f"Server error {response.status_code}"
                )

            # --- Success ---
            data = response.json()
            return data["choices"][0]["message"]["content"]

        except OpenAIAuthenticationError:
            # Never retry auth issues
            raise
    
        except OpenAIRateLimitError as e:
            logger.warning(f"{e} – retrying...")
        except requests.exceptions.Timeout:
            logger.warning("Request timed out – retrying...")
        except requests.exceptions.RequestException as e:
            logger.warning(f"Connection error: {e}")
        except OpenAIAPIError as e:
            logger.warning(f"{e} – retrying...")

        # --- Backoff ---
        if attempt < MAX_RETRIES:
            sleep_time = BACKOFF_BASE ** (attempt - 1)
            logger.info(f"Waiting {sleep_time}s before retry")
            time.sleep(sleep_time)
    # --- Final Failure ---
    logger.error("All retry attempts failed")
    raise OpenAIAPIError(
        "Failed to get response from OpenAI after multiple attempts. "
        "Please try again later."
    )

SECTION_HEADERS = {
    "track_overview": ["track overview", "overview"],
    "reference_tracks": ["reference tracks", "references", "similar tracks"],
    "mixing_analysis": ["mixing analysis", "mix analysis"],
    "recommendations": ["recommendations", "suggestions", "next steps"],
}


def parse_llm_response(raw_response: str) -> Dict:
    """
    Parses a markdown-formatted LLM response into structured sections.

    Args:
        raw_response (str): Raw LLM markdown response

    Returns:
        dict: Parsed sections with graceful fallbacks
    """

    sections = {
        "track_overview": None,
        "reference_tracks": [],
        "mixing_analysis": None,
        "recommendations": None,
        "warnings": [], 
    }

    if not raw_response or not raw_response.strip():
        sections["warnings"].append("Empty LLM response")
        return sections

    # --- Normalize markdown ---
    text = raw_response.lower()
    lines = raw_response.splitlines()

    # --- Identify section line indices ---
    section_indices = {}

    for idx, line in enumerate(lines):
        clean = line.strip().lower().lstrip("# ").strip()
        for key, aliases in SECTION_HEADERS.items():
            if clean in aliases:
                section_indices[key] = idx

    # --- Extract section content ---
    sorted_sections = sorted(
        section_indices.items(), key=lambda x: x[1]
    )

    for i, (section, start_idx) in enumerate(sorted_sections):
        end_idx = (
            sorted_sections[i + 1][1]
            if i + 1 < len(sorted_sections)
            else len(lines)
        )
        content = "\n".join(lines[start_idx + 1 : end_idx]).strip()

        if section == "reference_tracks":
            sections["reference_tracks"] = _parse_reference_tracks(content)
        else:
            sections[section] = content if content else None

    # --- Validation ---
    if len(sections["reference_tracks"]) != 5:
        sections["warnings"].append(
            f"Expected 5 reference tracks, found {len(sections['reference_tracks'])}"
        )

    for key in ["track_overview", "mixing_analysis", "recommendations"]:
        if not sections[key]:
            sections["warnings"].append(f"Missing section: {key}")

    return sections


def _parse_reference_tracks(text: str) -> List[str]:
    """
    Attempts to extract up to 5 reference tracks from a section.

    Accepts numbered lists, bullet points, or loose lines.
    """

    if not text:
        return []

    tracks = []

    for line in text.splitlines():
        line = line.strip()

        # Match numbered or bullet lists
        match = re.match(r"^(\d+\.|\-|\*)\s*(.+)", line)
        if match:
            tracks.append(match.group(2).strip())
        elif " - " in line:
            tracks.append(line)

        if len(tracks) == 5:
            break

    return tracks
 
def generate_report(
    uploaded_fp: Dict[str, Any],
    top_5_matches: List[Dict],
    llm_config: Dict[str, Any],
) -> str:
    """
    Generates a complete markdown analysis report.

    Args:
        uploaded_fp (dict): Uploaded track fingerprint
        top_5_matches (list): Top 5 reference tracks
        llm_config (dict): {
            "api_key": str,
            "model": str
        }

    Returns:
        str: Markdown-formatted report
    """

    start_time = time.time()
    timestamp = datetime.utcnow().isoformat()
    model = llm_config.get("model", "gpt-4-turbo") # TODO: add to llm_config

    # --- Step 2: Build prompt ---
    try:
        prompt = build_analysis_prompt(uploaded_fp, top_5_matches)
    except Exception as e:
        raise Exception(_error_report(
            "Failed to build LLM prompt",
            e,
            timestamp,
            model,
            start_time,
        ))
    

    # --- Step 3: Query OpenAI ---
    try:
        raw_response = query_openai(
            prompt=prompt,
            api_key=llm_config["api_key"]
        )
    except OpenAIAPIError as e:
        raise OpenAIAPIError(_error_report(
            "LLM request failed",
            e,
            timestamp,
            model,
            start_time,
        ))
    return raw_response
    """
    # --- Step 4: Parse response ---
    try:
        parsed = parse_llm_response(raw_response)
    except Exception as e:
        return _error_report(
            "Failed to parse LLM response",
            e,
            timestamp,
            model,
            start_time,
        )

    processing_time = round(time.time() - start_time, 2)

    # --- Step 5: Format final markdown ---
    return _format_markdown_report(
        parsed,
        timestamp,
        model,
        processing_time,
    )"""

def _format_markdown_report(
    parsed: dict,
    timestamp: str,
    model: str,
    processing_time: float,
) -> str:
    """
    Formats parsed LLM output + metadata into a markdown report.

    This is a private helper used by generate_report().
    """

    md = []

    md.append("# Track Analysis Report\n")

    md.append("## Metadata")
    md.append(f"- **Timestamp:** {timestamp}")
    md.append(f"- **Model:** {model}")
    md.append(f"- **Processing Time:** {processing_time}s\n")

    if parsed.get("track_overview"):
        md.append("## Track Overview")
        md.append(parsed["track_overview"] + "\n")

    if parsed.get("reference_tracks"):
        md.append("## Reference Tracks")
        for i, track in enumerate(parsed["reference_tracks"], 1):
            md.append(f"{i}. {track}")
        md.append("")

    if parsed.get("mixing_analysis"):
        md.append("## Mixing Analysis")
        md.append(parsed["mixing_analysis"] + "\n")

    if parsed.get("recommendations"):
        md.append("## Recommendations")
        md.append(parsed["recommendations"] + "\n")

    if parsed.get("warnings"):
        md.append("## Warnings")
        for w in parsed["warnings"]:
            md.append(f"- {w}")

    return "\n".join(md)

def _error_report(
    stage: str,
    error: Exception,
    timestamp: str,
    model: str,
    start_time: float,
) -> str:
    processing_time = round(time.time() - start_time, 2)

    return f"""# Track Analysis Report (Failed)
        ## Metadata
        - **Timestamp:** {timestamp}
        - **Model:** {model}
        - **Processing Time:** {processing_time}s

        ## Error
        **Stage:** {stage}
        {str(error)}"""

def build_analysis_prompt(uploaded_fingerprint: Dict, top_5_matches: List[Dict]):
    """
    Generate a complete analysis prompt for the LLM.
    
    Takes the uploaded track's fingerprint and top 5 matching reference tracks,
    formats them according to the prompt template, and returns a complete prompt
    ready to send to OpenAI/Claude/Ollama.
    
    Args:
        uploaded_fingerprint (dict): Fingerprint of uploaded track
            {
                "bpm": float,
                "spectral_centroid_mean": float,
                "spectral_centroid_std": float,
                "loudness": float,
                "dynamic_complexity": float,
                "embedding_summary": {
                    "mean": float,
                    "std": float,
                    "sample": [[...], [...]]
                }
            }
        
        top_5_matches (list): List of 5 reference tracks with similarity data
            [
                {
                    "track_id": str,
                    "metadata": {"name": str, "artist": str},
                    "similarity_score": float (0.0-1.0),
                    "breakdown": {
                        "embedding_similarity": float (0.0-1.0),
                        "bpm_difference": float,
                        "spectral_match": float (0.0-1.0),
                        "loudness_difference": float,
                        "dynamic_complexity_difference": float
                    }
                },
                ...
            ]
    
    Returns:
        str: Complete prompt text ready for LLM API
    
    Raises:
        ValueError: If uploaded_fingerprint or top_5_matches are invalid
    
    Example:
        >>> fp = {
        ...     "bpm": 86.06,
        ...     "spectral_centroid_mean": 0.146,
        ...     "spectral_centroid_std": 0.089,
        ...     "loudness": 2282.78,
        ...     "dynamic_complexity": -27.18,
        ...     "embedding_summary": {"mean": 0.180, "std": 2.170}
        ... }
        >>> matches = [...]  # 5 reference tracks
        >>> prompt = build_analysis_prompt(fp, matches)
        >>> print(len(prompt))  # Should be ~1200-1400 tokens
    """
    
    # Validate inputs
    _validate_inputs(uploaded_fingerprint, top_5_matches)
    
    # Extract fingerprint data
    bpm = uploaded_fingerprint["bpm"]
    spectral_mean = uploaded_fingerprint["spectral_centroid_mean"]
    spectral_std = uploaded_fingerprint["spectral_centroid_std"]
    loudness = uploaded_fingerprint["loudness"]
    dynamic_complexity = uploaded_fingerprint["dynamic_complexity"]
    embedding_mean = uploaded_fingerprint["embedding_summary"]["mean"]
    embedding_std = uploaded_fingerprint["embedding_summary"]["std"]
    
    # Build the prompt
    prompt = f"""# Audio Track Analysis Request

        I need you to analyze an uploaded music track based on its audio fingerprint and comparison to similar reference tracks in our database.

        ## UPLOADED TRACK CHARACTERISTICS

        **Tempo:** {bpm:.2f} BPM
        **Frequency Brightness:** Spectral centroid mean = {spectral_mean:.3f} (0-1 scale, where higher = brighter)
        **Frequency Consistency:** Spectral centroid std = {spectral_std:.3f} (lower = more consistent)
        **Loudness:** {loudness:.2f} (Essentia units, typical range: 0-10,000)
        **Dynamic Range:** {dynamic_complexity:.2f} dB (typical range: -60 to 0 dB, higher = more dynamic)

        **Embedding Characteristics:**
        - Mean: {embedding_mean:.3f}
        - Std: {embedding_std:.3f}

        ## TOP 5 SIMILAR REFERENCE TRACKS

        """
    
    # Add each reference track
    for rank, match in enumerate(top_5_matches, start=1):
        track_name = match["track"]["name"]
        artist = match["track"]["artist"]
        similarity = match["similarity_score"] * 100  # Convert to percentage
        
        breakdown = match["matching_features"]
        embedding_sim = breakdown["embedding_similarity"] * 100
        feature_sim = breakdown["feature_similarity"] * 100
        bpm_diff = abs(breakdown["bpm_difference"])
        dynamic_match = abs(breakdown["dynamic_match"]) * 100
        spectral_match = breakdown["spectral_match"] * 100
        loudness_diff = abs(breakdown["loudness_difference"])
        
        # Determine comparison words
        bpm_comparison = _get_bpm_comparison(breakdown["bpm_difference"])
        loudness_comparison = _get_loudness_comparison(breakdown["loudness_difference"])
        dynamic_comparison = _get_dynamic_comparison(breakdown["dynamic_match"])
        
        prompt += f"""### {rank}. "{track_name}" - {artist}
            - **Overall Similarity:** {similarity:.0f}% match
            - **Embedding Similarity:** {embedding_sim:.0f}% (musical essence match)
            - **Feature Similarity:** {feature_sim:.0f}% (detailed audio feature match)
            - **BPM Difference:** {bpm_diff:.1f} BPM ({bpm_comparison})
            - **Spectral Match:** {spectral_match:.0f}% (frequency characteristic similarity)
            - **Loudness Difference:** {loudness_diff:.0f} units ({loudness_comparison})
            - **Dynamic Range Difference:** {dynamic_match:.1f} dB ({dynamic_comparison})
            """
    print(prompt)
    # Add task instructions
    prompt += """## YOUR TASK

        You are an expert music producer and audio engineer with deep knowledge of mixing, mastering, 
        and music production across all genres. You analyze audio tracks to provide educational insights 
        about production techniques, genre characteristics, and mixing decisions. You will be provided
        with an uploaded track's audio fingerprint data, and a list of 5 similar reference tracks with detailed
        similarity breakdowns, along with their corresponding fingerprints. These fingerprints include tempo (BPM), 
        spectral characteristics, loudness levels, dynamic complexity, and high-dimensional audio embeddings that capture 
        musical essence.
        Using this information, generate a comprehensive analysis report in markdown format covering the following sections:

        ### 1. Analysis Confidence Score
        Start with an overall confidence score (0-100%) for this analysis based on:
        - How strong the reference track matches are (higher similarity = higher confidence)
        - How consistent the reference tracks are with each other (all similar genre = higher confidence)
        - Whether the uploaded track has unusual characteristics that make classification uncertain
        - The quality and completeness of the audio fingerprint data
        - Overall how confident you are in your analysis

        Briefly explain (1-2 sentences) why you assigned this confidence level.

        ### 2. Track Overview
        - Identify the likely genre(s) and subgenre(s)
        - Describe the overall sonic character and mood
        - Note any distinctive production characteristics
        - Estimate the production era/style if relevant

        ### 3. Reference Track Analysis
        For each of the 5 reference tracks:
        - Explain WHY this track matches (what specific characteristics align?)
        - Highlight what the producer can learn from this reference
        - Note key differences that are worth understanding

        ### 4. Mixing & Mastering Observations
        Based on the spectral, loudness, and dynamic data:
        - Frequency balance observations (bright vs. dark, balanced vs. skewed)
        - Loudness and dynamics (compressed vs. dynamic, commercial loudness levels)
        - How these choices serve the genre and artistic intent
        - Comparison to typical reference track values

        ### 5. Actionable Recommendations
        Provide 3-5 specific, actionable suggestions:
        - Technical improvements (if any gaps are apparent)
        - Creative considerations based on genre conventions
        - Reference track elements worth studying or incorporating
        - Next steps for the producer

        ## IMPORTANT GUIDELINES
        - Be constructive and educational, not judgmental
        - Focus on technical observations, not subjective quality judgments
        - Assume the producer has artistic intent - explain trade-offs, don't prescribe "fixes"
        - Reference all 5 tracks in your analysis
        - Keep recommendations actionable and specific
        - Use markdown formatting for readability
        - Include the confidence score at the very end"""
    
    return prompt

def _validate_inputs(uploaded_fingerprint, top_5_matches):
    """
    Validate that inputs have required structure and data.
    
    Raises:
        ValueError: If inputs are invalid
    """
    # Validate uploaded_fingerprint
    if not isinstance(uploaded_fingerprint, dict):
        raise ValueError("uploaded_fingerprint must be a dict")
    
    required_fp_keys = ["bpm", "spectral_centroid_mean", "spectral_centroid_std", 
                        "loudness", "dynamic_complexity", "embedding_summary"]
    for key in required_fp_keys:
        if key not in uploaded_fingerprint:
            raise ValueError(f"uploaded_fingerprint missing required key: {key}")
    
    # Validate embedding_summary
    embedding_summary = uploaded_fingerprint["embedding_summary"]
    if not isinstance(embedding_summary, dict):
        raise ValueError("embedding_summary must be a dict")
    if "mean" not in embedding_summary or "std" not in embedding_summary:
        raise ValueError("embedding_summary must contain 'mean' and 'std'")
    
    # Validate top_5_matches
    if not isinstance(top_5_matches, list):
        raise ValueError("top_5_matches must be a list")
    
    if len(top_5_matches) != 5:
        raise ValueError(f"top_5_matches must contain exactly 5 tracks, got {len(top_5_matches)}")
    
    # Validate each match
    for i, match in enumerate(top_5_matches):
        if not isinstance(match, dict):
            raise ValueError(f"Match {i} must be a dict")
        
        # Check required keys
        if "track" not in match:
            raise ValueError(f"Match {i} missing 'track'")
        if "similarity_score" not in match:
            raise ValueError(f"Match {i} missing 'similarity_score'")
        if "matching_features" not in match:
            raise ValueError(f"Match {i} missing 'matching_features'")
        
        # Check metadata
        metadata = match["track"]
        if "name" not in metadata or "artist" not in metadata:
            raise ValueError(f"Match {i} track missing 'name' or 'artist'")
        
        # Check breakdown
        breakdown = match["matching_features"]
        required_breakdown_keys = ["embedding_similarity", "bpm_difference", 
                                   "spectral_match", "loudness_difference", 
                                   "dynamic_match"]
        for key in required_breakdown_keys:
            if key not in breakdown:
                raise ValueError(f"Match {i} breakdown missing '{key}'")

def _get_bpm_comparison(bpm_difference):
    """
    Get human-readable BPM comparison text.
    
    Args:
        bpm_difference (float): Signed BPM difference (negative = reference slower)
    
    Returns:
        str: Comparison text (e.g., "faster", "slower", "similar tempo")
    """
    abs_diff = abs(bpm_difference)
    
    if abs_diff < 3:
        return "similar tempo"
    elif abs_diff < 10:
        return "slightly faster" if bpm_difference > 0 else "slightly slower"
    else:
        return "faster" if bpm_difference > 0 else "slower"

def _get_loudness_comparison(loudness_difference):
    """
    Get human-readable loudness comparison text.
    
    Args:
        loudness_difference (float): Signed loudness difference (negative = reference quieter)
    
    Returns:
        str: Comparison text (e.g., "louder", "quieter", "similar loudness")
    """
    abs_diff = abs(loudness_difference)
    
    if abs_diff < 100:
        return "similar loudness"
    elif abs_diff < 300:
        return "slightly louder" if loudness_difference > 0 else "slightly quieter"
    else:
        return "louder" if loudness_difference > 0 else "quieter"

def _get_dynamic_comparison(dynamic_difference):
    """
    Get human-readable dynamic complexity comparison text.
    
    Args:
        dynamic_difference (float): Signed dynamic complexity difference 
                                   (negative = reference more dynamic)
    
    Returns:
        str: Comparison text (e.g., "more dynamic", "less dynamic", "similar dynamics")
    """
    abs_diff = abs(dynamic_difference)
    
    if abs_diff < 2:
        return "similar dynamics"
    elif abs_diff < 5:
        return "slightly more dynamic" if dynamic_difference > 0 else "slightly less dynamic"
    else:
        return "more dynamic" if dynamic_difference > 0 else "less dynamic"


if __name__ == "__main__":
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    prompt = "Write a haiku about clean code."

    try:
        # result = query_openai(prompt, api_key)
        # print("API key loaded successfully.")
        # print(result)
        print(api_key)
        file_path = '/workspace/wrong.json'
        second_path = '/workspace/wrong_reference.json'

        data = {}
        second_data = []
        # Decode the JSON file
        with open(file_path, 'r') as f:
            data = json.load(f)
        with open(second_path, 'r') as f:
            second_data = json.load(f)
        print(type(data), type(second_data))
        # result = build_analysis_prompt(data, second_data['results']["analysis"])
        result = generate_report(data, second_data, {
            "api_key": api_key,
            "model": "gpt-4-turbo"
        })
        print(result)
    except Exception as e:
        print(f"Error: {e}")