from essentia.standard import (
    MonoLoader, 
    Spectrum, 
    Centroid,
    Windowing,
    FrameGenerator,
    Loudness,
    DynamicComplexity,
    RhythmExtractor2013,
    TensorflowPredictMusiCNN
)
import numpy as np
import json
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def generate_fingerprint(filename):
    # Load audio
    audio = MonoLoader(filename=filename, sampleRate=44100)()
    
    # Extract comprehensive features
    features = {}
    
    # Rhythm
    rhythm = RhythmExtractor2013()
    bpm, _, _, _, _ = rhythm(audio)
    features['bpm'] = float(bpm)
    
    # Spectral
    spectrum = Spectrum()
    spectral_centroid = Centroid()
    w = Windowing(type='hann')
    
    centroids = []
    for frame in FrameGenerator(audio, frameSize=2048, hopSize=512):
        spec = spectrum(w(frame))
        centroids.append(spectral_centroid(spec))
    
    features['spectral_centroid_mean'] = float(np.mean(centroids))
    features['spectral_centroid_std'] = float(np.std(centroids))
    
    # Loudness
    loudness = Loudness()
    features['loudness'] = float(loudness(audio))
    
    # Dynamic complexity
    dynamic_complexity = DynamicComplexity()
    complexity_loudness, complexity_value = dynamic_complexity(audio)
    features['dynamic_complexity'] = float(complexity_value)
    
    # Embeddings
    audio_16k = MonoLoader(filename=filename, sampleRate=16000)()
    model = TensorflowPredictMusiCNN(
        graphFilename="/models/msd-musicnn-1.pb",
        output="model/dense/BiasAdd"
    )
    embeddings = model(audio_16k)
    features['embedding_summary'] = {
        'mean': float(embeddings.mean()),
        'std': float(embeddings.std()),
        'sample': embeddings[:].tolist()
    }
    
    return features

if __name__ == '__main__':
    # Run analysis
    result = generate_fingerprint("/audio/TheIslandPrince_WrongThing_Demo.mp3")
    print(json.dumps(result, indent=2))
