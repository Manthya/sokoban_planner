"""
LLM Configuration for Speed Optimization
"""

# Model options (ordered by speed, fastest first)
MODELS = {
    # Fastest: Quantized models (2-4 bit)
    "mistral-q2": {
        "name": "mistral:7b-instruct-q2_K",
        "size": "3GB",
        "speed": "ultra-fast (~0.5-1s)",
        "quality": "good",
    },
    "mistral-q4": {
        "name": "mistral:7b-instruct-q4_0",
        "size": "4GB",
        "speed": "very-fast (~1-1.5s)",
        "quality": "very good",
    },
    
    # Standard: Full precision
    "mistral": {
        "name": "mistral:7b-instruct",
        "size": "4.4GB",
        "speed": "fast (~2-3s)",
        "quality": "excellent",
    },
    
    # Alternative: Smaller models
    "phi3-mini": {
        "name": "phi3:mini",
        "size": "1.8GB",
        "speed": "very-fast (~0.8-1.2s)",
        "quality": "good",
    },
    "gemma2-2b": {
        "name": "gemma2:2b",
        "size": "1.6GB",
        "speed": "ultra-fast (~0.5-0.8s)",
        "quality": "good",
    },
}

# Recommended configuration for <1s inference
RECOMMENDED_FAST = "mistral-q4"  # Best balance of speed and quality

# Recommended configuration for best quality
RECOMMENDED_QUALITY = "mistral"

def get_model_config(profile="fast"):
    """Get model configuration for a given profile."""
    if profile == "fast":
        return MODELS[RECOMMENDED_FAST]["name"]
    elif profile == "quality":
        return MODELS[RECOMMENDED_QUALITY]["name"]
    else:
        return MODELS.get(profile, {}).get("name", MODELS[RECOMMENDED_FAST]["name"])


def print_models():
    """Print available models."""
    print("Available LLM Models:")
    print("=" * 70)
    for key, config in MODELS.items():
        print(f"\n{key}:")
        print(f"  Model: {config['name']}")
        print(f"  Size: {config['size']}")
        print(f"  Speed: {config['speed']}")
        print(f"  Quality: {config['quality']}")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    print_models()
    print(f"\nRecommended for speed (<1s): {MODELS[RECOMMENDED_FAST]['name']}")
    print(f"Recommended for quality: {MODELS[RECOMMENDED_QUALITY]['name']}")
