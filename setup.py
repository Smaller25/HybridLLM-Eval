"""Setup script for HybridLLM-Eval."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_file = Path(__file__).parent / "README.md"
long_description = ""
if readme_file.exists():
    long_description = readme_file.read_text(encoding="utf-8")

setup(
    name="hybridllm-eval",
    version="0.1.0",
    author="HybridLLM-Eval Contributors",
    description="Evaluation framework for hybrid language models (GDN, Mamba2)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/HybridLLM-Eval",  # Update with actual repo URL
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "transformers>=4.45.0",
        "accelerate>=0.34.0",
        "datasets>=2.14.0",
        "einops>=0.8.0",
        "numpy>=1.24.0",
        "psutil>=5.9.0",
        "tqdm>=4.66.0",
        "lm-eval>=0.4.0",
        "platformdirs>=3.0.0",
    ],
    extras_require={
        "dev": [
            "jupyter>=1.0.0",
            "ipython>=8.12.0",
            "matplotlib>=3.7.0",
            "pandas>=2.0.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
