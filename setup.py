"""
Setup script for Neuro-Symbolic Dual Memory Framework
Paper: Aligning Progress and Feasibility (arXiv:2604.02734)
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="dual-memory-framework",
    version="0.1.0",
    author="Paper Implementation",
    description="Neuro-Symbolic Dual Memory Framework for Long-Horizon LLM Agents",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://arxiv.org/abs/2604.02734",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": ["pytest>=7.0.0", "jupyter>=1.0.0", "notebook>=6.0.0"],
        "alfworld": ["alfworld>=0.3.0"],
    },
)