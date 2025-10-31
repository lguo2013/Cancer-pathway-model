"""
Setup script for Cancer Pathway Model v2.2
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="cancer-pathway-model",
    version="2.2.0",
    author="Lijing Guo",
    author_email="[Your Email]",
    description="ODE-based cancer signaling pathway model with PRMT5 inhibitor resistance prediction",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="[Your Repository URL]",
    py_modules=["cancer_model_v22", "predict_v22"],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    keywords="cancer, signaling pathways, PRMT5, resistance, ODE, mathematical modeling",
    project_urls={
        "Bug Reports": "[Your Issues URL]",
        "Source": "[Your Repository URL]",
        "Documentation": "[Your Docs URL]",
    },
)

