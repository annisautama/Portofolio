from setuptools import find_packages, setup

setup(
    name="sensorlens",
    version="1.0.0",
    description="Representation learning and drift monitoring for a 128-dimensional gas sensor array",
    author="Annisa Utama Berliana",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.10",
)
