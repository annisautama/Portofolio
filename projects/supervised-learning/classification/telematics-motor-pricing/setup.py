from setuptools import find_packages, setup

setup(
    name="telematics-motor-pricing",
    version="2.0.0",
    description="Telematics motor insurance pricing for Indonesia: Poisson GLM tariff, challenger model, implementation pack",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.10",
)
