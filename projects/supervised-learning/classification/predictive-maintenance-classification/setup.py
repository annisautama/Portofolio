from setuptools import find_packages, setup

setup(
    name="predictive-maintenance-classification",
    version="1.0.0",
    description="Calibrated, cost-aware machine failure prediction on the AI4I 2020 dataset",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.10",
)
