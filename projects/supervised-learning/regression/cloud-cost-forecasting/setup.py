from setuptools import find_packages, setup

setup(
    name="cloud-cost-forecasting",
    version="1.0.0",
    description="Multi-horizon cloud cost forecasting with prediction intervals and anomaly detection",
    packages=find_packages(include=["src", "src.*", "api"]),
    python_requires=">=3.10",
)
