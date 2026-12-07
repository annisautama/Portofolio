from setuptools import find_packages, setup

setup(
    name="usage-based-insurance-driver-risk",
    version="1.0.0",
    description="Telematics-based driver risk classification for usage-based insurance (POLIDriving)",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.10",
)
