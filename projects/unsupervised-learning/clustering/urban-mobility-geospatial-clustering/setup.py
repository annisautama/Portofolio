from setuptools import find_packages, setup

setup(
    name="urban-mobility-geospatial-clustering",
    version="1.0.0",
    description="Mobility archetypes of NYC taxi zones from 40 million TLC trip records",
    author="Annisa Utama Berliana",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.10",
)
