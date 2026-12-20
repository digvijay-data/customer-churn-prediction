from setuptools import find_packages, setup

setup(
    name="customer-churn-prediction",
    version="1.0.0",
    author="Digvijay Chauhan",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.11",
)
