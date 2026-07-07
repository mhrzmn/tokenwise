"""TokenWise — fallback setup.py for environments without wheel."""
from setuptools import setup, find_packages

setup(
    name="tokenwise",
    version="0.1.0",
    packages=find_packages(where=".", exclude=["tests", "tests.*"]),
    python_requires=">=3.10",
)
