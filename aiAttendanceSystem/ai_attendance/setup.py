"""
setup.py
========
Package installer for AI Attendance System.

Install in development mode::

    pip install -e .

This creates an ``ai-attendance`` console script entry point.
"""

from setuptools import find_packages, setup

with open("README.md", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", encoding="utf-8") as fh:
    requirements = [
        line.strip()
        for line in fh
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="ai-attendance-system",
    version="1.0.0",
    author="AI Attendance Project",
    description="Production-quality AI-powered attendance system with face recognition",
    long_description=long_description,
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    packages=find_packages(exclude=["tests*"]),
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "ai-attendance=main:main",
            "ai-attendance-train=scripts.train:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
        "Topic :: Multimedia :: Video :: Capture",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    include_package_data=True,
    package_data={
        "": ["models/*.prototxt", "config/*.json"],
    },
)
