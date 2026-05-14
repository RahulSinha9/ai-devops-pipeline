from setuptools import setup, find_packages

setup(
    name="ai-devops-pipeline",
    version="1.0.0",
    description="Production-ready AI/ML DevOps pipeline with FastAPI, Docker, and GitHub Actions",
    author="Rahul Sinha",
    packages=find_packages(exclude=["tests*", "scripts*"]),
    python_requires=">=3.10",
    install_requires=[
        "fastapi>=0.115",
        "uvicorn[standard]>=0.30",
        "pydantic>=2.8",
        "pydantic-settings>=2.4",
        "scikit-learn>=1.5",
        "numpy>=1.26",
        "pandas>=2.2",
        "prometheus-client>=0.21",
    ],
    extras_require={
        "dev": [
            "pytest>=8.3",
            "pytest-cov>=5.0",
            "httpx>=0.27",
            "flake8>=7.1",
            "black>=24.8",
            "isort>=5.13",
        ]
    },
)
