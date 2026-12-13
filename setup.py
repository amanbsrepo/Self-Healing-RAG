from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).parent


def read_requirements() -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {"runtime": [], "ml": [], "dev": [], "api": []}
    section_headers = {
        "# Optional semantic embeddings": "ml",
        "# Development and test dependencies": "dev",
        "# Optional HTTP API": "api",
    }
    section = "runtime"

    for raw_line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            section = section_headers.get(line, section)
            continue
        sections[section].append(line)
    return sections


requirements = read_requirements()

setup(
    name="self-healing-rag",
    version="0.1.0",
    description="A self-healing RAG pipeline using LangGraph and FAISS",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["self_healing_rag*"]),
    python_requires=">=3.10",
    install_requires=requirements["runtime"],
    extras_require={"dev": requirements["dev"], "ml": requirements["ml"], "api": requirements["api"]},
    include_package_data=True,
    package_data={"self_healing_rag.api": ["static/*"]},
    entry_points={
        "console_scripts": [
            "self-healing-rag=self_healing_rag.cli:main",
            "self-healing-rag-api=self_healing_rag.api.main:serve",
        ]
    },
    zip_safe=False,
)
