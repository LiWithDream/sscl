"""Package setup for SSCL."""

from os import path
from setuptools import find_packages, setup

here = path.abspath(path.dirname(__file__))


def _read_reqs(relpath):
    fullpath = path.join(here, relpath)
    with open(fullpath, encoding="utf-8") as f:
        return [s.strip() for s in f.readlines() if s.strip() and not s.startswith("#")]


REQUIREMENTS = _read_reqs("requirements.txt")

with open(path.join(here, "src", "open_clip", "version.py"), encoding="utf-8") as vf:
    exec(vf.read())  # noqa: S102

setup(
    name="sscl",
    version=__version__,
    description="SSCL: Learning Semantic Consistency for Open-Vocabulary Dense Perception (NeurIPS 2026)",
    url="https://github.com/LiWithDream/sscl",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="open-vocabulary dense perception CLIP CISC SGSR semantic segmentation object detection",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    include_package_data=True,
    install_requires=REQUIREMENTS,
    package_data={
        "open_clip": ["*.txt.gz", "model_configs/*.json"],
        "open_clip.eva_clip": ["*.txt.gz", "model_configs/*.json"],
    },
    python_requires=">=3.10",
)
