import setuptools
from version import __version__

setuptools.setup(
    name = "cib-frdy-ingmatlib",    
    version = __version__,
    author = "Anonymous",    
    author_email = "jonhdoe@mail.com",
    description = "Python package to do very cool stuff",
    packages = setuptools.find_packages(include=['src.*']),
    classifiers = [
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    python_requires = '>=3.9',
)
