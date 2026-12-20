from setuptools import setup

VERSION = "0.12.0"

REQUIREMENTS = ["pyvista", "fenics-dolfinx>=0.12.0"]

setup(
    name='febug',
    version=VERSION,
    packages=['febug',
              'febug.dolfinx',
              'febug.dolfinx.fem',
              'febug.dolfinx.nls'],
    python_requires=">=3.10",
    install_requires=REQUIREMENTS,
    url='',
    license='MIT',
    author='Nate Sime',
    author_email='nsime@carnegiescience.edu',
    description='Utility functions for debugging dolfinx gotchas'
)
