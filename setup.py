from setuptools import find_packages, setup

setup(
    name='labq',
    version='0.1.0',
    description='Latent-Anchored Binary Quantization (LABQ): an image tokenizer and a MaskGIT generator on its tokens',
    packages=find_packages(),
    python_requires='>=3.10',
)
