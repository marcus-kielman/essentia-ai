# Start with miniconda base image
FROM continuumio/miniconda3:latest

# Install nano and other utilities
RUN apt-get update && apt-get install -y \
    nano \
    vim \
    git \
    wget \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create conda environment for essentia
RUN conda create -n essentia python=3.9 -y

# Activate environment and install packages
SHELL ["conda", "run", "-n", "essentia", "/bin/bash", "-c"]

RUN conda install -c conda-forge numpy pandas matplotlib jupyter -y && \
    pip install librosa

# Set working directory
WORKDIR /workspace

# Make conda environment activate on container start
RUN echo "conda activate essentia" >> ~/.bashrc

# Default command
CMD ["/bin/bash"]
