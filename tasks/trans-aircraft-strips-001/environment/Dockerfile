FROM python:3.11-slim
WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.2.6 opencv-python-headless==4.13.0.92 scipy==1.15.3
COPY assets/ /workspace/assets/
CMD ["sleep", "infinity"]
