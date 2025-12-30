#!/bin/bash
set -e

IMAGE_NAME="codeapp-api"

echo "Building Docker image: $IMAGE_NAME..."
docker build -t $IMAGE_NAME .

echo "Build complete."
echo "To run the container, use:"
echo "docker run -p 8001:8001 $IMAGE_NAME"
