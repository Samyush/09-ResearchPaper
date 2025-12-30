# Use an official Python runtime as a parent image
FROM python:3.11-slim


# Set the working directory in the container
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*


# Copy the requirements file into the container at /app
COPY requirements.txt /app/

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the current directory contents into the container at /app/CodeApp
# We copy to /app/CodeApp because the code structure seems to rely on "CodeApp" being a top-level package
# relative to the execution point, or we need to adjust PYTHONPATH.
# Based on the user's file structure: .../CodeApp/scripts/api.py
# If we run from inside /app, and we want "import CodeApp.scripts.api" to work,
# we should probably have the directory structure /app/CodeApp.
# Let's verify what the context is. The Dockerfile is in .../CodeApp/.
# So copying . to /app/CodeApp results in /app/CodeApp/scripts/...
COPY . /app/CodeApp

# Set environment variables
# PYTHONPATH needs to include /app so that "CodeApp" is importable as a top-level package.
ENV PYTHONPATH=/app

# Expose the port the app runs on
EXPOSE 8001

# Run the command to start the application
CMD ["uvicorn", "CodeApp.scripts.api:app", "--host", "0.0.0.0", "--port", "8001"]
