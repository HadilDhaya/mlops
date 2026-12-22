# ===== 1. Base image: Python 3.11 on minimal Linux =====
FROM python:3.11-slim


# ===== 2. Working folder in the image =====
WORKDIR /app


# ===== 3. Copy and install the required libraries =====
# This layer is cached: as long as requirements.txt does not change,
# Docker does not redo the installation (saves several minutes).

COPY requirements.txt .
RUN pip install -r requirements.txt


# ===== 4. Copy the application code and the model =====
# These files change more often.

COPY app.py .
COPY model/ model/


# ===== 5. Default value: load the model from the model folder =====
ENV MODEL_URI=model


# ===== 6. Document the API port =====
# This does not publish the port.

EXPOSE 8000


# ===== 7. Command executed when the container starts =====
# --host 0.0.0.0: listen on all the container's addresses.
# With 127.0.0.1, the API would be unreachable from outside.

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]