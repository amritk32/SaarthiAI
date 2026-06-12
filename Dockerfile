# 1. Base OS aur Python version (3.11 stable hai ML packages ke liye)
FROM python:3.11-slim

# 2. Asli villain ka ilaaj (C++ OpenMP library system level par install)
RUN apt-get update && apt-get install -y libgomp1 && rm -rf /var/lib/apt/lists/*

# 3. Working directory set karna
WORKDIR /app

# 4. Requirements copy karke install karna
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Tera baaki ka code server par copy karna
COPY . .

# 6. Streamlit ka port open karna
EXPOSE 8501

# 7. Final bulletproof start command
CMD ["streamlit", "run", "frontend.py", "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true"]
