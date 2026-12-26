# Loan RAG System

An AI-powered loan information and analysis application built with Retrieval-Augmented Generation (RAG).

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/SOO2023/loan-rag-system.git
cd loan-rag-system
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

**Windows (Git Bash):**
```bash
source venv/Scripts/activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Copy the example environment file:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```
**Linux/macOS/Git Bash:**
```bash
cp .env.example .env
```

### 6. Run the application

```bash
python main.py
```
