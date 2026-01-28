# Movie Recommendation System

A containerized, production-ready movie recommendation engine built with Python, FastAPI, and Docker. This project implements multiple filtering techniques and handles the user cold-start problem using the MovieLens 100k dataset.

##  Features
- **Hybrid Recommendation Engine**: Implements SVD (Matrix Factorization), User-Based CF, Item-Based CF, and Content-Based Filtering.
- **Automated Pipeline**: Single-command execution for data preprocessing, model training, and evaluation.
- **RESTful API**: Fast and scalable endpoints for serving recommendations.
- **Cold-Start Logic**: Automatically serves popularity-based recommendations for unknown users.
- **Dockerized**: Fully containerized environment ensuring "it works on my machine" works everywhere.

##  Tech Stack
- **Language**: Python 3.9
- **Framework**: FastAPI / Uvicorn
- **ML Libraries**: Surprise (SVD/k-NN), Scikit-Learn, Pandas, NumPy
- **DevOps**: Docker & Docker Compose

##  Project Structure
```text
/ (repository root)
├── data/              # Raw MovieLens data & processed_movies.csv
├── output/            # Generated model outputs (5 files)
├── src/               # Python source code (API, Models, Preprocessing)
├── Dockerfile         # Docker image configuration
├── docker-compose.yml # Orchestration & Volume mapping
├── .env.example       # Template for environment variables
├── requirements.txt   # Project dependencies
└── README.md          # Project documentation
```
## Quick Start
1. Prerequisites
Docker Desktop installed and running.

2. Run the Application
From the project root, run the following command:

Bash
docker-compose up --build
This command will:

Build the Docker image.

Preprocess the MovieLens dataset.

Train and evaluate all 4 recommendation models.

Save results to the output/ directory.

Start the API server at http://localhost:8000.

# API Endpoints
Health Check: GET http://localhost:8000/health
Verifies the service is alive.

Get Recommendations: GET http://localhost:8000/recommendations/{user_id}
Returns 10 movie recommendations for the given ID. Note: Using ID 9999 will trigger cold-start logic.

# Model Evaluation
Performance metrics (RMSE, Precision@10, NDCG@10) are automatically calculated and stored in output/evaluation_metrics.json. The SVD model is utilized for the primary API endpoint due to its superior performance in handling sparse interaction matrices.