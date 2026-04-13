# 🎮 Steam Recommendation Engine

A microservice-based system for recommending Steam games using text embeddings of genres, tags, categories, descriptions and popularity.  
Write the names of your favourite games and the engine will return the best suggestions that are similar to your taste. 
Includes 5 services: Collector, Storage, ML Service, WebMaster (API Gateway), and Visualization UI.

---

# 🔧 Installation

### 1. Install Docker + Docker Compose  
Make sure your system has:

- Docker  
- Docker Compose  

### 2. Download `games.json`  
Download the `games.json` file from the [Releases](https://github.com/NotTwist/game-recommendation/releases) page and place it in the `data/` directory.

---

# 🚀 Run the whole project

```bash
docker compose up --build
```

This will launch all services automatically.

---

# 🌐 Service Endpoints

| Service             | URL                                            | Description               |
| ------------------- | ---------------------------------------------- | ------------------------- |
| Visualization UI    | [http://localhost:8050](http://localhost:8050) | Main web interface        |
| WebMaster (Gateway) | [http://localhost:8000](http://localhost:8000) | Routes all requests       |
| ML Service          | [http://localhost:8003](http://localhost:8003) | Training + recommendation |
| Collector           | [http://localhost:8001](http://localhost:8001) | Data batches              |
| Storage             | [http://localhost:8002](http://localhost:8002) | Save/load artifacts       |

---

# 🧠 Usage (Workflow)

### **1. Collect data**

Click **"Collect Data"** in the UI.
Sends request to:

```
GET /collector/batch
```

### **2. Train or update the model**

Click **"Train / Update Model"**.
Runs:

```
POST /ml/train
```

This generates:

- text embeddings
- genre/tag/category matrices
- popularity features
  and stores them into `/ml_service/model`.

### **3. Get recommendations**

Enter one or more game names (comma-separated), e.g.:

```
Terraria, Balatro
```

UI calls:

```
POST /ml/recommend
```

Returns:

- recommended games
- Steam links
- header images
- tags, genres
- scores

### **4. Download feature report**

Click **"Download Report"** to fetch:

```
GET /ml/model_report
```
