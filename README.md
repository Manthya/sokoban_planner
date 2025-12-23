# Sokoplan

LLM-guided Sokoban puzzle solver using Weighted A* search with plateau-adaptive LLM guidance.

## 🚀 Quick Start with Docker (Recommended)

### Prerequisites
- Docker and Docker Compose installed
- 4GB+ RAM (8GB+ recommended for GPU)
- Optional: NVIDIA GPU with nvidia-docker2 for GPU acceleration

### 1. Start All Services

GPU is automatically detected at runtime. No special configuration needed:

```bash
make up
# or
docker compose up -d
```

The setup automatically:
- ✓ Detects GPU/CUDA availability at container startup
- ✓ Configures Ollama and API for GPU if found, CPU otherwise
- ✓ Downloads qwen2.5:3b model (~2GB, first-time only)
- ✓ Starts all services with appropriate configuration

Check startup progress:
```bash
docker compose logs -f api           # API GPU/CPU detection log
docker compose logs -f model-loader  # Model download status
```

### 2. Access Services
- **Web UI**: http://localhost:8502
- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **Ollama**: http://localhost:11435

### Web UI Features

The interactive web interface lets you solve puzzles with two different strategies:

**Solver Selection:**
- 🎯 **Plateau-Adaptive LLM** - Efficient mode that calls LLM only when search stalls (fewer LLM calls)
- 🧠 **Always-LLM WA*** - THRESHOLD=0 mode that calls LLM at every expansion (more LLM-guided)

**Features:**
- Paste your Sokoban level in the puzzle input
- Choose solving strategy
- Click "Solve with AI" to find the solution
- View detailed solution with:
  - Total pushes and moves
  - Solving time
  - Number of state expansions
  - LLM calls made
  - Initial puzzle state
  - Step-by-step move visualization

**Example Result:**
```
Status: ✅ SOLVED
Pushes: 2 | Moves: 5
Time: 55.26s | 37 states | 0 LLM calls
Solver: 🧠 Always-LLM
```

### 3. Run Solvers

**Using Makefile (easiest):**
```bash
make wastar        # WA* + LLM (best: 92.9% solve rate)
make beam          # Beam Search + LLM
make beam-plateau  # Beam Search with plateau mode
make mcts          # MCTS + LLM
```

**Using docker exec:**
```bash
# WA* solver (best performance: 92.9% solve rate)
# 1. Default: THRESHOLD=0 mode (LLM called immediately)
docker exec sokoplan-api python eval/wastar_llm_solver.py

# 2. WA* with custom puzzle file (THRESHOLD=0 mode)
docker exec sokoplan-api python eval/wastar_llm_solver.py -microban data/custom.txt

# 3. WA* with plateau-adaptive mode (LLM called only when search stalls)
docker exec sokoplan-api python eval/wastar_llm_solver.py -plateau

# 4. WA* with plateau mode and custom puzzle file
docker exec sokoplan-api python eval/wastar_llm_solver.py -plateau -microban data/custom.txt

# Beam Search solver
# Note: Supports same variations as WA* (-plateau and -microban flags)
docker exec sokoplan-api python eval/beam_search_llm_solver.py                           # Default THRESHOLD=0


# MCTS solver
# Note: Supports same variations as WA* (-plateau and -microban flags)
docker exec sokoplan-api python eval/mcts_llm_solver.py                           # Default THRESHOLD=0

### 4. Manage Services

```bash
# View logs
docker-compose logs -f api
docker-compose logs -f ui
make logs                    # All services

# Restart services
docker-compose restart api
make restart

# Stop services
docker-compose down
make down

# Access container shell
docker exec -it sokoplan-api bash
make shell
```

### Troubleshooting

**GPU Issues:**

GPU detection is automatic at runtime. Check what was detected:
```bash
docker compose logs api | grep "GPU\|CUDA"
```

Expected outputs:
- ✓ GPU DETECTED - Using GPU acceleration
- ⚠ CUDA not available - Using CPU

**Build specific image variant:**

By default, the Dockerfile builds with GPU base (CUDA 12.1), which works on both GPU and CPU systems.

To explicitly build CPU-only variant:
```bash
docker build --target cpu-base -t sokoplan:cpu-only .
# Then use: docker run -it sokoplan:cpu-only
```

To build GPU variant explicitly:
```bash
docker build --target gpu-base -t sokoplan:gpu .
```

If you have GPU but it's not detected:
- Install nvidia-docker2: `sudo apt-get install nvidia-docker2`
- Restart Docker: `sudo systemctl restart docker`
- Check if GPU is accessible: `nvidia-smi`

To manually enable GPU in docker-compose.yml (if auto-detection fails):
1. Uncomment the `deploy` section in `docker-compose.yml` for `ollama` and `api` services
2. Restart: `docker compose down && docker compose up -d`

**Model not loaded?**
```bash
docker compose logs model-loader
docker exec sokoplan-ollama ollama pull qwen2.5:3b
```

**API not responding?**
```bash
docker compose logs api
docker compose restart api
curl http://localhost:8000/health
```

**Need to rebuild?**
```bash
docker compose down
docker compose build --no-cache
docker compose up -d
```

**Port conflicts?**
Edit `docker-compose.yml` to change ports (8000, 8502, 11435).

## Project Structure

```
sokoplan/
  sokoban/                    # Core Sokoban game mechanics
    parser.py                 # Level parsing utilities
    state.py                  # State representation
    simulator.py              # Environment and transitions
    push_actions.py           # Push-macro action generation
    render.py                 # Level visualization
  policy/                     # LLM policies
    ollama_policy.py          # Ollama-based LLM integration
    heuristic_policy.py       # Heuristic-based policies
    deadlock_filter.py        # Deadlock detection and filtering
  search/                     # Search algorithms
    astar.py                  # A* implementation
    bfs.py                    # Breadth-First Search
    beam.py                   # Beam Search
    mcts.py                   # MCTS base algorithm
    mcts_llm.py               # MCTS with LLM integration
    lfs.py                    # Linear Forward Search
  api/                        # FastAPI backend
    server.py                 # REST API endpoints and solver service
  ui/                         # Streamlit web interface
    app.py                    # Interactive visualization dashboard
  eval/                       # Evaluation and test scripts
    wastar_llm_solver.py      # WA* + LLM solver (best: 92.9%)
    beam_search_llm_solver.py # Beam Search + LLM solver
    mcts_llm_solver.py        # MCTS + LLM solver
    test_parser.py            # Parser unit tests
    test_simulator.py         # Simulator unit tests
    test_all_tree_algorithms.py # Comprehensive algorithm benchmarks(moves)
    test_all_tree_algorithms_push.py # Comprehensive algorithm benchmarks(push-macros)
  config/                     # Configuration files
    llm_config.py             # LLM model configuration
  data/                       # Puzzle datasets and results
    microban_full.txt         # Full Microban level set (155 puzzles)
    unsolved_microban.txt     # Unsolved levels subset
    results/                  # Benchmark results and statistics
  requirements.txt            # Python dependencies
  docker-compose.yml          # Docker service orchestration
  Dockerfile                  # Container image definition
  .dockerignore               # Build optimization rules
  Makefile                    # Convenience commands for Docker and testing
```

## Local Installation (Alternative to Docker)

### Prerequisites

- Python 3.9+
- Ollama installed locally ([ollama.ai](https://ollama.ai))

### Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Pull the LLM model
ollama pull qwen2.5:3b

# Start API server
PYTHONPATH=$PWD python api/server.py &

# Start UI
PYTHONPATH=$PWD streamlit run ui/app.py
```

## Usage

### Command Line Solvers

```bash
# WA* + LLM (Our Method - Best Performance: 92.9% solve rate)
python eval/wastar_llm_solver.py

# Beam Search + LLM (Threshold=0 mode)
python eval/beam_search_llm_solver.py

# Beam Search with Plateau Mode (More efficient)
python eval/beam_search_llm_solver.py -plateau

# MCTS + LLM
python eval/mcts_llm_solver.py

# Use custom puzzle file
python eval/wastar_llm_solver.py -microban data/custom_levels.txt
```

### Performance Comparison

| Algorithm         | Solved  | Success Rate | Avg Time | LLM Calls |
|-------------------|---------|--------------|----------|-----------|
| WA* + LLM (Ours)  | 144/155 | **92.9%**    | 367.1s   | 250.6     |
| Beam + LLM        | 134/155 | 86.5%        | 412.4s   | 325.9     |
| MCTS + LLM        | 57/155  | 36.8%        | 117.3s   | 160.3     |
| Push-WA* (No LLM) | 121/155 | 78.1%        | -        | 0         |

See `data/results/tree_vs_llm_performance.txt` for detailed analysis.

## 📊 Analysis Report

**Full Research Analysis**: [Analysis_report.pdf](Analysis_report.pdf)

Complete analysis including:
- Algorithm performance metrics
- LLM integration effectiveness
- Plateau-adaptive strategy evaluation
- Comparison with baseline methods
- Detailed benchmarking results
- Future work and recommendations

## Features

- **Plateau-Adaptive LLM**: Dynamically adjusts LLM usage (0-90% dominance) based on search progress
- **Push-Macro Actions**: Coarse-grained action space for efficient search
- **Multiple Algorithms**: WA*, Beam Search, MCTS with LLM integration
- **Web Interface**: Real-time visualization with auto-play controls
- **Docker Support**: One-command deployment with all dependencies
- **Comprehensive Evaluation**: Benchmarked on Microban (155 puzzles)

## Algorithm Details

Our **WA* + Plateau-Adaptive LLM** approach:
1. Uses Weighted A* (w=3.0) as foundation
2. Detects search plateaus (f-score not improving)
3. Gradually increases LLM guidance (0% → 90%)
4. LLM provides one-step action predictions
5. Blends heuristic and LLM priorities

**Key Innovation**: LLM is consulted strategically when search stalls, not on every expansion.

## Level Format

Sokoban levels use standard notation:
- `#` - Wall
- `@` - Player  
- `$` - Box
- `.` - Goal
- `*` - Box on goal
- `+` - Player on goal
- (space) - Empty floor

## Development

### Using Makefile

```bash
make help          # Show all commands
make up            # Start Docker services
make down          # Stop Docker services  
make logs          # View all logs
make shell         # Access container shell
make wastar        # Run WA* solver
make beam          # Run Beam Search solver
make beam-plateau  # Run Beam Search with plateau mode
make mcts          # Run MCTS solver
```

### Docker File Structure

Essential files for Docker deployment:
- `Dockerfile` - Multi-stage build with GPU (nvidia/cuda 12.1) and CPU (python 3.11-slim) stages
  - Defaults to GPU stage (works on both GPU and CPU systems)
  - GPU libraries included; auto-detects at runtime
  - Can build CPU-only variant with: `docker build --target cpu-base ...`
- `docker-compose.yml` - Single configuration file (GPU auto-detected at runtime)
- `entrypoint.sh` - GPU/CPU detection script
- `.dockerignore` - Build optimization
- `requirements.txt` - Python dependencies
- `Makefile` - Convenient commands

### Running Tests Locally (Without Docker)

```bash
# Set Python path
export PYTHONPATH=$PWD

# Run solvers
python eval/wastar_llm_solver.py
python eval/beam_search_llm_solver.py -plateau
python eval/mcts_llm_solver.py
```

### UI

![alt text](image.png)