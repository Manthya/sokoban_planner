.PHONY: help build up down restart logs test clean

help:
	@echo "Sokoplan Docker Management"
	@echo ""
	@echo "Available commands:"
	@echo "  make build     - Build Docker images"
	@echo "  make up        - Start all services (GPU auto-detected)"
	@echo "  make down      - Stop all services"
	@echo "  make restart   - Restart all services"
	@echo "  make logs      - View logs (all services)"
	@echo "  make test      - Test Docker setup"
	@echo "  make clean     - Remove containers and volumes"
	@echo ""
	@echo "Service-specific logs:"
	@echo "  make logs-api  - View API logs"
	@echo "  make logs-ui   - View UI logs"
	@echo "  make logs-ollama - View Ollama logs"
	@echo ""
	@echo "Shell access:"
	@echo "  make shell     - Enter API container shell"
	@echo ""

build:
	docker compose build

up:
	docker compose up -d
	@echo "Services starting... GPU will auto-detect at runtime"
	@echo "Check API logs: make logs-api"
	@echo "Web UI will be available at http://localhost:8502"
	@echo "API will be available at http://localhost:8000"

down:
	docker compose down

restart:
	docker compose restart

logs:
	docker compose logs -f

logs-api:
	docker compose logs -f api

logs-ui:
	docker compose logs -f ui

logs-ollama:
	docker compose logs -f ollama

test:
	./test-docker.sh

clean:
	docker-compose down -v
	@echo "Removed all containers and volumes"

shell:
	docker exec -it sokoplan-api /bin/bash

# Solver shortcuts
beam:
	./run-test.sh beam_search_llm_solver.py

beam-plateau:
	./run-test.sh beam_search_llm_solver.py -plateau

wastar:
	./run-test.sh wastar_llm_solver.py

mcts:
	./run-test.sh mcts_llm_solver.py
