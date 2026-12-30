.DEFAULT_GOAL := help

COMPOSE := docker compose
SERVICE := experiment

.PHONY: help build up down stop restart logs status stats shell clean

help: ## Show available commands
	@awk 'BEGIN {FS = ":.*## "; printf "\nAvailable commands:\n\n"} /^[a-zA-Z_-]+:.*## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

build: ## Build the Docker image
	$(COMPOSE) build

up: ## Build and start the experiment in the background
	$(COMPOSE) up --build -d

down: ## Stop and remove containers
	$(COMPOSE) down

stop: ## Stop the experiment without removing containers
	$(COMPOSE) stop

restart: ## Rebuild and restart the experiment
	$(COMPOSE) down
	$(COMPOSE) up --build -d

logs: ## Follow experiment logs
	$(COMPOSE) logs -f --tail=100

status: ## Show container status, including completed experiments
	$(COMPOSE) ps -a

stats: ## Monitor container resource usage
	$(COMPOSE) stats

shell: ## Open a shell in the experiment container
	$(COMPOSE) run --rm --no-deps --entrypoint /bin/bash $(SERVICE)

clean: ## Remove experiment containers and locally built images
	$(COMPOSE) down --rmi local
