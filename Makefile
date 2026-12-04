OLLAMA_MODEL ?= qwen2.5:0.5b

.PHONY: up pull-model logs ps down

up:
	docker compose up -d --build

pull-model:
	docker exec llmops-ollama ollama pull $(OLLAMA_MODEL)

logs:
	docker compose logs -f

ps:
	docker compose ps

down:
	docker compose down