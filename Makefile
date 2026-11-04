.PHONY: install demo test lint

install:
	pip install -e ".[dev]"

# Annotated video and per-frame poses for the bundled approach clip.
demo:
	mkdir -p out
	landing-pad-pose --video samples/approach.mp4 --out out/approach_annotated.mp4 --csv out/poses.csv

test:
	pytest -q

lint:
	ruff check . && ruff format --check .
