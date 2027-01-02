# One command per workflow. Run from this folder after `pip install -r requirements.txt -r requirements-test.txt`.
.PHONY: all models apps gif test lint

all: models evidence apps gif   ## everything: tables, figures, metrics, simulator, game, animation

models:                ## PD / LGD / EAD, cut-off, pricing, policy: outputs/ and reports/metrics.json
	python scripts/run_all.py

evidence:              ## notebook 05: WoE / IV uncertainty, naive Bayes, boosted stumps, Gini inside a cut-off
	python scripts/evidence.py

apps:                  ## the offline simulator and the game
	python app/build_app.py
	python app/build_game.py

gif: models            ## the cut-off sweep animation
	python scripts/make_cutoff_gif.py

test:
	pytest -q

lint:
	ruff check . && ruff format --check .
