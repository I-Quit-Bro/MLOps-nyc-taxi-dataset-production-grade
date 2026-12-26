CAND   ?= xgb_tweedie
FEATS  ?= no_weather_prophet
TRIALS ?= 15
YEAR   ?= 2025

.PHONY: dev tune train promote monitor flow tune-promote

dev:
	python train.py --candidate $(CAND) --features $(FEATS) --dev
	python promote.py --dev
	python monitor.py --year $(YEAR) --dev

tune:
	python train.py --candidate $(CAND) --features $(FEATS) --tune --trials $(TRIALS)

train:
	python train.py --candidate $(CAND) --features $(FEATS)

promote:
	python promote.py

monitor:
	python monitor.py --year $(YEAR)

flow:
	python pipeline.py --candidate $(CAND) --features $(FEATS) --year $(YEAR)

tune-promote: tune promote monitor