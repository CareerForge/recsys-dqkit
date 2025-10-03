
.PHONY: bench-movielens bench-retailrocket bench-mind bench-kuairand bench-otto bench-amazon all

RAW?=benchmarks/data
WORK?=benchmarks/work
OUT?=benchmarks/out

bench-movielens:
	python -m rqcheck bench --name movielens25m --raw-dir $(RAW)/movielens25m --work-dir $(WORK)/{name} --out $(OUT)/{name} --suite pretrain_default

bench-retailrocket:
	python -m rqcheck bench --name retailrocket --raw-dir $(RAW)/retailrocket --work-dir $(WORK)/{name} --out $(OUT)/{name} --suite pretrain_default

bench-mind:
	python -m rqcheck bench --name mind-small --raw-dir $(RAW)/mind-small --work-dir $(WORK)/{name} --out $(OUT)/{name} --suite pretrain_default

bench-kuairand:
	python -m rqcheck bench --name kuairand --raw-dir $(RAW)/kuairand --work-dir $(WORK)/{name} --out $(OUT)/{name} --suite pretrain_default

bench-otto:
	python -m rqcheck bench --name otto --raw-dir $(RAW)/otto --work-dir $(WORK)/{name} --out $(OUT)/{name} --suite pretrain_default

bench-amazon:
	python -m rqcheck bench --name amazon-reviews --raw-dir $(RAW)/amazon-reviews --work-dir $(WORK)/{name} --out $(OUT)/{name} --suite pretrain_default

all: bench-movielens bench-retailrocket bench-mind bench-kuairand bench-otto bench-amazon
