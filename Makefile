.PHONY: check test

check:
	sha256sum -c data/manifests/SHA256SUMS
	sha256sum -c checkpoints/SHA256SUMS
	sha256sum -c evaluation/results/SHA256SUMS
	sha256sum -c evaluation/aaai27/results/SHA256SUMS
	python -m unittest discover -s tests -v

test: check
