"""Shared code for the GST invoice extraction project.

Modules
-------
states      Indian state codes, names and aliases
gstin       GSTIN checksum, validation and generation
schema      Output schema, canonical JSON and the extraction prompt
pools       Entity pools (company names, people, places), split into train / test
catalog     Products and services with HSN/SAC codes and date-dependent GST rates
formatting  Money / date / quantity formatting, amount in words, OCR noise
generator   Samples a ground-truth invoice and renders it with a layout family
layouts     The 13 layout families
validate    Business-rule checks (section 7 of the plan)
parsing     Lenient JSON parsing and value normalisation for model outputs
metrics     Field matching and aggregate metrics (section 8 of the plan)
report      Static HTML report
modeling    Model loading, chat template, batched generation (needs torch)
"""
