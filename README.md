# Catalyst and recipe dependence of horizontally aligned nanotube array scores

Retrieve Database.xlsx from https://doi.org/10.5281/zenodo.13922366 and place it at the repository root. The upstream workbook is distributed by its depositors and is not bundled here. Read the permissions on the original record.

## Setup and execution

Use Python 3.12 and install the packages in requirements.txt. The numbered programs below run in order. Unnumbered modules supply shared loading, model and validation routines.

```sh
python -m pip install -r requirements.txt
python scripts/09_caremap_eval.py
python scripts/10_caremap_products.py
python scripts/11_separability.py
python scripts/12_carbon_feed.py
```

Only the analysis code is distributed in this repository. Cite the primary data release and respect the terms on its landing page.
