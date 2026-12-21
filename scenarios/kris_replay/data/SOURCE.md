# Kris replay data

The instance files are the corrected public Kris small set in
`../../casop_static/data/instances/KrisSmallDataCorrected/`. Restore them with
`python scripts/fetch_data.py casop_instances`. Their checksums are listed in
`../../casop_static/data/instances/SHA256SUMS.txt`.

The published plans come from the [Briant et al. solution archive](https://pagesperso.g-scop.grenoble-inp.fr/~cambazah/sequencing/).
Restore and verify `allSolutions.zip` with `python scripts/fetch_data.py kris_solutions`.
The archive is public and is not committed.
