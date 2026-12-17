# Multilayer Analysis of the Global Trade Network

Reproduction code for the revised analysis of BACI HS92, release V202601, covering 1995–2024. The input files determine the observed set of 234 reporting units, 5,018 products, 96 chapters and 21 sections. The code constructs export and import transition matrices separately.

## Input

Obtain the HS92 V202601 annual files from [CEPII BACI](https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37). Use the matching archived release if the current release differs. Put the original ZIP file or the 30 unmodified annual CSVs in a separate directory. The expected names are `BACI_HS92_Y1995_V202601.csv` through `BACI_HS92_Y2024_V202601.csv`. Supply only one copy per year. The reader uses year, exporter, importer, HS6 and value (t, i, j, k, v).

The input stage verifies decompressed file hashes and row counts against `metadata/input_hashes.csv`. It also checks the number of records with identical exporter and importer codes. Numeric reporting-unit codes are the identifiers. The small lookup in `metadata/display.csv` supplies display labels only. Raw trade records and generated results are excluded.

## Environment and tests

Use Linux with Bash and Python 3.12. The numerical versions in `requirements.txt` are based on the recorded calculation environment. Keep the same numerical libraries for comparisons of spectral partitions.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python tests/smoke_pipeline.py --work "$(mktemp -d)"
```

The smoke test generates its own small dataset and exercises the core stages, figure generation and checkpoint reuse. The supplementary scripts use the actual sample dimensions. Run those on the full input. Leave Python assertions enabled.

## Computation

Start from a clean checkout in a writable directory on a high-memory compute node. Use an absolute path to the input directory. For local execution, set the number of workers to match the allocation.

```bash
export GTN_N_JOBS=16
bash run.sh all /absolute/path/to/BACI
```

On Slurm, activate the environment in the repository root and instead run the following submission command. Check the memory and time requests in `submit.sh` against local limits. The three jobs run in sequence with successful completion dependencies.

```bash
bash submit.sh /absolute/path/to/BACI
```

The same three stages can be run individually on allocated compute nodes.

| Command | Purpose |
| --- | --- |
| `bash run.sh input /absolute/path/to/BACI` | Stream CSVs to Parquet, check annual hashes and derive the observed code lists. |
| `bash run.sh core` | Check the environment and prepare the annual arrays. Compute temporal similarities, communities, product and chapter influence, fitness and intermediate figures. |
| `bash run.sh analysis` | Run the sensitivity analyses, validate ranks, build tables, prepare the final figure collection and export Gephi inputs. |

The input and supplementary stages require fresh output directories. For a failed core stage use `python run.py STAGE` in the same environment and preserve its checkpoints. See `python run.py --help` for stage names. Keep all intermediate files through the end of the analysis. Never combine checkpoints from different data vintages, parameter sets or numerical environments. The analysis stage creates local symbolic links under `analysis/`. It reads the core outputs through those links.

## Methods and output map

- `gtn/core.py` and `gtn/temporal.py` implement JS-Walk and temporal comparisons. The full-period reference normalises aggregated flows. `analysis/turnover.py` distinguishes changes in participation from changes among continuing economies.
- `gtn/communities.py` and `config.json` define the two-stage partition, the official-chapter network and comparison partitions. The principal two-stage fit uses seed 0 and 10 initialisations. `analysis/initialisations.py` repeats the comparison with 10, 30, 50, 100 and 200 initialisations. The second-stage comparison with fixed chapters and the refit of both stages are separate experiments.
- `gtn/influence.py` computes displacement scores. `analysis/influence_checks.py` verifies ranks and cumulative scores. The scripts under `analysis/` also evaluate alternative weights, total variation, margins, time windows, flow thresholds and historical reporting units. The chapter-pair regressions in `analysis/models.py` describe in-sample associations.
- `outputs/V202601/` contains the intermediate arrays, tables and plots. Use `analysis/GTNfig/` for manuscript numbering, `analysis/GTNtables/` for the main table and eight supplementary tables, and `analysis/manifest.csv` for the figure inventory. Auxiliary numerical results are under `analysis/runs/`, `analysis/summary/` and `analysis/B/`.
- M06 and S10 are automated previews. For the typeset network layouts, use the two separate workspaces described in `analysis/gephi/README.txt`. The 2010 graphs use 228 undirected edges each, selected from 4,560 chapter pairs. There are 69 incident chapters for exports and 43 for imports. Use the supplied spectral assignments and trade volumes, then apply ForceAtlas2 in Gephi. Exact coordinates and label placement depend on the interactive layout. The complete 96-node tables are under `audit_only/`.

The code includes numerical checks against the study sample. A successful synthetic test checks the core implementation only. Hardware, BLAS and eigensolver differences can affect individual cluster assignments. Compare partitions up to label permutation and inspect the stability results. See `CITATION.cff` for attribution and `LICENSE` for the code licence.
