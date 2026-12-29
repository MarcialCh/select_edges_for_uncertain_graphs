## Project structure

```text
ES_Q_LastFM/
├── method/              # SerialExact, ParallelExact, GeneralSelect
├── baselines/           # PATH_G, PSTAR_G, Prob, Rand
├── datasets/
│   ├── graphs/lastfm/
│   └── queries/         # Single paths, parallel paths, full-graph pairs
├── scripts/             # Entropy estimation
├── util/                # Graph loading and sampling
├── run_example.py
├── run_structures.py    # Figures 5–12
├── run_tables.py        # Tables 1–2
├── test_examples.py
└── requirements.txt
```

## Run with Python 3.11

```sh
python -m pip install -r requirements.txt
python run_example.py
python run_example.py --full --workers 4
```

### Individual experiments

```sh
python run_structures.py --output results/structures
python run_tables.py --workers 4 --output results/tables
```

### Tests

```sh
python -m unittest -v test_examples
```
