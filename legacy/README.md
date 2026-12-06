# The 2023 notebooks

These two notebooks are the original 2023 coursework (Insper, Machine Learning, Prof. Fabio Ayres). They're kept as they were, with their saved outputs, for reference. The `vgc` package replaces all of it, and the [main README](../README.md#what-changed-from-the-2023-notebooks) lists the bugs it fixes.

- `01_web_scraper.ipynb` scrapes the Regulation E species list from the Serebii pages in `data/input/links.txt`, then downloads Showdown battle logs and writes each game's teams and winner to `data/output/matches.csv`.
- `02_pre_processing.ipynb` trains the Keras `judge` network on that CSV and runs the genetic search with pygad.
- `project_summary.pdf` is the hand-drawn design sketch for the judge and the genetic search.
- `data/input/test_log.txt` is one raw battle log, usernames included.

The notebooks' files sit next to them in `legacy/data/`, so their relative paths still work. `data/output/matches.csv` is their lossy match table: forms cut at the first hyphen, no replay ids or dates, and 560 exact duplicate rows.

The species list is the exception. `vgc` reads it, so it lives at the repo root in `data/output/pokemon_regE.txt`, and running the scraper writes a fresh copy to `legacy/data/output/` instead.

The notebooks need TensorFlow, pygad, BeautifulSoup and Jupyter, which are no longer in `requirements.txt`.
