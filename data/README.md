# Data

The pipeline expects `bikeshare_2011.csv` in this folder: hourly bike rentals in Washington D.C. for 2011 (8,645 rows), from the UCI Bike Sharing Dataset (Fanaee T and Gama, 2013, CC BY 4.0).

The same file ships with the ISLP Python package as `Bikeshare.csv`:

```bash
pip install --no-deps ISLP
python -c "import ISLP, shutil, os; shutil.copy(os.path.join(os.path.dirname(ISLP.__file__), 'data', 'Bikeshare.csv'), 'data/bikeshare_2011.csv')"
```
