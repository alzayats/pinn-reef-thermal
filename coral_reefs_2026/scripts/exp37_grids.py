"""Hourly grids of the development and test reefs in one file, as exp37_final.py expects."""
import os, pandas as pd
O = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/outputs/exp36/"
pd.to_pickle({**pd.read_pickle(O + "dev_grids.pkl"), **pd.read_pickle(O + "LOCKED_grids.pkl")}, O + "FINAL_grids.pkl")
