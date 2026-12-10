"""Prepare unused hosts and compute original full-window physical proposals."""
import json
import sys
from functools import partial
from unittest.mock import patch
import pandas as pd
import prospective_fit as base
import prospective_refit as refit

OUT=base.OUT.parent/'hierarchical_events'
PREV=base.OUT
DEV=(830,183,7259)

def selection():
    rows=pd.read_csv(OUT.parent/'lc_identifiability/candidates.csv')
    eligible=rows[~rows.chosen].sort_values(['used_events','kic'])
    ids=eligible.groupby('cadence').head(1).kic
    return rows.assign(selected=rows.kic.isin(ids))

def main(arg):
    context=partial(base.paths,OUT)
    with patch.multiple(base,OUT=OUT,paths=context,selection=selection),patch.multiple(refit,OUT=OUT,paths=context):
        if arg=='prepare':base.prepare()
        else:
            k=int(arg)
            base.fit(k,'source')
            refit.refit(k,'source')

if __name__=='__main__':main(sys.argv[1])

