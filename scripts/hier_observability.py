"""Apply the earlier frozen timestamp diagnostic to the five comparison hosts."""
from unittest.mock import patch
import pandas as pd
from hier_events import OUT,DEV,identify
import lc_design


def run():
    hosts=[(identify(host)[2],host) for host in [*DEV,188,850]]
    with patch.object(lc_design,'OUT',OUT):lc_design.measure(hosts,'timestamps')
    d=pd.read_csv(OUT/'timestamps_events.csv')
    d.groupby(['host','cadence']).agg(events=('epoch','size'),adequate=('adequate','sum'),
        effective_samples=('n_eff','median'),duration_efficiency=('duration_efficiency','median'),
        log_tau_info=('log_tau_info','median')).reset_index().to_csv(OUT/'timestamps.csv',index=False)

if __name__=='__main__':run()

