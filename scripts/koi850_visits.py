"""Retrieve individual visits and complete published stellar output columns."""
import json
from koi850_evidence import OUT, fetch, viz

if __name__=='__main__':
    urls={'apogee_allvis.tsv':viz('III/286/allvis',APOGEE='2M19353074+4139423',**{'-out':'**'}),
          'berger_table3.tsv':viz('J/AJ/171/23/table3',ID='kic6291653',**{'-out':'**'})}
    rows=[fetch(item) for item in urls.items()]
    (OUT/'visits_queries.json').write_text(json.dumps(rows,indent=2))
