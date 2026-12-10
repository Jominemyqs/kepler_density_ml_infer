"""Follow the final GKTH abundance provenance to the individual APOGEE visits."""
import json
from concurrent.futures import ThreadPoolExecutor
from koi850_evidence import OUT,viz,fetch

queries={
    'berger_final.tsv':viz('J/AJ/171/23',ID='kic6291653'),
    'apogee_visits.csv':('https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch',dict(cmd="select * from apogeeVisit where apogee_id='2M19353074+4139423'",format='csv')),
    'apogee_star.tsv':viz('III/286',**{'-c':'293.87811 41.66177','-c.rs':'3','-out.max':'10'}),
}

if __name__=='__main__':
    records=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for k,f in [(k,pool.submit(fetch,(k,v))) for k,v in queries.items()]:
            try:records.append(f.result())
            except Exception as e:records.append(dict(file=k,error=str(e)))
    (OUT/'spectra_queries.json').write_text(json.dumps(records,indent=2))
    print([(r['file'],r.get('error','OK')) for r in records])
