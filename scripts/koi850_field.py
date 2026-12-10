"""Target-specific complementary follow-up, including UKIRT counterparts missed by Gaia."""
import json
import hashlib
import io
import zipfile
from datetime import datetime,timezone
from urllib.request import urlopen
from koi850_evidence import OUT

def run():
    root='https://exofop.ipac.caltech.edu/tess/'
    urls={'exofop.json':root+'target.php?id=138430864&json',
          'followup.zip':root+'download_files_zip.php?id=138430864'}
    records=[]
    for name,url in urls.items():
        with urlopen(url,timeout=35) as response:data=response.read()
        if b'<html' in data[:1024].lower():raise ValueError(name+' returned HTML')
        if name=='exofop.json':assert 'KIC 6291653' in json.loads(data)['basic_info']['star_names']
        if name.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for suffix,out in [('UKJ.src','ukirt.src'),('UBV.src','ubv.src')]:
                    key,=[k for k in archive.namelist() if k.endswith(suffix)]
                    (OUT/out).write_bytes(archive.read(key))
        else:(OUT/name).write_bytes(data)
        records.append(dict(name=name,url=url,sha256=hashlib.sha256(data).hexdigest(),utc=datetime.now(timezone.utc).isoformat()))
    (OUT/'field_queries.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':run()
