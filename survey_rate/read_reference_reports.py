"""Reproduce reference IDs, epochs, and available depths from the local processing reports."""
import sys
import csv, gzip, mmap, re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOTS = [Path('/data_ssd/NMW-TexasTech/workdir'), Path('/mnt/nmwttu2/workdir2')]
CENTRAL = ZoneInfo('America/Chicago')
FITS = rb'[^\s"<>/]+\.(?:fits?|fts)'
STAMP = re.compile(r'(20\d\d-\d\d-\d\d_\d\d-\d\d-\d\d)')
DEPTH = re.compile(rb'^Limiting magnitude estimates:[^\n]*\n((?:[ \t]+-?\d+\.\d+ mag\.[ \t]+'+FITS+rb'[^\n]*\n){2,4})', re.M|re.I)
DEPTH_ROW = re.compile(rb'[ \t]+(-?\d+\.\d+) mag\.[ \t]+('+FITS+rb')',re.I)
BASENAMES = re.compile(FITS,re.I)
VAST_TIME = re.compile(rb'^(?:Ref\. +image|First image|Last +image): +\S+ +(\d\d\.\d\d\.\d{4} \d\d:\d\d:\d\d\.\d+) +[^\n]*?('+FITS+rb')', re.M|re.I)
PREVIEW = re.compile(rb'([\w-]+-Q[12]b1x1_[^\s/<>"]+\.fits)_preview\.png',re.I)
def key(name):
 return name.removeprefix('wcs_').removeprefix('fd_')
def timestamp(name):
 match=STAMP.search(name)
 return datetime.strptime(match[1],'%Y-%m-%d_%H-%M-%S') if match else None
def fmt(epoch):
 return epoch.isoformat(sep=' ',timespec='milliseconds') if epoch else ''
def get_bytes(f,n):
 f.seek(0,2)
 f.seek(max(0,f.tell()-n))
 return f.read()
def read_matching_lines(data, marker, maximum=16):
 ends=[]
 cursor=len(data)
 for _ in range(maximum):
  hit=data.rfind(marker,0,cursor)
  if hit<0: break
  line_end=data.find(b'\n',hit)
  ends.append(data[hit:line_end if line_end>=0 else None])
  cursor=hit
 return ends

def scan(data):
 depths=[]
 depth_start=data.rfind(b'Limiting magnitude estimates:')
 if depth_start>=0:
  m=DEPTH.match(data,depth_start)
  if m:
   depths=[DEPTH_ROW.findall(m[1])]
 pair=None
 if depths and len(depths[0])==4:
  pair=[s.decode() for _,s in depths[0]]
 if pair is None:
  for line in read_matching_lines(data,b'./vast --'):
   g=BASENAMES.findall(line)
   if len(g)==4:
    pair=[s.decode() for s in g]
    break
 known={}
 for marker in (b'Ref.  image:',b'First image:',b'Last  image:'):
  for line in read_matching_lines(data,marker,3):
   m=VAST_TIME.match(line)
   if m:
    t,name=m.groups()
    known[key(name.decode())]=datetime.strptime(t.decode(),'%d.%m.%Y %H:%M:%S.%f')
 return pair,depths,known
def first_pass(row):
 report=Path(row['log'])/'index.html'
 for root in ROOTS:
  try:
   f=(root/report).open('rb')
   break
  except OSError:
   pass
 else:
  return row,None,[],{},'missing_report'
 with f:
  for size in (65536,262144,1048576):
   data=get_bytes(f,size)
   pair,depth,known=scan(data)
   if pair and depth:
    break
   if f.tell() <= size:
    break
  if not depth:
   with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
    full_pair,full_depth,earlier=scan(mapped)
   pair=full_pair or pair
   depth=full_depth or depth
   known.update(earlier)
  if pair is None:
   f.seek(0)
   prefix=f.read(262144)
   pair,_,earlier=scan(prefix)
   known.update(earlier)
   if pair:
    return row,pair,depth,known,'log_prefix'
   preview=list(dict.fromkeys(key(n.decode()) for n in PREVIEW.findall(prefix)))
   if len(preview) == 4 and all(timestamp(n) for n in preview):
    pair=preview
    return row,pair,depth,known,'preview'
 return row,pair,depth,known,'log' if pair else 'missing_pair'

def clock_offset(utc,local):
 if utc is None or local is None:
  return None
 offset=(utc-local).total_seconds()/3600
 nearest=round(offset)
 return nearest if abs(offset-nearest)<0.002 else None

def main():
 here=Path(__file__).resolve().parent
 with gzip.open(here/'visits.csv.gz','rt') as src:
  selected=[]
  for visit in csv.DictReader(src):
   t=datetime(2025,12,23)+timedelta(milliseconds=round(float(visit['day'])*86400000))
   selected.append(dict(field=visit['field_camera'],utc=t.isoformat(sep=" ",timespec="milliseconds"),
                        camera=visit['camera'],log='./'+visit['log']+'/',maglim=visit['limiting_magnitude']))
 tasks=sorted(selected,key=lambda r:r['log'])
 all_rows=[]
 verified={}
 with ThreadPoolExecutor(max_workers=12) as pool:
  for i,result in enumerate(pool.map(first_pass,tasks)):
   all_rows.append(result)
   row,pair,depth,known,source=result
   for name,t in known.items():
    verified[name]=t
   if i%5000==0:
    print(i,Counter(x[4] for x in all_rows),flush=True)
 counts=Counter(x[4] for x in all_rows)
 print('parsing outcome',counts,flush=True)
 validation=Counter()
 coverage=Counter()
 with gzip.open(sys.argv[1] if len(sys.argv)>1 else here/'reference_pairs.csv.gz','wt',newline='') as dst:
  out=csv.writer(dst)
  out.writerow('field utc camera log maglim source ref1_utc ref2_utc new1_utc new2_utc ref1_maglim ref2_maglim ref_pair_both_maglim ref_pair_either_maglim ref1_img ref2_img new1_img new2_img ref1_time_source ref2_time_source new1_time_source new2_time_source'.split())
  for row,pair,depth,known,source in all_rows:
   prefix=[row[k] for k in ('field','utc','camera','log','maglim')]+[source]
   if pair is None:
    out.writerow(prefix+['']*16); continue
   names=[key(n) for n in pair]
   dates=[timestamp(n) for n in names]
   summary=datetime.fromisoformat(row['utc'])
   anchor=clock_offset(summary,dates[3])
   if anchor is not None:
    verified[names[3]]=summary
   dates_out=[]; sources=[]
   mapping={key(n.decode()):float(v) for g in depth for v,n in g}
   for name,date in zip(names,dates):
    exact=verified.get(name)
    estimate=None
    if date:
     zone_offset=-int(date.replace(tzinfo=CENTRAL).utcoffset().total_seconds()/3600)
     if exact:
      validation[(date.strftime('%Y-%m'),clock_offset(exact,date),zone_offset)]+=1
     if anchor==0:
      offset=0
     else:
      offset=zone_offset
     estimate=date+timedelta(hours=offset)
    dates_out.append(fmt(exact or estimate))
    sources.append('vast' if exact else 'filename_central' if estimate and anchor!=0 else 'filename_utc' if estimate else '')
   validation[('summary',anchor,None)]+=1
   ref_limits=[mapping.get(n) for n in names[:2]]
   if all(v is not None for v in ref_limits):
    limits=ref_limits+[min(ref_limits),max(ref_limits)]
   else:
    limits=ref_limits+['','']
   coverage[(all(dates_out[:2]),all(v is not None for v in ref_limits))]+=1
   out.writerow(prefix+dates_out+limits+names+sources)
 print('coverage',coverage)
 print('clock',sorted(validation.items(),key=str))
if __name__=='__main__':
 main()
