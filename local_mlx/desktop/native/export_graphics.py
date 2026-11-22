"""Export original SVG geometry for CoreSVG; expand cross-element references."""
from pathlib import Path
import copy,json,re,xml.etree.ElementTree as ET
NS='http://www.w3.org/2000/svg';ET.register_namespace('',NS)

def export(schema,dest):
 p=json.loads(Path(schema).read_text());raw=next(x for x in p['components'] if x['id']==1)['props']['value'];svgs=re.findall(r'<svg\b.*?</svg>',raw,re.S)
 root=ET.fromstring(svgs[0]);refs={n.get('id'):n for n in root.iter() if n.get('id')}
 def expand(n,seen=()):
  if n.tag.split('}')[-1]=='use':
   key=(n.get('href') or n.get('{http://www.w3.org/1999/xlink}href','')).lstrip('#')
   if key in seen or key not in refs:return copy.deepcopy(n)
   child=expand(refs[key],(*seen,key));wrap=ET.Element('{'+NS+'}g', {k:v for k,v in n.attrib.items() if 'href' not in k});wrap.append(child);return wrap
  result=ET.Element(n.tag,n.attrib);result.text=n.text;result.tail=n.tail
  for k in n:result.append(expand(k,seen))
  return result
 target=Path(dest);target.mkdir(exist_ok=True,parents=True)
 ring=ET.Element('{'+NS+'}svg',{'viewBox':'-200 -200 400 400','width':'400','height':'400'});ring.append(expand(refs['bistro-pastry-flower-ring']));ET.ElementTree(ring).write(target/'ring.svg',encoding='unicode')
 core=ET.fromstring(next(s for s in svgs if 'class="ph-core"' in s));core.set('width','200');core.set('height','200');ET.ElementTree(core).write(target/'core.svg',encoding='unicode')
 brand=ET.fromstring(svgs[-1]);brand.set('width','690');brand.set('height','96')
 # CoreSVG drops the custom title text on this SDK. AppKit draws those glyphs
 # from the same converted font files at the original SVG baselines.
 for parent in list(brand.iter()):
  for e in list(parent):
   if e.tag.split('}')[-1]=='text' and e.text in ('SLM','BISTRO'):parent.remove(e)
 for e in brand.iter():
  if 'font-family' in e.attrib:
   f=e.attrib['font-family'];e.set('font-family','BistroVremena-Regular' if 'Vremena' in f else 'BistroMurena-Italic' if 'Murena' in f else 'IBMPlexMono')
 ET.ElementTree(brand).write(target/'brand.svg',encoding='unicode')
if __name__=='__main__':
 import sys;export(*sys.argv[1:])
