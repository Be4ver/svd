#!/usr/bin/env python3
"""Plot normalized per-AIC Cube time from profile_balance.py, using only the standard library."""
import argparse
import csv
from pathlib import Path
from statistics import mean, pstdev
import xml.etree.ElementTree as ET


def draw(source, dest):
    with source.open(newline='', encoding='utf8') as f:
        data = [r for r in csv.DictReader(f) if r['stage']=='3']
    root = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width='1120', height='650',
                      viewBox='0 0 1120 650', role='img')
    ET.SubElement(root, 'title').text = 'FP32 精化阶段各 AIC 的 Cube 忙碌时间'
    ET.SubElement(root, 'desc').text = '以每种调度下 20 个 AIC 的平均 Cube 时间为 100%，逐核对比实测偏差。'
    ET.SubElement(root, 'rect', width='1120', height='650', fill='white')
    g = ET.SubElement(root, 'g', {'font-family':'Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif'})
    ink, muted, old, new = '#122b43', '#4e6275', '#bf5821', '#007c72'

    def label(x, y, text, size=15, color=ink, anchor='start', weight='normal'):
        ET.SubElement(g, 'text', {'x':str(x), 'y':str(y), 'fill':color, 'font-size':str(size),
                                  'text-anchor':anchor,'font-weight':weight}).text=text

    def line(x1, y1, x2, y2, color, width=1):
        ET.SubElement(g,'line',dict(x1=str(x1),x2=str(x2),y1=str(y1),y2=str(y2),
                                   stroke=color, **{'stroke-width':str(width)}))

    def mark(x, y, original, title):
        if original:
            item=ET.SubElement(g, 'rect', x=str(x-4.5), y=str(y-4.5), width='9', height='9', fill=old)
        else:
            item=ET.SubElement(g, 'circle', cx=str(x), cy=str(y), r='5', fill=new)
        ET.SubElement(item, 'title').text=title

    label(38,45,'FP32 精化阶段的逐核 Cube 忙碌时间',26,weight='bold')
    label(38,76,'每种调度的 20 核均值为 100%。点越靠近基准线，该核与均值的偏差越小。',16,muted)
    for x, name, original in [(810,'静态分配',True),(952,'均衡分配',False)]:
        mark(x,45,original,name)
        label(x+15,51,name,17)
    panels = [('kappa1e4_4096', '4096 × 4096     目标条件数 10⁴'),
              ('kappa1e8_8192', '8192 × 8192     目标条件数 10⁸')]
    for idx,(case, title) in enumerate(panels):
        series=[]
        for mode in ('static', 'balanced'):
            rows = [r for r in data if r['case']==case and r['schedule']==mode]
            rows.sort(key=lambda r:int(r['core']))
            if [int(r['core']) for r in rows] != list(range(20)):
                raise ValueError('missing or duplicated physical core')
            series.append([float(r['cube_ms']) for r in rows])
        cv = [pstdev(v)/mean(v) for v in series]
        y = 122+idx*247
        label(38,y,title,18,weight='bold')
        label(1075,y,f'核间变异系数    {cv[0]:.2%}  →  {cv[1]:.2%}',17,anchor='end',weight='bold')
        scale = [100*t/mean(v) for v in series for t in v]
        low = min(85, 5*int(min(scale)/5))
        high = max(125, 5*int(max(scale)/5+1))

        def py(percent):
            return y+28+144*(high-percent)/(high-low)

        for value in range(100-(100-low)//10*10,high+1,10):
            line(97,py(value),1074,py(value),'#8194a7' if value==100 else '#e0e8ed')
            label(86,py(value)+5,str(value)+'%',14,muted,'end')
        for i in range(20):
            x=116+i*49.5
            a,b=scale[i],scale[i+20]
            line(x-4,py(a),x+4,py(b),'#bfced6',2)
            for k,v in enumerate([a,b]):
                mark(x-4+k*8,py(v),k==0,f'AIC {i}   {series[k][i]:.3f} ms   {v:.2f}%')
            label(x,y+198,str(i),14,muted,'middle')
        label(86,y+198,'AIC',14,muted,'end')
    label(38,622,'数据来自 msprof op 的 aic_cube_time(us)。核间变异系数为各核时间的总体标准差除以均值。',15,muted)
    # Serialize to bytes so the XML declaration uses LF on both Windows and Linux.
    data = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    Path(dest).write_bytes(data.replace(b'\r\n', b'\n'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    options=parser.parse_args()
    draw(options.source,options.out)
