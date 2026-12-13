#!/usr/bin/env python3
"""Draw a report figure from the main comparison. Uses only the standard library."""
import argparse
import csv
from math import log10
from pathlib import Path
import xml.etree.ElementTree as ET


def render(data, out):
    with (data/'summary.csv').open(encoding='utf8',newline='') as fp:
        records={(r['case'],r['mode']):r for r in csv.DictReader(fp)}
    with (data/'speedups.csv').open(encoding='utf8',newline='') as fp:
        gains={r['case']:float(r['speedup']) for r in csv.DictReader(fp)
               if r['baseline']=='original' and r['mode']=='mixed' and r['speedup']}
    root=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1200 520',
                    width='1200',height='520',role='img')
    ET.SubElement(root,'title').text='910B3 单边 Jacobi SVD 的加速比和单值相对误差'
    ET.SubElement(root,'desc').text='左侧 12 组配对耗时之比，右侧为目标条件数一亿时的原 FP32 与新混合版最大奇异值相对误差。'
    g=ET.SubElement(root,'g',{'font-family':'Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif'})
    ink,sub,light='#122f43','#486174','#daE5e9'
    teal,brown='#00625a','#a74520'

    def shape(kind,**a):
        ET.SubElement(g,kind,**{k.replace('_','-'):str(v) for k,v in a.items()})

    def box(x,y,w,h,c,r=0):
        shape('rect',x=x,y=y,width=w,height=h,fill=c,rx=r)

    def line(x1,y1,x2,y2,c=light,w=1):
        shape('line',x1=x1,y1=y1,x2=x2,y2=y2,stroke=c,stroke_width=w)

    def text(x,y,value,size=16,color=ink,weight=400,center=False):
        style={'font-size':str(size),'font-weight':str(weight),
               'text-anchor':'middle' if center else 'start'}
        ET.SubElement(g,'text',x=str(x),y=str(y),fill=color,**style).text=value

    def dot(x,y,c):
        shape('circle',cx=x,cy=y,r=6,fill=c)

    box(0,0,1200,520,'white')
    text(32,44,'单边 Jacobi SVD 的速度与小奇异值精度',26,ink,700)
    text(32,76,'Ascend 910B3   /   批量 1，计算 U   /   4 次执行，设备时间取后 3 次均值',16,sub)
    line(32,98,1168,98)
    line(592,118,592,441)
    text(32,136,'默认混合版相对原 FP32 的加速比',20,ink,600)
    text(32,171,'目标谱',16,sub)
    sizes=[1024,4096,8192]
    for j,n in enumerate(sizes):
        text(222+131*j,171,f'{n} 阶',16,sub,500,True)
    for i,(s,label) in enumerate([('kappa1e4','κ ≈ 10⁴'),('kappa1e6','κ ≈ 10⁶'),
                                  ('kappa1e8','κ ≈ 10⁸'),('clustered','聚簇谱')]):
        y=186+i*64
        text(32,y+34,label,17)
        for j,n in enumerate(sizes):
            value=gains[f'{s}_{n}']
            blend=min(1.0,max(0.0,(value-1)/2.5))
            rgb=tuple(round(a+(b-a)*blend) for a,b in zip((239,249,246),(0,83,78)))
            box(161+131*j,y,122,56,'#%02x%02x%02x'%rgb,4)
            text(222+131*j,y+36,f'{value:.2f}×',21,
                 '#fff' if blend>0.58 else ink,600,True)
    text(625,136,'κ ≈ 10⁸ 时的最大单值相对误差',20,ink,600)
    dot(634,166,teal)
    text(650,172,'默认混合版',16,teal,550)
    dot(806,166,brown)
    text(822,172,'原 FP32',16,brown,550)

    def axis(x):
        return 743+(log10(x)+7)*56

    for exp,label in [(-7,'10⁻⁷'),(-5,'10⁻⁵'),(-3,'10⁻³'),(-1,'10⁻¹'),(0,'1')]:
        x=axis(10**exp)
        line(x,201,x,407)
        text(x,430,label,15,sub,400,True)
    for i,n in enumerate(sizes):
        case=f'kappa1e8_{n}'
        a,b=(records[case,mode] for mode in ('mixed','original'))
        if a['status']!='passed' or b['status']!='passed':
            raise ValueError('unqualified run for '+case)
        low,high=(float(row['max_relative_s']) for row in (a,b))
        if not 1e-7<=low<high<=1:
            raise ValueError('values outside this comparison scale')
        y=242+i*73
        text(626,y+5,f'{n} 阶',16,sub)
        line(axis(low),y,axis(high),y,'#a2b5be',2)
        dot(axis(low),y,teal)
        dot(axis(high),y,brown)
        text(axis(low),y-14,f'{low:.2e}',15,teal,600,True)
        text(axis(high),y-14,f'{high:.1%}',15,brown,600,True)
    line(32,456,1168,456)
    text(32,490,'左图为原 FP32 时间除以混合版时间。右图采用对数轴，参考值为实际 FP32 输入的双精度 SVD。',16,sub)
    ET.ElementTree(root).write(out,encoding='utf-8',xml_declaration=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    render(args.data,args.out)
