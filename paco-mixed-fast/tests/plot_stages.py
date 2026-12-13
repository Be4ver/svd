#!/usr/bin/env python3
"""Render stream and cycle breakdowns with distinct denominators, without plotting dependencies."""
import argparse
import csv
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def read(name):
    with name.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def render(campaign,profiles,out):
    jobs=[('kappa1e4_4096','4096 阶，κ ≈ 10⁴'),('kappa1e8_8192','8192 阶，κ ≈ 10⁸')]
    stream={r['case']:r for r in read(campaign/'stages.csv') if r['mode']=='mixed'}
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1200 674',
                   width='1200',height='674',role='img')
    ET.SubElement(svg,'title').text='混合版各阶段用时及种子和精化的 AIV 周期构成'
    ET.SubElement(svg,'desc').text='正式设备测量与 AIV 诊断周期分开列示。重投影从迭代用时中单独列出。'
    g=ET.SubElement(svg,'g',{'font-family':'Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif'})
    dark='#122f43'
    grey='#506979'
    rule='#d5e1e5'
    cyan='#007268'
    blue='#275478'
    orange='#ad532c'

    def rect(x,y,w,h,c):
        ET.SubElement(g,'rect',x=str(x),y=str(y),width=str(w),height=str(h),fill=c)

    def text(x,y,label,size=16,c=dark,bold=False,anchor='start'):
        ET.SubElement(g,'text',x=str(x),y=str(y),fill=c,**{
            'font-size':str(size),'font-weight':'bold' if bold else 'normal',
            'text-anchor':anchor}).text=label

    def key(x,y,c,label):
        rect(x,y-13,14,14,c)
        text(x+21,y,label,16,grey)

    def bar(x,y,w,values,colors,minimum=.095):
        if len(values)!=len(colors) or min(values)<-1e-6:
            raise ValueError(values)
        total=sum(values)
        for v,c in zip(values,colors):
            width=max(v,0)*w/total
            rect(x,y,width,36,c)
            if v/total>=minimum:
                fg=dark if c.startswith(('#9','#a8','#e','#f','#b9')) else '#ffffff'
                text(x+width/2,y+24,f'{v/total:.1%}',16,fg,True,'middle')
            x+=width

    rect(0,0,1200,674,'white')
    text(32,44,'混合版的时间花在哪里',26,dark,True)
    text(32,76,'正式构建的设备耗时取后 3 次均值。诊断构建另行采集 AIV 周期。',16,grey)
    rect(32,97,1136,1,rule)
    text(32,132,'各阶段的设备耗时占比',20,dark,True)
    colors=['#96b4cc','#59938e',blue,orange,cyan,'#e0e6e9']
    labels=['初始 QR','FP16 种子','基迭代','重投影','FP32 精化','输出恢复']
    for x,c,label in zip([32,210,401,570,755,961],colors,labels):
        key(x,169,c,label)
    counts=[]
    for j,(name,title) in enumerate(jobs):
        row=stream[name]
        t=float(row['warm_ms'])
        times=[float(row[k]) for k in ['stage1_qr1_ms','stage1_seed_ms','stage2_ms','refresh_ms',
                                       'stage3_fp32_ms','stage3_finalize_ms']]
        times[2]-=times[3]
        if not math.isclose(sum(times),t,rel_tol=2e-5):
            raise ValueError('mismatched stream time')
        y=192+j*61
        text(32,y+24,title,17)
        bar(220,y,793,times,colors,.077)
        text(1167,y+25,f'{t:,.2f} ms',19,dark,True,'end')
        n=name.split('_')[-1]
        stats={r['stage']:r for r in read(profiles/n/'counter_summary.csv') if r['mode']=='mixed'}
        counts.append((n,stats))
    text(32,326,'基迭代已扣除重投影。8192 阶的 FP32 精化为 %.2f ms，重投影为 %.2f ms。'
         %(times[4],times[3]),16,grey)
    rect(32,350,1136,1,rule)
    text(32,388,'40 个 AIV 各自计时后汇总的周期占比',20,dark,True)
    colors=[cyan,blue,orange,'#b9c9da','#ebeff1']
    labels=['计算局部旋转','等待块版本','等待 Gram 应答','等待应用应答','其余控制']
    for x,c,label in zip([32,232,438,672,931],colors,labels):
        key(x,424,c,label)
    for i,(n,stats) in enumerate(counts):
        for j,(stage,label) in enumerate([('fp16_seed','FP16 种子'),('fp32_finish','FP32 精化')]):
            r=stats[stage]
            if int(r['aiv_actors'])!=40:
                raise ValueError('incomplete AIV coverage')
            ticks=[float(r['aiv_'+k+'_fraction']) for k in ['parameters_job','wait_version',
                                                           'wait_gram_ack','wait_apply_ack']]
            ticks.append(1-sum(ticks))
            y=447+94*i+43*j
            text(32,y+24,n+'   '+label,17)
            bar(220,y,948,ticks,colors,.074)
    text(32,652,'下图每行以该阶段的 AIV 总周期为分母。等待时间可能与 AIC 计算重叠，不能直接折算成可节省的毫秒数。',16,grey)
    ET.ElementTree(svg).write(out,encoding='utf-8',xml_declaration=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign',type=Path)
    p.add_argument('profiles',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    render(args.campaign,args.profiles,args.out)
