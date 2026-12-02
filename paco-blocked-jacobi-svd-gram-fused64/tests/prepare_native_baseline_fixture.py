#!/usr/bin/env python3
"""Host-only raw Gram/B export; links the unchanged native baseline device lib."""
import argparse
from pathlib import Path

def replace_once(code,old,new):
    assert code.count(old)==1,(old,code.count(old))
    return code.replace(old,new,1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    code=(args.source/'main.cpp').read_text()
    code=replace_once(code,'Write(c.output + "/B_rot.bin", bt);','''
    std::vector<float> raw(b.bytes/sizeof(float)); b.Download(raw.data());
    Write(c.output + "/raw_B.bin",raw);
    std::vector<float> gg(gram.bytes/sizeof(float)); gram.Download(gg.data());
    Write(c.output + "/raw_gram.bin",gg);
    Write(c.output + "/B_rot.bin", bt);''')
    args.output.write_text(code)


if __name__=='__main__': main()
