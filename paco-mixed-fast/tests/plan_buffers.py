#!/usr/bin/env python3
"""Count explicit operator GM allocations using the host configuration only.

The standalone executable has no Ascend libraries or device calls. It
executes the real CLI's allocation and alias decisions up to the end of
planning. Buffer addresses are distinct host virtual allocations. No QR
or Jacobi results or timing are produced. Runtime, library workspaces,
allocator rounding, and external reservations are not included.
"""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PROLOGUE=r'''
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <unordered_map>
#include "experiment/runtime/runtime/rt.h"
static std::unordered_map<void*,size_t> plan;
static size_t live=0,peak=0,allocs=0;
static void report() {
    std::cout<<"plan "<<allocs<<" "<<live<<" "<<peak;
    for(const auto& item:plan) std::cout<<" "<<item.second;
    std::cout<<std::endl;
}
#define main unused_cli
#include "main.cpp"
#undef main
#include "reference.hpp"
extern "C" {
aclError aclrtMalloc(void** p,size_t n,aclrtMemMallocPolicy) {
    *p=std::malloc(n);
    if(!*p || !plan.emplace(*p,n).second) return ACL_ERROR_INVALID_PARAM;
    ++allocs;
    live+=n;
    peak=std::max(peak,live);
    return 0;
}
aclError aclrtFree(void* p) {
    live-=plan.at(p);
    plan.erase(p);
    std::free(p);
    return 0;
}
aclError aclrtMemset(void*,size_t n,int32_t,size_t count) {
    return n<count?ACL_ERROR_INVALID_PARAM:0;
}
aclError aclrtMemcpy(void* d,size_t n,const void* src,size_t count,aclrtMemcpyKind k) {
    if(k!=ACL_MEMCPY_HOST_TO_DEVICE || n<count) return ACL_ERROR_INVALID_PARAM;
    if(count==sizeof(float)) std::memcpy(d,src,count);
    return 0;
}
}
int main(int argc,char** argv) {
    graph_reference::stream=&graph_reference::marker;
    auto c=Parse(argc,argv);
    if(c.useMicro || c.output!="." || c.input!="." || !c.accurateTail ||
       c.precision!="mixed" || c.batch!=1 || c.repeat!=1) return 1;
    int rc=RunTriangularSvd(c);
    return (rc || live || !plan.empty()) ? 2:0;
}
'''


CHECKS=r'''
        if(striped) {
            auto* base=static_cast<unsigned char*>(ring.temporary.ptr);
            if(plan.at(base)!=nn*10 || w.ptr!=base || q.ptr!=base+nn*4)
                throw std::runtime_error("unexpected striped matrix slices");
            for(int i=0;i<4;++i) {
                auto& s=*ring.qr[i];
                auto* block=static_cast<unsigned char*>(i==3?ring.temporary.ptr:ring.slots[i]->ptr);
                if(plan.at(block)<nn*4 || s.input.ptr!=block || s.left.ptr!=block+nn*2 ||
                   s.partial.ptr!=base+nn*8 || s.input.bytes!=nn*2 ||
                   s.left.bytes!=nn*2 || s.partial.bytes!=nn*2)
                    throw std::runtime_error("invalid tiled QR slices");
            }
        }
        auto extent=[&](const void* p) -> size_t {
            if(striped && (p==w.ptr || p==q.ptr)) return nn*4;
            return plan.at(const_cast<void*>(p));
        };
        auto distinct=[&](std::initializer_list<const void*> values) {
            for(auto i=values.begin();i!=values.end();++i) {
                if(!*i) continue;
                const auto x=reinterpret_cast<uintptr_t>(*i);
                const size_t bytes=extent(*i);
                for(auto j=i+1;j!=values.end();++j) if(*j) {
                    const auto y=reinterpret_cast<uintptr_t>(*j);
                    if(x<y+extent(*j) && y<x+bytes)
                        throw std::runtime_error("overlapping live views");
                }
            }
        };
        // Check simultaneously live buffers of the projection and both
        // final kernels. Completion lines are never offered for reuse.
        if(storage) {
            if(striped) {
                distinct({a.ptr,b1.ptr,b0.ptr,w.ptr,q.ptr,high.bout.ptr});
                if(!tileStorage || !stripes || high.bout.bytes!=size_t(n)*4 ||
                   (seed && (seed->bout.bytes!=size_t(n)*4 || seed->vt.ptr!=q.ptr)) ||
                   l0.ptr!=b1.ptr || l1.ptr!=b0.ptr || b!=ring.FinalB()->ptr ||
                   (c.computeU && (left!=ring.slots[SquareRing::Left(steps)]->ptr ||
                    ordered.ptr!=w.ptr || u.ptr!=ring.FinalOutput()->ptr)) ||
                   (high.vt.bytes && high.vt.ptr!=b) || w.ptr!=slots.input.ptr ||
                   q.ptr!=slots.left.ptr || ring.temporary.bytes!=nn*10)
                    throw std::runtime_error("invalid striped plan");
                if(c.computeU) distinct({left,b,u.ptr,ordered.ptr,q.ptr,high.bout.ptr});
            } else {
                distinct({a.ptr,b0.ptr,b1.ptr,tileStorage?nullptr:w.ptr,tileStorage?nullptr:q.ptr,
                          l0.ptr,l1.ptr,original.ptr,savedV.ptr,unusedR.ptr,
                          slots.input.ptr,slots.left.ptr,slots.partial.ptr});
                if(tileStorage && (w.ptr!=slots.input.ptr || q.ptr!=slots.left.ptr ||
                   high.bout.ptr!=b1.ptr || (high.vt.bytes && high.vt.ptr!=b0.ptr) ||
                   c.emitB || !c.squareTiles || m!=n || wide || direct || factor ||
                   (seed && (seed->vt.ptr!=q.ptr || seed->bout.ptr!=b1.ptr))))
                    throw std::runtime_error("invalid square QR views");
            }
            if(high.matrix->bytes<=slots.Matrix().bytes && high.matrix->ptr!=slots.Matrix().ptr)
                throw std::runtime_error("missed matrix reuse");
            if(high.q->bytes && high.q->bytes<=slots.Basis().bytes && high.q->ptr!=slots.Basis().ptr)
                throw std::runtime_error("missed Jacobi Q reuse");
            if((high.qout.bytes && high.qout.ptr!=slots.partial.ptr) ||
               (u.bytes && u.ptr!=slots.partial.ptr))
                throw std::runtime_error("missed result reuse");
            if(c.useMicroFinish && ordered.bytes && ordered.ptr==b)
                throw std::runtime_error("in-place micro output");
        }
        distinct({high.matrix->ptr,high.q->ptr,high.qout.ptr,high.order.ptr,
                  high.sigma.ptr,high.bout.ptr,high.vt.ptr,tileStorage?nullptr:b,accumulated});
        distinct({high.matrix->ptr,high.q->ptr,b,accumulated});
        distinct({high.qout.ptr,high.order.ptr,ordered.ptr});
        distinct({u.ptr,ordered.ptr,left,wideU.ptr,bout.ptr});
        report();
    }
    return 0;
}
'''


def snippet(src,first,last,replacement):
    if src.count(first)!=1 or src.count(last)!=1:
        raise ValueError('unsupported source change '+first)
    start=src.index(first)
    stop=src.index(last,start)
    return src[:start]+replacement+src[stop:]


def build_probe(build,tmp,reuse='build'):
    # Change private copies only. No user data or model output is read.
    (tmp/'main.cpp').write_bytes((ROOT/'src/main.cpp').read_bytes())
    src=(ROOT/'src/triangular_mixed.hpp').read_text()
    src=snippet(src,'    auto input=toms25::Read','    Runtime runtime(c.device);',
                '    const float scale=1.f; const bool largeInput=false;\n')
    src=snippet(src,'    if(c.useMicro) return RunMicro','    Buffer a(mn*4)','')
    src=src.replace('    (wide?original:a).Upload(input.data());','')
    src=src.replace('if(striped) a.Upload(input.data());','')
    src=snippet(src,'    std::ofstream metrics','    std::vector<float> times;','')
    marker='        Buffer workspace(std::max({bytes,qr1.Workspace(),basis.Workspace()}));'
    if src.count(marker)!=1:
        raise ValueError('cannot locate final workspace')
    src=src[:src.index(marker)+len(marker)]+CHECKS
    (tmp/'triangular_mixed.hpp').write_text(src)
    ref=(HERE/'camodel_reference_ops.hpp').read_text()
    ref=ref.replace('scale->Load<float>()[0]','*static_cast<const float*>(scale->data)')
    (tmp/'reference.hpp').write_text(ref)
    (tmp/'plan.cpp').write_text(PROLOGUE)
    flags=build/'CMakeFiles/jacobi_svd_main.dir/flags.make'
    opts=[]
    for line in flags.read_text().splitlines():
        if line.startswith(('CXX_INCLUDES','CXX_DEFINES')):
            opts.extend(shlex.split(line.split('=',1)[1]))
    if reuse!='build':
        opts=[f for f in opts if not f.startswith('-DSVD_REUSE_STAGE_STORAGE=')]
        opts.append('-DSVD_REUSE_STAGE_STORAGE='+('1' if reuse=='on' else '0'))
    binary=tmp/'plan'
    acl=Path(os.environ['ASCEND_HOME_PATH'])/'include'/'experiment'
    opts+=['-I'+str(acl/k) for k in ['runtime','msprof']]
    subprocess.run(['g++','-std=c++17','-O1','-ffunction-sections','-fdata-sections',
                    '-Wl,--gc-sections','-DSVD_CAMODEL_GRAPH=1',
                    '-I'+str(ROOT/'src'),*opts,'plan.cpp','-o',str(binary)],cwd=tmp,check=True)
    linked=subprocess.check_output(['ldd',str(binary)],text=True)
    if any(x in linked for x in ('libruntime','libascend','libacl','not found')):
        raise ValueError('expected a host-only program')
    return binary


def plan(binary,m,n,mode,extra=()):
    cmd=[str(binary),'1',str(m),str(n),'1','40','100','--precision','mixed',
         '--preset','aspect','--no-b-rot','--input-dir','.','--output-dir','.',
         '--compute-vt','on' if mode in ('withU','Vt') else 'off',*extra]
    if mode in ('withU','U'):
        cmd+=['--compute-u']
    out=subprocess.check_output(cmd,cwd=binary.parent,text=True)
    line,=[x for x in out.splitlines() if x.startswith('plan ')]
    count,live,peak,*items=map(int,line.split()[1:])
    if not items or sum(items)!=live or live>peak or len(items)>count:
        raise ValueError('invalid allocation trace')
    return dict(m=m,n=n,mode=mode,peak_explicit_bytes=peak,peak_mib=round(peak/2**20,3),
                allocations=count,max_allocation=max(items),
                buffers=json.dumps(sorted(items,reverse=True),separators=(',',':')))


def exercise(binary):
    count=0
    for m,n in ((64,64),(128,128),(1024,1024),(8000,8000),(8192,8192),(83,43),
                (2112,576),(576,2112),(320,8000),(8000,320),(32000,256)):
        for mode in ('withU','U','Vt','noU'):
            plan(binary,m,n,mode)
            count+=1
    # Restoration, direct AV and compact variants can have different
    # live ranges even at the same shape. Test both orientations.
    for m,n in ((1024,128),(128,1024)):
        for flags in ('--tall-final direct',
                      '--tall-final qr --tall-product stacked',
                      '--tall-final qr --tall-product columns',
                      '--tall-final factor --tall-product packed',
                      '--tall-final factor --tall-product packed-columns',
                      '--tall-final factor --left-basis compact --projection-steps 3 --refresh-after 2'):
            for mode in ('withU','noU'):
                plan(binary,m,n,mode,flags.split())
                count+=1
    return count


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--full',action='store_true')
    p.add_argument('--exercise',action='store_true')
    p.add_argument('--tiled',action='store_true',help='use the opt-in square build and table')
    p.add_argument('--stripes',action='store_true',help='check compact square lifetimes')
    p.add_argument('--reuse',choices=('build','on','off'),default='build')
    a=p.parse_args()
    shapes=[(8000,n) for n in (64,320,576,2112,4160,6208,7744,8000)]
    if a.full:
        shapes=[(m,n) for m in range(64,8001,256) for n in range(64,m+1,256)]
    shapes.extend([(16000,128),(16384,256),(32000,256),(32768,512),(8192,8192)])
    with tempfile.TemporaryDirectory(prefix='plan-',dir=a.build.resolve()) as d:
        binary=build_probe(a.build,Path(d),a.reuse)
        if a.exercise:
            print('additional plans',exercise(binary))
        if a.stripes:
            rows=[dict(plan(binary,n,n,mode,['--square-tiles','4','--square-stripes','8',
                                         '--projection-steps',str(steps)]),tiles=4,stripes=8,steps=steps)
                  for n in (256,512,4096,12288,16384) for steps in range(1,9)
                  for mode in ('withU','noU','U','Vt')]
        elif a.tiled:
            rows=[dict(plan(binary,n,n,mode,['--square-tiles',str(tiles)]),tiles=tiles)
                  for edge in (64,128,1024,2048,4096) for tiles in (3,4)
                  for n in (edge*tiles,) for mode in ('withU','noU','U','Vt')]
        else:
            rows=[plan(binary,m,n,mode) for m,n in shapes for mode in ('withU','noU')]
    data=io.StringIO(newline='')
    writer=csv.DictWriter(data,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    a.out.write_bytes(data.getvalue().encode())
    for mode in ('withU','noU'):
        largest=max((r for r in rows if r['mode']==mode),key=lambda r:r['peak_explicit_bytes'])
        print(mode,'largest explicit allocation total',largest['m'],largest['n'],largest['peak_mib'],'MiB')


if __name__=='__main__':
    main()
