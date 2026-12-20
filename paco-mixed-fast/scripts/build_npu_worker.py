"""Reuse the Release device objects for a persistent, single-ACL-context benchmark."""
import argparse
import pathlib
import shlex
import subprocess

P=pathlib.Path
p=argparse.ArgumentParser()
p.add_argument('project',type=P)
p.add_argument('build',type=P)
p.add_argument('out',type=P)
a=p.parse_args()
out=a.out.resolve()
if out==(a.project/'src').resolve():
    p.error('worker output must be separate from the source directory')
out.mkdir(parents=True,exist_ok=True)
b=a.build.resolve()
target=b/'CMakeFiles/jacobi_svd_main.dir'
flags=[shlex.split(line.split('=',1)[1]) for line in (target/'flags.make').read_text().splitlines() if line.startswith('CXX_')]
link=shlex.split((target/'link.txt').read_text())
# Only rewrite private copies. Keep the operator and its launch arguments
# identical to the CLI, including initialization of all per-solve buffers.
for name in ['main.cpp','triangular_mixed.hpp','mp_runner.hpp']:
    text=(a.project/'src'/name).read_text()
    if text.count('Runtime runtime(c.device);')!=1:raise ValueError('unsupported source')
    text=text.replace('Runtime runtime(c.device);','Runtime& runtime=SharedRuntime(c.device);')
    if name=='main.cpp':
        if text.count('struct DeviceBuffer {')!=1 or text.count('int main(int argc, char** argv)')!=1:
            raise ValueError('unsupported CLI entry point')
        text=text.replace('struct DeviceBuffer {','Runtime& SharedRuntime(int d){ static Runtime instance(d);return instance; }\nstruct DeviceBuffer {')
        text=text.replace('int main(int argc, char** argv)', 'int solve(int argc, char** argv)')
        text+=r'''
#include <sstream>
int main(){
    std::string line;
    while(std::getline(std::cin,line)){
        std::istringstream in(line);
        std::vector<std::string> v{"svd"};
        for(std::string s;in>>std::quoted(s);)v.push_back(s);
        std::vector<char*> argv;
        for(auto &s:v)argv.push_back(s.data());
        int rc=solve(argv.size(),argv.data());
        std::cout<<"\nDONE "<<rc<<std::endl;
    }
}
'''
    (out/name).write_text(text)
# Prefer headers from this project even if a host-only rebuild reuses
# device objects and include flags from a different checkout.
cmd=[link[0],'-I'+str((a.project/'src').resolve()),*sum(flags,[]),str(out/'main.cpp'),'-o',str(out/'worker'),*link[link.index('-o')+2:]]
subprocess.run(cmd,cwd=b,check=True)
