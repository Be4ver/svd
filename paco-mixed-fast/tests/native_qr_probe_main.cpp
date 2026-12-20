// Exercise the production QR implementation without Jacobi or SVD recovery.
#include <cstring>
#define main JacobiProductionMain
#include "../src/main.cpp"
#undef main
#include "../src/mp_native_qr.hpp"

int main(int argc,char** argv) {
    try {
        const bool rOnly=argc>1 && std::string(argv[argc-1])=="--r-only";
        if(rOnly) --argc;
        const auto c=Parse(argc,argv);
        if(c.rows<c.cols || c.batch!=1) throw std::runtime_error("QR probe requires tall batch1");
        auto input=toms25::Read(c.input+"/A_batch.bin",static_cast<size_t>(c.rows)*c.cols);
        Runtime runtime(c.device);
        std::filesystem::create_directories(c.output);
        if(c.precision=="fp16") {
            std::vector<uint16_t> halfInput(input.size());
            for(size_t i=0;i<input.size();++i) halfInput[i]=blocked_jacobi::FloatToHalfBits(input[i]);
            toms25::Buffer a(halfInput.size()*2),r(static_cast<size_t>(c.cols)*c.cols*2);
            a.Upload(halfInput.data());
            HalfHouseholderQr qr(a.ptr,r.ptr,c.rows,c.cols,c.cols);
            qr.Prepare();qr.Run(runtime.stream);
            toms25::Check(aclrtSynchronizeStream(runtime.stream),"half QR probe synchronize");
            qr.CheckCompletion();
            std::vector<uint16_t> values(static_cast<size_t>(c.cols)*c.cols);
            r.Download(values.data());Write(c.output+"/R.bin",values);
            return 0;
        }
        toms25::Buffer a(input.size()*4),q(rOnly?0:input.size()*4),r(static_cast<size_t>(c.cols)*c.cols*4);
        a.Upload(input.data());
        toms25::Check(aclrtMemset(r.ptr,r.bytes,0xff,r.bytes),"QR probe R sentinel");
        if(q.bytes) toms25::Check(aclrtMemset(q.ptr,q.bytes,0xff,q.bytes),"QR probe Q sentinel");
        NativeHouseholderQr qr(a.ptr,q.ptr,r.ptr,c.rows,c.cols,c.cols,1,nullptr,
                               triangular::OrderInputRows(c.rowOrder),c.qrForm,false,nullptr,
                               c.tallQr=="guarded");
        for(int rep=0;rep<c.repeat;++rep) {
            qr.Prepare();
            toms25::Event begin,finish;
            begin.Record(runtime.stream);
            qr.Run(runtime.stream);
            finish.Record(runtime.stream);
            toms25::Check(aclrtSynchronizeStream(runtime.stream),"QR probe synchronize");
            const int decision=qr.CheckCompletion();
            if(decision) std::cout<<"guarded_qr_status="<<decision<<std::endl;
            std::cout<<"thin="<<qr.Thin()<<" device_ms="<<finish.Since(begin)<<std::endl;
        }
        std::vector<float> saved(input.size());
        a.Download(saved.data());
        if(std::memcmp(saved.data(),input.data(),a.bytes))
            throw std::runtime_error("QR overwrote its device input");
        std::cout<<"input_preserved=1 aligned_io="<<int(qr.AlignedIo())<<std::endl;
        if(qr.RowPermutation().bytes) {
            std::vector<uint32_t> indices(qr.RowPermutation().bytes/4);
            qr.RowPermutation().Download(indices.data());
            indices.resize(c.rows);
            Write(c.output+"/order.bin",indices);
        }
        if(!rOnly) toms25::Save(c.output+"/Q.bin",q);
        toms25::Save(c.output+"/R.bin",r);
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; return 1; }
}
