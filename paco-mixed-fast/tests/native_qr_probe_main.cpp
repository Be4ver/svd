// Exercise the production QR implementation without Jacobi or SVD recovery.
#define main JacobiProductionMain
#include "../src/main.cpp"
#undef main
#include "../src/mp_native_qr.hpp"

int main(int argc,char** argv) {
    try {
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
        toms25::Buffer a(input.size()*4),q(input.size()*4),r(static_cast<size_t>(c.cols)*c.cols*4);
        a.Upload(input.data());
        NativeHouseholderQr qr(a.ptr,q.ptr,r.ptr,c.rows,c.cols,c.cols);
        qr.Prepare();
        qr.Run(runtime.stream);
        toms25::Check(aclrtSynchronizeStream(runtime.stream),"QR probe synchronize");
        qr.CheckCompletion();
        toms25::Save(c.output+"/Q.bin",q);
        toms25::Save(c.output+"/R.bin",r);
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; return 1; }
}
