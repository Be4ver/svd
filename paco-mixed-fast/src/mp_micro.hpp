#pragma once
#include "aclrtlaunch_mp_micro.h"
#include "micro_batch_policy.hpp"

// An entire solve fits in one AIV's UB. The single event interval includes
// the row order (if requested), QR, compensated projection, sweeps and output.
namespace triangular {
inline std::pair<int,bool> MicroStatus(const int32_t* p,int n,int maxSweeps) {
    if(p[0]!=0x4d535644 || p[1]!=n || p[2]<1 || p[2]>maxSweeps || (p[3]!=0 && p[3]!=1))
        throw std::runtime_error("invalid small Jacobi completion");
    return {p[2],p[3]!=0};
}

inline std::pair<int,bool> MicroCompletion(const toms25::Buffer& done,int maxSweeps,int& refined) {
    int32_t status[8];
    done.Download(status);
    refined=status[4];
    if(refined<0 || refined>8 || (refined && !status[3]))
        throw std::runtime_error("invalid tail refinement count");
    return MicroStatus(status,64,maxSweeps);
}

inline int RunMicro(const Config& c,const std::vector<float>& normalized,const std::vector<float>& scales,
                    aclrtStream stream,bool sortRows) {
    using toms25::Buffer;
    using toms25::Check;
    const int n=c.cols, batch=c.batch, lanes=std::min(40,batch);
    const size_t size=static_cast<size_t>(n)*n*sizeof(float)*batch;
    if(scales.size()!=static_cast<size_t>(batch) || normalized.size()*sizeof(float)!=size)
        throw std::runtime_error("micro input size mismatch");
    const bool refine=SVD_REFINE_MICRO_FACTORS && (c.computeU || c.computeVt);
    Buffer a(size),sigma(n*4*batch),left((refine || c.computeU)?size:0),vt((refine || c.computeVt)?size:0);
    Buffer done(size_t(32)*batch*c.repeat),factors(batch>1?sizeof(float)*batch:0);
    if(factors.bytes) factors.Upload(scales.data());
    a.Upload(normalized.data());
    Check(aclrtMemset(done.ptr,done.bytes,0xff,done.bytes),"small SVD status");
    std::vector<toms25::Event> start(c.repeat),end(c.repeat);
    for(int i=0;i<c.repeat;++i) {
        start[i].Record(stream);
        Check(aclrtlaunch_mp_micro(lanes,stream,a.ptr,sigma.ptr,vt.ptr,left.ptr,
              static_cast<char*>(done.ptr)+size_t(32)*batch*i,n,scales.front(),c.tol,c.sweeps,
              sortRows,batch,factors.ptr),"small Jacobi");
        end[i].Record(stream);
    }
    Check(aclrtSynchronizeStream(stream),"small SVD completion");
    std::vector<int32_t> status(size_t(c.repeat)*batch*8);
    done.Download(status.data());
    std::ofstream out(c.output+"/metrics.json");
    out<<std::setprecision(9)<<"{\"precision\":\"mixed\",\"algorithm\":\"aiv_givens_compensated\""
        <<",\"preset\":\""<<c.preset<<"\""
        <<",\"rows\":"<<n<<",\"cols\":"<<n<<",\"batch\":"<<batch;
    if(batch==1) out<<",\"input_scale\":"<<scales.front();
    else out<<",\"scale_per_matrix\":true";
    const int grouped=GroupedCount(n,batch,lanes,sortRows,SVD_GROUP_MICRO_BATCH!=0);
    const bool adaptive=SVD_MICRO_ADAPTIVE && grouped>0 && (n==24 || n==32);
    out <<",\"factor_residual_check\":"<<(refine?"true":"false")
        <<",\"adaptive_projection\":"<<(adaptive?"true":"false")
        <<",\"matrix_schedule\":\"cyclic\""
        <<",\"grouped_matrices\":"<<grouped<<",\"group_capacity\":"<<GroupCapacity(n,batch,lanes,grouped)
        <<",\"qr_preprocess\":true,\"qr_row_norm_order\":"<<(sortRows?"true":"false")
        <<",\"qr1_precision\":\"fp32\",\"qr_q_form\":\"ub\",\"compact_left_basis\":false"
        <<",\"seed_precision\":\"none\",\"projection_steps\":0,\"refresh_side\":\"left\""
        <<",\"fused_output_scale\":true"
        <<",\"accurate_tail\":true,\"refresh_backend\":\""
        <<(adaptive?"guarded_two_product_two_sum":"two_product_two_sum")<<"\""
        <<",\"stage1_pair_schedule\":\"none\",\"stage3_pair_schedule\":\"aiv_ring\""
        <<",\"tolerance\":"<<c.tol<<",\"compute_u\":"<<(c.computeU?"true":"false")
        <<",\"compute_vt\":"<<(c.computeVt?"true":"false")<<",\"q_layout\":\"thin_u\""
        <<",\"b_rows\":0,\"device_resident\":true,\"aic\":0,\"aiv\":"<<lanes<<",\"runs\":[";
    std::vector<float> times;
    bool ok=true;
    for(int i=0;i<c.repeat;++i) {
        int total=0,highest=0,converged=0,changedU=0,changedV=0;
        int accepted=0,retried=0,extraSweeps=0;
        for(int k=0;k<batch;++k) {
            const auto* p=status.data()+8*(size_t(i)*batch+k);
            const auto result=MicroStatus(p,n,c.sweeps);
            if(p[4]<0 || p[4]>8 || p[5]<0 || p[5]>8 ||
               ((p[4] || p[5]) && (!refine || !result.second)))
                throw std::runtime_error("invalid singular vector correction count");
            if(p[6]<0 || p[6]>1 || p[7]<0 || p[7]>c.sweeps ||
               (p[6] && (!result.second || p[7])) || ((p[6] || p[7]) && !adaptive))
                throw std::runtime_error("invalid adaptive QR status");
            accepted+=p[6];
            retried+=int(p[7]>0);
            extraSweeps+=p[7];
            changedU+=p[4];
            changedV+=p[5];
            total+=result.first;
            highest=std::max(highest,result.first);
            converged+=int(result.second);
        }
        if(accepted+retried>grouped)
            throw std::runtime_error("invalid adaptive QR matrix count");
        ok=ok && converged==batch;
        times.push_back(end[i].Since(start[i]));
        out<<(i?",":"")<<"{\"stage1_sweeps\":0,\"stage3_sweeps\":"<<highest
           <<",\"stage3_total_sweeps\":"<<total<<",\"converged_matrices\":"<<converged
           <<",\"qr_direct_matrices\":"<<accepted<<",\"qr_retried_matrices\":"<<retried
           <<",\"discarded_sweeps\":"<<extraSweeps
           <<",\"changed_u_columns\":"<<changedU<<",\"changed_v_columns\":"<<changedV
           <<",\"stage3_converged\":"<<(converged==batch?"true":"false")
           <<",\"fused_ms\":"<<times.back()<<",\"total_stream_ms\":"<<times.back()<<"}";
    }
    out<<"],\"stream_ms\":[";
    for(int i=0;i<c.repeat;++i) out<<(i?",":"")<<times[i];
    out<<"],\"converged\":"<<(ok?"true":"false")<<"}\n";
    if(!out) throw std::runtime_error("small SVD metrics write failed");
    SaveFinite(c.output+"/sigma.bin",sigma);
    if(c.computeU) SaveFinite(c.output+"/Q.bin",left);
    else std::filesystem::remove(c.output+"/Q.bin");
    if(c.computeVt) SaveFinite(c.output+"/Vt.bin",vt);
    else std::filesystem::remove(c.output+"/Vt.bin");
    std::filesystem::remove(c.output+"/B_rot.bin");
    if(c.computeU || c.computeVt) {
        std::vector<int32_t> order(size_t(n)*batch);
        for(int k=0;k<batch;++k) std::iota(order.begin()+k*n,order.begin()+(k+1)*n,0);
        Write(c.output+"/Q_order.bin",order);
    } else std::filesystem::remove(c.output+"/Q_order.bin");
    return ok?0:2;
}
} // namespace triangular
