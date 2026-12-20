#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include "batch_qr/config.hpp"
#include "rectangular_args.hpp"

// Owns GM storage and one immutable descriptor; launches no device work.
class RectangularSvd {
    int m,n,batch,mp,np,longPad,shortPad,window;
    bool tall,computeU,preserveSmallVt;
public:
    DeviceBuffer raw,packed,qrA,qrQ,scale,tau,t,w,y,eye,work,finalQ;
    DeviceBuffer rowNorms,rowOrder,inverseRowOrder;
public:
    DeviceBuffer bout,sout,vtout,qout,descriptor,ticks;
    RectangularSvd(const Config& c,const std::vector<float>& input)
        : m(c.rows),n(c.cols),batch(c.batch),mp((m+63)/64*64),np((n+63)/64*64),
          longPad(std::max(mp,np)),shortPad(std::min(mp,np)),
          window(std::min(batch,kSdcBatchMax)),tall(m>=n),computeU(c.computeU),
          preserveSmallVt(c.preserveSmallVt || c.precision=="mixed-toms25"),
          raw(input.size()*4),packed(static_cast<size_t>(batch)*mp*np*4),qrA(packed.bytes),
          qrQ(tall&&computeU?static_cast<size_t>(batch)*mp*mp*4:0),scale(static_cast<size_t>(batch)*41*8*4),
          tau(static_cast<size_t>(window)*shortPad*4),t(static_cast<size_t>(window+1)*32768*4),
          w((kQdwhWVecTotal+kQdwhWGap+static_cast<size_t>(window)*128*longPad)*4),
          y(static_cast<size_t>(3)*64*longPad*window*4),eye(128*128*4),
          work(tall?static_cast<size_t>(batch)*np*np*4:packed.bytes),finalQ(qrQ.bytes),
          rowNorms(static_cast<size_t>(batch)*m*4),
          // MP-strided maps keep parallel matrix owners on separate cache lines.
          rowOrder(static_cast<size_t>(batch)*mp*4),
          inverseRowOrder(static_cast<size_t>(batch)*mp*4),
          bout(c.emitB?raw.bytes:0),sout(static_cast<size_t>(batch)*std::min(m,n)*4),
          vtout(c.computeVt?static_cast<size_t>(batch)*std::min(m,n)*n*4:0),
          qout(computeU?static_cast<size_t>(batch)*m*m*4:0),descriptor(sizeof(RectangularArgs)),ticks(8*64) {
        raw.Upload(input.data());
        std::vector<float> identity(128*128,0.0f);
        for(int i=0;i<128;++i) identity[i*128+i]=1.0f;
        eye.Upload(identity.data());
        const RectangularArgs args{
            reinterpret_cast<uint64_t>(raw.ptr),reinterpret_cast<uint64_t>(packed.ptr),
            reinterpret_cast<uint64_t>(qrA.ptr),reinterpret_cast<uint64_t>(qrQ.ptr),
            reinterpret_cast<uint64_t>(scale.ptr),reinterpret_cast<uint64_t>(tau.ptr),
            reinterpret_cast<uint64_t>(t.ptr),reinterpret_cast<uint64_t>(w.ptr),
            reinterpret_cast<uint64_t>(y.ptr),reinterpret_cast<uint64_t>(eye.ptr),
            reinterpret_cast<uint64_t>(work.ptr),reinterpret_cast<uint64_t>(finalQ.ptr),
            reinterpret_cast<uint64_t>(bout.ptr),reinterpret_cast<uint64_t>(sout.ptr),
            reinterpret_cast<uint64_t>(vtout.ptr),reinterpret_cast<uint64_t>(qout.ptr),
            reinterpret_cast<uint64_t>(ticks.ptr),m,n,batch,computeU?1:0,
            reinterpret_cast<uint64_t>(rowNorms.ptr),reinterpret_cast<uint64_t>(rowOrder.ptr),
            reinterpret_cast<uint64_t>(inverseRowOrder.ptr),kRectangularArgsAbiVersion,
            blocked_jacobi::EncodeRectangularMode(0,preserveSmallVt)};
        descriptor.Upload(&args);
    }
    size_t WorkspaceBytes() const {
        return raw.bytes+packed.bytes+qrA.bytes+qrQ.bytes+scale.bytes+tau.bytes+t.bytes+
               w.bytes+y.bytes+eye.bytes+work.bytes+finalQ.bytes+rowNorms.bytes+rowOrder.bytes+
               inverseRowOrder.bytes+descriptor.bytes+ticks.bytes;
    }
    void MakePhaseDescriptor(DeviceBuffer& target,uint32_t mode) {
        RectangularArgs args{};
        descriptor.Download(&args);
        args.reserved=blocked_jacobi::EncodeRectangularMode(
            mode,blocked_jacobi::RectangularPreserveSmallVt(args.reserved));
        target.Upload(&args);
    }
    void DownloadRowOrdering(std::vector<float>& norms,std::vector<uint32_t>& order,
        std::vector<uint32_t>& inverse) {
        const size_t count=static_cast<size_t>(batch)*m;
        norms.resize(count); order.resize(count); inverse.resize(count);
        rowNorms.Download(norms.data());
        std::vector<uint32_t> paddedOrder(static_cast<size_t>(batch)*mp);
        std::vector<uint32_t> paddedInverse(static_cast<size_t>(batch)*mp);
        rowOrder.Download(paddedOrder.data()); inverseRowOrder.Download(paddedInverse.data());
        for(int b=0;b<batch;++b) {
            std::copy_n(paddedOrder.data()+static_cast<size_t>(b)*mp,m,
                        order.data()+static_cast<size_t>(b)*m);
            std::copy_n(paddedInverse.data()+static_cast<size_t>(b)*mp,m,
                        inverse.data()+static_cast<size_t>(b)*m);
        }
    }
};
