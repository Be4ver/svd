#pragma once
#include "batch_qr/config.hpp"
#include "rectangular_args.hpp"

// Owns GM storage and one immutable descriptor; launches no device work.
class RectangularSvd {
    int m,n,batch,mp,np,longPad,shortPad,window;
    bool tall,computeU;
    DeviceBuffer raw,packed,qrA,qrQ,scale,tau,t,w,y,eye,work,finalQ;
public:
    DeviceBuffer bout,sout,vtout,qout,descriptor,ticks;
    RectangularSvd(const Config& c,const std::vector<float>& input)
        : m(c.rows),n(c.cols),batch(c.batch),mp((m+63)/64*64),np((n+63)/64*64),
          longPad(std::max(mp,np)),shortPad(std::min(mp,np)),
          window(std::min(batch,kSdcBatchMax)),tall(m>=n),computeU(c.computeU),
          raw(input.size()*4),packed(static_cast<size_t>(batch)*mp*np*4),qrA(packed.bytes),
          qrQ(tall&&computeU?static_cast<size_t>(batch)*mp*mp*4:0),scale(static_cast<size_t>(batch)*41*8*4),
          tau(static_cast<size_t>(window)*shortPad*4),t(static_cast<size_t>(window+1)*32768*4),
          w((kQdwhWVecTotal+kQdwhWGap+static_cast<size_t>(window)*128*longPad)*4),
          y(static_cast<size_t>(3)*64*longPad*window*4),eye(128*128*4),
          work(tall?static_cast<size_t>(batch)*np*np*4:packed.bytes),finalQ(qrQ.bytes),
          bout(raw.bytes),sout(static_cast<size_t>(batch)*std::min(m,n)*4),
          vtout(static_cast<size_t>(batch)*std::min(m,n)*n*4),
          qout(computeU?static_cast<size_t>(batch)*m*m*4:0),descriptor(sizeof(RectangularArgs)),ticks(6*64) {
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
            reinterpret_cast<uint64_t>(ticks.ptr),m,n,batch,computeU?1:0};
        descriptor.Upload(&args);
    }
    size_t WorkspaceBytes() const {
        return raw.bytes+packed.bytes+qrA.bytes+qrQ.bytes+scale.bytes+tau.bytes+t.bytes+
               w.bytes+y.bytes+eye.bytes+work.bytes+finalQ.bytes+descriptor.bytes+ticks.bytes;
    }
};
