// Exercise the same parser as the CLI/worker without constructing an ACL
// context or reading any matrix. The unreachable solver entry is discarded.
#define main unused_solver_entry_point
#include "../src/main.cpp"
#undef main
#include <cassert>
#include <sstream>

static Config options(const std::string& command) {
    std::istringstream in(command);
    std::vector<std::string> args{"svd","1"};
    for(std::string token;in>>token;) args.push_back(token);
    std::vector<char*> argv;
    for(auto& s:args) argv.push_back(s.data());
    return Parse(static_cast<int>(argv.size()),argv.data());
}

static void reject(const std::string& command) {
    try { (void)options(command); }
    catch(const std::runtime_error&) { return; }
    assert(false && "an unsupported option was accepted");
}

static void check_micro_groups() {
    using namespace triangular;
    for(int n : {8,16,24,32}) {
        const int width=n==8?8:4;
        assert(MicroWidth(n)==width);
        for(int b=1;b<=16385;++b) {
            const int lanes=std::min(40,b);
            int expected=0,paired=0;
            for(int lane=0;lane<lanes;++lane) {
                int cnt=1+(b-1-lane)/lanes;
                int rem=cnt%width;
                expected+=cnt-rem+(rem>=3?rem:0);
                paired+=cnt-rem+(rem>=2?rem:0);
            }
            assert(GroupedCount(n,b,lanes,false,true,false)==expected);
            assert(GroupedCount(n,b,lanes,false,true,true)==paired);
            assert(GroupedCount(n,b,lanes,false,true)==(SVD_MICRO_PAIR_SUFFIX?paired:expected));
            assert(GroupCapacity(n,b,lanes,expected)==(b<=80?1:width));
            assert(GroupCapacity(n,b,lanes,paired)==(b<=40?1:b<=80?2:width));
            assert(GroupedCount(n,b,lanes,true,true,true)==0);
            if(b==41) assert(paired==2);
            if(b==64) assert(paired==48);
            if(b==80 || b==81 || b==256) assert(paired==b);
            assert(GroupedCount(n,b,lanes,false,false)==0);
            assert(GroupedCount(n,b,lanes,true,true)==0);
            if(b<=80) assert(expected==0);
            if(b==81) assert(expected==3);
            if(b==120 || b==160 || b==320) assert(expected==b);
        }
    }
    assert(GroupedCount(64,160,40,false,true)==0);
    assert(GroupedCount(64,80,40,false,true,true)==0);
    assert(GroupedCount(32,256,40,false,true,false)==208);
    assert(GroupedCount(32,256,40,false,true,true)==256);
}

static void check_stage_storage() {
    using Layout=triangular::StageStorageLayout;
    constexpr size_t d=projection_contract::kDigits;
    constexpr size_t bytes=d*projection_contract::kDigitBytes;
    static_assert(!Layout{}.Enabled() && Layout{}.Total()==0);
    for(size_t n : {32,64,85,128,320,512,7744,8000,8192}) {
        const size_t sq=n*n;
        const auto square=Layout::ForSolve(n,n,false,false,false,false);
        assert(square.Enabled() && square.inputBytes==bytes*sq &&
               square.leftBytes==bytes*sq && square.partialBytes==4*sq);
        for(size_t m : {n+1,n+64,size_t(8192),size_t(32768)}) {
            if(m<=n || (m>8192 && n>512)) continue;
            const size_t full=m*n;
            for(bool direct:{false,true}) for(bool columns:{false,true}) {
                // Packed rotations use one d-by-d digit expansion.
                const auto packed=Layout::ForSolve(m,n,true,false,columns,false);
                assert(packed.inputBytes==sq*bytes*d && packed.leftBytes==full*bytes &&
                       packed.partialBytes==full*4*d);
                const auto plain=Layout::ForSolve(m,n,false,false,columns,direct);
                assert(plain.inputBytes==bytes*(columns||direct?full:sq));
                assert(plain.leftBytes==bytes*(columns||direct?sq:full));
                assert(plain.partialBytes==full*4);
                const auto stacked=Layout::ForSolve(m,n,false,true,columns,direct);
                assert(stacked.inputBytes==plain.inputBytes && stacked.leftBytes==plain.leftBytes &&
                       stacked.partialBytes==(full+127)/128*128*4*d);
            }
        }
    }
}

int main() {
    check_micro_groups();
    check_stage_storage();
    using namespace triangular;
    const std::string mixed=" 1 --precision mixed --no-b-rot ";
    using namespace blocked_jacobi;
    const auto aspect=mixed+"--preset aspect ";
    for(int parts:{3,4}) for(int edge=64;edge<=4096;edge+=64) {
        const SquareTilePlan plan{parts*edge,parts};
        if(plan.n>8192 && plan.n%128) {assert(!plan.Valid()); continue;}
        assert(plan.Valid() && plan.Width()<=8192);
        int visited=0;
        for(int col=0;col<parts-1;++col) for(int row=parts-2;row>=col;--row) {
            auto pair=plan.At(visited++);
            assert(pair.firstRow==row*edge && pair.firstCol==col*edge &&
                   pair.tail>=0 && pair.tail<=plan.Width() &&
                   pair.firstCol+plan.Width()+pair.tail==plan.n);
        }
        assert(plan.At(-1).tail<0 && plan.At(visited).tail<0 && visited==plan.Steps());
    }
    for(auto dims:{"12288 12288","16384 16384"}) {
        const int parts=std::string(dims)=="12288 12288"?3:4;
        const std::string args=dims+aspect;
        reject(args);
        const auto tile=args+"--square-tiles "+std::to_string(parts);
        if(SVD_TILED_SQUARE) {
            for(auto mode:{""," --compute-u"," --compute-vt off"," --compute-u --compute-vt off"}) {
                const auto p=options(tile+mode);
                assert(p.squareTiles==parts && !p.tsqrLeafRows && p.mpFp32Block==64 &&
                       p.mpFp16Block==64 && !p.emitB && !p.useMicro);
            }
        } else reject(tile);
        reject(tile+" --qr-row-order norm");
        reject(tile+" --tsqr-leaf-rows 8192");
        reject(tile+" --block 32");
        reject(tile+" --no-refresh");
    }
    for(int i=0;i<8;++i) {
        assert(SquareRing::B(i)!=SquareRing::Left(i));
        assert(SquareRing::B(i)!=SquareRing::B(i+1));
        assert(SquareRing::B(i)==SquareRing::Left(i+1));
        assert(SquareRing::Panel(i)!=SquareRing::Left(i));
        assert(!i || SquareRing::Panel(i)!=SquareRing::B(i));
    }
    for(auto n:{"256","512","12288","16384"}) {
        auto striped=std::string(n)+" "+n+aspect+"--square-tiles 4 --square-stripes 8";
        if(SVD_TILED_SQUARE && SVD_REUSE_STAGE_STORAGE) {
            auto p=options(striped+" --compute-u --projection-steps 3 --repeat 2");
            assert(p.squareStripes==8 && p.squareTiles==4 && p.refreshAfter==1);
        } else reject(striped);
        reject(striped+" --refresh-after 2 --projection-steps 2");
        reject(striped+" --left-basis compact");
    }
    reject("192 192"+aspect+"--square-tiles 3 --square-stripes 8");
    reject("16384 16384"+aspect+"--square-tiles 4 --square-stripes 4");
    reject("256 256"+aspect+"--square-stripes 8");
    reject("12288 16384"+aspect+"--square-tiles 3");
    reject("16384 16384 1 --precision mixed --preset aspect --square-tiles 4");
    reject("16384 16384"+aspect+"--square-tiles 3");
    reject("16384 16384"+aspect+"--square-tiles 0");
    reject("32768 32768"+aspect+"--square-tiles 4");
    for(auto precision:{"fp32","fp16"}) for(auto qr:{"off","on","auto"}) {
        for(auto shape:{"64 64 1","128 64 1","64 128 2"}) {
            auto args=std::string(shape)+" --precision "+precision+" --qr "+qr;
            const auto full=options(args+" --compute-u");
            assert(full.computeVt && full.computeU && full.emitB);
            const auto uv=options(args+" --compute-u --no-b-rot");
            assert(uv.computeVt && uv.computeU && !uv.emitB);
            const auto values=options(args+" --compute-vt off");
            assert(!values.computeVt && !values.computeU && !values.emitB);
            const auto left=options(args+" --compute-u --compute-vt off");
            assert(!left.computeVt && left.computeU && !left.emitB);
        }
    }
    reject("128 64 1 --precision mixed-toms25 --compute-vt off");
    reject("128 64 1 --precision mixed-toms25 --no-b-rot");
    reject("320 64 1 --precision fp32 --preset aspect");
    reject("320 64"+aspect+"--no-refresh");
    reject("320 64"+mixed+"--preset unknown");
    for(int side:{8,16,24,32}) for(int batch:{2,39,40,41,16384}) {
        auto n=std::to_string(side);
        auto args=n+" "+n+" "+std::to_string(batch)+" --precision mixed ";
        assert(options(args+"--preset aspect --no-b-rot").useMicro);
        assert(options(args+"--micro on --compute-vt off --no-b-rot").useMicro);
        reject(args+"--preset aspect");
        reject(args+"--no-b-rot");
        reject(args+"--no-b-rot --preset aspect --micro off");
    }
    reject("64 64 2 --precision mixed --preset aspect --no-b-rot");
    reject("16 8 41 --precision mixed --preset aspect --no-b-rot");
    for(const auto* dims:{"16000 128","16384 256","32000 256","32768 512"}) {
        if(projection_contract::PackedRightSupported(256)) {
            auto p=options(dims+aspect);
            assert(p.tsqrLeafRows==8192 && p.tallSeed=="qr" && p.tallFinal=="factor");
            assert(p.tallProduct=="packed" && p.projectionSteps==2);
        } else reject(dims+aspect);
        reject(dims+mixed);
        reject(dims+aspect+"--qr-row-order norm");
        reject(dims+aspect+"--qr-q full");
        reject(dims+aspect+"--tall-product packed-columns");
        reject(dims+aspect+"--tall-final direct");
    }
    if(projection_contract::PackedRightSupported(128))
        assert(options("512 128"+aspect+"--tsqr-leaf-rows 256").tsqrLeafRows==256);
    reject("512 128"+aspect+"--tsqr-leaf-rows 64");
    reject("512 128"+aspect+"--tsqr-leaf-rows 512");
    reject("8193 128"+aspect);
    reject("32769 128"+aspect);
    reject("12288 12288"+aspect);
    reject("128 16384"+aspect);
    for(int n=128;n<=512;n+=64) for(int m=8256;m<=32768;m+=64) {
        const TallQrPartition part{m,n,8192};
        assert(part.Valid() && part.Begin(0)==0 && part.Begin(part.Pieces())==m);
        for(int i=0;i<part.Pieces();++i) {
            assert(part.Count(i)%64==0 && part.Count(i)>=2*n && part.Count(i)<=8192);
            assert(part.Count(0)-part.Count(i)<=64 && part.Count(0)>=part.Count(i));
        }
    }
    for(const auto* dims:{"8000 64","64 8000"}) {
        auto p=options(dims+aspect+"--qr-row-order norm --compute-u");
        assert(p.preset=="aspect" && p.tallSeed=="qr" && p.useMicroFinish);
        assert(p.rowOrder==RowOrder::Norm && p.tallFinal=="polish");
        assert((p.tallProduct=="packed")==projection_contract::PackedRightSupported(64));
        assert((p.tallQr=="guarded")==UseSinglePanel(8000,64,QForm::Auto,false));
        p=options(dims+aspect+"--micro off --tall-qr householder --tall-seed fp16 --tall-product layered");
        assert(!p.useMicroFinish && p.tallFinal=="auto" && p.tallSeed=="fp16");
        assert(p.tallQr=="householder" && p.tallProduct=="layered");
        assert(options(dims+aspect+"--tall-final direct").tallProduct=="auto");
        assert(!options(dims+aspect+"--pair-order circle").useMicroFinish);
        assert(!options(dims+aspect+"--band-sweeps 1").useMicroFinish);
        assert(options(dims+aspect+"--qr-q full").tallQr=="auto");
        assert(options(dims+aspect+"--mp-fp16-max-sweeps 3").tallSeed=="auto");
    }
    assert(options("321 64"+aspect).tallQr=="auto");
    assert(!options("320 64 1 --precision mixed --preset aspect").useMicroFinish);
    for(const auto* dims:{"8000 320","320 8000"}) {
        const auto p=options(dims+aspect);
        assert(p.projectionSteps==2 && p.band.passes==4 && p.band.width==2 && p.band.compact);
        assert((p.tallProduct=="packed")==projection_contract::PackedRightSupported(320));
        assert((p.tallFinal=="factor")==projection_contract::PackedRightSupported(320));
        assert((p.tallSeed=="qr")==projection_contract::PackedRightSupported(320));
        assert(options(dims+aspect+"--mp-fp16-max-sweeps 2").tallSeed=="auto");
        assert(options(dims+aspect+"--tall-seed fp16").tallSeed=="fp16");
        assert(options(dims+aspect+"--tall-final qr").tallFinal=="qr");
        assert(options(std::string(dims)+" 1 --precision mixed --preset aspect").tallFinal=="auto");
        const auto manual=options(dims+aspect+"--band-sweeps 0 --pair-order finish --projection-steps 1");
        assert(manual.projectionSteps==1 && !manual.band.passes && manual.pairOrder==PairOrder::Finish);
    }
    const auto big="8000 8000"+aspect;
    const auto chosen=options(big);
    assert(chosen.projectionSteps==4 && chosen.pairOrder==PairOrder::Anti);
    assert(chosen.band.passes==4 && chosen.band.width==15 && chosen.band.compact);
    assert(!options(big+"--band-layout scan").band.compact);
    assert(options(big+"--band-layout grow --band-width 5").band.growing);
    assert(options(big+"--band-width 5").band.width==5);
    assert(!options(big+"--fixed-sweeps").band.passes);
    assert(!options(big+"--mp-skip-unchanged-pairs off").band.passes);
    assert(!options("8000 8000 1 40 4 --precision mixed --preset aspect").band.passes);
    assert(!options("8000 8000"+mixed+"--preset default").band.passes);
    for(int m=64;m<=8000;m+=256) for(int n=64;n<=8000;n+=256) {
        const auto dims=std::to_string(m)+" "+std::to_string(n);
        for(auto flags:{"--compute-u","--compute-vt off"}) {
            const auto p=options(dims+aspect+flags);
            const int k=std::min(m,n);
            assert(!OrderInputRows(p.rowOrder) && p.accurateTail && p.refreshAfter==1);
            assert((p.band.passes==4)==(k>=320));
            assert(p.useMicroFinish==(m!=n && k==64));
            bool qr320=m!=n && k==320 && projection_contract::PackedRightSupported(320);
            assert((p.tallSeed=="qr")==(p.useMicroFinish || qr320));
            assert((p.tallFinal=="factor")==qr320);
            assert((p.projectionSteps==2)==(m!=n && k==320));
        }
    }
    static_assert(!UseAntiOrder(PairOrder::Finish,true) && UseAntiOrder(PairOrder::Finish,false));
    static_assert(UseAntiOrder(PairOrder::Anti,true) && !UseAntiOrder(PairOrder::Circle,false));
    static_assert(DecodeAntiOrder(PairOrderFlags(true)) && !DecodeAntiOrder(PairOrderFlags(false)));
    static_assert(DecodeAntiOrder(0)==kDefaultAnti);
    auto routing=options("8000 320"+mixed+"--pair-order finish --band-layout compact --band-sweeps 4");
    assert(routing.pairOrder==PairOrder::Finish && routing.band.compact);
    assert(!(routing.band.Flags() & kTogglePairOrder));
    assert(options("96 96"+mixed+"--pair-order circle").pairOrder==PairOrder::Circle);
    assert(options("96 96"+mixed+"--pair-order anti").pairOrder==PairOrder::Anti);
    reject("96 96"+mixed+"--pair-order other");
    reject("96 96 1 --precision fp16 --pair-order anti");
    reject("96 64"+mixed+"--pair-order finish --micro on");
    for(int n:{8,16,24,32}) {
        const auto dims=std::to_string(n)+" "+std::to_string(n);
        const auto q=options(dims+mixed+"--compute-u --qr-row-order norm");
        assert(q.useMicro && q.computeU && q.computeVt && OrderInputRows(q.rowOrder));
        assert(options(dims+aspect).useMicro);
        assert(!options(dims+mixed+"--micro off").useMicro);
        assert(!options(dims+mixed+"--pair-schedule auto").useMicro);
        assert(!options(dims+" 1 --precision mixed").useMicro);
    }
    for(const auto& dims:{"8000 64","64 8000","385 129","129 385"}) {
        const auto q=options(dims+mixed+"--tall-seed qr --tall-product layered --qr-q thin --qr-row-order norm");
        assert(q.tallSeed=="qr" && q.qrForm==QForm::Thin && q.tallProduct=="layered");
        assert(q.accurateTail && q.refreshAfter==1 && q.rowOrder==RowOrder::Norm);
        const auto d=options(dims+mixed+"--compute-vt off --tall-final direct");
        assert(!d.computeVt && !d.emitB && d.projectionSteps==d.refreshAfter);
        assert(options(dims+mixed+"--tall-product auto").tallProduct=="auto");
        assert(options(dims+mixed+"--tall-product stacked").tallProduct=="stacked");
    }
    const auto tall="320 64"+mixed;
    assert(options(tall+"--tall-qr householder").tallQr=="householder");
    if(triangular::UseSinglePanel(320,64,QForm::Auto,false)) {
        assert(options(tall+"--tall-qr guarded").tallQr=="guarded");
        assert(options("64 320"+mixed+"--tall-qr guarded --compute-u").tallQr=="guarded");
    } else reject(tall+"--tall-qr guarded");
    reject(tall+"--tall-qr guarded --qr-q full");
    reject(tall+"--tall-qr guarded --tall-final direct");
    reject("321 64"+mixed+"--tall-qr guarded");
    reject("320 128"+mixed+"--tall-qr guarded");
    reject("64 64"+mixed+"--tall-qr guarded");
    reject(tall+"--tall-qr unsupported");
    if(projection_contract::PackedRightSupported(64)) {
        const auto p=options(tall+"--tall-seed qr --tall-product packed --trace-qr");
        assert(p.tallProduct=="packed" && p.traceQr);
        assert(options("64 320"+mixed+"--tall-product packed").tallProduct=="packed");
    } else reject(tall+"--tall-product packed");
    reject("320 65"+mixed+"--tall-product packed");
    reject("8000 576"+mixed+"--tall-product packed");
    reject(tall+"--tall-product packed --tall-final direct");
    if(projection_contract::PackedRightSupported(64)) {
        assert(options("320 64"+aspect+"--tall-product packed-columns").tallQr!="guarded");
        assert(options("64 320"+mixed+"--tall-product packed-columns").tallProduct=="packed-columns");
        assert(options("8000 320"+aspect+"--tall-product packed-columns").projectionSteps==2);
        assert(options("320 64"+mixed+"--tall-product packed-columns --tall-final direct").tallFinal=="direct");
    } else reject("320 64"+mixed+"--tall-product packed-columns");
    reject("320 64"+mixed+"--tall-product packed-columns --tall-qr guarded");
    reject("321 64"+mixed+"--tall-product packed-columns");
    reject("320 96"+mixed+"--tall-product packed-columns");
    reject("8000 576"+mixed+"--tall-product packed-columns");
    reject("320 320"+mixed+"--tall-product packed-columns");
    assert(options("8000 576"+mixed+"--tall-product stacked").tallProduct=="stacked");
    assert(options("8000 576"+mixed+"--tall-product columns").tallProduct=="columns");
    assert(options("576 8000"+mixed+"--tall-product columns").tallProduct=="columns");
    assert(options("320 64"+aspect+"--tall-product columns").tallQr!="guarded");
    reject("321 64"+mixed+"--tall-product columns");
    reject("320 65"+mixed+"--tall-product columns");
    reject(tall+"--tall-product columns --tall-final direct");
    reject(tall+"--tall-product columns --tall-qr guarded");
    reject("320 320"+mixed+"--tall-product columns");
    reject("576 576"+mixed+"--tall-product stacked");
    assert(options(tall+"--tall-final factor").tallFinal=="factor");
    assert(options("64 320"+mixed+"--tall-final factor --compute-u").computeU);
    assert(options(tall+"--tall-final factor --projection-steps 3 --compute-vt off").projectionSteps==3);
    assert(options(tall+"--tall-final factor --projection-steps 3").projectionSteps==3);
    assert(options("64 320"+mixed+"--tall-final factor --compute-u --projection-steps 3").computeU);
    assert(options("3136 320"+mixed+"--preset aspect --tall-final factor").projectionSteps==2);
    assert(options("320 3136"+mixed+"--preset aspect --tall-final factor --compute-u").projectionSteps==2);
    reject(tall+"--tall-final factor --refresh-after 3 --projection-steps 2");
    reject(tall+"--tall-final polish --micro on --projection-steps 2");
    reject("320 64 1 --precision mixed --tall-final factor");
    reject(tall+"--no-refresh --tall-seed qr");
    reject(tall+"--tall-seed qr --refresh-after 2 --projection-steps 2");
    reject(tall+"--tall-product other");
    reject(tall+"--qr-row-order other");
    assert(options(tall+"--micro on").useMicroFinish);
    assert(options("64 320"+mixed+"--micro on").useMicroFinish);
    assert(!options(tall+"--micro off").useMicroFinish);
    reject(tall+"--micro on --tall-final direct");
    reject(tall+"--tall-final polish");
    reject("64 64"+mixed+"--micro on --tall-final polish");
    reject("320 32"+mixed+"--micro on --tall-final polish");
    assert(options(tall+"--micro on --tall-final polish").useMicroFinish);
    assert(options("64 320"+mixed+"--micro on --tall-final polish --compute-u").computeU);
    assert(!options(tall+"--micro on --tall-final polish --compute-vt off").computeVt);
    reject(tall+"--micro on --projection-steps 2");
    reject(tall+"--micro on --mp-fp32-block 32");
    reject("320 65"+mixed+"--micro on");
    reject("8000 8000"+mixed+"--tall-seed qr");
    reject("8000 8000"+mixed+"--qr off");
    const auto band=options("8000 8000"+mixed+"--band-sweeps 4");
    assert(band.device==1 && band.rows==8000 && band.cols==8000 && band.batch==1);
    assert(band.band.passes==4 && band.band.width==31 && band.skipUnchangedPairs);
    assert(!band.band.compact);
    const auto near=options("8000 8000"+mixed+"--band-sweeps 4 --band-layout compact").band;
    assert(near.compact && near.Rounds(0,250)==62 && near.Rounds(4,250)==249);
    assert(near.FirstEpoch(4,250)==248 && near.FirstEpoch(5,250)==497);
    const auto grow=options("8000 8000"+mixed+"--band-sweeps 6 --band-layout grow").band;
    assert(grow.compact && grow.growing && !(grow.Flags() & kTogglePairOrder));
    assert(grow.Radius(0)==3 && grow.Radius(1)==7 && grow.Radius(2)==15 && grow.Radius(3)==31);
    assert(grow.FirstEpoch(6,250)==236 && grow.FirstEpoch(7,250)==485);
    reject(tall+"--band-layout grow");
    reject(tall+"--band-layout compact");
    reject(tall+"--band-sweeps 2 --band-layout unchecked");
    reject(tall+"--band-sweeps 2 --mp-fp32-block 16 --band-width 2 --band-layout compact");
    assert(options("64 320"+mixed+"--mp-fp32-block 16 --band-sweeps 2 --band-width 1").band.width==1);
    reject(tall+"--band-width 1");
    reject(tall+"--band-sweeps 9");
    reject(tall+"--band-sweeps 1 --micro on");
    reject(tall+"--band-sweeps 1 --mp-fp32-block 32");
    reject(tall+"--band-sweeps 1 --mp-fp32-block 16 --band-width 3");
    reject("320 320 1 40 3 --precision mixed --band-sweeps 3");
    reject("320 320 1 --precision fp32 --band-sweeps 1");
    reject("64 8000 1 --precision mixed-toms25");
    reject("64 8000 1 --precision fp32-iter");
}
