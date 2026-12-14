// Matched-observation simulation for the two-coordinate affine example.
// Each step's word gives 16 independent pseudorandom sign triples. In lane j
// bits j, j+16 and j+32 feed BOTH algorithms. Groups use disjoint jumps of
// xoshiro256** (SplitMix64 initialization).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>
namespace {
constexpr int W=16;
using V=std::array<double,W>;
using u64=std::uint64_t;
constexpr double L=1024.,b=.30,z=8.;
struct RNG {
    std::array<uint64_t,4> s;
    static uint64_t rot(uint64_t x, int k) {return (x<<k)|(x>>(64-k));}
    uint64_t next() {
        uint64_t out=rot(s[1]*5,7)*9,t=s[1]<<17;
        s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rot(s[3],45);
        return out;
    }
    explicit RNG(uint64_t x) {
        for(auto& a:s){
            uint64_t z=(x+=UINT64_C(0x9e3779b97f4a7c15));
            z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
            z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
            a=z^(z>>31);
        }
    }
    void jump() {
        constexpr uint64_t p[]={0x180ec6d33cfd0abaULL,0xd5a61266f0c9392cULL,
                                0xa9582618e03fc9aaULL,0x39abdc4529b1661cULL};
        std::array<uint64_t,4> jumped{};
        for(auto w:p)for(int k=0;k<64;k++){
            if((w>>k)&1)for(int j=0;j<4;j++)jumped[j]^=s[j];
            next();
        }
        s=jumped;
    }
};
struct Budget { int n,K,T; std::array<int,3> m; double eta; };
struct Result { double rx,ry,sx,sy,sy0; };
struct State {
    V x{},y{},X{},Y{},y0{},Y0{};
    RNG rng;
    explicit State(RNG seed) : rng(seed) { x.fill(1.); y.fill(1.); y0.fill(1.); }
    static inline double sign(u64 word,int bit) {
        return ((word>>bit)&1) ? 1. : -1.;
    }
    // Since both stepsizes are <= 1/L and |x01| <= 1.5, all fast iterates
    // belong to [-1.5,1.5]. clip_5 is therefore the identity along each path.
    inline void sa(int j,double h,double e,double f,double g){
        const double a=1.6*e+1.2*f;
        y0[j]-=h*((1+b)*y0[j]+a);
        Y0[j]+=y0[j];
        y[j]-=h*((1+b)*y[j]+a+z*g*x[j]);
        x[j]-=h*L*(x[j]+1.5*e);
        X[j]+=x[j]; Y[j]+=y[j]; // post-update average
    }
    void simulate(const Budget& c,const std::vector<double>& steps,Result* out) {
        V u{},v{}; u.fill(1.); v.fill(1.);
        int pos=0;
        for(int m:c.m){
            V bx{},by{};
            for(int r=0;r<c.K;++r){
                V A{},D{},F{};
                for(int i=0;i<m;++i){
                    const double h=steps[pos++];
                    const u64 word=rng.next();
                    for(int j=0;j<W;++j){
                        const double e=sign(word,j),f=sign(word,j+16),g=sign(word,j+32);
                        sa(j,h,e,f,g);
                        A[j]+=e; D[j]+=f; F[j]+=g;
                    }
                }
                V ax{},ay{},p=u,q=v,sx{},sy{};
                for(int j=0;j<W;++j){
                    ax[j]=1.5*A[j]/m;
                    ay[j]=b*v[j]+(1.6*A[j]+1.2*D[j]+z*u[j]*F[j])/m;
                }
                for(int t=0;t<c.T;++t){
                    const double h=steps[pos++];
                    const u64 word=rng.next();
                    for(int j=0;j<W;++j){
                        const double e=sign(word,j),f=sign(word,j+16),g=sign(word,j+32);
                        sa(j,h,e,f,g);
                        sx[j]+=p[j]; sy[j]+=q[j]; // SF uses pre-update iterates
                        q[j]-=c.eta*(q[j]+ay[j]+z*g*(p[j]-u[j]));
                        p[j]-=c.eta*L*(p[j]+ax[j]);
                    }
                }
                for(int j=0;j<W;++j){
                    u[j]=sx[j]/c.T; v[j]=sy[j]/c.T;
                    bx[j]+=u[j]; by[j]+=v[j];
                }
            }
            for(int j=0;j<W;++j){ u[j]=bx[j]/c.K; v[j]=by[j]/c.K; }
        }
        for(int j=0;j<W;++j)out[j]={u[j],v[j],X[j]/pos,Y[j]/pos,Y0[j]/pos};
    }
};
} // namespace

int main(int argc,char** argv) try {
    if(argc!=3) throw std::runtime_error("usage: cloud INPUT OUTPUT");
    Budget c;
    int paths;
    u64 seed;
    std::ifstream input(argv[1]);
    if(!(input>>c.n>>c.K>>c.T>>c.m[0]>>c.m[1]>>c.m[2]>>c.eta>>seed>>paths)
       || c.n<1 || c.K<1 || c.T<1 || *std::min_element(c.m.begin(),c.m.end())<1
       || !(c.eta>0. && c.eta*L<=1.) || paths<1 || c.n%c.K!=0
       || c.n/c.K!=(3LL*c.T+c.m[0]+c.m[1]+c.m[2]))
        throw std::runtime_error("invalid budget, stepsize or sample count");
    std::vector<double> h(c.n);
    const double gain=std::pow(2.,-.25);
    for(int i=0;i<c.n;++i) h[i]=std::min(1./L,gain*std::pow(i+1.,-.875));
    const int groups=1+(paths-1)/W, workers=std::min(4,groups);
    std::vector<Result> points(static_cast<size_t>(W)*groups);
    std::vector<RNG> streams;
    RNG rng(seed);
    for(int i=0;i<groups;++i){ streams.push_back(rng); rng.jump(); }
    std::vector<std::thread> pool;
    for(int i=0;i<workers;++i)pool.emplace_back([&,i]{
        for(int j=i;j<groups;j+=workers)
            State(streams[j]).simulate(c,h,points.data()+W*j);
    });
    for(auto& worker:pool)worker.join();
    std::ofstream out(argv[2]);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(17)<<"path,rx,ry,sx,sy,sy0\n";
    for(int i=0;i<paths;++i){
        auto p=points[i];
        if(!(std::isfinite(p.rx)&&std::isfinite(p.ry)&&std::isfinite(p.sx)&&std::isfinite(p.sy)&&std::isfinite(p.sy0)))
            throw std::runtime_error("non-finite point");
        out<<i<<','<<p.rx<<','<<p.ry<<','<<p.sx<<','<<p.sy<<','<<p.sy0<<'\n';
    }
    out.close();
    return 0;
} catch(const std::exception& e){
    std::cerr<<"cloud: "<<e.what()<<'\n'; return 1;
}
