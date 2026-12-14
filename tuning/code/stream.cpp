// Exact first and second moments for averaged SA. Never generates paths.
// Each row returns coefficients valid for all starts and multiplicative noise scales.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
using namespace std;
struct Moment {
    double v=0,c=0,s=0;  // variance of current, covariance with sum, variance of sum
    inline void update(double a, double r){
        v=a*a*v+r;
        c=a*c+v;
        s+=2*c-v;
    }
    double tail(const Moment& old, double w) const { return s-old.s-2*old.c*w; }
};
struct State {
    double f=1,g=1;
    Moment F,A,Z,X;
    inline void update(double fast,double slow,double h2,double lh) {
        A.update(slow,4*h2);
        Z.update(slow,h2*F.v);
        X.update(slow,h2*f*f);
        F.update(fast,2.25*lh*lh);
        f*=fast;g*=slow;
    }
};
// Coefficients of the state at a boundary in subsequent iterates and their sum.
struct Gain {
    double p=1,w=0;
    inline void update(double a){ p*=a; w+=p; }
    void append(Gain a){ w+=p*a.w; p*=a.p; }
};
struct Cut { State st; Gain fast,slow; };
int main(int argc,char**argv){
    if(argc!=5)throw runtime_error("stream L b queries output");
    int L=stoi(argv[1]); double b=stod(argv[2]);
    ifstream in(argv[3]); ofstream out(argv[4]);
    if(!in || !out) throw runtime_error("I/O error");
    out<<setprecision(17)<<"id,n,burn,bf,bs,vf,va,vz,vx\n";
    vector<pair<int,int>> req;
    map<int,int> cuts; cuts[0]=0;
    int q,n,d,id;
    in>>q;
    for(int i=0;i<q;i++){in>>n>>d;req.emplace_back(n,d);cuts[n]=cuts[d]=0;}
    int seq=0;
    for(auto& e:cuts)e.second=seq++;
    double cap,c,nu;
    while(in>>id>>cap>>c>>nu){
        State x;
        int t=0;
        vector<Cut> hist;
        const double bound=cap/L;
        const double scale=1+b;
        for(auto it:cuts){
            Gain f,s;
            // Compose segment gains later to support several burn-in windows.
            int upper=it.first;
            while(t<upper){
                ++t;
                double h=min(bound,c*(nu==.75 ? sqrt(sqrt(double(t)))/t : pow(double(t),-nu)));
                double lh=L*h;
                x.update(1-lh,1-scale*h,h*h,lh);
                f.update(1-lh);s.update(1-scale*h);
            }
            hist.push_back({x,f,s});
        }
        for(auto [N,D]:req){
            int i=cuts.at(D),j=cuts.at(N);
            auto& u=hist[i].st; auto& v=hist[j].st;
            Gain f,g;
            for(int k=i+1;k<=j;k++){f.append(hist[k].fast);g.append(hist[k].slow);}
            double m=N-D,m2=m*m;
            out<<id<<','<<N<<','<<D<<','<<pow(u.f*f.w/m,2)<<','<<pow(u.g*g.w/m,2)<<','
                <<v.F.tail(u.F,f.w)/m2<<','<<v.A.tail(u.A,g.w)/m2<<','
                <<v.Z.tail(u.Z,g.w)/m2<<','<<v.X.tail(u.X,g.w)/m2<<'\n';
        }
    }
}
