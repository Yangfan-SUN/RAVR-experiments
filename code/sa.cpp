// Trace of the raw second moment of the full post-update average.
// Per coordinate retain E[x^2], E[x sum x] and E[(sum x)^2].
// The multiplicative innovation uses the fast coordinate BEFORE this update.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <string>
struct Moment{
    double x2=1., cross=0., sum2=0.;
    inline void advance(double factor,double noise){
        x2=factor*factor*x2+noise;
        cross=factor*cross+x2;
        sum2+=2*cross-x2;
    }
};
int main(int argc, char **argv) {
    const double b=argc>1 ? std::stod(argv[1]) : .30;
    int n, t=0;
    Moment fast,slow,slow0;
    const double gain=std::pow(2.,-0.25);
    std::cout << std::setprecision(17);
    while(std::cin>>n){
        if(n<=t) return 1;
        while(t<n) {
            ++t;
            const double h=std::min(1./1024,gain*std::pow(double(t),-0.875));
            slow.advance(1.-(1.+b)*h,h*h*(4.+64.*fast.x2));
            slow0.advance(1.-(1.+b)*h,4.*h*h);
            fast.advance(1.-1024.*h,2.25*(1024.*h)*(1024.*h));
        }
        std::cout<<n<<' '<<(fast.sum2+slow.sum2)/(double(n)*n)
                 <<' '<<(fast.sum2+slow0.sum2)/(double(n)*n)<<'\n';
    }
    return 0;
}
