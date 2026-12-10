/* Gaussian innovations for irregular OU (one state) and exact Matern-3/2
   (two states, derivative divided by lambda). Restart at every event.
   Whiten residual and all five random-effect columns with the same gains. */
#include <math.h>
void gp_stats(int n, int kernel, double amp, double tau, const int *event,
              const double *gap, const double *sigma, const double *phase,
              const double *flux, const int *index, const double *alpha,
              const double *grid, double *stats) {
    double P=0,C=0,D=0, mean[6]={0}, slope[6]={0};
    const double variance=amp*amp;
    for(int i=0;i<n;i++){
        int first=(i==0 || event[i]!=event[i-1]);
        if(first){
            P=D=variance; C=0;
            for(int j=0;j<6;j++)mean[j]=slope[j]=0;
        }
        double x=gap[i]*(kernel==2?sqrt(3.):1.)/tau;
        double a=exp(-x), f=a, g=0, h=0, l=0;
        if(kernel==2){f=a*(1+x);g=a*x;h=-g;l=a*(1-x);}
        if(!first){
            /* Propagate P-S relative to stationary covariance S. */
            double p=P-variance,d=D-variance;
            P=variance+f*f*p+2*f*g*C+g*g*d;
            if(kernel==2){
                D=variance+h*h*p+2*h*l*C+l*l*d;
                C=f*h*p+(f*l+g*h)*C+g*l*d;
            }
        }
        double s=sigma[i]*sigma[i], innov=P+s, km=P/innov, ks=C/innov;
        D-=C*ks; C*=s/innov; P*=s/innov;
        int k=index[i]; double delta=grid[k]+alpha[i]*(grid[k+1]-grid[k]);
        double m=1+delta,u=phase[i], z[6]={flux[i]-delta,m,m*u,m*u*u,m*u*u*u,delta};
        double *out=stats+22*event[i], inv=1./sqrt(innov);
        for(int j=0;j<6;j++){
            double b=f*mean[j]+g*slope[j], c=h*mean[j]+l*slope[j];
            double r=z[j]-b; mean[j]=b+km*r; slope[j]=c+ks*r; z[j]=r*inv;
        }
        int k2=0;
        for(int j=0;j<6;j++)for(int t=0;t<=j;t++)out[k2++]+=z[j]*z[t];
        out[21]+=log(innov);
    }
}

