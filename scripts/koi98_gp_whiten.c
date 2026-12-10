/* Generic multi-right-hand-side innovations transform. Each input column is
   a time series on one event. Same stationary covariance as gp_stats. */
#include <math.h>
#include <stdlib.h>
double gp_whiten(int n,int cols,int kernel,double amp,double tau,const double *gap,
                 const double *sigma,const double *input,double *output){
    double var=amp*amp,P=var,D=var,C=0,ld=0,mean[cols],slope[cols];
    for(int j=0;j<cols;j++){mean[j]=0;slope[j]=0;}
    for(int i=0;i<n;i++){
        double x=gap[i]*(kernel==2?sqrt(3.):1.)/tau,a=exp(-x);
        double f=a,g=0,h=0,l=0;
        if(kernel==2){f=a*(1+x);g=a*x;h=-g;l=a*(1-x);}
        if(i){
            double p=P-var,d=D-var;P=var+f*f*p+2*f*g*C+g*g*d;
            if(kernel==2){D=var+h*h*p+2*h*l*C+l*l*d;C=f*h*p+(f*l+g*h)*C+g*l*d;}
        }
        double s=sigma[i]*sigma[i],v=P+s,b=P/v,c=C/v;
        P*=s/v;D-=C*c;C*=s/v;ld+=log(v);double inv=1/sqrt(v);
        for(int j=0;j<cols;j++){
            double mu=f*mean[j]+g*slope[j], vel=h*mean[j]+l*slope[j];
            double r=input[i*cols+j]-mu;mean[j]=mu+b*r;slope[j]=vel+c*r;
            output[i*cols+j]=r*inv;
        }
    }
    return ld;
}

